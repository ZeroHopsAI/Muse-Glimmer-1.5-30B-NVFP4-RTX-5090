"""Runtime planner and launcher for the SM120 native NVFP4 paged causal prefill kernel.

Controlled by VLLM_MUSE_NVFP4_NATIVE_PREFILL:
  0 (default): disabled (stock FlashInfer FA2 path)
  2:           2-pass residual NVFP4 Q * NVFP4 K + FP8->FP16 P*V (FP32 outer accum)
  1:           1-pass NVFP4 Q * NVFP4 K + FP8->FP16 P*V (FP32 outer accum)
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

ENV_MODE = "VLLM_MUSE_NVFP4_NATIVE_PREFILL"
ENV_SO_PATH = "VLLM_MUSE_NVFP4_NATIVE_PREFILL_SO"
DEFAULT_SO_PATH = "/usr/local/lib/libmuse_sm120_nvfp4_prefill.so"

TILE_Q_TOKS = 8
TILE_KV = 64
GROUP_SIZE = 16
HEAD_DIM = 128
MAX_SPLITS = 64


def configured_q_passes() -> int:
    raw = os.environ.get(ENV_MODE, "0").strip()
    if raw in ("", "0", "off", "false"):
        return 0
    val = int(raw)
    if val not in (1, 2):
        raise ValueError(f"{ENV_MODE} must be 0, 1, or 2, got {raw!r}")
    return val


_LIB_FN = None


def _load_fn():
    global _LIB_FN
    if _LIB_FN is not None:
        return _LIB_FN
    so_path = os.environ.get(ENV_SO_PATH, DEFAULT_SO_PATH)
    if not Path(so_path).is_file():
        raise FileNotFoundError(f"SM120 NVFP4 prefill library not found: {so_path}")
    lib = ctypes.CDLL(so_path)
    fn = lib.sm120_nvfp4_paged_prefill
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    _LIB_FN = fn
    return fn


def choose_num_splits(
    total_q_tiles: int,
    num_kv_heads: int,
    max_kv_len: int,
    sm_count: int = 170,
) -> int:
    """Pick a KV split factor to keep SMs saturated on short tails over deep context."""
    base_ctas = total_q_tiles * num_kv_heads
    if base_ctas <= 0 or max_kv_len < 1024 or base_ctas >= sm_count:
        return 1
    target_ctas = sm_count * 2
    splits = max(1, target_ctas // base_ctas)
    # Keep at least 8 KV tiles (512 tokens) per split so merge overhead stays tiny.
    max_useful = max(1, max_kv_len // (TILE_KV * 8))
    return min(MAX_SPLITS, splits, max_useful)


def build_tile_lists(qo_indptr_cpu: list[int] | torch.Tensor) -> tuple[list[int], list[int]]:
    if isinstance(qo_indptr_cpu, torch.Tensor):
        indptr = qo_indptr_cpu.tolist()
    else:
        indptr = list(qo_indptr_cpu)
    t_req: list[int] = []
    t_qoff: list[int] = []
    for r in range(len(indptr) - 1):
        qlen = int(indptr[r + 1] - indptr[r])
        for off in range(0, qlen, TILE_Q_TOKS):
            t_req.append(r)
            t_qoff.append(off)
    return t_req, t_qoff


@dataclass(slots=True)
class Sm120Nvfp4PrefillPlan:
    qo_indptr: torch.Tensor
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    kv_last_page_len: torch.Tensor
    tile_to_req: torch.Tensor
    tile_to_qoff: torch.Tensor
    total_q: int
    total_q_tiles: int
    num_kv_heads: int
    page_size: int
    num_splits: int
    q_passes: int
    is_hnd: bool


@dataclass(slots=True)
class DeferredFlashInferPlan:
    plan: Callable[[], None] | None
    copied: torch.cuda.Event

    def prepare(self) -> None:
        if self.plan is not None:
            self.plan()
            # FlashInfer reuses its pinned workspace on the next batch.
            self.copied.record()
            self.plan = None


class Sm120Nvfp4PrefillRunner:
    """Per-builder reusable buffer manager and launcher."""

    def __init__(self, device: torch.device, sm_count: int = 170):
        self.device = device
        self.sm_count = sm_count
        self._tmp_o: torch.Tensor | None = None
        self._tmp_lse: torch.Tensor | None = None

    def plan(
        self,
        qo_indptr_cpu: torch.Tensor,
        kv_indptr_cpu: torch.Tensor,
        kv_indices_gpu: torch.Tensor,
        kv_last_page_len_cpu: torch.Tensor,
        kv_lens_cpu: torch.Tensor,
        num_kv_heads: int,
        page_size: int,
        q_passes: int,
        is_hnd: bool,
    ) -> Sm120Nvfp4PrefillPlan:
        t_req_list, t_qoff_list = build_tile_lists(qo_indptr_cpu)
        total_q = int(qo_indptr_cpu[-1].item())
        total_q_tiles = len(t_req_list)
        max_kv_len = int(kv_lens_cpu.max().item()) if kv_lens_cpu.numel() > 0 else 0
        num_splits = choose_num_splits(total_q_tiles, num_kv_heads, max_kv_len, self.sm_count)

        # Stage small metadata tensors to GPU asynchronously
        qo_gpu = qo_indptr_cpu.to(self.device, dtype=torch.int32, non_blocking=True)
        kv_indptr_gpu = kv_indptr_cpu.to(self.device, dtype=torch.int32, non_blocking=True)
        kv_last_gpu = kv_last_page_len_cpu.to(self.device, dtype=torch.int32, non_blocking=True)
        t_req_gpu = torch.tensor(t_req_list, dtype=torch.int32, pin_memory=True).to(
            self.device, non_blocking=True
        )
        t_qoff_gpu = torch.tensor(t_qoff_list, dtype=torch.int32, pin_memory=True).to(
            self.device, non_blocking=True
        )

        return Sm120Nvfp4PrefillPlan(
            qo_indptr=qo_gpu,
            kv_indptr=kv_indptr_gpu,
            kv_indices=kv_indices_gpu,
            kv_last_page_len=kv_last_gpu,
            tile_to_req=t_req_gpu,
            tile_to_qoff=t_qoff_gpu,
            total_q=total_q,
            total_q_tiles=total_q_tiles,
            num_kv_heads=num_kv_heads,
            page_size=page_size,
            num_splits=num_splits,
            q_passes=q_passes,
            is_hnd=is_hnd,
        )

    def _ensure_split_buffers(self, num_splits: int, total_q: int, num_qo_heads: int):
        need_lse = num_splits * total_q * num_qo_heads
        need_o = need_lse * HEAD_DIM
        if self._tmp_o is None or self._tmp_o.numel() < need_o:
            self._tmp_o = torch.empty(need_o, dtype=torch.float32, device=self.device)
        if self._tmp_lse is None or self._tmp_lse.numel() < need_lse:
            self._tmp_lse = torch.empty(need_lse, dtype=torch.float32, device=self.device)
        return self._tmp_o, self._tmp_lse

    def run(
        self,
        plan: Sm120Nvfp4PrefillPlan,
        q: torch.Tensor,
        k_data: torch.Tensor,
        v_data: torch.Tensor,
        k_sf: torch.Tensor,
        v_sf: torch.Tensor,
        out: torch.Tensor,
        sm_scale: float,
        pv_fp32: bool = False,
    ) -> None:
        if plan.total_q_tiles == 0:
            return
        fn = _load_fn()
        if q.stride(-1) != 1:
            q = q.contiguous()
        out_contig = out.stride(-1) == 1
        out_buf = out if out_contig else torch.empty_like(q)

        is_hnd = plan.is_hnd

        def _kv_strides(t: torch.Tensor) -> tuple[int, int, int]:
            return (
                (t.stride(0), t.stride(2), t.stride(1))
                if is_hnd
                else (t.stride(0), t.stride(1), t.stride(2))
            )

        k_ps, k_ts, k_hs = _kv_strides(k_data)
        ksf_ps, ksf_ts, ksf_hs = _kv_strides(k_sf)
        v_ps, v_ts, v_hs = _kv_strides(v_data)
        vsf_ps, vsf_ts, vsf_hs = _kv_strides(v_sf)

        tmp_o_ptr = 0
        tmp_lse_ptr = 0
        if plan.num_splits > 1:
            tmp_o, tmp_lse = self._ensure_split_buffers(
                plan.num_splits, plan.total_q, plan.num_kv_heads * GROUP_SIZE
            )
            tmp_o_ptr = tmp_o.data_ptr()
            tmp_lse_ptr = tmp_lse.data_ptr()

        stream = torch.cuda.current_stream(q.device).cuda_stream
        fn(
            q.data_ptr(),
            k_data.data_ptr(),
            k_sf.data_ptr(),
            v_data.data_ptr(),
            v_sf.data_ptr(),
            plan.qo_indptr.data_ptr(),
            plan.kv_indptr.data_ptr(),
            plan.kv_indices.data_ptr(),
            plan.kv_last_page_len.data_ptr(),
            plan.tile_to_req.data_ptr(),
            plan.tile_to_qoff.data_ptr(),
            out_buf.data_ptr(),
            tmp_o_ptr,
            tmp_lse_ptr,
            plan.total_q,
            plan.total_q_tiles,
            plan.num_kv_heads,
            plan.page_size,
            q.stride(0),
            q.stride(1),
            out_buf.stride(0),
            out_buf.stride(1),
            k_ps,
            k_ts,
            k_hs,
            ksf_ps,
            ksf_ts,
            ksf_hs,
            v_ps,
            v_ts,
            v_hs,
            vsf_ps,
            vsf_ts,
            vsf_hs,
            float(sm_scale),
            plan.num_splits,
            plan.q_passes,
            int(pv_fp32),
            stream,
        )
        if not out_contig:
            out.copy_(out_buf)
