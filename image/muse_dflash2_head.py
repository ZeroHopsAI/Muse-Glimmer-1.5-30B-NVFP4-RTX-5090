# SPDX-License-Identifier: Apache-2.0
# Two-stage drafter screening inspired by aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare.
"""Screen DFlash-2 vocabulary tiles, then score them from the shared NVFP4 head."""

from __future__ import annotations

import ctypes as C
import math
import os
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

ENV_FLAG = "VLLM_MUSE_DFLASH_TWO_STAGE_HEAD"
TILE = 64
MAX_ROWS = 64
MAX_TILES = 4096
ROW_PICKS = 32


def enabled(batch_invariant: bool, capability: tuple[int, int] | None) -> bool:
    # The sm_120a cubin is architecture-specific.
    return (
        os.environ.get(ENV_FLAG, "1") == "1"
        and not batch_invariant
        and capability == (12, 0)
    )


def supports_input(x: torch.Tensor, device: torch.device, hidden: int) -> bool:
    import torch

    return (
        x.ndim == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.shape[1] == hidden
        and x.device == device
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )


@cache
def _library():
    lib = C.CDLL("/usr/local/lib/libmuse_dflash2_head.so")
    pointer, integer, scalar = C.c_void_p, C.c_int, C.c_float
    signatures = {
        "build": [pointer] * 4 + [integer] * 5 + [pointer],
        "screen": [pointer] * 4 + [integer] * 3 + [pointer],
        "select": [pointer] * 3 + [integer] * 3 + [pointer],
        "exact": [pointer] * 7 + [integer] * 8 + [pointer],
        "map": [pointer] * 5 + [integer] * 2 + [scalar] * 2 + [pointer],
    }
    for name, signature in signatures.items():
        launch = getattr(lib, f"muse_head_{name}")
        launch.argtypes = signature
        launch.restype = integer
    return lib


def _launch(kernel, stream, *args):
    status = kernel(
        *(arg.data_ptr() if hasattr(arg, "data_ptr") else arg for arg in args),
        stream,
    )
    if status:
        raise RuntimeError(f"{kernel.__name__} failed with CUDA error {status}")


def _screen_tiles(rows: int, tiles: int) -> int:
    return min(192 if rows <= 32 else 256, tiles)


def _splits(rows: int, hidden: int) -> int:
    return min(4 if rows <= 32 else 2, hidden // 64)


class TwoStageHead:
    def __init__(self, weight, scale, global_scale, vocab: int, native: bool):
        import torch

        self.weight = weight
        self.scale = scale
        self.global_scale = global_scale
        self.vocab = vocab
        self.native = native
        self.hidden = weight.shape[0] * 16
        self.tiles = (vocab + TILE - 1) // TILE
        self.lib = _library()

        device = weight.device
        width = _screen_tiles(MAX_ROWS, self.tiles) * TILE
        self.signs = torch.empty(
            (self.tiles, self.hidden // 32, 128), dtype=torch.uint16, device=device
        )
        self.quantized = torch.empty((MAX_ROWS, self.hidden), dtype=torch.int8, device=device)
        self.tile_scores = torch.empty((MAX_ROWS, self.tiles), dtype=torch.float32, device=device)
        self.picks = torch.empty((ROW_PICKS, MAX_ROWS), dtype=torch.int32, device=device)
        self.tile_ids = torch.empty((width // TILE,), dtype=torch.int32, device=device)
        # One workspace serves the drafter's ordered eager and graph calls.
        # Size it for the largest partial tensor across supported batch sizes.
        partial_elements = max(
            rows * _screen_tiles(rows, self.tiles) * TILE * _splits(rows, self.hidden)
            for rows in (32, MAX_ROWS)
        )
        self.partial = torch.empty(partial_elements, dtype=torch.float32, device=device)
        self.logits = torch.empty(MAX_ROWS * width, dtype=torch.bfloat16, device=device)
        with torch.cuda.device(device):
            _launch(
                self.lib.muse_head_build, self.stream(), weight, scale, global_scale,
                self.signs, self.hidden, self.tiles, weight.shape[1], scale.shape[1],
                native,
            )

    def stream(self):
        import torch

        return torch.cuda.current_stream(self.weight.device).cuda_stream

    def select(self, x, stream):
        rows = x.shape[0]
        count = _screen_tiles(rows, self.tiles)
        _launch(
            self.lib.muse_head_screen, stream, x, self.signs, self.quantized,
            self.tile_scores, rows, self.hidden, self.vocab,
        )
        _launch(
            self.lib.muse_head_select, stream, self.tile_scores, self.picks,
            self.tile_ids, rows, self.tiles, count,
        )
        return self.tile_ids[:count]

    def exact(self, x, tiles, stream):
        rows = x.shape[0]
        count = tiles.numel()
        logits = self.logits[:rows * count * TILE].view(rows, count * TILE)
        _launch(
            self.lib.muse_head_exact, stream, x, self.weight, self.scale, self.global_scale,
            tiles, self.partial, logits, rows, self.hidden, self.vocab,
            self.weight.shape[1], self.scale.shape[1], count, _splits(rows, self.hidden),
            self.native,
        )
        return logits

    def candidates(self, x, processor, k: int):
        import torch
        from vllm.model_executor.layers.logits_processor import _topk

        with torch.cuda.device(x.device):
            stream = self.stream()
            tiles = self.select(x, stream)
            values, local = _topk(self.exact(x, tiles, stream), k)
            # Results have caller-owned storage in eager mode and the graph pool
            # during capture. Only scratch tensors are shared across invocations.
            ids = torch.empty_like(local, dtype=torch.int64)
            logits = torch.empty_like(values, dtype=torch.float32)
            _launch(
                self.lib.muse_head_map, stream, local, values, tiles, ids, logits,
                values.numel(), local.dtype == torch.int64, processor.scale,
                processor.soft_cap or 0.0,
            )
        return ids, logits


def prepare_head(lm_head, processor, top_k: int) -> TwoStageHead | None:
    import torch
    from vllm import envs

    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or not enabled(envs.VLLM_BATCH_INVARIANT, torch.cuda.get_device_capability(weight.device))
        or lm_head.tp_size != 1
        or lm_head.shard_indices.org_vocab_start_index != 0
        or processor.head_dtype not in (None, torch.bfloat16)
        or not math.isfinite(processor.scale)
        or processor.scale <= 0
        or top_k != 16
    ):
        return None

    from vllm.model_executor.kernels.linear.nvfp4.humming import HummingNvFp4LinearKernel

    kernel = getattr(lm_head.quant_method, "kernel", None)
    if type(kernel) is not HummingNvFp4LinearKernel or envs.VLLM_HUMMING_USE_F16_ACCUM:
        return None
    try:
        if version("humming-kernels") != "0.1.22":
            return None
        _library()
    except (OSError, PackageNotFoundError):
        return None

    from humming import dtypes

    forward = kernel.humming
    config = forward.layer_config
    if (
        config.a_dtype != dtypes.bfloat16
        or config.b_dtype != dtypes.float4e2m1
        or config.c_dtype != dtypes.bfloat16
        or config.bs_dtype != dtypes.float8e4m3
        or config.weight_scale_group_size != 16
        or not config.is_tensor_weight_scale_2
        or config.has_zero_point
        or config.use_raw_weight
        or config.use_flat_weight
        or config.use_packed_k_layout
        or forward.hadamard_block_size > 1
        or forward.input_scale is not None
        or forward.tensors["input_scale_2"] is not None
    ):
        return None

    scale = forward.tensors["weight_scale"]
    global_scale = forward.tensors["weight_scale_2"]
    vocab = min(processor.org_vocab_size, lm_head.org_vocab_size)
    tiles = (vocab + TILE - 1) // TILE
    hidden = lm_head.input_size
    if (
        not (top_k <= vocab and tiles <= MAX_TILES and 0 < hidden <= 8192 and hidden % 128 == 0)
        or forward.tensors["weight"] is not weight
        or weight.dtype != torch.int32
        or weight.ndim != 2
        or weight.shape[0] != hidden // 16
        or weight.shape[1] < tiles * 128
        or weight.shape[1] % 128
        or not weight.is_contiguous()
        or scale is None
        or scale.device != weight.device
        or scale.dtype != torch.float8_e4m3fn
        or scale.ndim != 2
        or scale.shape[0] != hidden // 16
        or scale.shape[1] < tiles * TILE
        or scale.shape[1] % TILE
        or not scale.is_contiguous()
        or global_scale is None
        or global_scale.device != weight.device
        or global_scale.dtype != torch.float32
        or global_scale.numel() != 1
    ):
        return None

    return TwoStageHead(weight, scale, global_scale, vocab, config.use_native_dequant)


def try_candidates(state, lm_head, processor, hidden, k):
    if (
        state is not None
        and lm_head.weight is state.weight
        and supports_input(hidden, state.weight.device, state.hidden)
    ):
        return state.candidates(hidden, processor, k)
    return None
