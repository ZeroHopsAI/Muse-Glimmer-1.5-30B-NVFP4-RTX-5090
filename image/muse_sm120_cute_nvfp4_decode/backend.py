# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""vLLM dispatch and workspace for FlashInfer's SM120 NVFP4 decode kernel."""

import math
from functools import cache

import torch

PAGE_BYTES = 18432
PAGE_SIZE = 64
NUM_Q_HEADS = 32
NUM_KV_HEADS = 2
HEAD_DIM = 128
MAX_Q_LEN = 16
_GROUP = NUM_Q_HEADS // NUM_KV_HEADS
_PAGE_OFFSETS = (0, 8192, 9216, 17408)
_LOG2_E = math.log2(math.e)


@cache
def sm120_sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    props = torch.cuda.get_device_properties(device)
    return props.multi_processor_count if (props.major, props.minor) == (12, 0) else 0


def _page_base(kv, sf) -> torch.Tensor | None:
    """Return a zero-copy view at the layer's first K byte for the TMA descriptors."""
    k, v = kv
    ks, vs = sf
    pages = k.shape[0]
    stride = k.stride(0)
    if not pages or stride < PAGE_BYTES or stride % 16:
        return None

    base = k.data_ptr()
    if base % 16 or k.storage_offset() + (pages - 1) * stride + PAGE_BYTES > (
        k.untyped_storage().nbytes()
    ):
        return None

    for part, offset, width, dtype in zip(
        (k, ks, v, vs),
        _PAGE_OFFSETS,
        (64, 8, 64, 8),
        (torch.uint8, torch.float8_e4m3fn, torch.uint8, torch.float8_e4m3fn),
        strict=True,
    ):
        if (
            part.dtype != dtype
            or part.shape != (pages, PAGE_SIZE, NUM_KV_HEADS, width)
            or part.stride() != (stride, NUM_KV_HEADS * width, width, 1)
            or part.device != k.device
            or part.data_ptr() != base + offset
        ):
            return None

    return k.as_strided((PAGE_BYTES,), (1,))


def try_decode(
    query: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    sf: tuple[torch.Tensor, torch.Tensor],
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    q_len: int,
    bmm1_scale: float,
    bmm2_scale: float,
) -> bool:
    """Launch if the tensor geometry is supported. Sequence lengths stay on device."""
    batch, table_width = block_table.shape
    shape = (batch * q_len, NUM_Q_HEADS, HEAD_DIM)
    if (
        not 1 <= q_len <= MAX_Q_LEN
        or not 1 <= batch <= 256
        or not 1 <= table_width <= 2**25 - 1
        or batch * table_width > 2**29 - 1
        or query.shape != shape
        or out.shape != shape
        or query.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or not query.is_contiguous()
        or not out.is_contiguous()
        or query.data_ptr() % 16
        or out.data_ptr() % 16
        or seq_lens.shape != (batch,)
        or block_table.dtype not in (torch.int32, torch.uint32)
        or seq_lens.dtype not in (torch.int32, torch.uint32)
        or not block_table.is_contiguous()
        or not seq_lens.is_contiguous()
        or not all(t.device == query.device for t in (kv[0], out, block_table, seq_lens))
        or bmm1_scale <= 0
        or not math.isfinite(bmm1_scale)
        or not math.isfinite(bmm2_scale)
    ):
        return False

    device = query.device
    num_sms = sm120_sm_count(device)
    if not num_sms or (page_base := _page_base(kv, sf)) is None:
        return False

    from .kernel import get_kernels

    # Each CTA can leave two partial states per query token. Capture allocates
    # this scratch in the graph's pool. Its size depends on SM count and query
    # width, while both kernels recompute the page shares from device seq_lens.
    rows = num_sms * 2 * q_len
    split = rows * _GROUP * HEAD_DIM
    raw = torch.empty(split + rows * _GROUP * 2, dtype=torch.float32, device=device)
    ws_out = raw[:split].view(rows, _GROUP, HEAD_DIM)
    ws_stats = raw[split:].view(rows, _GROUP, 2)
    block_table = block_table.view(torch.int32)
    seq_lens = seq_lens.view(torch.int32)
    scale_log2 = bmm1_scale * _LOG2_E

    # Spread the merge for small batches over CTAs that would otherwise be idle.
    merge_split = 1
    while merge_split < _GROUP and batch * q_len * NUM_KV_HEADS * merge_split * 2 <= num_sms:
        merge_split *= 2

    with torch.cuda.device(device):
        split_kernel, merge_kernel = get_kernels(q_len, device)
        split_kernel(
            query, page_base, block_table, seq_lens, out, ws_out, ws_stats,
            batch, q_len, num_sms, kv[0].shape[0], kv[0].stride(0),
            scale_log2, bmm2_scale,
        )
        merge_kernel(
            ws_out, ws_stats, seq_lens, out, batch, q_len, num_sms, merge_split,
            scale_log2, bmm2_scale,
        )
    return True
