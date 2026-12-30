# SPDX-License-Identifier: Apache-2.0
"""Fuse the Muse sandwich norm and NVFP4 activation quantizer on Spark."""

import os
from functools import cache

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

SPARK_FUSED_PREFILL = os.environ.get("SPARK_FUSED_PREFILL") == "1"
FUSED_PREFILL_SHAPE = (4096, 6656)
_ROWS, _WIDTH = FUSED_PREFILL_SHAPE
_GATE_UP_WIDTH = 9984
logger = init_logger(__name__)
_logged_first_dispatch = False


@cache
def _is_gb10(device):
    return torch.cuda.get_device_capability(device) == (
        12,
        1,
    ) and "GB10" in torch.cuda.get_device_name(device)


@triton.jit
def _approx_reciprocal(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _pack_fp4(even, odd):
    return tl.inline_asm_elementwise(
        """
        {
          .reg .b8 pair;
          cvt.rn.satfinite.e2m1x2.f32 pair, $2, $1;
          mov.b32 $0, {pair, 0, 0, 0};
        }
        """,
        "=r,f,f",
        [even, odd],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _store_nvfp4_row(
    y,
    row,
    scale_inv,
    Packed,
    Scales,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    groups = tl.reshape(y.to(tl.float32), (BLOCK // 16, 16))
    amax = tl.max(tl.abs(groups), 1)
    # Match the CUDA quantizer's intermediate E4M3 rounding and FTZ reciprocals.
    scaled_amax = scale_inv * (amax * _approx_reciprocal(6.0))
    scale = tl.minimum(scaled_amax, 448.0).to(tl.float8e4nv)
    rounded = scale.to(tl.float32)
    step_inv = tl.where(
        rounded != 0.0, _approx_reciprocal(rounded * _approx_reciprocal(scale_inv)), 0.0
    )
    pairs = tl.reshape(groups * step_inv[:, None], (BLOCK // 2, 2))
    even, odd = tl.split(pairs)
    pairs_idx = tl.arange(0, BLOCK // 2)
    tl.store(
        Packed + row * (WIDTH // 2) + pairs_idx,
        _pack_fp4(even, odd),
        (row < ROWS) & (pairs_idx < WIDTH // 2),
    )

    # CUTLASS scale order is [m / 128, k / 64, m % 32, (m % 128) / 32, k % 64 / 16].
    k_group = tl.arange(0, BLOCK // 16)
    sf_offset = (
        (row // 128 * (WIDTH // 64) + k_group // 4) * 512
        + row % 32 * 16
        + row // 32 % 4 * 4
        + k_group % 4
    )
    scale_byte = scale.to(tl.uint8, bitcast=True)
    tl.store(
        Scales + sf_offset, tl.where(row < ROWS, scale_byte, 0), k_group < WIDTH // 16
    )


@triton.jit
def sandwich_nvfp4(
    X,
    Residual,
    Post,
    Pre,
    ScaleInv,
    Packed,
    Scales,
    ResidualOut,
    x_stride,
    residual_stride,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    POST_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
):
    # Keep the flat reduction and the source kernel's FP32 norm/residual arithmetic.
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    row = tl.program_id(0).to(tl.int64)
    idx = row * WIDTH + col
    x = tl.load(X + row * x_stride + col, mask & (row < ROWS), other=0.0).to(tl.float32)
    r = tl.load(
        Residual + row * residual_stride + col, mask & (row < ROWS), other=0.0
    ).to(tl.float32)
    post = tl.load(Post + col, mask, other=0.0).to(tl.float32) + 1.0
    pre = tl.load(Pre + col, mask, other=0.0).to(tl.float32) + 1.0
    scale = tl.rsqrt(tl.sum(x * x, 0) / WIDTH + POST_EPS)
    value = x * scale * post + r
    tl.store(ResidualOut + idx, value, mask & (row < ROWS))
    scale = tl.rsqrt(tl.sum(value * value, 0) / WIDTH + PRE_EPS)
    y = (value * scale * pre).to(tl.bfloat16)
    _store_nvfp4_row(y, row, tl.load(ScaleInv), Packed, Scales, ROWS, WIDTH, BLOCK)


def _matches(tensor, shape, dtype, device):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.device == device
        and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0
    )


def _is_single_prefill(attention_layer_name):
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    if not is_forward_context_available():
        return False

    ctx = get_forward_context()
    offsets = ctx.query_start_loc_cpu
    metadata = ctx.attn_metadata
    if (
        not isinstance(metadata, dict)
        or offsets is None
        or offsets.device.type != "cpu"
        or offsets.shape != (2,)
    ):
        return False

    layer_meta = metadata.get(attention_layer_name)
    # The runner's actual token count and CPU offsets exclude graph padding.
    return (
        isinstance(layer_meta, FlashAttentionMetadata)
        and layer_meta.num_actual_tokens == layer_meta.max_query_len == _ROWS
        and layer_meta.num_split_decodes == 0
        and offsets.tolist() == [0, _ROWS]
    )


def try_spark_fused_prefill(
    x, residual, post, pre, post_eps, pre_eps, gate_up, attention_layer_name
):
    """Emit the pre-quantized input to the validated TP4 gate-up consumer."""
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        FlashInferCutlassNvFp4LinearKernel,
    )
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        get_input_quant_key,
    )
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.modelopt import (
        FormatScheme,
        ModelOptLinearMethod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic

    device = x.device
    if (
        device.type != "cuda"
        or torch.compiler.is_compiling()
        or not _is_gb10(device)
        or (post_eps, pre_eps) != (1e-8, 1e-5)
        or not _matches(x, FUSED_PREFILL_SHAPE, torch.bfloat16, device)
        or not _matches(residual, FUSED_PREFILL_SHAPE, torch.bfloat16, device)
        or not _matches(post, (_WIDTH,), torch.bfloat16, device)
        or not _matches(pre, (_WIDTH,), torch.bfloat16, device)
        or not _is_single_prefill(attention_layer_name)
        or type(gate_up) is not MergedColumnParallelLinear
        or gate_up.tp_size != 4
        or gate_up.input_size_per_partition != _WIDTH
        or gate_up.output_size_per_partition != _GATE_UP_WIDTH
        or get_input_quant_key(gate_up) != kNvfp4Dynamic
    ):
        return None

    method = gate_up.quant_method
    if (
        type(method) is not ModelOptLinearMethod
        or type(method.fmt) is not FormatScheme
        or type(method.kernel) is not FlashInferCutlassNvFp4LinearKernel
        or not _matches(
            gate_up.weight, (_GATE_UP_WIDTH, _WIDTH // 2), torch.uint8, device
        )
        or not _matches(
            gate_up.weight_scale,
            (_GATE_UP_WIDTH, _WIDTH // 16),
            torch.float8_e4m3fn,
            device,
        )
    ):
        return None

    inverse_scale = getattr(gate_up, "input_global_scale_inv", None)
    if (
        inverse_scale is None
        or inverse_scale.shape not in ((), (1,))
        or not _matches(inverse_scale, inverse_scale.shape, torch.float32, device)
    ):
        return None

    packed = torch.empty((_ROWS, _WIDTH // 2), device=device, dtype=torch.uint8)
    scales = torch.empty(
        (_ROWS, _WIDTH // 16), device=device, dtype=torch.float8_e4m3fn
    )
    out = torch.empty_like(residual)
    sandwich_nvfp4[(_ROWS,)](
        x,
        residual,
        post,
        pre,
        inverse_scale,
        packed,
        scales.view(torch.uint8),
        out,
        x.stride(0),
        residual.stride(0),
        _ROWS,
        _WIDTH,
        8192,
        post_eps,
        pre_eps,
        num_warps=4,
    )

    global _logged_first_dispatch
    if not _logged_first_dispatch:
        logger.info(
            "Spark fused prefill dispatched: TP rank=%d layer=%s rows=%d backend=%s",
            gate_up.tp_rank,
            gate_up.prefix,
            x.shape[0],
            method.kernel.backend,
        )
        _logged_first_dispatch = True
    return QuantizedActivation(packed, scales, x.dtype, x.shape, kNvfp4Dynamic), out
