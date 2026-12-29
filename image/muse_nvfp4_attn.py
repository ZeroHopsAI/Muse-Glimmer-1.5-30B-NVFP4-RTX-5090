# SPDX-License-Identifier: Apache-2.0
"""Phase-dispatched ModelOpt NVFP4 linears for Muse's text attention."""

import ctypes
import functools
import threading

import torch

from vllm._custom_ops import cutlass_scaled_fp4_mm
from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel
from vllm.model_executor.kernels.linear.nvfp4.humming import HummingNvFp4LinearKernel
from vllm.platforms import current_platform
from vllm.utils.b12x import get_b12x_blockscaled, get_b12x_preparation

DECODE_LIMIT = 64
DECODE_ROWS = (1, 16, 32, 48, 64)
PROJECTIONS = {(8704, 6656), (6656, 4096)}
_FLASHINFER_ROWS = {(6656, 4096): (1, 16)}
# RTX 5090 cold-L2 CUDA graph timings on the pinned FlashInfer release.
# Entries give (tile_m, tile_n, tile_k, split_k) for winning b12x tactics.
_B12X_TACTICS = {
    (8704, 6656): {
        1: (16, 64, 64, 2),
        16: (16, 64, 64, 2),
        32: (32, 64, 64, 2),
        48: (32, 64, 64, 4),
    },
    (6656, 4096): {48: (32, 64, 64, 4), 64: (32, 64, 64, 4)},
}
_eager_scratch = threading.local()


@functools.cache
def _quantizer():
    launch = ctypes.CDLL("/usr/local/lib/libmuse_dual_nvfp4_quant.so").muse_dual_nvfp4_quant
    launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


class DualNvfp4Scratch:
    def __init__(self):
        self.buffers = {}

    def buffer(self, name, size, dtype, device):
        buf = self.buffers.get(name)
        if buf is None or buf.device != device or buf.numel() < size:
            buf = torch.empty(size, dtype=dtype, device=device)
            self.buffers[name] = buf
        return buf[:size]

    def quantize(self, x, weight_scale):
        """Return two (FP4 values, swizzled E4M3 scales, FP32 alpha) tuples."""
        m, k = x.shape
        if not (x.is_cuda and x.dtype == torch.bfloat16 and k % 16 == 0):
            raise ValueError("Dual NVFP4 quantization requires CUDA BF16 and K divisible by 16")
        if (
            weight_scale.device != x.device
            or weight_scale.dtype != torch.float32
            or weight_scale.numel() != 1
        ):
            raise ValueError("Dual NVFP4 quantization requires a scalar CUDA FP32 weight scale")
        x = x.contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        device = x.device
        m_pad = (m + 127) // 128 * 128
        groups_pad = (k + 63) // 64 * 4
        codes_shape = (m, k // 2)
        scales_shape = (m_pad, groups_pad)
        x_hi, x_lo = (
            self.buffer(name, m * k // 2, torch.uint8, device).view(codes_shape)
            for name in ("x_hi", "x_lo")
        )
        sf_hi, sf_lo = (
            self.buffer(name, m_pad * groups_pad, torch.float8_e4m3fn, device)
            .view(scales_shape)
            for name in ("sf_hi", "sf_lo")
        )
        alpha = self.buffer("alpha", 2, torch.float32, device)
        amax = self.buffer("amax", 1, torch.int32, device)
        with torch.cuda.device(device):
            status = _quantizer()(
                x.data_ptr(), amax.data_ptr(), x_hi.data_ptr(), sf_hi.data_ptr(),
                x_lo.data_ptr(), sf_lo.data_ptr(), alpha.data_ptr(), weight_scale.data_ptr(),
                m, k, torch.cuda.current_stream(device).cuda_stream,
            )
        if status:
            raise RuntimeError(f"Muse dual NVFP4 quantization launch failed ({status})")
        return (x_hi, sf_hi, alpha[:1]), (x_lo, sf_lo, alpha[1:])


def _prefill_scratch(device):
    # Captures use their own allocator pool. Eager calls share scratch across
    # layers on the same thread and stream, where launches run in order.
    if torch.cuda.is_current_stream_capturing():
        return DualNvfp4Scratch()
    stream = torch.cuda.current_stream(device)
    if getattr(_eager_scratch, "stream", None) != stream:
        _eager_scratch.stream = stream
        _eager_scratch.buffers = DualNvfp4Scratch()
    return _eager_scratch.buffers


@functools.cache
def _prepare_decode(device, n, k):
    api = get_b12x_blockscaled()
    preparation = get_b12x_preparation()
    plans = {}
    requests = []
    for m in (0, *DECODE_ROWS):
        if m in _FLASHINFER_ROWS.get((n, k), ()):
            continue
        query = api.BlockscaledQuery(
            recipe="nvfp4", num_tokens=m or DECODE_LIMIT, expected_m=m or None,
            in_features=k, padded_in_features=k, out_features=n,
            activation_mode="a16", workspace_form="provided",
        )
        tactic = _B12X_TACTICS.get((n, k), {}).get(m)
        override = None
        if tactic is not None:
            tile_m, tile_n, tile_k, split_k = tactic
            override = api.BlockscaledConfig(
                mode="a16", tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, split_k=split_k,
            )
        plan = api.plan(query, override=override)
        plans[m] = plan
        requests.append(plan.request(
            name=f"muse-attn-{n}-{k}-{m}",
            prepare_call=lambda state: preparation.PreparedCall(run=lambda: None),
        ))
    # The prepared plans borrow no weight tensors. Their workspaces are
    # supplied by each call so different capture or eager streams can coexist.
    session = preparation.PreparationSession(device=device, autotune=False, compile_workers=0)
    try:
        session.prepare(requests)
    except Exception:
        session.close()
        raise
    return session, plans


def _flashinfer_decode(x, weight, scales, scale):
    from flashinfer import mm_bf16_fp4

    return mm_bf16_fp4(x, weight, scales, scale.reshape(1), backend="cute-dsl-native")


def _decode(x, weight, scales, scale):
    m, k = x.shape
    n = weight.shape[0]
    if m in _FLASHINFER_ROWS.get((n, k), ()):
        return _flashinfer_decode(x, weight, scales, scale)
    _, plans = _prepare_decode(x.device, n, k)
    plan = plans.get(m, plans[0])
    api = get_b12x_blockscaled()
    packed = api.pack_weight(weight, scales, recipe="nvfp4", global_scale=scale)
    workspace = torch.empty(api.workspace_size(plan), dtype=torch.uint8, device=x.device)
    return api.mm(x, packed, plan=plan, workspace=workspace, required_mode="a16")


@torch.library.custom_op("vllm::muse_nvfp4_attn_linear", mutates_args=())
def _linear(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor,
            scale: torch.Tensor) -> torch.Tensor:
    n, k = weight.shape[0], x.shape[-1]
    x = x.reshape(-1, k).contiguous()
    m = x.shape[0]
    if m == 0:
        return x.new_empty((0, n))
    if m <= DECODE_LIMIT:
        if x.data_ptr() % 16:
            x = x.clone()
        return _decode(x, weight, scales, scale)

    with torch.cuda.device(x.device):
        scratch = _prefill_scratch(x.device)
        (x_hi, sf_hi, alpha_hi), (x_lo, sf_lo, alpha_lo) = scratch.quantize(x, scale)
        y_hi = cutlass_scaled_fp4_mm(x_hi, weight, sf_hi, scales, alpha_hi, x.dtype)
        y_lo = scratch.buffer("y_lo", m * n, x.dtype, x.device).view(m, n)
        torch.ops._C.cutlass_scaled_fp4_mm(y_lo, x_lo, weight, sf_lo, scales, alpha_lo, None)
        return y_hi.add_(y_lo)


@_linear.register_fake
def _linear_fake(x, weight, scales, scale):
    return x.new_empty((x.numel() // x.shape[-1], weight.shape[0]))


class MuseNvfp4AttentionKernel(CutlassNvFp4LinearKernel):
    def input_quant_key(self):
        return None

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        n, packed_k = layer.weight.shape
        _quantizer()
        _prepare_decode(layer.weight.device, n, packed_k * 2)
        if (n, packed_k * 2) in _FLASHINFER_ROWS:
            layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(self, layer, _token_counts, _output_dtype):
        from vllm.utils.b12x import B12xWarmupUnit

        def warm():
            for m in _FLASHINFER_ROWS[(n, k)]:
                _flashinfer_decode(
                    layer.weight.new_zeros((m, k), dtype=torch.bfloat16),
                    layer.weight, layer.weight_scale, layer.weight_global_scale,
                )

        n, packed_k = layer.weight.shape
        k = packed_k * 2
        return B12xWarmupUnit("Muse NVFP4 attention", (type(self), layer.weight.device, n, k), warm)

    def apply_weights(self, layer, x, bias=None):
        output = _linear(x, layer.weight, layer.weight_scale, layer.weight_global_scale)
        if bias is not None:
            output.add_(bias)
        return output.view(*x.shape[:-1], layer.output_size_per_partition)


def install_attention_kernel(layer):
    """Called only for the two Muse text attention projections."""
    if not (current_platform.is_cuda() and current_platform.is_device_capability(120)):
        raise ValueError("NVFP4_ATTN_PREFILL_MODE=w4a8_2pass requires SM120 CUDA")
    method = layer.quant_method
    if (
        not isinstance(getattr(method, "kernel", None), HummingNvFp4LinearKernel)
        or method.spec.activation is not None
        or method.ctx.group_size != 16
        or layer.params_dtype != torch.bfloat16
        or (layer.output_size_per_partition, layer.input_size_per_partition) not in PROJECTIONS
    ):
        raise ValueError("w4a8_2pass requires the Muse TP1 BF16 ModelOpt W4A16 attention projections")
    method.kernel = MuseNvfp4AttentionKernel(method.kernel.config)
