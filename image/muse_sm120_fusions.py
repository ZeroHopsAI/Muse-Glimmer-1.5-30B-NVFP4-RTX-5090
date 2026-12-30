"""Python custom-op wrappers for SM120 bit-faithful Muse Glimmer 1.5 fusions:
1. muse_sandwich_gemma_rmsnorm (BF16 output, optional rank-one GLP)
2. muse_sandwich_gemma_rmsnorm_fp4 (fused NVFP4 activation + 128x4 swizzled scale)
3. muse_qknorm_rope_kv_insert (fused weightless QK-norm + NeoX RoPE + BF16 paged KV insert)
4. muse_qknorm_nope (fused weightless QK-norm for NoPE global layers)
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

ENV_SO_PATH = "VLLM_MUSE_SM120_FUSIONS_SO"
DEFAULT_SO_PATH = "/usr/local/lib/libmuse_sm120_fusions.so"

_LIB = None


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    so_path = os.environ.get(ENV_SO_PATH, DEFAULT_SO_PATH)
    if not Path(so_path).is_file():
        return None
    lib = ctypes.CDLL(so_path)
    lib.muse_sandwich_gemma_rmsnorm_6656.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.muse_sandwich_gemma_rmsnorm_glp_6656.argtypes = (
        [ctypes.c_void_p] * 3 + lib.muse_sandwich_gemma_rmsnorm_6656.argtypes
    )
    lib.muse_sandwich_gemma_rmsnorm_fp4_6656.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.muse_qknorm_rope_kv_insert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.muse_qknorm_nope.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    _rank1_argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.muse_rank1_add_4096_6656.argtypes = _rank1_argtypes
    lib.muse_rank1_add_6656_4096.argtypes = _rank1_argtypes
    _LIB = lib
    return lib


def sm120_fusions_available() -> bool:
    if os.environ.get("VLLM_MUSE_SM120_FUSIONS", "1") == "0":
        return False
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (12, 0):
        return False
    return _load_lib() is not None


def _gemma_rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (w.float() + 1.0)).to(x.dtype)


def apply_glp(
    hidden: torch.Tensor,
    directions: torch.Tensor,
    dir_scales: torch.Tensor,
    token_alpha: torch.Tensor,
) -> torch.Tensor:
    h = hidden.float()
    coeff = h @ directions.transpose(0, 1)
    alpha = token_alpha.unsqueeze(-1)
    projection = ((coeff * dir_scales) * alpha) @ directions
    steered = (h - projection).to(hidden.dtype)
    return torch.where((alpha != 0) & dir_scales.ne(0).any(), steered, hidden)


def muse_sandwich_gemma_rmsnorm_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor | None,
    eps1: float,
    eps2: float,
    direction: torch.Tensor | None = None,
    dir_scale: torch.Tensor | None = None,
    token_alpha: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the next normalized input (empty without w2) and the residual."""
    if direction is not None:
        assert dir_scale is not None and token_alpha is not None
        assert direction.shape == (x.shape[-1],)
        assert dir_scale.shape == (1,) and token_alpha.shape == (x.shape[0],)
        assert all(
            t.dtype == torch.float32 and t.device == x.device
            for t in (direction, dir_scale, token_alpha)
        )

    lib = _load_lib()
    if (
        lib is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and w1.dtype == torch.bfloat16
        and (w2 is None or w2.dtype == torch.bfloat16)
        and x.ndim == 2
        and x.shape[-1] == 6656
        and residual.shape == x.shape
    ):
        if not x.is_contiguous():
            x = x.contiguous()
        if not residual.is_contiguous():
            residual = residual.contiguous()
        res_out = torch.empty_like(residual)
        bf16_out = torch.empty_like(x) if w2 is not None else x.new_empty((0,))
        stream = torch.cuda.current_stream(x.device).cuda_stream
        launch_args = (
            x.data_ptr(),
            residual.data_ptr(),
            w1.data_ptr(),
            w2.data_ptr() if w2 is not None else None,
            res_out.data_ptr(),
            bf16_out.data_ptr() if w2 is not None else None,
            x.shape[0],
            float(eps1),
            float(eps2),
            stream,
        )
        if direction is None:
            lib.muse_sandwich_gemma_rmsnorm_6656(*launch_args)
        else:
            direction = direction.contiguous()
            dir_scale = dir_scale.contiguous()
            token_alpha = token_alpha.contiguous()
            lib.muse_sandwich_gemma_rmsnorm_glp_6656(
                direction.data_ptr(),
                dir_scale.data_ptr(),
                token_alpha.data_ptr(),
                *launch_args,
            )
        return bf16_out, res_out
    res_out = residual + _gemma_rms_norm_ref(x, w1, eps1)
    if direction is not None:
        res_out = apply_glp(res_out, direction.unsqueeze(0), dir_scale, token_alpha)
    bf16_out = _gemma_rms_norm_ref(res_out, w2, eps2) if w2 is not None else x.new_empty((0,))
    return bf16_out, res_out


def muse_sandwich_gemma_rmsnorm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor | None,
    eps1: float,
    eps2: float,
    direction: torch.Tensor | None = None,
    dir_scale: torch.Tensor | None = None,
    token_alpha: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x) if w2 is not None else x.new_empty((0,)),
        torch.empty_like(residual),
    )


def muse_sandwich_gemma_rmsnorm_fp4_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    eps1: float,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lib = _load_lib()
    m = x.shape[0]
    m_pad = ((m + 127) // 128) * 128
    if (
        lib is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and w1.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[-1] == 6656
        and residual.shape == x.shape
    ):
        if not x.is_contiguous():
            x = x.contiguous()
        if not residual.is_contiguous():
            residual = residual.contiguous()
        res_out = torch.empty_like(residual)
        fp4_out = torch.empty((m, 3328), dtype=torch.uint8, device=x.device)
        sf_out = torch.empty((m_pad, 416), dtype=torch.float8_e4m3fn, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        lib.muse_sandwich_gemma_rmsnorm_fp4_6656(
            x.data_ptr(),
            residual.data_ptr(),
            w1.data_ptr(),
            w2.data_ptr(),
            res_out.data_ptr(),
            fp4_out.data_ptr(),
            sf_out.data_ptr(),
            input_global_scale_inv.data_ptr(),
            m,
            float(eps1),
            float(eps2),
            stream,
        )
        return fp4_out, sf_out, res_out
    from vllm._custom_ops import scaled_fp4_quant

    res_out = residual + _gemma_rms_norm_ref(x, w1, eps1)
    bf16_out = _gemma_rms_norm_ref(res_out, w2, eps2)
    fp4_out, sf_out = scaled_fp4_quant(
        bf16_out, input_global_scale_inv, is_sf_swizzled_layout=True
    )
    return fp4_out, sf_out, res_out


def muse_sandwich_gemma_rmsnorm_fp4_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    eps1: float,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    m_pad = ((m + 127) // 128) * 128
    h = x.shape[-1]
    return (
        x.new_empty((m, h // 2), dtype=torch.uint8),
        x.new_empty((m_pad, ((h // 16 + 3) // 4) * 4), dtype=torch.float8_e4m3fn),
        torch.empty_like(residual),
    )


def muse_qknorm_rope_kv_insert_impl(
    qkvg: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    layer_name,
) -> torch.Tensor:
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.utils.torch_utils import _resolve_layer_name

    lib = _load_lib()
    assert lib is not None
    _, _, kv_cache, slot_mapping = get_attention_context(
        _resolve_layer_name(layer_name)
    )
    if not qkvg.is_contiguous():
        qkvg = qkvg.contiguous()
    if positions.dtype != torch.int64:
        positions = positions.to(torch.int64)
    if not positions.is_contiguous():
        positions = positions.contiguous()
    assert qkvg.dtype == torch.bfloat16, f"Expected bfloat16 qkvg, got {qkvg.dtype}"
    assert cos_sin_cache.dtype == torch.bfloat16 and cos_sin_cache.is_contiguous(), (
        f"Expected contiguous bfloat16 cos_sin_cache, got {cos_sin_cache.dtype}"
    )
    m = qkvg.shape[0]
    q_out = torch.empty((m, num_q_heads * 128), dtype=qkvg.dtype, device=qkvg.device)
    if slot_mapping is None or kv_cache.numel() == 0:
        num_slots = 0
        slot_ptr = 0
        kv_ptr = 0
        b_stride = h_stride = t_stride = 0
        page_size = 1
    else:
        assert slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        assert kv_cache.ndim == 4 and kv_cache.dtype == torch.bfloat16
        assert kv_cache.shape[1] == num_kv_heads and kv_cache.shape[3] == 256
        num_slots = slot_mapping.shape[0]
        slot_ptr = slot_mapping.data_ptr()
        kv_ptr = kv_cache.data_ptr()
        b_stride, h_stride, t_stride = (
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
        )
        page_size = kv_cache.shape[2]
    stream = torch.cuda.current_stream(qkvg.device).cuda_stream
    lib.muse_qknorm_rope_kv_insert(
        qkvg.data_ptr(),
        positions.data_ptr(),
        cos_sin_cache.data_ptr(),
        slot_ptr,
        q_out.data_ptr(),
        kv_ptr,
        m,
        num_slots,
        qkvg.stride(0),
        num_q_heads,
        num_kv_heads,
        b_stride,
        h_stride,
        t_stride,
        page_size,
        float(eps),
        stream,
    )
    return q_out


def muse_qknorm_rope_kv_insert_fake(
    qkvg: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    layer_name,
) -> torch.Tensor:
    return qkvg.new_empty((qkvg.shape[0], num_q_heads * 128))


def muse_qknorm_nope_impl(
    qkvg: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _load_lib()
    assert lib is not None
    if not qkvg.is_contiguous():
        qkvg = qkvg.contiguous()
    assert qkvg.dtype == torch.bfloat16, f"Expected bfloat16 qkvg, got {qkvg.dtype}"
    m = qkvg.shape[0]
    q_out = torch.empty((m, num_q_heads * 128), dtype=qkvg.dtype, device=qkvg.device)
    k_out = torch.empty((m, num_kv_heads * 128), dtype=qkvg.dtype, device=qkvg.device)
    stream = torch.cuda.current_stream(qkvg.device).cuda_stream
    lib.muse_qknorm_nope(
        qkvg.data_ptr(),
        q_out.data_ptr(),
        k_out.data_ptr(),
        m,
        qkvg.stride(0),
        num_q_heads,
        num_kv_heads,
        float(eps),
        stream,
    )
    return q_out, k_out


def muse_qknorm_nope_fake(
    qkvg: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        qkvg.new_empty((qkvg.shape[0], num_q_heads * 128)),
        qkvg.new_empty((qkvg.shape[0], num_kv_heads * 128)),
    )


def apply_rank1_add(
    out: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    token_scale: torch.Tensor,
) -> torch.Tensor:
    dot = x.float() @ a
    coeff = (dot * token_scale).unsqueeze(-1)
    updated = (out.float() + coeff * b).to(out.dtype)
    return torch.where(token_scale.unsqueeze(-1) != 0, updated, out).contiguous()


def muse_rank1_add_impl(
    out: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    token_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply out + (token_scale * (x @ a)) * b with SM120 fused kernel when available."""
    assert out.ndim == 2 and x.ndim == 2
    assert out.shape[0] == x.shape[0]
    m, n = out.shape
    k = x.shape[1]
    assert a.shape == (k,) and b.shape == (n,) and token_scale.shape == (m,)
    assert a.dtype == b.dtype == token_scale.dtype == torch.float32
    assert a.device == b.device == token_scale.device == x.device == out.device

    lib = (
        _load_lib()
        if os.environ.get("VLLM_MUSE_SM120_FUSIONS", "1") != "0"
        else None
    )
    kernel = None
    if (
        lib is not None
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and out.stride(1) == 1
        and out.stride(0) % 8 == 0
        and out.data_ptr() % 16 == 0
    ):
        if (k, n) == (4096, 6656):
            kernel = lib.muse_rank1_add_4096_6656
        elif (k, n) == (6656, 4096):
            kernel = lib.muse_rank1_add_6656_4096

    if kernel is not None:
        if not x.is_contiguous():
            x = x.contiguous()
        a = a.contiguous()
        b = b.contiguous()
        token_scale = token_scale.contiguous()
        out_res = torch.empty((m, n), dtype=out.dtype, device=out.device)
        stream = torch.cuda.current_stream(out.device).cuda_stream
        kernel(
            out.data_ptr(),
            x.data_ptr(),
            a.data_ptr(),
            b.data_ptr(),
            token_scale.data_ptr(),
            out_res.data_ptr(),
            m,
            int(out.stride(0)),
            stream,
        )
        return out_res

    return apply_rank1_add(out, x, a, b, token_scale)


def muse_rank1_add_fake(
    out: torch.Tensor,
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    token_scale: torch.Tensor,
) -> torch.Tensor:
    return out.new_empty((out.shape[0], out.shape[1]))


def _register_vllm_ops() -> None:
    try:
        from vllm.utils.torch_utils import LayerNameType, direct_register_custom_op
    except ImportError:
        return
    if hasattr(torch.ops.vllm, "muse_sandwich_gemma_rmsnorm"):
        return

    # Annotate layer_name with LayerNameType so torch.compile accepts the custom op.
    muse_qknorm_rope_kv_insert_impl.__annotations__["layer_name"] = LayerNameType
    muse_qknorm_rope_kv_insert_fake.__annotations__["layer_name"] = LayerNameType

    direct_register_custom_op(
        op_name="muse_sandwich_gemma_rmsnorm",
        op_func=muse_sandwich_gemma_rmsnorm_impl,
        mutates_args=[],
        fake_impl=muse_sandwich_gemma_rmsnorm_fake,
    )
    direct_register_custom_op(
        op_name="muse_sandwich_gemma_rmsnorm_fp4",
        op_func=muse_sandwich_gemma_rmsnorm_fp4_impl,
        mutates_args=[],
        fake_impl=muse_sandwich_gemma_rmsnorm_fp4_fake,
    )
    direct_register_custom_op(
        op_name="muse_qknorm_rope_kv_insert",
        op_func=muse_qknorm_rope_kv_insert_impl,
        mutates_args=[],
        fake_impl=muse_qknorm_rope_kv_insert_fake,
    )
    direct_register_custom_op(
        op_name="muse_qknorm_nope",
        op_func=muse_qknorm_nope_impl,
        mutates_args=[],
        fake_impl=muse_qknorm_nope_fake,
    )
    direct_register_custom_op(
        op_name="muse_rank1_add",
        op_func=muse_rank1_add_impl,
        mutates_args=[],
        fake_impl=muse_rank1_add_fake,
    )


_register_vllm_ops()
