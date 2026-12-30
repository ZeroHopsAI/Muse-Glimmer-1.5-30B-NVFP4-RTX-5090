"""Fail-closed inline rank-1 attention adapter loader for Muse Glimmer 1.5 Thinkingless."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import struct
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)

EXPECTED_NUM_LAYERS = 52
EXPECTED_HIDDEN_SIZE = 6656
EXPECTED_Q_SIZE = 4096
DEFAULT_SCALE = 1.0
DEFAULT_EFFORTS = frozenset(("high", "xhigh"))
_VALID_EFFORTS = frozenset(("low", "medium", "high", "xhigh"))
_STRENGTH_TO_EFFORT = {8: "low", 32: "medium", 256: "high", 512: "xhigh"}
_STRENGTH_RE = re.compile(r"Reasoning strength:\s*(\d+)\.")
# Exact Muse Glimmer 1.5 token IDs for the opening system turn and effort line:
#   <|start|>system<|message|> ... Reasoning strength: {8,32,256,512}. ... <|eot|>
_MUSE_SYS_HEADER = (200022, 15651, 200023)
_MUSE_EOT_ID = 200008
_MUSE_STRENGTH_PREFIX = (34956, 300, 9762, 38, 220)
_MUSE_STRENGTH_TOKEN_TO_EFFORT = {
    36: "low",
    1271: "medium",
    6506: "high",
    14274: "xhigh",
}
_PER_REQUEST_SCALE_KEYS = ("thinkingless_scale",)
_TENSOR_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:language_model\.|model\.)?"
    r"layers\.(\d+)\.self_attn\.(o_proj|gate_proj|output_gate_proj)\."
    r"lora_(A|B)\.weight$"
)
_SAFETENSORS_DTYPE_SIZE = {"BF16": 2, "F16": 2, "F32": 4}


@dataclass(frozen=True)
class ThinkinglessSpec:
    """Validated rank-1 Thinkingless updates ready to register on MuseGlimmerModel."""

    path: str
    o_proj: dict[int, tuple[torch.Tensor, torch.Tensor]]
    gate_proj: dict[int, tuple[torch.Tensor, torch.Tensor]]
    scale: float
    file_sha256: str


def _decode_safetensor_to_f32(raw: bytes, dtype: str, shape: list[int]) -> torch.Tensor:
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
        return torch.from_numpy(arr).reshape(shape)
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").copy()
        return torch.from_numpy(arr).to(torch.float32).reshape(shape)
    if dtype == "BF16":
        arr_u16 = np.frombuffer(raw, dtype="<u2").copy()
        tensor = torch.from_numpy(arr_u16).view(torch.bfloat16)
        return tensor.to(torch.float32).reshape(shape)
    raise ValueError(f"unsupported safetensors dtype {dtype!r}")


def read_safetensors(path: str) -> tuple[dict[str, torch.Tensor], str]:
    """Read a safetensors file with stdlib + torch/numpy and return (tensors_f32, sha256)."""
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) < 8:
        raise ValueError(f"{path}: truncated safetensors header length")
    (header_len,) = struct.unpack_from("<Q", data, 0)
    data_start = 8 + header_len
    if header_len == 0 or data_start > len(data):
        raise ValueError(f"{path}: invalid safetensors header length {header_len}")
    try:
        header = json.loads(data[8:data_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: malformed safetensors JSON header") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be a JSON object")

    payload_len = len(data) - data_start
    tensors: dict[str, torch.Tensor] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: malformed header entry for {name!r}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if dtype not in _SAFETENSORS_DTYPE_SIZE:
            raise ValueError(f"{path}: unsupported dtype {dtype!r} for {name!r}")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"{path}: invalid shape {shape!r} for {name!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(o) is not int for o in offsets)
        ):
            raise ValueError(f"{path}: invalid data_offsets {offsets!r} for {name!r}")
        start, end = offsets
        numel = 1
        for dim in shape:
            numel *= dim
        expected_bytes = numel * _SAFETENSORS_DTYPE_SIZE[dtype]
        if start < 0 or end < start or end > payload_len or (end - start) != expected_bytes:
            raise ValueError(
                f"{path}: invalid byte range [{start}, {end}) for {name!r} "
                f"(expected {expected_bytes} bytes within {payload_len})"
            )
        raw = data[data_start + start : data_start + end]
        tensors[name] = _decode_safetensor_to_f32(raw, dtype, shape)

    return tensors, hashlib.sha256(data).hexdigest()


def _parse_scale_value(value: object, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{key} must be a finite number, got {type(value).__name__}")
    try:
        scale = float(value)
    except ValueError as exc:
        raise ValueError(f"{key} must be a finite number, got {value!r}") from exc
    if not math.isfinite(scale):
        raise ValueError(f"{key} must be finite, got {value!r}")
    return 0.0 if scale == 0.0 else scale


def load_thinkingless_adapter(
    path: str,
    *,
    num_layers: int = EXPECTED_NUM_LAYERS,
    hidden_size: int = EXPECTED_HIDDEN_SIZE,
    q_size: int = EXPECTED_Q_SIZE,
    scale_override: float | str | None = None,
) -> ThinkinglessSpec:
    """Load and fail-closed validate a rank-1 Thinkingless attention adapter."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Thinkingless adapter not found: {path}")

    tensors, file_sha256 = read_safetensors(path)
    if not tensors:
        raise ValueError(f"{path}: safetensors file contains no tensors")

    grouped: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
    for name, tensor in tensors.items():
        match = _TENSOR_RE.fullmatch(name)
        if match is None:
            raise ValueError(f"{path}: unsupported tensor {name!r}")
        layer_id = int(match.group(1))
        raw_proj = match.group(2)
        proj = "gate_proj" if raw_proj in ("gate_proj", "output_gate_proj") else "o_proj"
        side = match.group(3)
        if layer_id < 0 or layer_id >= num_layers:
            raise ValueError(
                f"{path}: {name} layer id {layer_id} out of valid range 0..{num_layers - 1}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{path}: {name} contains non-finite values")
        slot = grouped.setdefault((proj, layer_id), {})
        if side in slot:
            raise ValueError(f"{path}: duplicate lora_{side} for layer {layer_id} {proj}")
        slot[side] = tensor

    o_proj: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    gate_proj: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for (proj, layer_id), pair in sorted(grouped.items()):
        if set(pair) != {"A", "B"}:
            raise ValueError(
                f"{path}: layer {layer_id} {proj} missing lora_A or lora_B "
                f"(found {sorted(pair)})"
            )
        a_tensor, b_tensor = pair["A"], pair["B"]
        if proj == "o_proj":
            in_dim, out_dim = q_size, hidden_size
        else:
            in_dim, out_dim = hidden_size, q_size
        if tuple(a_tensor.shape) != (1, in_dim):
            raise ValueError(
                f"{path}: layer {layer_id} {proj} lora_A shape {tuple(a_tensor.shape)}, "
                f"expected (1, {in_dim})"
            )
        if tuple(b_tensor.shape) != (out_dim, 1):
            raise ValueError(
                f"{path}: layer {layer_id} {proj} lora_B shape {tuple(b_tensor.shape)}, "
                f"expected ({out_dim}, 1)"
            )
        vec_a = a_tensor.reshape(in_dim).contiguous()
        vec_b = b_tensor.reshape(out_dim).contiguous()
        if proj == "o_proj":
            o_proj[layer_id] = (vec_a, vec_b)
        else:
            gate_proj[layer_id] = (vec_a, vec_b)

    if scale_override is not None and str(scale_override).strip() != "":
        scale = _parse_scale_value(scale_override, "VLLM_MUSE_THINKINGLESS_SCALE")
    else:
        scale = DEFAULT_SCALE

    return ThinkinglessSpec(
        path=path,
        o_proj=o_proj,
        gate_proj=gate_proj,
        scale=scale,
        file_sha256=file_sha256,
    )


def load_thinkingless_from_env(
    *,
    num_layers: int = EXPECTED_NUM_LAYERS,
    hidden_size: int = EXPECTED_HIDDEN_SIZE,
    q_size: int = EXPECTED_Q_SIZE,
) -> ThinkinglessSpec | None:
    """Load inline Thinkingless buffers from VLLM_MUSE_THINKINGLESS_* env vars."""
    path = os.environ.get("VLLM_MUSE_THINKINGLESS_PATH", "").strip()
    if not path:
        return None
    scale_env = os.environ.get("VLLM_MUSE_THINKINGLESS_SCALE", "").strip() or None
    spec = load_thinkingless_adapter(
        path,
        num_layers=num_layers,
        hidden_size=hidden_size,
        q_size=q_size,
        scale_override=scale_env,
    )
    logger.info(
        "Muse Glimmer inline Thinkingless active: path=%s default_scale=%.4f "
        "o_proj_layers=%s gate_proj_layers=%s sha256=%s",
        spec.path,
        spec.scale,
        sorted(spec.o_proj),
        sorted(spec.gate_proj),
        spec.file_sha256[:16],
    )
    return spec


def extract_request_scale(
    extra_args: dict | None,
    default_scale: float,
) -> tuple[float, bool]:
    """Return ``(effective_scale, was_explicit)`` from request ``vllm_xargs``."""
    default = 0.0 if default_scale == 0.0 else float(default_scale)
    if not extra_args:
        return default, False
    for key in _PER_REQUEST_SCALE_KEYS:
        if key in extra_args and extra_args[key] is not None:
            return _parse_scale_value(extra_args[key], key), True
    return default, False


def default_scale_from_env() -> float | None:
    """Return server default Thinkingless scale when enabled, else None."""
    path = os.environ.get("VLLM_MUSE_THINKINGLESS_PATH", "").strip()
    if not path:
        return None
    scale_env = os.environ.get("VLLM_MUSE_THINKINGLESS_SCALE", "").strip()
    if scale_env:
        return _parse_scale_value(scale_env, "VLLM_MUSE_THINKINGLESS_SCALE")
    return DEFAULT_SCALE


def parse_effort_spec(raw: str | None) -> frozenset[str] | None:
    """Parse VLLM_MUSE_THINKINGLESS_EFFORTS ('high,xhigh', 'all', etc.).

    Returns None for 'all' (no effort gating), or a non-empty frozenset of
    effort names in {'low', 'medium', 'high', 'xhigh'}.
    """
    if raw is None or not str(raw).strip():
        return DEFAULT_EFFORTS
    cleaned = str(raw).strip().lower()
    if cleaned == "all":
        return None
    efforts = frozenset(tok.strip() for tok in cleaned.split(",") if tok.strip())
    if not efforts or not efforts.issubset(_VALID_EFFORTS):
        raise ValueError(
            f"Invalid VLLM_MUSE_THINKINGLESS_EFFORTS={raw!r}; expected 'all' or "
            f"comma-separated values from {sorted(_VALID_EFFORTS)}"
        )
    return efforts


def default_efforts_from_env() -> frozenset[str] | None:
    """Return allowed efforts when Thinkingless effort gating is active, else None."""
    return parse_effort_spec(os.environ.get("VLLM_MUSE_THINKINGLESS_EFFORTS"))


def _detect_muse_token_effort(
    prompt_token_ids: list[int] | tuple[int, ...],
) -> str | None:
    """Fast tokenizer-free effort detection on Muse Glimmer 1.5 token IDs."""
    n = len(prompt_token_ids)
    if n < 10:
        return None
    if tuple(prompt_token_ids[0:3]) == _MUSE_SYS_HEADER:
        sys_start = 3
    elif tuple(prompt_token_ids[1:4]) == _MUSE_SYS_HEADER:
        sys_start = 4
    else:
        return None

    scan_limit = min(n, sys_start + 16384)
    try:
        sys_end = prompt_token_ids.index(_MUSE_EOT_ID, sys_start, scan_limit)
    except ValueError:
        return None

    plen = len(_MUSE_STRENGTH_PREFIX)
    p0 = _MUSE_STRENGTH_PREFIX[0]
    found: str | None = None
    idx = sys_start
    limit = sys_end - plen
    while idx < limit:
        try:
            pos = prompt_token_ids.index(p0, idx, limit)
        except ValueError:
            break
        if tuple(prompt_token_ids[pos : pos + plen]) == _MUSE_STRENGTH_PREFIX:
            eff = _MUSE_STRENGTH_TOKEN_TO_EFFORT.get(prompt_token_ids[pos + plen])
            if eff is not None:
                found = eff
        idx = pos + 1
    return found


def detect_prompt_effort(
    prompt_token_ids: list[int] | tuple[int, ...] | np.ndarray | None,
    tokenizer: object | None = None,
) -> str | None:
    """Detect Muse Glimmer reasoning_effort strictly from the opening system turn."""
    if prompt_token_ids is None or len(prompt_token_ids) == 0:
        return None
    if not isinstance(prompt_token_ids, (list, tuple)):
        prompt_token_ids = prompt_token_ids.tolist()
    fast = _detect_muse_token_effort(prompt_token_ids)
    if fast is not None:
        return fast
    if tokenizer is None:
        return None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    decode = getattr(tokenizer, "decode", None)
    if convert is None or decode is None:
        return None

    start_id = convert("<|start|>")
    eot_id = convert("<|eot|>")
    if not isinstance(start_id, int) or not isinstance(eot_id, int):
        return None

    if prompt_token_ids[0] == start_id:
        sys_start = 0
    elif len(prompt_token_ids) > 1 and prompt_token_ids[1] == start_id:
        sys_start = 1
    else:
        return None

    scan_limit = min(len(prompt_token_ids), sys_start + 16384)
    try:
        sys_end = prompt_token_ids.index(eot_id, sys_start + 1, scan_limit)
    except ValueError:
        return None

    head_slice = prompt_token_ids[sys_start : min(sys_end, sys_start + 16)]
    if not decode(list(head_slice)).startswith("<|start|>system<|message|>"):
        return None

    tail_start = max(sys_start, sys_end - 512)
    matches = _STRENGTH_RE.findall(decode(list(prompt_token_ids[tail_start:sys_end])))
    if not matches and tail_start > sys_start:
        matches = _STRENGTH_RE.findall(decode(list(prompt_token_ids[sys_start:sys_end])))
    if not matches:
        return None
    return _STRENGTH_TO_EFFORT.get(int(matches[-1]))


def salt_cache_for_thinkingless(
    cache_salt: str | None,
    extra_args: dict | None,
    *,
    prompt_token_ids: list[int] | tuple[int, ...] | None = None,
    tokenizer: object | None = None,
    sampling_params: object | None = None,
) -> str | None:
    """Validate/gate per-request thinkingless_scale and isolate prefix cache blocks."""
    default_scale = default_scale_from_env()
    if default_scale is None:
        scale, explicit = extract_request_scale(extra_args, 0.0)
        if explicit and scale != 0.0:
            raise ValueError(
                "Per-request thinkingless_scale requires starting the server "
                "with THINKINGLESS=1"
            )
        return cache_salt

    scale, explicit = extract_request_scale(extra_args, default_scale)
    if not explicit and scale != 0.0:
        allowed_efforts = default_efforts_from_env()
        if allowed_efforts is not None:
            effort = detect_prompt_effort(prompt_token_ids, tokenizer)
            if effort is not None and effort not in allowed_efforts:
                scale = 0.0
                if sampling_params is not None:
                    merged = dict(getattr(sampling_params, "extra_args", None) or {})
                    merged["thinkingless_scale"] = 0.0
                    sampling_params.extra_args = merged

    tag = f"tl:{0.0 if scale == 0.0 else scale:.6g}"
    if cache_salt:
        parts = cache_salt.split("|")
        if any(p.startswith("tl:") for p in parts):
            return cache_salt
        return f"{cache_salt}|{tag}"
    return tag


def fill_token_scale_buffer(
    buf: torch.Tensor,
    req_ids: list[str],
    query_start_loc_np: np.ndarray,
    num_tokens_after_padding: int,
    req_scales: dict[str, float],
    default_scale: float,
) -> None:
    """Populate the per-token Thinkingless scale buffer in place before a step."""
    if num_tokens_after_padding <= 0:
        return
    if num_tokens_after_padding > buf.shape[0]:
        raise RuntimeError(
            f"Thinkingless token scale buffer too small: batch has "
            f"{num_tokens_after_padding} tokens, buffer holds {buf.shape[0]}"
        )
    if not req_ids:
        buf[:num_tokens_after_padding].fill_(default_scale)
        return

    scales = [req_scales.get(req_id, default_scale) for req_id in req_ids]
    num_reqs = len(scales)
    num_tokens = int(query_start_loc_np[num_reqs])
    if len(set(scales)) == 1:
        val = scales[0]
        if num_tokens >= num_tokens_after_padding or val == 0.0:
            buf[:num_tokens_after_padding].fill_(val)
        else:
            buf[:num_tokens].fill_(val)
            buf[num_tokens:num_tokens_after_padding].zero_()
        return

    host = np.zeros(num_tokens_after_padding, dtype=np.float32)
    for idx, scale in enumerate(scales):
        start = int(query_start_loc_np[idx])
        end = int(query_start_loc_np[idx + 1])
        if end > start:
            host[start:end] = scale
    buf[:num_tokens_after_padding].copy_(torch.from_numpy(host))
