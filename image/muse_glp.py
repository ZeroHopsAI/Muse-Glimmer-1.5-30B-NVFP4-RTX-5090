"""Fail-closed GLP (GGUF Layer Projection) control-vector loader for Muse Glimmer 1.5."""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import struct
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)

EXPECTED_HOOK = "residual_stream_post_layer"
EXPECTED_BASE_MODEL = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
EXPECTED_BASE_REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
EXPECTED_NUM_LAYERS = 52
EXPECTED_HIDDEN_SIZE = 6656
MAX_RANK = 2
_PER_REQUEST_ALPHA_KEYS = ("glp_alpha", "steering_scale")
_DEFAULT_ALPHA_CACHE: dict[tuple[str, str], float] = {}

_GGUF_SCALAR_SIZE = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}
_GGUF_SCALAR_FMT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<B",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_DIRECTION_RE = re.compile(r"direction\.(\d+)(?:\.(\d+))?")


@dataclass(frozen=True)
class GLPSteeringSpec:
    """Validated steering buffers ready to register on MuseGlimmerModel."""

    path: str
    stack: torch.Tensor
    dir_scales: torch.Tensor  # [layer, direction], zero for excluded layers
    alpha: float
    matched_layers: tuple[int, ...]
    rank: int
    spec_version: int
    content_sha256: str | None


def parse_layer_spec(layers: str | None) -> set[int] | None:
    """Parse a comma-separated list of layer IDs or inclusive a-b spans."""
    if layers is None or not str(layers).strip():
        return None
    selected: set[int] = set()
    for part in str(layers).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start < 0 or start > end:
                raise ValueError(f"invalid GLP layer span {part!r}")
            selected.update(range(start, end + 1))
        else:
            layer_id = int(part)
            if layer_id < 0:
                raise ValueError(f"invalid GLP layer id {part!r}")
            selected.add(layer_id)
    if not selected:
        raise ValueError(f"empty GLP layer selection {layers!r}")
    return selected


def _int_meta(meta: dict, key: str, default: int) -> int:
    value = meta.get(key)
    if value is None or value == "":
        return default
    return int(float(str(value)))


def read_gguf_cvec(path: str) -> tuple[dict, dict[str, np.ndarray], dict[str, bytes]]:
    """Read a GGUF v3 control-vector container (F32 tensors only).

    Returns ``(meta, tensors, raw_bytes)``. Uses stdlib ``struct`` + ``numpy``
    so serving images need no external ``gguf`` package.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) < 24 or data[:4] != b"GGUF":
        raise ValueError(f"{path}: bad magic, not a GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    if version != 3:
        raise ValueError(f"{path}: GGUF version {version}, expected 3")
    off = 24

    def rd_string(pos: int) -> tuple[str, int]:
        (length,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        end = pos + length
        if end > len(data):
            raise ValueError(f"{path}: truncated GGUF string at offset {pos}")
        return data[pos:end].decode("utf-8"), end

    meta: dict = {}
    for _ in range(n_kv):
        key, off = rd_string(off)
        (vtype,) = struct.unpack_from("<I", data, off)
        off += 4
        if vtype == 8:
            val, off = rd_string(off)
        elif vtype == 9:
            etype, count = struct.unpack_from("<IQ", data, off)
            off += 12
            if etype == 8:
                arr = []
                for _ in range(count):
                    item, off = rd_string(off)
                    arr.append(item)
                val = arr
            elif etype in _GGUF_SCALAR_FMT:
                val = struct.unpack_from(
                    f"<{count}{_GGUF_SCALAR_FMT[etype][1]}", data, off
                )
                off += _GGUF_SCALAR_SIZE[etype] * count
            else:
                raise ValueError(f"{path}: unsupported GGUF array element type {etype}")
        elif vtype in _GGUF_SCALAR_FMT:
            (val,) = struct.unpack_from(_GGUF_SCALAR_FMT[vtype], data, off)
            off += _GGUF_SCALAR_SIZE[vtype]
        else:
            raise ValueError(f"{path}: unsupported GGUF value type {vtype} for {key!r}")
        meta[key] = val

    infos = []
    for _ in range(n_tensors):
        name, off = rd_string(off)
        (ndims,) = struct.unpack_from("<I", data, off)
        off += 4
        dims = struct.unpack_from(f"<{ndims}Q", data, off)
        off += 8 * ndims
        (ttype,) = struct.unpack_from("<I", data, off)
        off += 4
        (toff,) = struct.unpack_from("<Q", data, off)
        off += 8
        infos.append((name, dims, ttype, toff))

    align = int(meta.get("general.alignment", 32))
    if align <= 0:
        raise ValueError(f"{path}: invalid general.alignment {align}")
    base = (off + align - 1) // align * align

    tensors: dict[str, np.ndarray] = {}
    raw_bytes: dict[str, bytes] = {}
    for name, dims, ttype, toff in infos:
        if ttype != 0:
            raise ValueError(f"{path}: {name} is not F32 (ggml type {ttype})")
        numel = 1
        for dim in dims:
            numel *= int(dim)
        start = base + toff
        end = start + numel * 4
        if end > len(data):
            raise ValueError(f"{path}: tensor {name!r} extends past EOF")
        chunk = data[start:end]
        raw_bytes[name] = chunk
        tensors[name] = np.frombuffer(chunk, dtype="<f4", count=numel).copy()

    return meta, tensors, raw_bytes


def load_glp_vector(
    path: str,
    *,
    num_layers: int = EXPECTED_NUM_LAYERS,
    hidden_size: int = EXPECTED_HIDDEN_SIZE,
    expected_base_model: str | None = EXPECTED_BASE_MODEL,
    expected_base_revision: str | None = EXPECTED_BASE_REVISION,
    alpha_override: float | str | None = None,
    layers_override: str | None = None,
) -> GLPSteeringSpec:
    """Load and fail-closed validate a GLP GGUF control vector."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"GLP control vector not found: {path}")

    meta, tensors, raw_bytes = read_gguf_cvec(path)

    if meta.get("glp.mode") != "project":
        raise ValueError(
            f"{path}: glp.mode={meta.get('glp.mode')!r}, expected 'project'"
        )
    if meta.get("glp.hook_point") != EXPECTED_HOOK:
        raise ValueError(
            f"{path}: glp.hook_point={meta.get('glp.hook_point')!r}, "
            f"expected {EXPECTED_HOOK!r}"
        )
    derived_at = meta.get("glp.derived_at")
    if derived_at is not None and derived_at != EXPECTED_HOOK:
        raise ValueError(
            f"{path}: glp.derived_at={derived_at!r}, expected {EXPECTED_HOOK!r}"
        )

    if expected_base_model is not None and meta.get("glp.base_model") != expected_base_model:
        raise ValueError(
            f"{path}: glp.base_model={meta.get('glp.base_model')!r}, "
            f"expected {expected_base_model!r}"
        )
    if (
        expected_base_revision is not None
        and meta.get("glp.base_revision") != expected_base_revision
    ):
        raise ValueError(
            f"{path}: glp.base_revision={meta.get('glp.base_revision')!r}, "
            f"expected {expected_base_revision!r}"
        )

    spec_version = _int_meta(meta, "glp.spec_version", 0)
    if spec_version == 3:
        if "glp.stream_convention" in meta:
            raise ValueError(
                f"{path}: GLP v3 file unexpectedly declares glp.stream_convention"
            )
    elif spec_version == 4:
        if meta.get("glp.stream_convention") != "single":
            raise ValueError(
                f"{path}: GLP v4 file requires glp.stream_convention='single', "
                f"got {meta.get('glp.stream_convention')!r}"
            )
    elif spec_version not in (1, 2):
        raise ValueError(
            f"{path}: unsupported glp.spec_version={meta.get('glp.spec_version')!r}"
        )

    if meta.get("glp.clamp", "none") != "none":
        raise ValueError(
            f"{path}: glp.clamp={meta.get('glp.clamp')!r} is not supported"
        )
    for unsupported in ("glp.layer_scales", "glp.layer_biases", "glp.probe_sha256"):
        if unsupported in meta:
            raise ValueError(f"{path}: {unsupported} is not supported by this runtime")
    if any(name.startswith("probe.") for name in tensors):
        raise ValueError(f"{path}: oblique probe.* tensors are not supported")

    rank_declared = _int_meta(meta, "glp.rank", 1)
    if rank_declared not in range(1, MAX_RANK + 1):
        raise ValueError(
            f"{path}: unsupported glp.rank={meta.get('glp.rank')!r} (max {MAX_RANK})"
        )
    if spec_version == 1 and (rank_declared != 1 or "glp.dir_scales" in meta):
        raise ValueError(
            f"{path}: rank > 1 or dir_scales requires glp.spec_version >= 2"
        )

    grouped: dict[int, dict[int, torch.Tensor]] = {}
    canonical_raw: list[tuple[tuple[int, int], bytes]] = []
    for name, arr in tensors.items():
        match = _DIRECTION_RE.fullmatch(name)
        if match is None:
            if name.startswith("direction."):
                raise ValueError(f"{path}: malformed tensor name {name!r}")
            continue
        layer_id = int(match.group(1))
        dir_idx = int(match.group(2) or 0)
        if layer_id < 1 or layer_id >= num_layers:
            raise ValueError(
                f"{path}: {name} layer id {layer_id} out of valid range 1..{num_layers - 1}"
            )
        vec = np.asarray(arr, dtype=np.float32).reshape(-1)
        if vec.size != hidden_size:
            raise ValueError(
                f"{path}: {name} width {vec.size} != expected {hidden_size}"
            )
        if not np.isfinite(vec).all() or not np.any(vec):
            raise ValueError(f"{path}: {name} must be finite and nonzero")
        grouped.setdefault(layer_id, {})[dir_idx] = torch.from_numpy(vec.copy())
        canonical_raw.append(((layer_id, dir_idx), raw_bytes[name]))

    if not grouped:
        raise ValueError(f"{path}: no direction.<N> tensors found")

    for layer_id, dir_map in grouped.items():
        if sorted(dir_map) != list(range(rank_declared)):
            raise ValueError(
                f"{path}: layer {layer_id} has direction indices {sorted(dir_map)}, "
                f"expected 0..{rank_declared - 1}"
            )

    declared_layers = meta.get("glp.layer_ids_zero_based")
    if declared_layers:
        try:
            want = sorted(
                int(tok) for tok in str(declared_layers).split(",") if tok.strip()
            )
        except ValueError as exc:
            raise ValueError(
                f"{path}: invalid glp.layer_ids_zero_based={declared_layers!r}"
            ) from exc
        if want != sorted(grouped):
            raise ValueError(
                f"{path}: glp.layer_ids_zero_based ({len(want)} layers) does not "
                f"match direction tensors ({len(grouped)} layers)"
            )

    declared_sha = meta.get("glp.content_sha256")
    if declared_sha is not None:
        digest = hashlib.sha256()
        for _, chunk in sorted(canonical_raw, key=lambda item: item[0]):
            digest.update(chunk)
        actual_sha = digest.hexdigest()
        if actual_sha != str(declared_sha):
            raise ValueError(
                f"{path}: glp.content_sha256 mismatch "
                f"(declared {declared_sha}, actual {actual_sha})"
            )

    if rank_declared > 1 and str(meta.get("glp.orthonormal", "")).lower() not in (
        "true",
        "1",
    ):
        raise ValueError(
            f"{path}: rank-{rank_declared} vector requires glp.orthonormal=true"
        )

    if alpha_override is not None and str(alpha_override).strip() != "":
        alpha = float(alpha_override)
    else:
        alpha = float(meta.get("glp.alpha_default", 1.0))
    if not math.isfinite(alpha):
        raise ValueError(f"non-finite GLP alpha {alpha!r}")

    raw_scales = meta.get("glp.dir_scales")
    if raw_scales:
        scales = [float(tok) for tok in str(raw_scales).split(",") if tok.strip()]
    else:
        scales = [1.0] * rank_declared
    if len(scales) != rank_declared or any(not math.isfinite(s) for s in scales):
        raise ValueError(
            f"{path}: invalid glp.dir_scales={raw_scales!r} for rank {rank_declared}"
        )
    selected = parse_layer_spec(layers_override)
    stack = torch.zeros((num_layers, rank_declared, hidden_size), dtype=torch.float32)
    matched: list[int] = []
    for layer_id in sorted(grouped):
        if selected is not None and layer_id not in selected:
            continue
        normed_rows = []
        for dir_idx in range(rank_declared):
            row = grouped[layer_id][dir_idx]
            norm = row.double().norm()
            if not torch.isfinite(norm) or norm <= 0:
                raise ValueError(
                    f"{path}: layer {layer_id} dir {dir_idx} has zero/non-finite norm"
                )
            normed_rows.append((row.double() / norm).float())
        if len(normed_rows) == 2:
            cos = abs(float(torch.dot(normed_rows[0].double(), normed_rows[1].double())))
            if cos > 1e-3:
                raise ValueError(
                    f"{path}: layer {layer_id} rank-2 basis not orthogonal "
                    f"(|cos|={cos:.4g})"
                )
        for dir_idx, row in enumerate(normed_rows):
            stack[layer_id, dir_idx].copy_(row)
        matched.append(layer_id)

    if not matched:
        raise ValueError(
            f"{path}: GLP layer filter {layers_override!r} matched no layers"
        )

    dir_scales = torch.zeros((num_layers, rank_declared), dtype=torch.float32)
    dir_scales[matched] = torch.tensor(scales, dtype=torch.float32)
    return GLPSteeringSpec(
        path=path,
        stack=stack,
        dir_scales=dir_scales,
        alpha=alpha,
        matched_layers=tuple(matched),
        rank=rank_declared,
        spec_version=spec_version,
        content_sha256=str(declared_sha) if declared_sha is not None else None,
    )


def load_glp_from_env(
    *,
    num_layers: int = EXPECTED_NUM_LAYERS,
    hidden_size: int = EXPECTED_HIDDEN_SIZE,
) -> GLPSteeringSpec | None:
    """Load GLP steering buffers from VLLM_MUSE_GLP_* env vars, or None if off."""
    path = os.environ.get("VLLM_MUSE_GLP_PATH", "").strip()
    if not path:
        return None
    alpha_env = os.environ.get("VLLM_MUSE_GLP_ALPHA", "").strip() or None
    layers_env = os.environ.get("VLLM_MUSE_GLP_LAYERS", "").strip() or None
    spec = load_glp_vector(
        path,
        num_layers=num_layers,
        hidden_size=hidden_size,
        alpha_override=alpha_env,
        layers_override=layers_env,
    )
    logger.info(
        "Muse Glimmer GLP steering active: path=%s default_alpha=%.4f layers=%d..%d (%d) "
        "rank=%d spec_v=%d content_sha256=%s",
        spec.path,
        spec.alpha,
        spec.matched_layers[0],
        spec.matched_layers[-1],
        len(spec.matched_layers),
        spec.rank,
        spec.spec_version,
        (spec.content_sha256 or "none")[:16],
    )
    return spec


def _parse_alpha_value(value: object, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{key} must be a finite number, got {type(value).__name__}")
    try:
        alpha = float(value)
    except ValueError as exc:
        raise ValueError(f"{key} must be a finite number, got {value!r}") from exc
    if not math.isfinite(alpha):
        raise ValueError(f"{key} must be finite, got {value!r}")
    return 0.0 if alpha == 0.0 else alpha


def extract_request_alpha(
    extra_args: dict | None,
    default_alpha: float,
) -> tuple[float, bool]:
    """Return ``(effective_alpha, was_explicit)`` from request ``vllm_xargs``."""
    if not extra_args:
        return (0.0 if default_alpha == 0.0 else float(default_alpha)), False

    found: list[tuple[str, float]] = []
    for key in _PER_REQUEST_ALPHA_KEYS:
        if key in extra_args and extra_args[key] is not None:
            found.append((key, _parse_alpha_value(extra_args[key], key)))

    if not found:
        return (0.0 if default_alpha == 0.0 else float(default_alpha)), False
    if len(found) == 2 and found[0][1] != found[1][1]:
        raise ValueError(
            f"Conflicting {found[0][0]}={found[0][1]} and {found[1][0]}={found[1][1]}"
        )
    return found[0][1], True


def default_alpha_from_env() -> float | None:
    """Return server default GLP alpha when GLP steering is enabled, else None."""
    path = os.environ.get("VLLM_MUSE_GLP_PATH", "").strip()
    if not path:
        return None
    alpha_env = os.environ.get("VLLM_MUSE_GLP_ALPHA", "").strip()
    cache_key = (path, alpha_env)
    cached = _DEFAULT_ALPHA_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if alpha_env:
        alpha = _parse_alpha_value(alpha_env, "VLLM_MUSE_GLP_ALPHA")
    else:
        meta, _, _ = read_gguf_cvec(path)
        alpha = _parse_alpha_value(meta.get("glp.alpha_default", 1.0), "glp.alpha_default")
    _DEFAULT_ALPHA_CACHE[cache_key] = alpha
    return alpha


def salt_cache_for_glp(
    cache_salt: str | None,
    extra_args: dict | None,
) -> str | None:
    """Validate per-request GLP alpha and isolate prefix cache blocks by alpha."""
    default_alpha = default_alpha_from_env()
    if default_alpha is None:
        alpha, explicit = extract_request_alpha(extra_args, 0.0)
        if explicit and alpha != 0.0:
            raise ValueError(
                "Per-request glp_alpha/steering_scale requires starting the server "
                "with GLP_STEERING=1"
            )
        return cache_salt

    alpha, _ = extract_request_alpha(extra_args, default_alpha)
    tag = f"glp:{0.0 if alpha == 0.0 else alpha:.6g}"
    return f"{cache_salt}|{tag}" if cache_salt else tag


def fill_token_alpha_buffer(
    buf: torch.Tensor,
    req_ids: list[str],
    query_start_loc_np: np.ndarray,
    num_tokens_after_padding: int,
    req_alphas: dict[str, float],
    default_alpha: float,
) -> None:
    """Populate the per-token GLP alpha buffer in place before a model step."""
    if num_tokens_after_padding <= 0:
        return
    if num_tokens_after_padding > buf.shape[0]:
        raise RuntimeError(
            f"GLP token alpha buffer too small: batch has {num_tokens_after_padding} "
            f"tokens, buffer holds {buf.shape[0]}"
        )
    if not req_ids:
        buf[:num_tokens_after_padding].fill_(default_alpha)
        return

    alphas = [req_alphas.get(req_id, default_alpha) for req_id in req_ids]
    num_reqs = len(alphas)
    num_tokens = int(query_start_loc_np[num_reqs])
    if len(set(alphas)) == 1:
        val = alphas[0]
        if num_tokens >= num_tokens_after_padding or val == 0.0:
            buf[:num_tokens_after_padding].fill_(val)
        else:
            buf[:num_tokens].fill_(val)
            buf[num_tokens:num_tokens_after_padding].zero_()
        return

    host = np.zeros(num_tokens_after_padding, dtype=np.float32)
    for idx, alpha in enumerate(alphas):
        start = int(query_start_loc_np[idx])
        end = int(query_start_loc_np[idx + 1])
        if end > start:
            host[start:end] = alpha
    buf[:num_tokens_after_padding].copy_(torch.from_numpy(host))
