"""Fuse DFlash-2's NVFP4 context K/V projection across its five layers.

Keep checkpoint FP8 weight_scale intact and apply the exact per-layer FP32
weight_scale_2 / max(weight_scale_2) ratios inside the Triton cache writer.
"""
from pathlib import Path

import vllm

root = Path(vllm.__file__).resolve().parent

# Patch vllm/models/common/ops/draft_context_kv.py for exact per-layer FP32 kv_scales
ckv_path = root / "models/common/ops/draft_context_kv.py"
ckv = ckv_path.read_text()

for anchor, replacement, label in [
    (
        """def _context_kv_kernel(
    KV,
    WEIGHT,""",
        """def _context_kv_kernel(
    KV,
    KV_SCALES,
    WEIGHT,""",
        "ckv_sig_scales",
    ),
    (
        """    FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK: tl.constexpr,""",
        """    FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HAS_KV_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,""",
        "ckv_sig_has_scale",
    ),
    (
        """    key = tl.load(KV + offsets, mask, 0).to(tl.float32)
    if BLOCK == 128:""",
        """    key = tl.load(KV + offsets, mask, 0).to(tl.float32)
    if HAS_KV_SCALE:
        key = key * tl.load(KV_SCALES + layer * 2)
    if BLOCK == 128:""",
        "ckv_scale_k",
    ),
    (
        """    value = tl.load(KV + offsets + HEADS * DIM, mask, 0).to(tl.float32)
    if FP8:""",
        """    value = tl.load(KV + offsets + HEADS * DIM, mask, 0).to(tl.float32)
    if HAS_KV_SCALE:
        value = value * tl.load(KV_SCALES + layer * 2 + 1)
    if FP8:""",
        "ckv_scale_v",
    ),
    (
        """    eps: float,
    scale_ptrs: torch.Tensor | None = None,
) -> None:
    \"\"\"Normalize, apply NeoX RoPE, and scatter all draft layers' context K/V.\"\"\"
    rows, layers, _, heads, dim = kv.shape
    fp8 = cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    assert cache.dtype == kv.dtype or fp8
    assert not fp8 or scale_ptrs is not None
    if rows:
        _context_kv_kernel[(triton.cdiv(rows, 4), layers * heads)](
            kv,
            weight,""",
        """    eps: float,
    scale_ptrs: torch.Tensor | None = None,
    kv_scales: torch.Tensor | None = None,
) -> None:
    \"\"\"Normalize, apply NeoX RoPE, and scatter all draft layers' context K/V.\"\"\"
    rows, layers, _, heads, dim = kv.shape
    fp8 = cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    assert cache.dtype == kv.dtype or fp8
    assert not fp8 or scale_ptrs is not None
    has_kv_scale = kv_scales is not None
    if rows:
        _context_kv_kernel[(triton.cdiv(rows, 4), layers * heads)](
            kv,
            kv_scales if has_kv_scale else kv,
            weight,""",
        "ckv_store_sig",
    ),
    (
        """            fp8,
            torch.finfo(cache.dtype).max if fp8 else 0.0,
            triton.next_power_of_2(dim),""",
        """            fp8,
            torch.finfo(cache.dtype).max if fp8 else 0.0,
            has_kv_scale,
            triton.next_power_of_2(dim),""",
        "ckv_store_call",
    ),
    (
        """        slot_mapping: torch.Tensor | list[torch.Tensor | None] | None,
        eps: float,
    ) -> None:""",
        """        slot_mapping: torch.Tensor | list[torch.Tensor | None] | None,
        eps: float,
        kv_scales: torch.Tensor | None = None,
    ) -> None:""",
        "ckv_writer_sig",
    ),
    (
        """            cache.view(fp8) if fp8 else cache,
            eps,
            self._ptrs[1],
        )""",
        """            cache.view(fp8) if fp8 else cache,
            eps,
            self._ptrs[1],
            kv_scales=kv_scales,
        )""",
        "ckv_writer_call",
    ),
]:
    assert ckv.count(anchor) == 1, f"anchor {label} count={ckv.count(anchor)}"
    ckv = ckv.replace(anchor, replacement, 1)

ckv_path.write_text(ckv)
print(f"Patched {ckv_path}")

# Patch vllm/model_executor/models/qwen3_dflash.py for single fused exact-scale NVFP4 context K/V
df_path = root / "model_executor/models/qwen3_dflash.py"
df = df_path.read_text()

for anchor, replacement, label in [
    (
        "from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config",
        """from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMxFp8Config,
    ModelOptNvFp4Config,
)""",
        "df_import_nvfp4",
    ),
    (
        """def _is_mxfp8_linear(layer: nn.Module) -> bool:
    return isinstance(
        getattr(layer, "quant_config", None), ModelOptMxFp8Config
    ) and not isinstance(layer.quant_method, UnquantizedLinearMethod)


_QKV_PARAM = re.compile(
    r"^layers\\.(\\d+)\\.self_attn\\.qkv_proj\\.(weight|weight_scale|bias)$"
)""",
        """def _is_mxfp8_linear(layer: nn.Module | None) -> bool:
    return isinstance(
        getattr(layer, "quant_config", None), ModelOptMxFp8Config
    ) and not isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod)


def _is_nvfp4_context_kv_linear(layer: nn.Module | None) -> bool:
    quant_config = getattr(layer, "quant_config", None)
    return (
        isinstance(quant_config, ModelOptNvFp4Config)
        and getattr(quant_config, "is_checkpoint_nvfp4_serialized", False)
        and getattr(quant_config, "weight_scale_encoding", None) is None
        and not isinstance(
            getattr(layer, "quant_method", None), UnquantizedLinearMethod
        )
    )


_QKV_PARAM = re.compile(
    r"^layers\\.(\\d+)\\.self_attn\\.qkv_proj\\."
    r"(weight|weight_scale|weight_scale_2|input_scale|bias)$"
)""",
        "df_predicates",
    ),
    (
        """        self._context_kv_proj: ReplicatedLinear | None = None
        if all(_is_mxfp8_linear(getattr(a, "qkv_proj", None)) for a in layers_attn):
            self._context_kv_proj = self._make_mxfp8_context_kv_proj(layers_attn)""",
        """        self._context_kv_proj: ReplicatedLinear | None = None
        self._context_kv_is_nvfp4: bool = False
        self._context_kv_ws2: dict[tuple[int, str], float] = {}
        self._context_kv_input_scale: torch.Tensor | None = None
        self._context_kv_scale_ratios: torch.Tensor | None = None
        if layers_attn and all(
            _is_mxfp8_linear(getattr(a, "qkv_proj", None)) for a in layers_attn
        ):
            self._context_kv_proj = self._make_context_kv_proj(layers_attn)
        elif layers_attn and all(
            _is_nvfp4_context_kv_linear(getattr(a, "qkv_proj", None))
            for a in layers_attn
        ):
            self._context_kv_proj = self._make_context_kv_proj(layers_attn)
            self._context_kv_is_nvfp4 = True""",
        "df_init",
    ),
    (
        """    def _make_mxfp8_context_kv_proj(
        self, layers_attn: list[nn.Module]
    ) -> ReplicatedLinear:
        \"\"\"One MXFP8 GEMM over the K/V rows of every layer's QKV projection.

        MXFP8 block scales are per output row, so it holds the K/V rows of the
        checkpoint's weights and scales as-is. They are loaded from the
        checkpoint's K/V tensors (`load_weights`), so the projection goes
        through post-load processing and weight reloads like any other layer.
        \"\"\"
        first = layers_attn[0].qkv_proj
        proj = ReplicatedLinear(
            first.input_size,
            sum(2 * a.kv_size for a in layers_attn),
            bias=first.bias is not None,
            params_dtype=first.params_dtype,
            quant_config=first.quant_config,
            prefix=first.prefix,
            return_bias=False,
            disable_tp=True,  # holds this rank's K/V rows
        )
        for param in proj.parameters():
            param.weight_loader = _load_context_kv_rows
        offsets = [0]
        for a in layers_attn:
            offsets.append(offsets[-1] + 2 * a.kv_size)
        self._context_kv_offsets = offsets
        return proj

    def _load_context_kv(
        self, layer_idx: int, shard_id: str, param_name: str, weight: torch.Tensor
    ) -> None:
        \"\"\"Load this rank's rows of a layer's K or V checkpoint tensor into the
        MXFP8 context projection, sharded as the layer's QKV projection does.\"\"\"
        assert self._context_kv_proj is not None
        attn = self.layers[layer_idx].self_attn
        qkv = attn.qkv_proj
        rank = qkv.tp_rank // qkv.num_kv_head_replicas
        rows = weight.narrow(0, rank * attn.kv_size, attn.kv_size)
        offset = self._context_kv_offsets[layer_idx]
        if shard_id == "v":
            offset += attn.kv_size
        param = getattr(self._context_kv_proj, param_name)
        param.weight_loader(param, rows, offset)""",
        """    def _make_context_kv_proj(self, layers_attn: list[nn.Module]) -> ReplicatedLinear:
        \"\"\"One quantized GEMM over the K/V rows of every layer's QKV projection.

        MXFP8 and NVFP4 block scales are per output row, so the fused layer
        holds every draft layer's K/V rows untouched. For NVFP4, per-shard
        `weight_scale_2` ratios (`ws2 / max(ws2)`) are kept in FP32 and applied
        inside `ContextKVWriter` (or the fallback path) without re-quantizing
        the checkpoint's FP8 `weight_scale` tensors.
        \"\"\"
        first = layers_attn[0].qkv_proj
        proj = ReplicatedLinear(
            first.input_size,
            sum(2 * a.kv_size for a in layers_attn),
            bias=first.bias is not None,
            params_dtype=first.params_dtype,
            quant_config=first.quant_config,
            prefix=first.prefix,
            return_bias=False,
            disable_tp=True,  # holds this rank's K/V rows
        )
        for name, param in proj.named_parameters():
            if name not in ("weight_scale_2", "input_scale"):
                param.weight_loader = _load_context_kv_rows
        offsets = [0]
        for a in layers_attn:
            offsets.append(offsets[-1] + 2 * a.kv_size)
        self._context_kv_offsets = offsets
        return proj

    def _load_context_kv(
        self, layer_idx: int, shard_id: str, param_name: str, weight: torch.Tensor
    ) -> None:
        \"\"\"Load this rank's rows of a layer's K or V checkpoint tensor into the
        fused context projection, sharded as the layer's QKV projection does.\"\"\"
        assert self._context_kv_proj is not None
        if param_name == "weight_scale_2":
            if getattr(self, "_context_kv_is_nvfp4", False):
                self._context_kv_ws2[(layer_idx, shard_id)] = float(
                    weight.reshape(-1)[0].item()
                )
            return
        if param_name == "input_scale":
            if getattr(self, "_context_kv_is_nvfp4", False) and (
                getattr(self._context_kv_proj, "input_scale", None) is not None
            ):
                val = weight.reshape(-1)[:1].float()
                if self._context_kv_input_scale is None:
                    self._context_kv_input_scale = val.clone()
                else:
                    self._context_kv_input_scale = torch.maximum(
                        self._context_kv_input_scale, val
                    )
            return
        attn = self.layers[layer_idx].self_attn
        qkv = attn.qkv_proj
        rank = qkv.tp_rank // qkv.num_kv_head_replicas
        rows = weight.narrow(0, rank * attn.kv_size, attn.kv_size)
        offset = self._context_kv_offsets[layer_idx]
        if shard_id == "v":
            offset += attn.kv_size
        param = getattr(self._context_kv_proj, param_name)
        param.weight_loader(param, rows, offset)

    def _finalize_nvfp4_context_kv_scales(self) -> None:
        \"\"\"Keep checkpoint FP8 `weight_scale` untouched and record exact FP32
        per-layer ratios `ws2 / max(ws2)` for `ContextKVWriter`.\"\"\"
        proj = self._context_kv_proj
        assert proj is not None
        ratios: torch.Tensor | None = None
        if self._context_kv_ws2:
            ws2_max = max(self._context_kv_ws2.values())
            if ws2_max > 0.0:
                vals = [
                    [
                        self._context_kv_ws2.get((i, "k"), ws2_max) / ws2_max,
                        self._context_kv_ws2.get((i, "v"), ws2_max) / ws2_max,
                    ]
                    for i in range(len(self.layers))
                ]
                if any(r != 1.0 for pair in vals for r in pair):
                    ratios = torch.tensor(
                        vals, dtype=torch.float32, device=proj.weight_scale_2.device
                    )
            proj.weight_scale_2.data.fill_(ws2_max)
        if ratios is not None:
            refill_derived(self, "_context_kv_scale_ratios", ratios)
        else:
            self._context_kv_scale_ratios = None
        if self._context_kv_input_scale is not None:
            input_scale = getattr(proj, "input_scale", None)
            if input_scale is not None:
                input_scale.data.copy_(
                    self._context_kv_input_scale.to(
                        dtype=input_scale.dtype, device=input_scale.device
                    ).view_as(input_scale.data)
                )""",
        "df_make_and_load",
    ),
    (
        """        all_kv = self._project_context_kv_token_major(
            context_states, num_ctx, num_layers, num_kv_heads, head_dim
        )
        # Single contiguous copy that separates K/V and transposes to""",
        """        all_kv = self._project_context_kv_token_major(
            context_states, num_ctx, num_layers, num_kv_heads, head_dim
        )
        if self._context_kv_scale_ratios is not None:
            all_kv = (
                all_kv.float()
                * self._context_kv_scale_ratios.view(1, num_layers, 2, 1, 1)
            ).to(all_kv.dtype)
        # Single contiguous copy that separates K/V and transposes to""",
        "df_fallback_scale",
    ),
    (
        """                self._rope_cos_sin_cache.to(all_kv.dtype),
                slots,
                self._rms_norm_eps,
            )""",
        """                self._rope_cos_sin_cache.to(all_kv.dtype),
                slots,
                self._rms_norm_eps,
                kv_scales=self._context_kv_scale_ratios,
            )""",
        "df_writer_scale",
    ),
    (
        """    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        proj = self._context_kv_proj
        if proj is not None:
            weights = self._tee_context_kv(weights)
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if proj is not None:
            loaded |= {
                f"_context_kv_proj.{name}" for name, _ in proj.named_parameters()
            }
        return loaded""",
        """    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        proj = self._context_kv_proj
        if proj is not None:
            self._context_kv_ws2.clear()
            self._context_kv_input_scale = None
            weights = self._tee_context_kv(weights)
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if proj is not None:
            if self._context_kv_is_nvfp4:
                self._finalize_nvfp4_context_kv_scales()
            loaded |= {
                f"_context_kv_proj.{name}" for name, _ in proj.named_parameters()
            }
        return loaded""",
        "df_load_weights",
    ),
]:
    assert df.count(anchor) == 1, f"anchor {label} count={df.count(anchor)}"
    df = df.replace(anchor, replacement, 1)

df_path.write_text(df)
print(f"Patched {df_path}")
