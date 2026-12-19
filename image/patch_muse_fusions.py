"""Bit-faithful model and DFlash-2 fusions for Muse Glimmer 1.5 on SM120:
1. Fuse self_attn.qkv_proj + self_attn.output_gate_proj -> qkv_gate_proj
   (all 52 layers share identical weight_scale_2 across [q, k, v, gate]).
2. Fold qk_scale_factor (3.87) into attention scaling (RoPE is linear and Q
   remains BF16, eliminating 52 [M, 4096] multiplies per forward pass).
3. Single-pass in-place Triton output_multiplier + final_logit_softcapping in
   compute_logits (eliminating 3 out-of-place [M, 202048] allocations).
4. DFlash-2 K/V-only NVFP4 context projections (cutting 2/3 wasted Q reads
   across all 5 draft layers every decode step and prefill chunk while keeping
   each layer's exact native weight_scale_2).
"""
from pathlib import Path

import vllm

root = Path(vllm.__file__).resolve().parent

# 1-3. Patch vllm/model_executor/models/muse_glimmer.py
mg_path = root / "model_executor/models/muse_glimmer.py"
mg = mg_path.read_text()

old_mlp = "class MuseGlimmerMLP(nn.Module):"
new_mlp = """from vllm.triton_utils import tl as _mg_tl, triton as _mg_triton
from vllm.triton_utils import tldevice as _mg_libdevice


@_mg_triton.jit
def _mg_scale_softcap_kernel(
    X,
    WIDTH: _mg_tl.constexpr,
    STRIDE: _mg_tl.constexpr,
    SCALE_OVER_CAP: _mg_tl.constexpr,
    CAP: _mg_tl.constexpr,
    BLOCK: _mg_tl.constexpr,
):
    row = _mg_tl.program_id(0).to(_mg_tl.int64)
    col = _mg_tl.program_id(1) * BLOCK + _mg_tl.arange(0, BLOCK)
    mask = col < WIDTH
    x = _mg_tl.load(X + row * STRIDE + col, mask, 0.0).to(_mg_tl.float32)
    y = _mg_libdevice.tanh(x * SCALE_OVER_CAP) * CAP
    _mg_tl.store(X + row * STRIDE + col, y, mask)


def _mg_scale_softcap_inplace(
    logits: torch.Tensor, scale: float, cap: float
) -> torch.Tensor:
    if logits.is_cuda and logits.ndim == 2 and logits.stride(1) == 1 and logits.numel():
        _mg_scale_softcap_kernel[
            (logits.shape[0], _mg_triton.cdiv(logits.shape[1], 1024))
        ](
            logits,
            logits.shape[1],
            logits.stride(0),
            float(scale) / float(cap),
            float(cap),
            1024,
        )
        return logits
    logits.mul_(scale / cap).tanh_().mul_(cap)
    return logits


class MuseGlimmerMLP(nn.Module):"""
assert mg.count(old_mlp) == 1, "anchor old_mlp"
mg = mg.replace(old_mlp, new_mlp, 1)

old_attn_init = """        self.scaling = self.head_dim**-0.5

        # iRoPE: layers with a zero RoPE theta are NoPE
        self.use_rope = bool(config.layer_rope_theta[self.layer_idx])

        # Weightless, computed in fp32, applied per head over head_dim.
        self.qk_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)
        self.scale_query_by = config.qk_scale_factor

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.output_gate_proj = ColumnParallelLinear(
            self.hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.output_gate_proj",
        )"""

new_attn_init = """        self.scale_query_by = config.qk_scale_factor
        # Fold constant query pre-scaling into attention scale (RoPE is linear, Q stays BF16).
        self.scaling = (self.head_dim**-0.5) * self.scale_query_by

        # iRoPE: layers with a zero RoPE theta are NoPE
        self.use_rope = bool(config.layer_rope_theta[self.layer_idx])

        # Weightless, computed in fp32, applied per head over head_dim.
        self.qk_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)

        self.qkv_gate_proj = MergedColumnParallelLinear(
            self.hidden_size,
            [
                self.total_num_heads * self.head_dim,
                self.total_num_kv_heads * self.head_dim,
                self.total_num_kv_heads * self.head_dim,
                self.total_num_heads * self.head_dim,
            ],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_gate_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )"""
assert mg.count(old_attn_init) == 1, "anchor old_attn_init"
mg = mg.replace(old_attn_init, new_attn_init, 1)

old_attn_fwd = """        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # QK-norm over head_dim, fp32, applied BEFORE RoPE; then pre-scale q.
        q = q.reshape(-1, self.head_dim)
        q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by
        k = k.reshape(-1, self.head_dim)
        k = self.qk_norm(k).reshape(-1, self.kv_size)
        q = q.to(v.dtype)
        k = k.to(v.dtype)

        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)

        # Gate reads the layer input hidden states (not the attn output).
        gate, _ = self.output_gate_proj(hidden_states)
        attn_output = torch.sigmoid(gate) * attn_output"""

new_attn_fwd = """        qkvg, _ = self.qkv_gate_proj(hidden_states)
        q, k, v, gate = qkvg.split(
            [self.q_size, self.kv_size, self.kv_size, self.q_size], dim=-1
        )

        # QK-norm over head_dim, fp32, applied BEFORE RoPE (scale_query_by folded into attn.scale).
        q = q.reshape(-1, self.head_dim)
        q = self.qk_norm(q).reshape(-1, self.q_size)
        k = k.reshape(-1, self.head_dim)
        k = self.qk_norm(k).reshape(-1, self.kv_size)
        q = q.to(v.dtype)
        k = k.to(v.dtype)

        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)

        # Gate was computed from hidden_states in the fused qkv_gate_proj.
        attn_output = torch.sigmoid(gate) * attn_output"""
assert mg.count(old_attn_fwd) == 1, "anchor old_attn_fwd"
mg = mg.replace(old_attn_fwd, new_attn_fwd, 1)

old_mapper = """        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }"""

new_mapper = """        orig_to_new_stacked={
            ".self_attn.q_proj": (".self_attn.qkv_gate_proj", 0),
            ".self_attn.k_proj": (".self_attn.qkv_gate_proj", 1),
            ".self_attn.v_proj": (".self_attn.qkv_gate_proj", 2),
            ".self_attn.output_gate_proj": (".self_attn.qkv_gate_proj", 3),
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    packed_modules_mapping = {
        "qkv_gate_proj": ["q_proj", "k_proj", "v_proj", "gate_proj"],
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }"""
assert mg.count(old_mapper) == 1, "anchor old_mapper"
mg = mg.replace(old_mapper, new_mapper, 1)

old_logits = """    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        logits = logits * self.output_multiplier
        if self.final_logit_softcapping is not None:
            cap = self.final_logit_softcapping
            logits = cap * torch.tanh(logits / cap)
        return logits"""

new_logits = """    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        if self.final_logit_softcapping is not None:
            return _mg_scale_softcap_inplace(
                logits, self.output_multiplier, self.final_logit_softcapping
            )
        logits.mul_(self.output_multiplier)
        return logits"""
assert mg.count(old_logits) == 1, "anchor old_logits"
mg = mg.replace(old_logits, new_logits, 1)

mg_path.write_text(mg)
print(f"Patched {mg_path}")

# 4. Patch vllm/model_executor/models/qwen3_dflash.py for K/V-only NVFP4 context proj
df_path = root / "model_executor/models/qwen3_dflash.py"
df = df_path.read_text()

old_qkv_re = """_QKV_PARAM = re.compile(
    r"^layers\\.(\\d+)\\.self_attn\\.qkv_proj\\.(weight|weight_scale|bias)$"
)"""
new_qkv_re = """_QKV_PARAM = re.compile(
    r"^layers\\.(\\d+)\\.self_attn\\.qkv_proj\\.(weight|weight_scale|weight_scale_2|bias)$"
)"""
assert df.count(old_qkv_re) == 1, "anchor old_qkv_re"
df = df.replace(old_qkv_re, new_qkv_re, 1)

old_df_init = """        self._context_kv_proj: ReplicatedLinear | None = None
        if all(_is_mxfp8_linear(getattr(a, "qkv_proj", None)) for a in layers_attn):
            self._context_kv_proj = self._make_mxfp8_context_kv_proj(layers_attn)"""

new_df_init = """        self._context_kv_proj: ReplicatedLinear | None = None
        self._context_kv_projs: nn.ModuleList | None = None
        if all(_is_mxfp8_linear(getattr(a, "qkv_proj", None)) for a in layers_attn):
            self._context_kv_proj = self._make_mxfp8_context_kv_proj(layers_attn)
        elif all(
            getattr(a, "qkv_proj", None) is not None
            and not _reads_raw_weights([a.qkv_proj])
            for a in layers_attn
        ):
            from vllm.model_executor.layers.linear import MergedColumnParallelLinear

            self._context_kv_projs = nn.ModuleList(
                [
                    MergedColumnParallelLinear(
                        a.qkv_proj.input_size,
                        [a.kv_size, a.kv_size],
                        bias=a.qkv_proj.bias is not None,
                        params_dtype=a.qkv_proj.params_dtype,
                        quant_config=a.qkv_proj.quant_config,
                        prefix=a.qkv_proj.prefix,
                        return_bias=False,
                        disable_tp=True,
                    )
                    for a in layers_attn
                ]
            )"""
assert df.count(old_df_init) == 1, "anchor old_df_init"
df = df.replace(old_df_init, new_df_init, 1)

old_df_proj = """        elif self._context_kv_proj is not None:
            all_kv = self._context_kv_proj(normed_context_states).view(
                num_ctx, num_layers, 2, num_kv_heads, head_dim
            )
        else:"""

new_df_proj = """        elif self._context_kv_proj is not None:
            all_kv = self._context_kv_proj(normed_context_states).view(
                num_ctx, num_layers, 2, num_kv_heads, head_dim
            )
        elif self._context_kv_projs is not None:
            layer_kv = [
                proj(normed_context_states).view(num_ctx, 2, num_kv_heads, head_dim)
                for proj in self._context_kv_projs
            ]
            all_kv = torch.stack(layer_kv, dim=1)
        else:"""
assert df.count(old_df_proj) == 1, "anchor old_df_proj"
df = df.replace(old_df_proj, new_df_proj, 1)

old_df_load = """    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        proj = self._context_kv_proj
        if proj is not None:
            weights = self._tee_context_kv(weights)
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if proj is not None:
            loaded |= {
                f"_context_kv_proj.{name}" for name, _ in proj.named_parameters()
            }
        return loaded

    def _tee_context_kv(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, weight in weights:
            mapped = self.hf_to_vllm_mapper._map_name_with_shard(name)
            if mapped is not None and mapped[1] in ("k", "v"):
                match = _QKV_PARAM.match(mapped[0])
                if match is not None:
                    self._load_context_kv(
                        int(match[1]), str(mapped[1]), match[2], weight
                    )
            yield name, weight"""

new_df_load = """    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        proj = self._context_kv_proj
        projs = self._context_kv_projs
        if proj is not None or projs is not None:
            weights = self._tee_context_kv(weights)
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if proj is not None:
            loaded |= {
                f"_context_kv_proj.{name}" for name, _ in proj.named_parameters()
            }
        if projs is not None:
            loaded |= {
                f"_context_kv_projs.{name}" for name, _ in projs.named_parameters()
            }
        return loaded

    def _tee_context_kv(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, weight in weights:
            mapped = self.hf_to_vllm_mapper._map_name_with_shard(name)
            if mapped is not None and mapped[1] in ("k", "v"):
                match = _QKV_PARAM.match(mapped[0])
                if match is not None:
                    layer_idx = int(match[1])
                    shard_id = str(mapped[1])
                    param_name = match[2]
                    if self._context_kv_proj is not None and param_name != "weight_scale_2":
                        self._load_context_kv(layer_idx, shard_id, param_name, weight)
                    elif self._context_kv_projs is not None:
                        kv_proj = self._context_kv_projs[layer_idx]
                        if hasattr(kv_proj, param_name):
                            param = getattr(kv_proj, param_name)
                            idx = 0 if shard_id == "k" else 1
                            param.weight_loader(param, weight, idx)
            yield name, weight"""
assert df.count(old_df_load) == 1, "anchor old_df_load"
df = df.replace(old_df_load, new_df_load, 1)

df_path.write_text(df)
print(f"Patched {df_path}")
