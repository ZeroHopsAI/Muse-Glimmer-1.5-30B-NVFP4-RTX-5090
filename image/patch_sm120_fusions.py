"""Wire SM120 bit-faithful target fusions into vllm/model_executor/models/muse_glimmer.py.

Runs after patch_muse_fusions.py and patch_muse_glp.py:
1. Fused weightless QK-norm + NeoX RoPE + BF16 paged KV cache insert for SWA
   layers (BLNHC layout, skipping reshape_and_cache_flash) and fused weightless
   QK-norm for Global NoPE layers.
2. Fused sandwich GemmaRMSNorm + residual add (+ fused NVFP4 activation
   quantization into 128x4 swizzled scales before W4A4 gate_up_proj), cleanly
   falling back when GLP steering is active or shapes/dtypes do not match.
"""

from pathlib import Path

import vllm

MARKER = "# [muse-sm120-fusions]"

root = Path(vllm.__file__).resolve().parent
mg_path = root / "model_executor/models/muse_glimmer.py"
mg = mg_path.read_text()

if MARKER not in mg:
    old_imports = "from vllm.utils.torch_utils import async_tensor_h2d"
    new_imports = f"""{MARKER}
import os

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.model_executor.models import muse_sm120_fusions as _muse_sm120_fusions
from vllm.utils.torch_utils import _encode_layer_name, async_tensor_h2d"""
    assert mg.count(old_imports) == 1, f"anchor old_imports count={mg.count(old_imports)}"
    mg = mg.replace(old_imports, new_imports, 1)

    old_attn_end = """            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )"""
    new_attn_end = """            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )
        self._qk_eps = float(config.rms_norm_eps)
        self._sm120_fusions_ok = (
            _muse_sm120_fusions.sm120_fusions_available()
            and self.head_dim == 128
            and self.o_proj.params_dtype == torch.bfloat16
        )
        self._fuse_swa_qknorm_rope_kv = (
            self._sm120_fusions_ok
            and os.environ.get("VLLM_KV_CACHE_LAYOUT", "") == "BLNHC"
            and self.rotary_emb is not None
            and getattr(self.rotary_emb, "is_neox_style", False)
            and self.rotary_emb.cos_sin_cache.dtype == torch.bfloat16
            and self.attn.attn_backend.get_name() == "FLASH_ATTN"
            and self.attn.kv_cache_dtype in ("auto", "bfloat16")
            and self.attn.impl.dcp_world_size == 1
            and self.attn.kv_sharing_target_layer_name is None
        )
        self._fuse_nope_qknorm = self._sm120_fusions_ok and self.rotary_emb is None"""
    assert mg.count(old_attn_end) == 1, f"anchor old_attn_end count={mg.count(old_attn_end)}"
    mg = mg.replace(old_attn_end, new_attn_end, 1)

    old_attn_fwd = """        qkvg, _ = self.qkv_gate_proj(hidden_states)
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

        attn_output = self.attn(q, k, v)"""

    new_attn_fwd = """        qkvg, _ = self.qkv_gate_proj(hidden_states)
        gate = qkvg[:, self.q_size + 2 * self.kv_size :]
        if self._fuse_swa_qknorm_rope_kv:
            assert self.rotary_emb is not None
            q = torch.ops.vllm.muse_qknorm_rope_kv_insert(
                qkvg,
                positions,
                self.rotary_emb.cos_sin_cache,
                self._qk_eps,
                self.num_heads,
                self.num_kv_heads,
                _encode_layer_name(self.attn.layer_name),
            )
            attn_output = self.attn(q, None, None)
        elif self._fuse_nope_qknorm:
            q, k = torch.ops.vllm.muse_qknorm_nope(
                qkvg,
                self._qk_eps,
                self.num_heads,
                self.num_kv_heads,
            )
            v = qkvg[:, self.q_size + self.kv_size : self.q_size + 2 * self.kv_size]
            attn_output = self.attn(q, k, v)
        else:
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

            attn_output = self.attn(q, k, v)"""
    assert mg.count(old_attn_fwd) == 1, f"anchor old_attn_fwd count={mg.count(old_attn_fwd)}"
    mg = mg.replace(old_attn_fwd, new_attn_fwd, 1)

    old_decoder_end = """        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, residual"""

    new_decoder_end = """        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, residual

    def forward_fused_body(
        self,
        positions: torch.Tensor,
        normed_hidden_states: torch.Tensor,
        residual: torch.Tensor,
        next_input_layernorm: GemmaRMSNorm | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out = self.self_attn(
            positions=positions, hidden_states=normed_hidden_states
        )
        gate_up = self.mlp.gate_up_proj
        in_scale_inv = getattr(gate_up, "input_global_scale_inv", None)
        if (
            get_input_quant_key(gate_up) == kNvfp4Dynamic
            and in_scale_inv is not None
            and gate_up.input_size_per_partition == 6656
        ):
            fp4_data, sf_out, residual = torch.ops.vllm.muse_sandwich_gemma_rmsnorm_fp4(
                attn_out,
                residual,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                in_scale_inv,
                float(self.post_attention_layernorm.variance_epsilon),
                float(self.pre_feedforward_layernorm.variance_epsilon),
            )
            mlp_in: torch.Tensor | QuantizedActivation = QuantizedActivation(
                fp4_data, sf_out, attn_out.dtype, attn_out.shape, kNvfp4Dynamic
            )
        else:
            mlp_in, residual = torch.ops.vllm.muse_sandwich_gemma_rmsnorm(
                attn_out,
                residual,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                float(self.post_attention_layernorm.variance_epsilon),
                float(self.pre_feedforward_layernorm.variance_epsilon),
            )
        mlp_out = self.mlp(mlp_in)
        if next_input_layernorm is not None:
            next_normed, residual = torch.ops.vllm.muse_sandwich_gemma_rmsnorm(
                mlp_out,
                residual,
                self.post_feedforward_layernorm.weight,
                next_input_layernorm.weight,
                float(self.post_feedforward_layernorm.variance_epsilon),
                float(next_input_layernorm.variance_epsilon),
            )
            return residual, next_normed
        mlp_out = self.post_feedforward_layernorm(mlp_out)
        residual = residual + mlp_out
        return residual, residual"""
    assert mg.count(old_decoder_end) == 1, f"anchor old_decoder_end count={mg.count(old_decoder_end)}"
    mg = mg.replace(old_decoder_end, new_decoder_end, 1)

    old_model_loop = """        _glp_alpha = (
            self._glp_token_alpha[: hidden_states.shape[0]].unsqueeze(-1)
            if self._glp_active
            else None
        )
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(positions, hidden_states, residual)
            if self._glp_active:
                _glp_dirs = self._glp_steer[layer_idx]
                _glp_h = hidden_states.float()
                _glp_coeff = torch.matmul(_glp_h, _glp_dirs.transpose(0, 1))
                _glp_proj = torch.matmul(
                    (_glp_coeff * self._glp_dir_scales) * _glp_alpha, _glp_dirs
                )
                hidden_states = (_glp_h - _glp_proj).to(hidden_states.dtype)
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, None
            )"""

    new_model_loop = """        _glp_alpha = (
            self._glp_token_alpha[: hidden_states.shape[0]].unsqueeze(-1)
            if self._glp_active
            else None
        )
        use_fused_sandwich = (
            not self._glp_active
            and _muse_sm120_fusions.sm120_fusions_available()
            and self.config.hidden_size == 6656
            and self.end_layer > self.start_layer
            and hidden_states.dtype == torch.bfloat16
        )
        if use_fused_sandwich:
            residual = hidden_states
            normed = self.layers[self.start_layer].input_layernorm(hidden_states)
            for layer_idx in range(self.start_layer, self.end_layer):
                layer = self.layers[layer_idx]
                next_ln = (
                    self.layers[layer_idx + 1].input_layernorm
                    if layer_idx + 1 < self.end_layer
                    else None
                )
                hidden_states, normed = layer.forward_fused_body(
                    positions, normed, residual, next_ln
                )
                residual = hidden_states
                self._maybe_add_hidden_state(
                    aux_hidden_states, layer_idx + 1, hidden_states, None
                )
        else:
            for layer_idx, layer in enumerate(
                islice(self.layers, self.start_layer, self.end_layer),
                start=self.start_layer,
            ):
                hidden_states, residual = layer(positions, hidden_states, residual)
                if self._glp_active:
                    _glp_dirs = self._glp_steer[layer_idx]
                    _glp_h = hidden_states.float()
                    _glp_coeff = torch.matmul(_glp_h, _glp_dirs.transpose(0, 1))
                    _glp_proj = torch.matmul(
                        (_glp_coeff * self._glp_dir_scales) * _glp_alpha, _glp_dirs
                    )
                    hidden_states = (_glp_h - _glp_proj).to(hidden_states.dtype)
                self._maybe_add_hidden_state(
                    aux_hidden_states, layer_idx + 1, hidden_states, None
                )"""
    assert mg.count(old_model_loop) == 1, f"anchor old_model_loop count={mg.count(old_model_loop)}"
    mg = mg.replace(old_model_loop, new_model_loop, 1)

    mg_path.write_text(mg)
    print(f"Patched {mg_path} with SM120 fusions")
