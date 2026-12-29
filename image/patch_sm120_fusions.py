"""Use recipe CUDA kernels at the upstream Muse Glimmer fusion boundaries.

Preserve weightless QK-norm + RoPE + BF16 KV insert and the 6656-wide sandwich
norm + NVFP4 gate/up activation quantizer. Fuse rank-one GLP into the post-MLP
sandwich. The upstream MLP still handles SiLU + NVFP4 quantization at down_proj.
"""

from pathlib import Path
from textwrap import indent

import vllm

path = Path(vllm.__file__).resolve().parent / "models/muse_glimmer/common/model.py"
source = path.read_text()


def replace_once(old: str, new: str) -> None:
    global source
    count = source.count(old)
    assert count == 1, f"Expected 1 anchor in {path}, found {count}: {old[:80]!r}"
    source = source.replace(old, new, 1)


marker = "# [muse-sm120-fusions]"
if marker not in source:
    replace_once("import math\n", "import math\nimport os\n")
    replace_once(
        "from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm",
        """from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm""",
    )
    replace_once(
        "from vllm.model_executor.layers.quantization import QuantizationConfig",
        """from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic""",
    )
    replace_once(
        "from vllm.models.muse_glimmer.common.kernels import (",
        f"""{marker}
from vllm.models.muse_glimmer.common import muse_sm120_fusions as _muse_sm120_fusions
from vllm.models.muse_glimmer.common.kernels import (""",
    )
    replace_once(
        "from vllm.utils.torch_utils import async_tensor_h2d",
        "from vllm.utils.torch_utils import _encode_layer_name, async_tensor_h2d",
    )

    replace_once(
        "        is_sliding = config.layer_types[self.layer_idx]",
        """        self._use_sm120_qk = (
            _muse_sm120_fusions.sm120_fusions_available()
            and self.head_dim == 128
            and self.o_proj.params_dtype == torch.bfloat16
        )
        if self._use_sm120_qk:
            # The recipe CUDA QK kernels leave query scaling to attention.
            self.scaling *= self.scale_query_by
            self.scale_query_by = 1.0

        is_sliding = config.layer_types[self.layer_idx]""",
    )
    attn_end = """            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )"""
    replace_once(
        attn_end,
        attn_end + """
        self._fuse_swa_qknorm_rope_kv = (
            self._use_sm120_qk
            and is_sliding
            and self.use_fused_qk
            and os.environ.get("VLLM_KV_CACHE_LAYOUT", "") == "BLNHC"
            and self.rotary_emb is not None
            and self.rotary_emb.is_neox_style
            and self.rotary_emb.cos_sin_cache.dtype == torch.bfloat16
            and self.rotary_emb.cos_sin_cache.is_contiguous()
            and self.attn.attn_backend.get_name() == "FLASH_ATTN"
            and self.attn.kv_cache_dtype in ("auto", "bfloat16")
            and self.attn.impl.dcp_world_size == 1
            and self.attn.kv_sharing_target_layer_name is None
        )""",
    )
    replace_once(
        """        qkv, _ = self.qkv_proj(hidden_states)
        gate = None""",
        """        packed_qkv, _ = self.qkv_proj(hidden_states)
        qkv = packed_qkv
        gate = None""",
    )
    replace_once(
        """        x = maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
        x, _ = self.down_proj(x)""",
        """        x = maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
        del gate_up
        x, _ = self.down_proj(x)""",
    )
    old_qk = """        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.use_fused_qk and qkv.dtype == torch.bfloat16 and positions.ndim == 1:
            q, k = fused_weightless_qk_norm_rope(
                qkv,
                positions,
                self.rotary_emb.cos_sin_cache if self.rotary_emb is not None else None,
                self.num_heads,
                self.num_kv_heads,
                self.qk_norm.variance_epsilon,
                self.scale_query_by,
            )
        else:
            # QK-norm over head_dim, fp32, applied BEFORE RoPE; then pre-scale q.
            q = q.reshape(-1, self.head_dim)
            q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by
            k = k.reshape(-1, self.head_dim)
            k = self.qk_norm(k).reshape(-1, self.kv_size)
            q = q.to(v.dtype)
            k = k.to(v.dtype)

            if self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)"""
    replace_once(
        old_qk,
        """        if (
            self._fuse_swa_qknorm_rope_kv
            and qkv.dtype == torch.bfloat16
            and positions.ndim == 1
        ):
            q = torch.ops.vllm.muse_qknorm_rope_kv_insert(
                packed_qkv,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.qk_norm.variance_epsilon,
                self.num_heads,
                self.num_kv_heads,
                _encode_layer_name(self.attn.layer_name),
            )
            attn_output = self.attn(q, None, None)
            del q
        elif (
            self._use_sm120_qk and self.rotary_emb is None and qkv.dtype == torch.bfloat16
        ):
            q, k = torch.ops.vllm.muse_qknorm_nope(
                packed_qkv,
                self.qk_norm.variance_epsilon,
                self.num_heads,
                self.num_kv_heads,
            )
            v = qkv[:, self.q_size + self.kv_size :]
            attn_output = self.attn(q, k, v)
            del q, k, v
        else:
""" + indent(old_qk + "\n        del q, k, v", "    "),
    )

    replace_once(
        """            attn_output = apply_packed_gate(attn_output, gate)

        output, _ = self.o_proj(attn_output)""",
        """            attn_output = apply_packed_gate(attn_output, gate)

        del packed_qkv, qkv, gate
        output, _ = self.o_proj(attn_output)""",
    )
    replace_once(
        "        x = self.self_attn(positions=positions, hidden_states=normalized_input)",
        """        x = self.self_attn(positions=positions, hidden_states=normalized_input)
        del normalized_input""",
    )

    replace_once(
        "        # Sandwich norms with baked +1 offset.",
        """        self._use_sm120_sandwich = (
            config.hidden_size == 6656 and _muse_sm120_fusions.sm120_fusions_available()
        )
        # Sandwich norms with baked +1 offset.""",
    )
    replace_once(
        "        next_input_norm: GemmaRMSNorm | None = None,",
        """        next_input_norm: GemmaRMSNorm | None = None,
        glp: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,""",
    )
    replace_once(
        """        if fuse:
            x, residual = fused_sandwich_norm(""",
        """        use_sm120 = (
            self._use_sm120_sandwich
            and x.ndim == 2
            and x.shape[-1] == 6656
            and x.shape == residual.shape
            and x.dtype == residual.dtype == torch.bfloat16
            and post.weight.dtype == pre.weight.dtype == torch.bfloat16
        )
        sandwich = (
            torch.ops.vllm.muse_sandwich_gemma_rmsnorm if use_sm120 else fused_sandwich_norm
        )
        gate_up = self.mlp.gate_up_proj
        in_scale_inv = getattr(gate_up, "input_global_scale_inv", None)
        if (
            use_sm120
            and get_input_quant_key(gate_up) == kNvfp4Dynamic
            and in_scale_inv is not None
            and gate_up.input_size_per_partition == 6656
        ):
            fp4, scales, residual = torch.ops.vllm.muse_sandwich_gemma_rmsnorm_fp4(
                x,
                residual,
                post.weight,
                pre.weight,
                in_scale_inv,
                post.variance_epsilon,
                pre.variance_epsilon,
            )
            x = QuantizedActivation(fp4, scales, x.dtype, x.shape, kNvfp4Dynamic)
            del fp4, scales
        elif fuse and (glp is None or use_sm120):
            x, residual = sandwich(""",
    )
    replace_once(
        """        if next_input_norm is not None:
            normalized, hidden_states = fused_sandwich_norm(""",
        """        if glp is None and next_input_norm is not None:
            normalized, hidden_states = sandwich(""",
    )
    replace_once(
        "        return residual + post(x), residual",
        """        if (
            use_sm120
            and x.shape == residual.shape
            and x.dtype == post.weight.dtype == torch.bfloat16
            and (next_input_norm is None or next_input_norm.weight.dtype == torch.bfloat16)
            and (glp is None or glp[0].shape[0] == 1)
        ):
            glp_args = () if glp is None else (glp[0][0], glp[1], glp[2])
            normalized, hidden_states = torch.ops.vllm.muse_sandwich_gemma_rmsnorm(
                x,
                residual,
                post.weight,
                next_input_norm.weight if next_input_norm is not None else None,
                post.variance_epsilon,
                next_input_norm.variance_epsilon if next_input_norm is not None else 0.0,
                *glp_args,
            )
            return hidden_states, normalized if next_input_norm is not None else residual

        hidden_states = residual + post(x)
        if glp is not None:
            hidden_states = _muse_sm120_fusions.apply_glp(hidden_states, *glp)
        if next_input_norm is not None:
            residual = next_input_norm(hidden_states)
        return hidden_states, residual""",
    )

    path.write_text(source)
    print(f"Patched {path} with SM120 fusions")
