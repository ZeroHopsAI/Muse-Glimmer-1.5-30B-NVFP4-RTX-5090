# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Add Muse BF16 SWA split-KV and tree dispatch to FlashAttention.

Adapted from vLLM PRs #75863, #78331 and #71940.
"""
from pathlib import Path

import vllm

backend = Path(vllm.__file__).resolve().parent / "v1/attention/backends/flash_attn.py"
text = backend.read_text()


def insert_before(text, anchor, addition):
    assert text.count(anchor) == 1, f"Expected one anchor in {backend}: {anchor!r}"
    return text.replace(anchor, addition + anchor, 1)


text = insert_before(text, "from dataclasses import dataclass\n", "import os\n")
text = insert_before(
    text,
    "    supports_kv_cache_update_bypass: bool = True\n",
    "    supports_spec_tree_verify: ClassVar[bool] = True\n",
)
text = insert_before(
    text,
    "    # For GQA DCP\n",
    """    spec_tree_parents: torch.Tensor | None = None
    spec_tree_depths: torch.Tensor | None = None
    spec_tree_anc_masks: torch.Tensor | None = None

""",
)
text = insert_before(
    text,
    "        if self.use_doc_segments and (\n",
    """        if self.use_doc_segments and common_attn_metadata.spec_tree_anc_masks is not None:
            raise NotImplementedError("FlashAttention tree verification cannot segment documents.")
""",
)
text = insert_before(
    text,
    "        # Compute mm_prefix range tensor if the batch contains\n",
    """        attn_metadata.spec_tree_parents = common_attn_metadata.spec_tree_parents
        attn_metadata.spec_tree_depths = common_attn_metadata.spec_tree_depths
        attn_metadata.spec_tree_anc_masks = common_attn_metadata.spec_tree_anc_masks

""",
)
text = insert_before(
    text,
    "    def _descale(\n",
    '''        self._muse_split_swa_supported = (
            self.vllm_flash_attn_version == 2
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and self.dcp_world_size == 1
            and self.attn_type == AttentionType.DECODER
            and self.head_size == 128
            and self.num_heads == 32
            and self.num_kv_heads in (2, 8)
            and self.alibi_slopes is None
            and not self.logits_soft_cap
            and self.sinks is None
            and not is_quantized_kv_cache(self.kv_cache_dtype)
        )
        self._muse_split_swa = (
            self._muse_split_swa_supported and os.environ.get("VLLM_MUSE_SPLIT_SWA") == "1"
        )

''',
)
text = insert_before(
    text,
    "            _FA4_DENSE_ATTENTION_KERNEL(\n                q=query[:num_actual_tokens],",
    '''            if (
                self._muse_split_swa
                and 1 <= max_seqlen_q <= 16
                and mm_mask_mod is None
                and rswa_mask_mod_fn is None
                and dynamic_causal is None
                and isinstance(causal, bool)
                and sliding_window_size is not None
                and sliding_window_size[0] >= 0
                and sliding_window_size[1] == (0 if causal else sliding_window_size[0])
                and query.dtype == key_cache.dtype == value_cache.dtype == torch.bfloat16
                and query.stride(-1) == output.stride(-1) == key_cache.stride(-1) == 1
                and key_cache.stride() == value_cache.stride()
                and key_cache.shape[1] in (64, 256)
                and block_table.stride(-1) == 1
            ):
                from vllm.v1.attention.ops.sm120_swa_splitkv import (
                    sm120_swa_gqa_splitkv_attention,
                )

                sm120_swa_gqa_splitkv_attention(
                    q=query[:num_actual_tokens],
                    k_cache=key_cache,
                    v_cache=value_cache,
                    out=output[:num_actual_tokens],
                    cu_seqlens_q=cu_seqlens_q,
                    seqused_k=seqused_k,
                    block_table=block_table,
                    max_seqlen_q=max_seqlen_q,
                    softmax_scale=self.scale,
                    window_left=sliding_window_size[0],
                    causal=causal,
                    batch_invariant=self.batch_invariant_enabled or envs.VLLM_BATCH_INVARIANT,
                )
                return output

''',
)
text = insert_before(
    text,
    "        # Handle encoder attention differently - no KV cache needed\n",
    '''        if attn_metadata.spec_tree_anc_masks is not None:
            return self._forward_spec_tree(query, kv_cache, output, attn_metadata)

''',
)
text = insert_before(
    text,
    "    def forward(\n        self,\n        layer: torch.nn.Module,",
    '''    def _forward_spec_tree(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
        metadata: FlashAttentionMetadata,
    ) -> torch.Tensor:
        masks = metadata.spec_tree_anc_masks
        depths = metadata.spec_tree_depths
        parents = metadata.spec_tree_parents
        if (
            not self._muse_split_swa_supported
            or metadata.causal is not True
            or metadata.mm_prefix_query_range_tensor is not None
            or metadata.rswa_prefix_lens is not None
            or self.sliding_window is None
            or self.sliding_window[0] < 0
            or self.sliding_window[1] != 0
            or query.dtype != torch.bfloat16
            or kv_cache.dtype != torch.bfloat16
            or not query.stride(-1) == output.stride(-1) == kv_cache.stride(-1) == 1
            or metadata.block_table.stride(-1) != 1
            or masks is None
            or parents is None
            or depths is None
            or not masks.shape == parents.shape == depths.shape
            or masks.shape[1] > 16
        ):
            raise NotImplementedError(
                "FlashAttention tree verification requires causal SM12x BF16 SWA."
            )

        # The packed cache holds K and V in the last dimension, not as pages.
        k, v = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        n = metadata.num_actual_tokens
        q, out = query[:n], output[:n]
        width = metadata.max_query_len
        if 1 <= width <= 16:
            from vllm.v1.attention.ops.sm120_swa_splitkv import (
                sm120_swa_gqa_splitkv_attention,
            )

            sm120_swa_gqa_splitkv_attention(
                q=q,
                k_cache=k,
                v_cache=v,
                out=out,
                cu_seqlens_q=metadata.query_start_loc,
                seqused_k=metadata.seq_lens,
                block_table=metadata.block_table,
                max_seqlen_q=width,
                softmax_scale=self.scale,
                window_left=self.sliding_window[0],
                batch_invariant=self.batch_invariant_enabled or envs.VLLM_BATCH_INVARIANT,
                spec_tree_anc_masks=masks,
                spec_tree_depths=depths,
            )
        else:
            # A prefill can exceed tree width in the same step as tree verification.
            from vllm.v1.attention.ops.triton_unified_attention import unified_attention

            unified_attention(
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=metadata.query_start_loc,
                max_seqlen_q=width,
                seqused_k=metadata.seq_lens,
                max_seqlen_k=metadata.max_seq_len,
                softmax_scale=self.scale,
                causal=True,
                window_size=self.sliding_window,
                block_table=metadata.block_table,
                softcap=0.0,
                q_descale=None,
                k_descale=None,
                v_descale=None,
                spec_tree_parents=parents,
                spec_tree_depths=depths,
                spec_tree_anc_masks=masks,
            )
        return output

''',
)
backend.write_text(text)
