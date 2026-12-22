# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt vLLM PR #75863 dispatch to opt-in BF16 Muse sliding-window layers only.

The accompanying kernel is unchanged from upstream commit e95e1ea2061b.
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
    "    def _descale(\n",
    '''        self._muse_split_swa = (
            os.environ.get("VLLM_MUSE_SPLIT_SWA") == "1"
            and self.vllm_flash_attn_version == 2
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
backend.write_text(text)
