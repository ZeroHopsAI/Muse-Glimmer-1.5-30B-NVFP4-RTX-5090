"""Wire the SM120 native NVFP4 paged causal prefill kernel into vLLM's FlashInfer backend.

Controlled by VLLM_MUSE_NVFP4_NATIVE_PREFILL (set to 2 by default in serve.sh):
  2: 2-pass residual NVFP4 Q * NVFP4 K + FP8->FP16 P*V (default)
  1: 1-pass NVFP4 Q * NVFP4 K + FP8->FP16 P*V (fastest)
  0: stock FlashInfer FA2 BF16 dequantization path
"""

from pathlib import Path

import vllm


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    count = text.count(old)
    assert count == 1, f"Expected 1 anchor in {path}, found {count}: {old[:80]!r}"
    path.write_text(text.replace(old, new, 1))
    print(f"Patched {path}")


backend = Path(vllm.__file__).resolve().parent / "v1/attention/backends/flashinfer.py"

# 1. Import our SM120 native NVFP4 prefill runner alongside _NVFP4_SPLIT_KV_MIN_TOKENS
replace_once(
    backend,
    '_NVFP4_SPLIT_KV_MIN_TOKENS = int(os.environ.get("VLLM_MUSE_NVFP4_SPLIT_KV_MIN_TOKENS", "0"))\n',
    '''_NVFP4_SPLIT_KV_MIN_TOKENS = int(os.environ.get("VLLM_MUSE_NVFP4_SPLIT_KV_MIN_TOKENS", "0"))
from vllm.v1.attention.backends.muse_sm120_nvfp4_prefill import (
    GROUP_SIZE as _SM120_NVFP4_GROUP_SIZE,
    HEAD_DIM as _SM120_NVFP4_HEAD_DIM,
    Sm120Nvfp4PrefillPlan as _Sm120Nvfp4PrefillPlan,
    Sm120Nvfp4PrefillRunner as _Sm120Nvfp4PrefillRunner,
    configured_q_passes as _sm120_nvfp4_q_passes,
)
''',
)

# 2. Extend FIPrefill dataclass with optional sm120_plan & sm120_runner
replace_once(
    backend,
    """@dataclass(slots=True)
class FIPrefill:
    \"\"\"Metadata for the native FlashInfer prefill pathway (non-TRTLLM).\"\"\"

    wrapper: BatchPrefillWithPagedKVCacheWrapper | BatchDCPPrefillWrapper
""",
    """@dataclass(slots=True)
class FIPrefill:
    \"\"\"Metadata for the native FlashInfer prefill pathway (non-TRTLLM).\"\"\"

    wrapper: BatchPrefillWithPagedKVCacheWrapper | BatchDCPPrefillWrapper
    sm120_plan: _Sm120Nvfp4PrefillPlan | None = None
    sm120_runner: _Sm120Nvfp4PrefillRunner | None = None
""",
)

# 3. Initialize lazy runner on FlashInferMetadataBuilder & build plan when eligible
replace_once(
    backend,
    """                attn_metadata.prefill = FIPrefill(wrapper=prefill_wrapper)""",
    """                sm120_plan = None
                sm120_runner = None
                q_passes = _sm120_nvfp4_q_passes()
                if (
                    q_passes > 0
                    and not self.use_dcp
                    and self.nvfp4_fa2
                    and current_platform.is_device_capability_family(120)
                    and self.head_dim == _SM120_NVFP4_HEAD_DIM
                    and self.num_qo_heads == self.num_kv_heads * _SM120_NVFP4_GROUP_SIZE
                    and self.window_left == -1
                    and self.logits_soft_cap is None
                    and attn_metadata.causal is True
                    and self.q_data_type_prefill == torch.bfloat16
                    and not self.has_sinks
                ):
                    sm120_runner = getattr(self, "_sm120_nvfp4_runner", None)
                    if sm120_runner is None:
                        sm_count = torch.cuda.get_device_properties(self.device).multi_processor_count
                        sm120_runner = _Sm120Nvfp4PrefillRunner(self.device, sm_count=sm_count)
                        self._sm120_nvfp4_runner = sm120_runner
                    is_hnd = get_flashinfer_layout_string(self.kv_cache_layout) == "HND"
                    sm120_plan = sm120_runner.plan(
                        qo_indptr_cpu=qo_indptr_prefill_cpu,
                        kv_indptr_cpu=paged_kv_indptr_prefill_cpu,
                        kv_indices_gpu=paged_kv_indices,
                        kv_last_page_len_cpu=paged_kv_last_page_len_prefill_cpu,
                        kv_lens_cpu=kv_lens_prefill_cpu,
                        num_kv_heads=self.num_kv_heads,
                        page_size=self.page_size,
                        q_passes=q_passes,
                        is_hnd=is_hnd,
                    )
                attn_metadata.prefill = FIPrefill(
                    wrapper=prefill_wrapper,
                    sm120_plan=sm120_plan,
                    sm120_runner=sm120_runner,
                )""",
)

# 4. Dispatch to our SM120 native NVFP4 kernel inside forward() when eligible
replace_once(
    backend,
    """                    else:
                        prefill_wrapper.run(
                            prefill_query,
                            kv_cache_for_fi,
                            q_scale=self.get_q_scale(layer, prefill_query.dtype),
                            k_scale=layer._k_scale_float,
                            v_scale=layer._v_scale_float,
                            out=out_prefill,
                            kv_cache_sf=kv_cache_sf,
                        )""",
    """                    elif (
                        attn_metadata.prefill.sm120_plan is not None
                        and attn_metadata.prefill.sm120_runner is not None
                        and kv_cache_sf is not None
                        and not needs_fp8_out_prefill
                        and prefill_query.dtype == torch.bfloat16
                        and out_prefill.dtype == torch.bfloat16
                        and layer._k_scale_float == 1.0
                        and layer._v_scale_float == 1.0
                    ):
                        attn_metadata.prefill.sm120_runner.run(
                            attn_metadata.prefill.sm120_plan,
                            prefill_query,
                            kv_cache_for_fi[0],
                            kv_cache_for_fi[1],
                            kv_cache_sf[0],
                            kv_cache_sf[1],
                            out_prefill,
                            sm_scale=self.scale,
                        )
                    else:
                        prefill_wrapper.run(
                            prefill_query,
                            kv_cache_for_fi,
                            q_scale=self.get_q_scale(layer, prefill_query.dtype),
                            k_scale=layer._k_scale_float,
                            v_scale=layer._v_scale_float,
                            out=out_prefill,
                            kv_cache_sf=kv_cache_sf,
                        )""",
)
