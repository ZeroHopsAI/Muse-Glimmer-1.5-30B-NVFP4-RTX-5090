"""Let NVFP4 paged prefill split the KV range when a short tail attends deep context.

FlashInfer 0.7.7 turns split-KV off for every NVFP4 cache on SM120/121 as an
empirical workaround. Without it a prefill step launches one block per 128
query rows and each block walks the whole context, so a 36-token follow-up at
262K tokens costs 16.5 ms per global layer instead of 0.8 ms.

VLLM_MUSE_NVFP4_SPLIT_KV_MIN_TOKENS=N lifts that workaround and asks for a
split only when a request in the step holds at least N KV tokens. 0 keeps
the stock plan everywhere.
"""
from pathlib import Path

import flashinfer
import vllm

ENV = "VLLM_MUSE_NVFP4_SPLIT_KV_MIN_TOKENS"


def replace_once(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, f"Expected 1 anchor in {path}, found {text.count(old)}"
    path.write_text(text.replace(old, new, 1))
    print(f"Patched {path}")


replace_once(
    Path(flashinfer.__file__).resolve().parent / "prefill.py",
    """    if not _is_nvfp4_kv_dtype(kv_data_type):
        return False
    return get_compute_capability(device) in _NVFP4_SPLIT_KV_BROKEN_ARCHS
""",
    f"""    if not _is_nvfp4_kv_dtype(kv_data_type) or int(os.environ.get("{ENV}", "0")) > 0:
        return False
    return get_compute_capability(device) in _NVFP4_SPLIT_KV_BROKEN_ARCHS
""",
)

backend = Path(vllm.__file__).resolve().parent / "v1/attention/backends/flashinfer.py"
replace_once(
    backend,
    "import inspect\n",
    f"""import inspect
import os

_NVFP4_SPLIT_KV_MIN_TOKENS = int(os.environ.get("{ENV}", "0"))
""",
)
plan_tail = """                        causal=attn_metadata.causal,
                        sm_scale=self.sm_scale,
                        window_left=self.window_left,
                        logits_soft_cap=self.logits_soft_cap,
                        q_data_type=self.q_data_type_prefill,
                        kv_data_type=self.kv_cache_dtype,
                        o_data_type=o_dtype,
                        fixed_split_size=self.prefill_fixed_split_size,
"""
replace_once(
    backend,
    plan_tail + "                        disable_split_kv=self.disable_split_kv,\n",
    plan_tail
    + """                        disable_split_kv=self.disable_split_kv
                        or (
                            self.nvfp4_fa2
                            and not 0
                            < _NVFP4_SPLIT_KV_MIN_TOKENS
                            <= int(kv_lens_prefill_cpu.max())
                        ),
""",
)
