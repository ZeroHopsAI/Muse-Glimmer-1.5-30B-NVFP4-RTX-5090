"""Allow power-of-two block_size scaling when unifying padded KV cache pages.

On Muse Glimmer 1.5 with `nvfp4_swa_fp8` and the 8-KV-head DFlash-2 drafter:
- DFlash-2 SWA FP8 (8 KV heads, block_size=64) sets max_page_size = 131,072 B.
- Target global NVFP4 (2 KV heads, block_size=64) has unpadded_page_size = 18,432 B
  (9/16 bytes/element due to FP4 data + FP8 block scale).
- Because 131,072 % 18,432 != 0, upstream unify_kv_cache_spec_page_size() falls back
  to padding each 64-token global block to 131,072 B (85.9% waste).
- Scaling block_size by the largest power-of-two divisor of max_page_size that fits
  (ratio=4 -> block_size=256, 73,728 B inside 131,072 B) keeps LBNHC kernel-block
  splitting exact (131,072 % 4 == 0) and scheduler LCM unchanged (256), while 4x-ing
  global KV cache capacity to >1M tokens on a single 32 GB RTX 5090.
"""
from pathlib import Path

import vllm

path = Path(vllm.__file__).resolve().parent / "v1/core/kv_cache_planning.py"
text = path.read_text()

old = """            else:
                new_spec = replace(layer_spec, page_size_padded=max_page_size)"""

new = """            else:
                max_ratio = max_page_size // unpadded_page_size
                ratio = 1
                while ratio * 2 <= max_ratio and max_page_size % (ratio * 2) == 0:
                    ratio *= 2
                if ratio > 1:
                    new_spec = replace(
                        layer_spec,
                        block_size=layer_spec.block_size * ratio,
                        page_size_padded=max_page_size,
                    )
                else:
                    new_spec = replace(layer_spec, page_size_padded=max_page_size)"""

count = text.count(old)
if count != 1:
    raise SystemExit(f"Expected 1 patch anchor in {path}, found {count}")

path.write_text(text.replace(old, new, 1))
print(f"Patched {path}")
