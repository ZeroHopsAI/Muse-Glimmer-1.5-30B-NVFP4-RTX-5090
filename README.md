<p align="center">
  <img src="assets/banner.jpeg" alt="Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090" width="100%">
</p>

# Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090

Serve [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
with its [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on one 32 GB RTX 5090 with the full **1,048,576-token (1M) context**, Meta's QAT-trained
**NVFP4 global + BF16 SWA/drafter KV cache**, probabilistic/block DFlash-2 speculative
decoding, reasoning, tool calling, structured outputs, and image vision.

The checkpoints run as published (Meta's ModelOpt NVFP4/W4A16/MXFP8 package,
nothing requantized). It builds a minimal, bit-faithful patch layer on top of the pinned
`vllm/vllm-openai` nightly image (`v0.36.0rc1`, CUDA 13.2, FlashInfer 0.7.7):

- [pr75696_muse_glimmer_1_5.patch](image/pr75696_muse_glimmer_1_5.patch) — upstream [vLLM PR #75696](https://github.com/vllm-project/vllm/pull/75696) for Muse Glimmer 1.5 support.
- [patch_muse_fusions.py](image/patch_muse_fusions.py) — fuses `qkv_proj` + `output_gate_proj` → `qkv_gate_proj` (verified identical `weight_scale_2` across all 52 layers), folds `qk_scale_factor` (`3.87`) into attention scale, replaces out-of-place logit scaling + softcap with a single in-place Triton pass, and adds K/V-only NVFP4 context projections for DFlash-2 (cutting 2/3 wasted Q reads per step and prefill chunk).
- [patch_xqa_splits.py](image/patch_xqa_splits.py) — fixes FlashInfer SM120 speculative XQA over-partitioning (`85` splits / `1,360` CTAs → `21` splits at `C=1` and `5` at `C=4`).
- [patch_muse_api.py](image/patch_muse_api.py) — fixes Anthropic `thinking.budget_tokens` (HTTP 400), `usage.reasoning_tokens` (was always `0`), `response_format: json_schema` enforcement after reasoning, and the `/v1/messages` inline-system prefix-cache probe (strips HF `{% generation %}` tags during probing so inline reminders stay inline instead of busting the prefix cache).
- [patch_nvfp4_kv_page.py](image/patch_nvfp4_kv_page.py) — fallback page-size fix if `KV_CACHE_LAYOUT=LBNHC` is explicitly requested (default `BLNHC` packs mixed KV groups with zero page padding waste and 64-token prefix-cache alignment, expanding the GPU KV pool to **1.88M tokens**).

| | Default configuration (recipe v2) |
| --- | --- |
| Engine | vLLM `v0.36.0rc1` nightly (`bbeefbde4d`) + [PR #75696](https://github.com/vllm-project/vllm/pull/75696) + SM120 XQA, fusion & API patches, FlashAttention + FlashInfer `0.7.7` XQA |
| Checkpoints | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17.43 GB) + `-assistant` DFlash-2 drafter (1.87 GB) |
| Context & KV cache | **1,048,576** max context, **1,876,428** GPU KV tokens (`1.79×` 1M, `10.24 GiB`), `BLNHC` layout, **NVFP4** on 13 global layers + **BF16** on 39 SWA-2048 & 5 DFlash-2 layers (matches Meta's QAT recipe), 64-token prefix-cache granularity |
| Single-stream decode (`C=1`, `T=1.0`) | **161 tok/s** prose, **341–376 tok/s** reasoning (up to **433 tok/s**), **256–296 tok/s** code (`14.1–14.6 ms/step`, probabilistic/block DFlash-2 `num_spec_tokens=15`) |
| Single-stream decode (`C=1`, `T=0`) | **169 tok/s** prose, **387 tok/s** reasoning, **220–240 tok/s** code (`14.06 ms/step` prose) |
| Cold prefill | **11.6K tok/s** at 1K (`0.11 s`), **11.3K tok/s** at 7K (`0.65 s`), **9.5K tok/s** at 32K (`3.78 s`), **5.9K tok/s** at 149K (`25.4 s`), **3.5K tok/s** at 346K (`98.0 s`) |
| Concurrency | 4 scheduler slots; **818–878 tok/s** aggregate decode (**246 tok/s** per stream at `C=4`, `17.4 ms/step`) |
| Features | Reasoning (`reasoning_effort`, `thinking.budget_tokens`, `usage.reasoning_tokens`), OpenAI tool calls, `response_format: json_schema`, `/v1/messages` inline-system prefix caching, image vision (up to 4 images/prompt), per-request metrics |
| Warm start & VRAM | ~25 s worker / ~38 s total warm-cache start (~4 min first run for AOT compile + FlashInfer XQA JIT); **30,792 / 32,607 MiB** peak VRAM |

## Requirements

- One dedicated 32 GB NVIDIA Blackwell GPU (RTX 5090, SM120; tested on driver `595.112.07`, CUDA 13.2). `serve.sh` waits for `30,000 MiB` free VRAM.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus`).
- About 20 GB of disk for the model + drafter weights and 25 GB for the Docker image and compile cache.

## Quick start

```bash
./install.sh          # pull pinned vLLM image, download + verify weights, build patched image
./start.sh            # serve on 127.0.0.1:8032 in the background
curl http://127.0.0.1:8032/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer-1.5-30b-nvfp4",
  "messages": [{"role": "user", "content": "Explain B-trees in two sentences."}],
  "max_tokens": 1024,
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 64,
  "reasoning_effort": "low"
}'
./stop.sh
```

`./serve.sh` runs the same container in the foreground for supervisors such as
`llama-swap` (see [examples/llama-swap.yaml](examples/llama-swap.yaml)) or
`systemd`. Weights download to `~/models/meta-models/` unless `MODEL_ROOT`,
`MODEL_DIR`, or `DRAFT_DIR` is overridden.

## Configuration

Override via environment variables before calling `serve.sh` or `start.sh`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8032` | Host port mapped to container port `8000` |
| `BIND_ADDRESS` | `127.0.0.1` | Host interface to bind |
| `GPU_UUID` / `GPU` | `0` | Single GPU UUID or index |
| `SERVED_MODEL_ID` | `muse-glimmer-1.5-30b-nvfp4` | OpenAI API `model` name |
| `MAX_MODEL_LEN` | `1048576` | Maximum sequence length (full 1M native context) |
| `MAX_NUM_SEQS` | `4` | Maximum concurrent sequences |
| `MAX_NUM_BATCHED_TOKENS` | `4096` | Prefill chunk token budget (4096 balances prefill speed and 1.88M KV capacity) |
| `GPU_UTIL` | `0.95` | `--gpu-memory-utilization` |
| `KV_CACHE_DTYPE` | `nvfp4` | Global-layer KV cache format (`nvfp4` or `auto` for BF16) |
| `KV_CACHE_SKIP_LAYERS` | `sliding_window` | Layers kept in native BF16 (matches Meta's QAT recipe: BF16 SWA + BF16 drafter) |
| `KV_CACHE_LAYOUT` | `BLNHC` | KV cache layout (`BLNHC` eliminates mixed-page padding waste and gives 64-token prefix alignment) |
| `DFLASH_TOKENS` | `15` | DFlash-2 draft length (`0` disables speculative decoding) |
| `DFLASH_SAMPLE_METHOD` | `probabilistic` | DFlash-2 proposal sampling (`probabilistic` or `greedy`) |
| `DFLASH_TEMP_SCALE` | `1.0` | Proposal temperature scale for probabilistic drafting (`0.8`–`1.0`) |
| `DFLASH_REJECTION_METHOD` | `block` | Exact target-distribution verification (`block` or `standard`) |
| `LIMIT_MM_PER_PROMPT` | `{"image":4,"video":0}` | Multimodal limits; disabling video avoids a 76.8K-token video budget on 32 GB VRAM |
| `SKIP_MM_PROFILING` | `1` | Passes `--skip-mm-profiling` to cut ~7 s from startup (4-image vision verified) |
| `TEXT_ONLY` | `0` | Set to `1` to pass `--language-model-only` (skips the 1.6 GiB vision tower for pure text/coding workloads) |

## API notes

- **Sampling.** Meta recommends `temperature: 1.0`, `top_p: 0.95`, and `top_k: 64`.
- **Reasoning.** Parsed into `message.reasoning` via `--reasoning-parser muse_glimmer`, with `usage.reasoning_tokens` populated accurately. Set `reasoning_effort` to `low`, `medium`, `high`, or `xhigh` (checkpoint default is `xhigh`), or use Anthropic `/v1/messages` `thinking: {"type": "enabled", "budget_tokens": >=1024}`.
- **Structured outputs.** `response_format: {"type": "json_schema", ...}` enforces the schema on the `to=user` answer while letting the model reason freely in `to=self`.
- **Tools.** Standard OpenAI `tools` via `--enable-auto-tool-choice --tool-call-parser muse_glimmer`.
- **Anthropic `/v1/messages` prefix caching.** Inline system/developer messages (such as Claude Code per-turn reminders) are preserved inline instead of merged into the leading system prompt, avoiding full-conversation prefix-cache invalidation.
- **Vision.** Supports `image_url` inputs (tested up to 4 images per prompt). Set `TEXT_ONLY=1` if you don't need vision and want extra KV headroom.
- **Metrics.** Every response includes `metrics` (`time_to_first_token_ms`, `generation_time_ms`, `mean_itl_ms`, `speculative_decoding`) and `usage.prompt_tokens_details.cached_tokens`. Pure decode speed is `1000 / mean_itl_ms`.

## Benchmarks

Measured on December 19, 2026 on a single dedicated RTX 5090 (driver `595.112.07`,
CUDA 13.2) with recipe v2 defaults (`BLNHC` layout, NVFP4 global + BF16 SWA/drafter KV,
probabilistic/block DFlash-2 `num_spec_tokens=15`, `max_model_len=1048576`,
`max_num_batched_tokens=4096`, `max_num_seqs=4`). Peak VRAM stayed at `30,792 / 32,607 MiB`
with **1,876,428 GPU KV tokens** (`1.79×` 1M context).

### Single-stream decode (`C=1`, 1,024 max tokens)

Prose and code used `reasoning_effort: "low"`; reasoning used `"high"`.
Decode rate is pure decode (`1000 / mean_itl_ms`).

| Sampling | Workload | v1 Baseline | **v2 Recipe** | Accept len | Step time | Gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `T=1.0, p=0.95, k=64` | Prose | 137.4 tok/s | **160.7 tok/s** | 2.28 | 14.16 ms | **+17.0%** |
| `T=1.0, p=0.95, k=64` | Reasoning | 285.2 tok/s | **340.5–376.2 tok/s** *(up to 433)* | 5.00–5.54 | 14.60 ms | **+19–32%** |
| `T=1.0, p=0.95, k=64` | Code | 230.0 tok/s | **256.1–295.6 tok/s** | 3.68–4.25 | 14.36 ms | **+11–29%** |
| `T=0.0` (greedy) | Prose | 148.6 tok/s | **169.0 tok/s** | 2.38 | 14.06 ms | **+13.7%** |
| `T=0.0` (greedy) | Reasoning | 332.7 tok/s | **387.2 tok/s** | 5.62 | 14.52 ms | **+16.4%** |
| `T=0.0` (greedy) | Code | 218.5 tok/s | **220.1–240.0 tok/s** | 3.19–3.43 | 14.31 ms | **+1–10%** |

Verify step time dropped from `15.69 ms` → **`14.06–14.5 ms`** (`99.3%` GPU busy in Torch Profiler; target MLP runs at `1,532–1,625 GB/s`, 86–91% of RTX 5090 GDDR7 peak).

### Context-depth prefill, decode & needle retrieval (`T=0.0`)

Unique prompts per trial (`cached_tokens = 0`), verifying exact 8-digit vault-code recall:

| Nominal | Prompt tokens | Needle | TTFT | Prefill (tok/s) | Decode (tok/s) | Step time |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1K | 1,284 | PASS | 0.11 s | **11,569** | 293.1 | 15.47 ms |
| 7K | 7,318 | PASS | 0.65 s | **11,322** | — | — |
| 8K | 9,075 | PASS | 0.82 s | **11,015** | 158.1 | 16.27 ms |
| 32K | 35,829 | PASS | 3.78 s | **9,481** | 222.2 | 17.69 ms |
| 56K | 55,948 | PASS | 6.52 s | **8,582** | — | — |
| 128K | 148,860 | PASS | 25.41 s | **5,858** | 257.5 | 19.24 ms |
| 300K | 345,924 | PASS | 98.00 s | **3,530** | 213.9 | 23.08 ms |

Prefix-cached 55,616-token follow-up hit in **67 ms TTFT** (64-token block granularity).

### Concurrent decode (`C=4`, Python tutorial, 512 tokens/stream, `T=0.0`)

- **v1 Baseline:** `706.5 tok/s` aggregate, `219.7 tok/s` per stream, `19.38 ms/step`
- **v2 Recipe:** **`817.7–877.7 tok/s`** aggregate, **`246.4 tok/s`** per stream, **`17.43 ms/step`** (**−10.1% step latency**)

### Quality & API verification

Verified on recipe v2: 4K/8K/32K/128K/300K needle recall (**5/5**), 55K prefix-cached follow-up (`67 ms`), single-image and 4-image vision, OpenAI tool calling, strict `response_format: json_schema`, accurate `usage.reasoning_tokens`, Anthropic `/v1/messages` `thinking.budget_tokens` (HTTP 200), and `/v1/messages` prefix caching (`cache_read_input_tokens`).

## License

Repository scripts and packaging are MIT licensed (see [LICENSE](LICENSE)).
Muse Glimmer 1.5 weights and upstream vLLM patches remain under their respective
Apache 2.0 licenses.
