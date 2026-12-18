<p align="center">
  <img src="assets/banner.jpeg" alt="Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090" width="100%">
</p>

# Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090

Serve [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
with its [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on one 32 GB RTX 5090 with the full **1,048,576-token (1M) context**, `nvfp4_swa_fp8` hybrid KV
cache, reasoning, tool calling, and image input.

The checkpoints run as published (Meta's ModelOpt NVFP4/W4A16/MXFP8 package,
nothing requantized). It builds a minimal patch layer on top of the pinned
`vllm/vllm-openai` nightly image (`v0.36.0rc1`, CUDA 13.2, FlashInfer 0.7.7)
applying upstream [vLLM PR #75696](https://github.com/vllm-project/vllm/pull/75696)
for Muse Glimmer 1.5 support and [patch_nvfp4_kv_page.py](image/patch_nvfp4_kv_page.py)
to fix an 85.9% NVFP4 KV page-padding loss when paired with the 8-KV-head DFlash-2
drafter (expanding the GPU KV pool 4x from 289K to 1.15M tokens in the same 10.08 GiB).

| | Default configuration |
| --- | --- |
| Engine | vLLM `v0.36.0rc1` nightly (`bbeefbde4d`) + [PR #75696](https://github.com/vllm-project/vllm/pull/75696) + NVFP4 KV page patch, FlashInfer `0.7.7` SM120 XQA |
| Checkpoints | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17.43 GB) + `-assistant` DFlash-2 drafter (1.87 GB) |
| Context & KV cache | **1,048,576** max context, **1,155,423** GPU KV tokens (`10.08 GiB`), `nvfp4_swa_fp8` (NVFP4 on 13 global layers, FP8 on 39 SWA-2048 layers) |
| Single-stream decode (`C=1`, `T=1.0`) | **139 tok/s** prose, **294 tok/s** reasoning, **378 tok/s** code (`15.6 ms/step`, DFlash-2 `num_spec_tokens=15`) |
| Single-stream decode (`C=1`, `T=0`) | **145 tok/s** prose, **431 tok/s** reasoning, **381 tok/s** code (up to **521 tok/s**) |
| Cold prefill | **10.3K tok/s** at 4K (`0.44 s`), **8.8K tok/s** at 32K (`3.99 s`), **5.5K tok/s** at 131K (`25.4 s`), **3.9K tok/s** at 240K (`65.7 s`) |
| Concurrency | 4 scheduler slots; up to **885 tok/s** aggregate decode (`234 tok/s` per stream at `C=4`) |
| Features | Reasoning (`reasoning_effort`), OpenAI tool calls, image vision (up to 4 images/prompt), prefix caching, per-request metrics |
| Cold start & VRAM | ~48 s warm-cache start (~4 min first run for AOT compile + FlashInfer XQA JIT); **29,808 / 32,607 MiB** peak VRAM |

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
| `GPU_UTIL` | `0.95` | `--gpu-memory-utilization` |
| `KV_CACHE_DTYPE` | `nvfp4_swa_fp8` | KV cache format (`nvfp4_swa_fp8` or `auto` for BF16) |
| `DFLASH_TOKENS` | `15` | DFlash-2 draft length (`0` disables speculative decoding) |
| `LIMIT_MM_PER_PROMPT` | `{"image":4,"video":0}` | Multimodal limits; disabling video avoids a 76.8K-token dummy-video profiling spike on 32 GB VRAM |

## API notes

- **Sampling.** Meta recommends `temperature: 1.0`, `top_p: 0.95`, and `top_k: 64`.
- **Reasoning.** Parsed into `message.reasoning` via `--reasoning-parser muse_glimmer`. Set `reasoning_effort` to `low`, `medium`, `high`, or `xhigh` (checkpoint default is `xhigh`).
- **Tools.** Standard OpenAI `tools` via `--enable-auto-tool-choice --tool-call-parser muse_glimmer`.
- **Vision.** Supports `image_url` inputs (tested with base64 PNG data URLs). Video is disabled by default so KV cache keeps 10.08 GiB on 32 GB cards; override `LIMIT_MM_PER_PROMPT` with a smaller `MAX_MODEL_LEN` if you need video input.
- **Metrics.** Every response includes `metrics` (`time_to_first_token_ms`, `generation_time_ms`, `mean_itl_ms`, `speculative_decoding`) and `usage.prompt_tokens_details.cached_tokens`. Note that vLLM's `metrics.tokens_per_second` includes TTFT; pure decode speed is `1000 / mean_itl_ms`.

## Benchmarks

Measured on December 18, 2026 on a single dedicated RTX 5090 (driver `595.112.07`,
CUDA 13.2) through `llama-swap` with repository defaults (`nvfp4_swa_fp8` KV,
DFlash-2 `num_spec_tokens=15`, `max_model_len=1048576`, `max_num_seqs=4`).
Peak VRAM stayed flat at `29,892 / 32,607 MiB` across all runs (max GPU temp `76 °C`).
Prefill throughput and decode verify step time (`15.6 ms/step`) were unchanged after
the 1M NVFP4 KV page patch (`4K`: `10,241 tok/s`, `32K`: `8,831 tok/s`, `15.56–15.65 ms/step`).

### Cold prefill

Unique prompts per trial (`cached_tokens = 0` on every run), measured from
vLLM server-side `time_to_first_token_ms`:

| Nominal | Prompt tokens | Runs | Median TTFT | Median prefill (tok/s) | Min–Max (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 1,258 | 3 | 0.131 s | **9,568** | 9,549–9,599 |
| 4K | 4,553 | 3 | 0.444 s | **10,265** | 10,246–10,267 |
| 16K | 17,772 | 3 | 1.824 s | **9,751** | 9,742–9,799 |
| 32K | 35,223 | 3 | 3.997 s | **8,824** | 8,805–8,827 |
| 64K | 70,441 | 2 | 9.579 s | **7,354** | 7,343–7,364 |
| 128K | 140,636 | 2 | 25.429 s | **5,531** | 5,515–5,546 |
| 240K | 257,184 | 1 | 65.694 s | **3,915** | — |

Prefill runs compute- and power-bound at 98–100% SM utilization (`550–592 W`).

### Single-stream decode (`C=1`, 1,024 max tokens, 3 runs each)

Prose and code used `reasoning_effort: "low"`; reasoning used `"high"`.
Decode rate is pure decode (`1000 / mean_itl_ms`; client SSE timing agreed within 1%).

| Sampling | Workload | Median (tok/s) | Min–Max (tok/s) | Accept len | Step time |
| --- | --- | ---: | ---: | ---: | ---: |
| `T=1.0, p=0.95, k=64` | Prose | **139.4** | 132.3–141.8 | 2.18 | 15.62 ms |
| `T=1.0, p=0.95, k=64` | Reasoning | **294.2** | 285.2–319.0 | 4.66 | 15.66 ms |
| `T=1.0, p=0.95, k=64` | Code | **377.9** | 322.1–391.7 | 5.96 | 15.64 ms |
| `T=0.0` (greedy) | Prose | **145.0** | 141.3–147.2 | 2.26 | 15.58 ms |
| `T=0.0` (greedy) | Reasoning | **431.3** | 346.7–455.5 | 6.73 | 15.61 ms |
| `T=0.0` (greedy) | Code | **381.4** | 343.3–520.6 | 5.95 | 15.60 ms |

Single-stream verify step time stays flat at `15.6 ms` (`71–72%` GDDR7 memory
controller utilization, ~435 W) because Muse Glimmer 1.5 is a dense 30B model
reading ~17.5 GB of active LLM + drafter weights per verify step.

### Context-depth decode (prose, 512 tokens, `T=0.0`)

| Context | Prompt tokens | TTFT | Decode (tok/s) | Accept len | Step time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 1,271 | 0.13 s | **132.0** | 2.06 | 15.61 ms |
| 8K | 8,976 | 0.89 s | **138.2** | 2.19 | 15.87 ms |
| 32K | 35,238 | 4.02 s | **127.7** | 2.11 | 16.47 ms |
| 128K | 140,553 | 25.37 s | **115.0** | 2.16 | 18.74 ms |

### Concurrent decode scaling (Python tutorial, 512 tokens/stream, `T=0.0`)

| Streams | Aggregate decode (tok/s) | Per-stream decode (tok/s) | Accept len | Step time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **275.1** | 275.5 | 4.33 | 15.59 ms |
| 2 | **580.3** | 298.3 | 4.79 | 15.86 ms |
| 4 | **884.9** | 233.5 | 4.43 | 18.96 ms |

### Needle retrieval & prefix cache (patched 1M KV pool)

Verified exact 8-digit vault-code recall across 4K sub-block depths (`11%`, `37%`, `63%`, `89%`),
32K cold + 35,328-token prefix-cached follow-up (`0.067 s` TTFT), 128K (`137,301` tokens),
and 300K (`321,636` tokens, `95.67 s` TTFT, `230.1 tok/s` decode): **8/8 passed**.

## License

Repository scripts and packaging are MIT licensed (see [LICENSE](LICENSE)).
Muse Glimmer 1.5 weights and upstream vLLM patches remain under their respective
Apache 2.0 licenses.
