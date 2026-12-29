<p align="center">
  <img src="assets/muse-glimmer-1-5.png" alt="Zero Hops Muse Glimmer 1.5, with a pixel-art rabbit and friend riding a graphics card" width="100%">
</p>

# Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090

Serve [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
and its [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on one 32 GB RTX 5090 with the full **1,048,576-token (1M) context**, NVFP4 global KV,
BF16 sliding-window attention (SWA) and drafter KV, and DFlash-2 speculative decoding.
The recipe runs the published ModelOpt NVFP4/W4A16/MXFP8 checkpoints without
requantization and supports reasoning, tools, structured outputs, and image vision.

**v6 is the default.** Exact-scale fused DFlash-2 context K/V and bit-faithful
SM120 target fusions cut decode step latency by **4.5% at C=1** and **3.8% at C=4**
versus v5, with zero capability regressions in the audit.
See the [v6 release](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases/tag/v6), [upgrade steps](#upgrading), and [all releases](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases).

## Overview

| | Default (`v6`) |
| --- | --- |
| Engine | vLLM `0.36.0rc1.dev564+gfc6955592`, CUDA 13.2, FlashInfer `0.7.7` |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17.43 GB) + `-assistant` DFlash-2 drafter (1.87 GB) |
| Context & KV cache | **1,048,576** max context, **1,885,269** GPU KV tokens, NVFP4 global + BF16 SWA/drafter (`BLNHC`, 64-token prefix blocks) |
| Single-stream decode | **184 tok/s** prose, **377 tok/s** code, **438 tok/s** reasoning (built `:v6`, `C=1`, greedy, 512 tokens, **13.03–13.12 ms/step**) |
| Cold prefill | **343 ms** at 4K and **2.96 s** at 32K (paired A/B). **11.41 s** at 105K and **37.83 s** at 262K (built `:v6` recall). |
| Concurrency | 4 scheduler slots, **916 tok/s** aggregate wall, **244 tok/s** per stream (built `:v6`, `C=4`, greedy, **15.85 ms/step**) |
| Startup & VRAM | **56 s** warm startup with compiled graphs cached (32.9 s worker startup, paired A/B). Requires 30,000 MiB free VRAM. |
| Features | Reasoning (`reasoning_effort`, `thinking.budget_tokens`), tools, `json_schema`, prefix caching, image vision, optional GLP steering (`GLP_STEERING=1`) |

## Requirements

- One 32 GB RTX 5090 (SM120), tested on driver `595.112.07`. The launcher requires 30,000 MiB free VRAM by default.
- Docker with the NVIDIA Container Toolkit.
- GNU `sha256sum` to verify the pinned weights, tokenizer, template, and configuration.
- About 20 GB for weights and 25 GB for the Docker image and compile cache.

## Quick start

```bash
./install.sh
./start.sh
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

`./serve.sh` runs in the foreground for supervisors such as `systemd`.
Weights default to `~/models/meta-models/`. Set `MODEL_ROOT` to change the base directory,
or set `MODEL_DIR` and `DRAFT_DIR` individually. Run `./scripts/verify_weights.sh`
to check the local snapshots.

### Upgrading

Run `./install.sh` to verify and reuse existing weights and build `:v6`, then restart the server.
To roll back, run `./stop.sh`, check out tag `v5` with `git switch --detach v5`, and run
`./start.sh` with the `:v5` image. The launcher checks the image label against
`RECIPE_VERSION` in `config.sh`, which is `5` at that tag.

## API notes

- **Sampling.** Meta recommends `temperature: 1.0`, `top_p: 0.95`, and `top_k: 64`.
- **Reasoning.** OpenAI chat returns `message.reasoning` and `usage.completion_tokens_details.reasoning_tokens`. Set `reasoning_effort` to `low`, `medium`, `high`, or `xhigh`. Anthropic `/v1/messages` accepts `thinking.budget_tokens` of at least 1,024.
- **Tools and structured outputs.** OpenAI chat supports `tools` and `response_format` with type `json_schema` alongside reasoning.
- **Vision.** Pass multiple `image_url` inputs. Video is disabled by default. Set `TEXT_ONLY=1` to skip loading the vision tower.
- **Metrics and streaming.** Responses report `metrics` (`time_to_first_token_ms`, `mean_itl_ms`, `speculative_decoding`) and `usage.prompt_tokens_details.cached_tokens`. Pure decode rate is `1000 / mean_itl_ms`. Set `SSE_KEEP_ALIVE_INTERVAL` for OpenAI chat and Anthropic Messages heartbeats. `FORCE_INCLUDE_USAGE=1` emits usage chunks in OpenAI chat streams even when the client omits `stream_options.include_usage`.

## Configuration

Set environment variables before running `./start.sh` or `./serve.sh`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8032` | Host port mapped to container port `8000` |
| `BIND_ADDRESS` | `127.0.0.1` | Host interface to bind |
| `GPU_UUID` / `GPU` | GPU index `0` | Select one GPU. UUID takes precedence. |
| `SERVED_MODEL_ID` | `muse-glimmer-1.5-30b-nvfp4` | API model name |
| `MAX_MODEL_LEN` | `1048576` | Maximum sequence length |
| `MAX_NUM_SEQS` | `4` | Concurrent scheduler slots |
| `MAX_NUM_BATCHED_TOKENS` | `4032` | Scheduler token budget per step |
| `KV_CACHE_DTYPE` | `nvfp4` | Global KV format (`auto` for BF16) |
| `KV_OFFLOAD_GIB` | `0` | Enable a host KV tier with this GiB limit in the Issue #26 candidate. See [offload settings](docs/validation.md#check-host-kv-offload). |
| `DFLASH_TOKENS` | `15` | Draft length (`0` disables speculative decoding) |
| `GPU_UTIL` | `0.95` | vLLM GPU memory utilization |
| `NVFP4_NATIVE_PREFILL` | `2` | Two-pass SM120 global prefill. Use `1` for single-pass or `0` for stock FlashInfer FA2. |
| `NVFP4_DECODE_BACKEND` | `sm120_cute` | SM120 CuTe global NVFP4 decode backend reading `BLNHC` pages in place. Set `xqa` for FlashInfer XQA. Tree, ragged, and wider decode fall back to XQA automatically. |
| `SM120_FUSIONS` | `1` | Target CUDA fusions. `0` uses stock ops and a separate compile cache. |
| `PREFILL_YIELD` | `off` | `short` lets other work progress during long prefills |
| `PREFIX_CACHE_RETENTION_INTERVAL` | `0` | Save SWA checkpoints every N prompt tokens for edits. Use multiples of 64. |
| `PROMPT_TOKEN_CACHE` | `1` | Reuse token IDs for unchanged prompt prefixes |
| `SSE_KEEP_ALIVE_INTERVAL` | `15` | Seconds of silence before a keep-alive comment (`0` disables) |
| `FORCE_INCLUDE_USAGE` | `0` | `1` passes `--enable-force-include-usage` |
| `PIN_CHAT_DATE` | `0` | `1` pins the chat template date at launch. Setting `CHAT_DATE` implies `1` unless explicitly disabled. |
| `CHAT_DATE` | unset | Pin a specific calendar date (`YYYY-MM-DD`). If unset, pinning uses the host's local date at launch. |
| `LIMIT_MM_PER_PROMPT` | `{"video":0}` | Video disabled. Uses vLLM's 999-image default. |
| `TEXT_ONLY` | `0` | `1` skips the vision tower |
| `VIT_CUDAGRAPH` | `0` | `1` enables CUDA graphs for image encoding in a build with the vision backport |
| `VIT_CUDAGRAPH_MAX_TOKENS` | vLLM default | Caps automatic image graph budgets in output tokens, minimum `64` |
| `GLP_STEERING` / `GLP_VECTOR` | `0` / unset | Enable steering or use a local GGUF vector |
| `GLP_ALPHA` / `GLP_LAYERS` | Vector defaults | Override strength or layer IDs and ranges such as `4-51` |

See [serve.sh](serve.sh) for `NVFP4_MLP_BACKEND`, `NVFP4_W4A16_BACKEND`, `SPLIT_SWA`, `NVFP4_SPLIT_KV_MIN_TOKENS`, `MIN_FREE_MIB`, and other overrides.

### DFlash-2 batch taper

`DFLASH_TOKENS_PER_BATCH_SIZE` defaults to `auto` (alias `taper`), using
15 drafts at batch sizes 1–2, 11 at 3–4, and 7 at 5–8, capped by
`DFLASH_TOKENS`. Set `DFLASH_TOKENS_PER_BATCH_SIZE=` (empty) to use a
fixed draft length. The taper requires host Python 3 and is automatically
disabled when `DFLASH_TREE=1`, `SUFFIX_CASCADE` is enabled, or
`DFLASH_TOKENS=0`. For single-stream decode near 1M context, use static
`DFLASH_TOKENS=7`. See [validation](docs/validation.md#check-the-dflash-2-batch-taper)
for custom schedules and compatible settings.

### Interactive latency and document edits

`PREFILL_YIELD=short ./start.sh` lets waiting requests use free slots at prefill
boundaries and alternates up to 24 decode steps with one prefill step under overlap.
Interactive replies can finish sooner while long prefills take longer.

`PREFIX_CACHE_RETENTION_INTERVAL=8192` saves SWA checkpoints for edits within a
cached document. Checkpoints consume cache capacity. Appends already reuse matching
prefixes with defaults.

`PIN_CHAT_DATE=1 ./start.sh` keeps the date in the default system prompt stable
across midnight so long prompts can keep reusing their cached prefixes. A
long-running server continues to report the pinned date. OpenAI chat requests
can override it with `chat_template_kwargs.current_date`, which changes the
prompt prefix if the date differs.

### Optional GLP activation steering

Accept the Responsible Use Agreement for the gated
[msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP](https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP)
vector, then export `HF_TOKEN` or run `hf auth login`. Start with `GLP_STEERING=1 ./start.sh`.
The first launch downloads and verifies the pinned 1.28 MB GLP v3 vector under
`~/models/msuiche/` (layers 4–51, alpha `0.9`). Prefetch with `INSTALL_GLP=1 ./install.sh`
or supply a local vector with `GLP_VECTOR=/path/to/vector.gguf ./start.sh`.

Set `vllm_xargs.glp_alpha` per request (`steering_scale` also works) while steering is
enabled. Alpha `0.0` is a no-op. The effective alpha salts the KV prefix cache so requests
at different strengths can share a batch. GLP uses an isolated compile cache.

### Optional GPU suffix cascade

On an image built with the cascade patch, set `SUFFIX_CASCADE=1` for repeated
edits. It verifies up to `SUFFIX_CASCADE_TOKENS` drafts (default 32, range
15–64) for batches of one or two requests, and 15 for larger batches.
DFlash-2 still supplies up to 15 neural drafts.

Set `SUFFIX_CASCADE=skip` to keep the draft width at 15. When every decoding
request has a full suffix match, the mode reads one GPU flag and skips the
neural draft forward. It still writes the draft context KV.
`SUFFIX_HEAD_KEEP` pins up to 8,192 prompt tokens by default ahead of a
32,768-token rolling tail. Both modes require DFlash-2 chain drafting.
`SUFFIX_CASCADE=0` is the default.

## Benchmarks

Paired v5/v6 serving A/B on one RTX 5090. Each arm ran three fresh boots with three
repeats per boot, four scheduler slots, a 4,032-token budget, and cold prompts.

| Metric | v5 | v6 | Delta |
| --- | ---: | ---: | ---: |
| `C=1` decode step | 13.727 ms | 13.112 ms | -4.48% |
| `C=1` pooled decode | 273.5 tok/s | 282.4 tok/s | +3.24% |
| `C=4` decode step | 16.513 ms | 15.881 ms | -3.83% |
| `C=4` pooled decode | 186.8 tok/s | 191.5 tok/s | +2.52% |
| 4,096-token cold TTFT | 346.2 ms | 342.8 ms | -0.99% |
| 32,768-token cold TTFT | 2,982.6 ms | 2,957.4 ms | -0.85% |

The built `:v6` image was verified separately at launcher defaults. Greedy decode ran
three repeats with 512 generated tokens per stream. Vault recall checked three depths
with zero failures and at least 99.8% prefix reuse for warm lookups.

| Built `:v6` check | Result |
| --- | --- |
| Greedy prose / code / reasoning (`C=1`) | 183.7 / 377.2 / 437.6 tok/s |
| Greedy tutorial (`C=4`) | 915.5 tok/s aggregate wall, 244.2 tok/s per stream, 15.85 ms/step |
| Cold vault recall TTFT at 32K / 105K / 262K | 2.979 s / 11.41 s / 37.83 s |

The v6 capability audit found zero regressions (BFCL 30/30, CRUXEval-O 99/100,
MATH-500 levels 4–5 87/100). See the [v6 release](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases/tag/v6)
for full results, [GitHub Releases](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases)
for v3–v5 history, and [GitHub Issues](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/issues)
for experiments.

## How it fits in 32 GB

- The `BLNHC` cache holds 1,885,269 GPU KV tokens with NVFP4 on 13 global target layers and BF16 on 39 SWA layers and the drafter.
- [Native SM120 prefill](image/sm120_nvfp4_prefill.cu) uses two-pass NVFP4 global attention with built-in split-KV.
- Exact-scale fused DFlash-2 context K/V and [SM120 target fusions](image/muse_sm120_fusions.cu) reduce launch overhead.
- The host prompt-token cache and current-turn parser fast path reduce repeated tokenization and parsing on long follow-ups.

## Validation

```bash
./scripts/verify_weights.sh
python3 scripts/quality_gate.py --base-url http://127.0.0.1:8032 \
  --model muse-glimmer-1.5-30b-nvfp4 --serial --output /tmp/muse-gate.json
```

See [validation](docs/validation.md) for benchmark commands, streaming and vision checks, and container unit tests.

## License

The recipe uses the [Apache License 2.0](LICENSE).
Muse Glimmer weights and upstream vLLM patches, including the optional
[split-KV kernel](image/sm120_swa_splitkv.py), also use [Apache 2.0](image/LICENSE-Apache-2.0).
See [CREDITS.md](CREDITS.md) for upstream projects and attributions.
