<p align="center">
  <img src="assets/muse-glimmer-1-5.png" alt="Zero Hops Muse Glimmer 1.5, with a pixel-art rabbit and friend riding a graphics card" width="100%">
</p>

# Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090

For four DGX Sparks on a switchless RoCE ring, use the [TP4 launcher](spark/README.md).
The commands and performance figures below apply to the RTX 5090.

Serve [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
and its [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on one 32 GB RTX 5090 with the full **1,048,576-token (1M) context**, NVFP4 global KV,
BF16 sliding-window attention (SWA) and drafter KV, and DFlash-2 speculative decoding.
The recipe runs the published ModelOpt NVFP4/W4A16/MXFP8 checkpoints without
requantization and supports reasoning, tools, structured outputs, and image vision.

**v8 is the default.** It keeps the verified v7 1M-context NVFP4, SM120 CuTe
decode, and DFlash-2 batch-taper core unchanged when default-off, and adds
opt-in inline SM120 Thinkingless reasoning compression (`THINKINGLESS=1`) with
automatic `high`/`xhigh` effort gating, zero step-time or KV-pool tax
(`14.75 ms/step`, `2,070,482` KV tokens), and full `GLP_STEERING=1`
coexistence.
See the [v8 release](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases/tag/v8), [upgrade steps](#upgrading), and [all releases](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases).

## Overview

| | Default (`v8`) |
| --- | --- |
| Engine | vLLM `0.36.0rc1.dev929+g5a75d5f1a` (Dec 28 nightly), CUDA 13.2, FlashInfer `0.7.7`, Humming `0.1.22` |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17.43 GB) + `-assistant` DFlash-2 drafter (1.87 GB) |
| Context & KV cache | **1,048,576** max context, **2,066,850** GPU KV tokens (`1.97×` at 1M; **2,464,513** with `TEXT_ONLY=1`), NVFP4 global + BF16 SWA/drafter (`BLNHC`, 64-token prefix blocks) |
| Single-stream decode | **14.66 ms/step** median across 15 natural-stop tasks (`T=1.0`, `top_p=0.95`, `top_k=64`, `high`); **28.85 ms/step** at **943K** context with default `sm120_cute` (v7 core, unchanged in v8) |
| Cold prefill | **11.35 s** (`9.25k tok/s`) at 105K, **38.47 s** (`6.82k tok/s`) at 262K, and **292.2 s** (`3.23k tok/s`) at 943K (v7 core, unchanged in v8) |
| Concurrency | 4 scheduler slots, **14.79 ms/step**, **197 tok/s** per stream, **682 tok/s** aggregate wall (`C=4`, `T=1.0`, `high`, default batch taper; v7 core) |
| Startup & VRAM | **57 s** warm startup with compiled graphs cached (`3 s` graph capture, `0.35 GiB`). Requires 30,000 MiB free VRAM. |
| Features | Reasoning (`reasoning_effort`, `thinking.budget_tokens`), streaming tools + XGrammar, `json_schema`, prefix caching (including shorter follow-ups), image vision, inline GLP steering (`GLP_STEERING=1`), inline Thinkingless compression (`THINKINGLESS=1`), plus opt-in `DFLASH_TREE=1`, `KV_OFFLOAD_GIB`, and `SUFFIX_CASCADE` |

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

Run `./install.sh` to verify and reuse existing weights and build `:v8`, then restart the server.
To roll back, run `./stop.sh`, check out tag `v7` with `git switch --detach v7`, and run
`./start.sh` with the `:v7` image. The launcher checks the image label against
`RECIPE_VERSION` in `config.sh`, which is `7` at that tag.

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
| `KV_OFFLOAD_GIB` | `0` | Enable elastic host-RAM KV offloading with this GiB limit. See [offload settings](docs/validation.md#check-host-kv-offload). |
| `DFLASH_TOKENS` | `15` | Draft length (`0` disables speculative decoding) |
| `DFLASH_TREE` | `0` | `1` enables lossless DFlash-2 Tree-16 speculation on SM120 XQA + SWA (disables batch taper and `sm120_cute`; constrained requests fall back to unspeculated decode) |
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
| `VIT_CUDAGRAPH` | `0` | `1` enables CUDA graphs for image encoding (opt-in; uncapped capture costs ~1.35 GiB KV) |
| `VIT_CUDAGRAPH_MAX_TOKENS` | vLLM default | Caps automatic image graph budgets in output tokens, minimum `64` |
| `GLP_STEERING` / `GLP_VECTOR` | `0` / unset | Enable steering or use a local GGUF vector |
| `GLP_ALPHA` / `GLP_LAYERS` | Vector defaults | Override strength or layer IDs and ranges such as `4-51` |
| `THINKINGLESS` / `THINKINGLESS_ADAPTER` | `0` / unset | Enable inline SM120 Thinkingless reasoning compression or use a local rank-1 safetensors file |
| `THINKINGLESS_SCALE` | `1.0` | Default scale when active (`0` leaves compression opt-in per request via `vllm_xargs.thinkingless_scale`) |
| `THINKINGLESS_EFFORTS` | `high,xhigh` | Effort levels that auto-activate compression (`low`, `medium`, `high`, `xhigh`, or `all`) |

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

### Optional inline Thinkingless compression

Start with `THINKINGLESS=1 ./start.sh` to shorten long reasoning chains without
enabling vLLM's LoRA runtime. The first launch downloads and SHA-256 verifies
the pinned 234 KiB rank-1 adapter from
[Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless)
under `~/models/Ash-Eriga/` (prefetch with `INSTALL_THINKINGLESS=1 ./install.sh`,
or pass a local file with `THINKINGLESS_ADAPTER=/path/to/adapter.safetensors`).

A coalesced SM120 kernel (`muse_rank1_add`) applies the 11 rank-1 updates
inline at the ten global `o_proj` layers (3 to 39) and the packed `gate` slice
at layer 51, keeping QKVG packing, SM120 norm-quant fusions, and the full 2.07M
KV pool intact. By default, `THINKINGLESS_EFFORTS=high,xhigh` inspects the
opening system turn (`Reasoning strength: 8/32/256/512.`) so `low` and `medium`
requests run bit-identically at scale `0.0` (`tl:0`) while `high` and `xhigh`
run at `1.0` (`tl:1`) inside the same server and batch without restarting.
Pass `vllm_xargs.thinkingless_scale` to override per request, or set
`THINKINGLESS_EFFORTS=all`. Coexists with `GLP_STEERING=1` in an isolated
compile cache (`vllm-glp-tl`).

### Optional GPU suffix cascade

Set `SUFFIX_CASCADE=1` for repeated edits. It verifies up to
`SUFFIX_CASCADE_TOKENS` drafts (default 32, range 15–64) for batches of one or
two requests, and 15 for larger batches. DFlash-2 still supplies up to 15 neural
drafts.

Set `SUFFIX_CASCADE=skip` to keep the draft width at 15. When every decoding
request has a full suffix match, the mode reads one GPU flag and skips the
neural draft forward. It still writes the draft context KV.
`SUFFIX_HEAD_KEEP` pins up to 8,192 prompt tokens by default ahead of a
32,768-token rolling tail. Both modes require DFlash-2 chain drafting.
`SUFFIX_CASCADE=0` is the default.

## Benchmarks

Core default-off serving (`THINKINGLESS=0`) is unchanged from v7 (measured on
one 32 GB RTX 5090 at launcher defaults: `MAX_NUM_SEQS=4`, 4,032-token budget,
NVFP4 + DFlash-2, `temperature=1.0`, `top_p=0.95`, `top_k=64`,
`reasoning_effort=high`, outputs include reasoning):

| Metric | Default (`v8` / `v7` core) |
| --- | ---: |
| GPU KV cache (`TEXT_ONLY=0`) | 2,066,850 tok (`1.97×` at 1M) |
| `C=1` decode step (15 natural-stop tasks) | 14.66 ms |
| `C=4` decode step (3 × 4 concurrent streams) | 14.79 ms (`196.8 tok/s` per stream) |
| 943K deep-context decode step (exact recall) | 28.85 ms |
| 105K / 262K / 943K uncached prefill | 9,250 / 6,816 / 3,227 tok/s |

Opt-in `THINKINGLESS=1` compared against Stock Base and `--enable-lora` on one
RTX 5090 at Meta's recommended settings (`T=1.0`, `top_p=0.95`, `top_k=64`,
`seed=42`, 428 questions across GPQA-Diamond 198, AIME 2024 30, MATH-500 L4-5
100, and CRUXEval-O 100):

| Metric | Stock Base | `--enable-lora` | Inline `THINKINGLESS=1` |
| --- | ---: | ---: | ---: |
| `C=1` step time (matched `k=15`) | 14.885 ms | 15.670 ms (+5.3%) | **14.752 ms** (−0.9%) |
| GPU KV cache (`C=4`, 1M vision) | 2,066,850 tok | 1,860,755 tok (−10.0%) | **2,070,482 tok** (`2,075,021` w/ GLP) |
| BFCL tool-use + JSON (30 checks) | 30/30 (`44.2 s` LoRA Base) | 30/30 (`36.2 s`) | **30/30 (`32.7 s`)** |
| All 428 questions `high` (`C=24`) | 392/428 (`928.2 s`) | 387/428 (`−30.6%` tok) | **389/428 (`682.7 s`, −26.4%)** |
| All 428 questions `xhigh` (`C=24`) | 386/428 (`1,241.4 s`) | 388/428 (`925.4 s`, −25.5%) | **390/428 (`812.1 s`, −34.6%)** |

Inline `C=24` runs used `serve.sh`'s default batch-size taper (`k=7` at `C=24`);
earlier Stock and `--enable-lora` `C=24` runs used fixed `k=5`. The `C=1` step
probe matched fixed `k=15` across all three servers.

Other opt-in modes verified on the v7/v8 stack: `DFLASH_TREE=1` (+15% to 39%
prose, +21% to 34% sampled code and `C=4`), `KV_OFFLOAD_GIB` (400× faster reload
of an evicted 750K prefix in 0.495 s at 24.25 GiB/s with ~0 B idle offload RSS),
`SUFFIX_CASCADE=skip` (1.44× to 1.73× on code edits and >40K replay), and
`GLP_STEERING=1` (coexists with `THINKINGLESS=1` in one concurrent batch).

See the [v8 release](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases/tag/v8)
for full results, [GitHub Releases](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases)
for v3 to v7 history, and [GitHub Issues](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/issues)
for experiments.

## How it fits in 32 GB

- With `expandable_segments:True`, the `BLNHC` cache holds 2,066,850 GPU KV tokens (`2,464,513` with `TEXT_ONLY=1`), using NVFP4 on 13 global target layers and BF16 on 39 SWA layers and the drafter.
- [Native SM120 prefill](image/sm120_nvfp4_prefill.cu) uses two-pass NVFP4 global attention with built-in split-KV, and [SM120 CuTe decode](image/muse_sm120_cute_nvfp4_decode/) reads the same `BLNHC` pages in place with a dynamic 64-bit TMA page stride.
- A zero-copy two-stage DFlash-2 head (`+160 MiB` 1-bit sign index), fused drafter body ops, exact-scale DFlash-2 context K/V, and [SM120 target fusions](image/muse_sm120_fusions.cu) (including inline rank-1 GLP steering and Thinkingless compression) reduce decode overhead.
- Optional elastic host-RAM KV offload (`KV_OFFLOAD_GIB`), host prompt-token caching, and bounded streaming parser caches extend multi-session capacity and reduce host CPU overhead.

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
