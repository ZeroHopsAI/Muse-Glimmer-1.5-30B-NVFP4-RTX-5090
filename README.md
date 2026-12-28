<p align="center">
  <img src="assets/muse-glimmer-1-5.png" alt="Zero Hops Muse Glimmer 1.5, with a pixel-art rabbit and friend riding a graphics card" width="100%">
</p>

# Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090

Serve [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
with its [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on one 32 GB RTX 5090 with the full **1,048,576-token (1M) context**, NVFP4 global +
BF16 SWA/drafter KV cache, DFlash-2 speculative decoding, reasoning, tool calling,
structured outputs, and image vision.

Recipe v6 runs the published ModelOpt NVFP4/W4A16/MXFP8 checkpoints without
requantization. The pinned [December 22 nightly](https://github.com/vllm-project/vllm/commit/fc6955592016cc3ab267446c9613936ef35e7823)
includes [native Glimmer 1.5 support](https://github.com/vllm-project/vllm/pull/75696),
[fused vision normalization](https://github.com/vllm-project/vllm/pull/76099) and
[hybrid cache eviction fixes](https://github.com/vllm-project/vllm/pull/63851).
Local [patches](image/) preserve the 1M context on 32 GB, accelerate prefill,
add bit-faithful SM120 target fusions (sandwich `GemmaRMSNorm` + NVFP4
activation quant, fused QK-norm/RoPE/KV-cache insert) and exact-scale fused
DFlash-2 context K/V projections, and handle streaming, tool calls and
structured answers.

| | Default configuration |
| --- | --- |
| Engine | vLLM `0.36.0rc1.dev564+gfc6955592`, CUDA 13.2, FlashInfer `0.7.7` |
| Checkpoints | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17.43 GB) + `-assistant` DFlash-2 drafter (1.87 GB) |
| Context & KV cache | **1,048,576** max context, **1,885,269** GPU KV tokens, NVFP4 global + BF16 SWA/drafter (`BLNHC`, 64-token prefix blocks) |
| Single-stream decode (512 tokens, greedy) | **184 tok/s** prose, **438 tok/s** reasoning, **377 tok/s** code (**13.03–13.12 ms/step**, -4.5% vs v5) |
| Single-stream code (`T=1.0`) | **293–336 tok/s** (`13.11 ms/step`, 3 repeats) |
| Cold prefill | **343 ms** at 4,096 tokens, **2.96 s** at 32,768, **11.41 s** at 105,000, **37.83 s** at 262,144 |
| Concurrency | 4 scheduler slots, **916 tok/s** aggregate including prefill, **244 tok/s** per stream during decode at `C=4` (**15.85 ms/step**, -3.8% vs v5) |
| Features | Reasoning (`reasoning_effort`, `thinking.budget_tokens`), tool calls, `json_schema`, prefix caching, image vision, optional GLP steering (`GLP_STEERING=1`) |
| Startup | 56 s to readiness (32.9 s worker startup) with compiled graphs cached |

See the [v6 comparison](docs/v6.md) (and earlier [v5 notes](docs/v5.md)) for
the paired benchmark results, precision/holdout audits, and reproducibility
limits.

## Requirements

- One dedicated 32 GB NVIDIA Blackwell GPU (RTX 5090, SM120; tested on driver `595.112.07`, CUDA 13.2). `serve.sh` waits for `30,000 MiB` free VRAM.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus`).
- GNU `sha256sum` to verify the pinned weights, tokenizer, template and configuration.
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

**Upgrading to v6.** Run `./install.sh` to build the `:v6` image from the
same pinned base. It reuses verified checkpoints and keeps the `:v5` image
available for rollback. Restart the server after installation.
See [validation](docs/validation.md) for local weight checks, API replay and
benchmarks.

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
| `MAX_NUM_BATCHED_TOKENS` | `4032` | Scheduler token budget per step. See [v5 chunk measurements](docs/v5.md#long-context-and-chunk-size). |
| `NVFP4_MLP_BACKEND` | `auto` | Choose the W4A4 MLP backend. The pinned image selects `flashinfer_cutlass` on this 5090. Also accepts `flashinfer_b12x`. |
| `NVFP4_W4A16_BACKEND` | `auto` | Weight-only NVFP4 linear layers, including attention and LM heads. Choose `humming` (selected automatically here) or `marlin` (v4 backend). |
| `PROMPT_TOKEN_CACHE` | `1` | Reuse token IDs of the unchanged part of long prompts across requests. `0` tokenizes every prompt in full ([measurements](docs/experiments.md#follow-up-turns-on-long-prompts)) |
| `NVFP4_NATIVE_PREFILL` | `2` | Global-layer NVFP4 prefill kernel on SM120. `2` (default): 2-pass residual NVFP4 `Q·Kᵀ` + FP8→FP16 `P·V` with built-in split-KV (v4 measured 1.43× at 262K and 1.76× at 1M). `1`: 1-pass NVFP4 `Q` (v4 measured 1.50× at 262K and 1.92× at 1M, with PPL/schema drift). `0`: stock FlashInfer FA2 BF16 dequantization path ([measurements](docs/experiments.md#native-sm120-nvfp4-prefill)) |
| `SPLIT_SWA` | `0` | Set to `1` to try the experimental SM120 split-KV attention kernel on BF16 sliding-window layers for short queries. Changes rounding. See [measurements](docs/v5.md). |
| `SM120_FUSIONS` | `1` | Enable bit-faithful SM120 CUDA fusions for sandwich `GemmaRMSNorm` (+ NVFP4 activation quant) and QK-norm/RoPE/KV-cache insert. Set to `0` to fall back to stock Inductor ops (automatically isolates `VLLM_CACHE_ROOT`). See [v6 measurements](docs/v6.md). |
| `NVFP4_SPLIT_KV_MIN_TOKENS` | `0` | Only applies when `NVFP4_NATIVE_PREFILL=0`. Set to `8192` to enable FlashInfer split-KV for short prompt tails on contexts of at least that many tokens. Cuts follow-up TTFT about 5x at 262K; outputs differ from unsplit at BF16 rounding ([measurements](docs/experiments.md#short-tails-on-deep-context)) |
| `PREFILL_YIELD` | `off` | Set to `short` to let waiting requests and ongoing replies make progress during long prefills |
| `PREFIX_CACHE_RETENTION_INTERVAL` | `0` | Save sliding-window cache checkpoints every N prompt tokens for edits. Use multiples of 64 with this recipe |
| `SSE_KEEP_ALIVE_INTERVAL` | `15` | Seconds of silence before a streaming keep-alive comment on OpenAI chat and Anthropic Messages (`0` disables) |
| `FORCE_INCLUDE_USAGE` | `0` | Set to `1` to pass `--enable-force-include-usage` so streaming responses always emit token usage chunks even when the client omits `stream_options.include_usage` |
| `GPU_UTIL` | `0.95` | `--gpu-memory-utilization` |
| `KV_CACHE_DTYPE` | `nvfp4` | Global-layer KV cache format (`nvfp4` or `auto` for BF16) |
| `DFLASH_TOKENS` | `15` | DFlash-2 draft length (`0` disables speculative decoding) |
| `LIMIT_MM_PER_PROMPT` | `{"video":0}` | Multimodal limits (uses vLLM's 999-image default; video disabled by default on 32 GB VRAM) |
| `TEXT_ONLY` | `0` | Set to `1` to skip the vision tower for pure text workloads |
| `GLP_STEERING` | `0` | Set to `1` to enable optional post-layer projective steering with [msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP](https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP) (auto-downloads on first use with `HF_TOKEN`) |
| `GLP_VECTOR` | `""` | Path to a local GLP `.gguf` control vector (implicitly enables `GLP_STEERING=1` unless `GLP_STEERING=0` is set) |
| `GLP_ALPHA` | *(vector default)* | Optional float override for steering strength (the pinned vector defaults to `0.9`; set `0` for a no-op check) |
| `GLP_LAYERS` | *(vector default)* | Optional comma-separated layer IDs or `a-b` spans (e.g. `4-51`) |

See [serve.sh](serve.sh) for additional KV, batching, and DFlash-2 overrides.

### Optional GLP activation steering (`GLP_STEERING=1`)

The recipe supports [msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP](https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP)
(a 1.28 MB weightless GLP v3 control vector over layers 4–51, default `α = 0.90`)
without modifying the base weights. Steering is **off by default** (`GLP_STEERING=0`),
adds zero overhead when disabled, and isolates its `torch.compile` cache under
`/root/.cache/vllm-glp` when enabled so toggling between steered and unsteered
runs never mixes compiled graphs.

Because the control-vector repository is gated on Hugging Face, accept its
Responsible Use Agreement first, export `HF_TOKEN` (or log in with `hf auth login`),
and start with `GLP_STEERING=1`:

```bash
HF_TOKEN=hf_... GLP_STEERING=1 ./start.sh
```

On first launch, `serve.sh` downloads the pinned snapshot into `~/models/msuiche/`
and verifies its SHA-256 checksum; subsequent launches run fully offline. You can
also pre-fetch it during installation via `INSTALL_GLP=1 HF_TOKEN=hf_... ./install.sh`
or mount a local file via `GLP_VECTOR=/path/to/vector.gguf ./start.sh`.

When `GLP_STEERING=1` is active, individual requests can override the strength on
the fly without restarting via `"vllm_xargs": {"glp_alpha": 0.0}` (or `0.9`,
`steering_scale` alias also accepted). KV prefix cache blocks are automatically
salted by the effective alpha so unsteered (`0.0`) and steered (`0.9`) requests
can safely share one server and even run concurrently in the same batch. Setting
`GLP_STEERING=1 GLP_ALPHA=0.0` lets `llama-swap` expose both default and steered
aliases on a single loaded container with zero-second switching (see
[examples/llama-swap.yaml](examples/llama-swap.yaml)).

For interactive traffic, try `PREFILL_YIELD=short ./start.sh`. With a free slot,
the scheduler gives queued work a turn at a prefill boundary. During sustained
overlap it alternates up to 24 decode steps with a prefill step. This can delay
the long request. In three paired trials with a 105K prefill already running,
the median time to 512 code tokens fell from **16.81 s to 3.35 s**. The prefill
request finished in **17.05 s instead of 15.61 s**. See the [v3 results and
quality limits](docs/experiments.md) or [repeat the comparison](docs/validation.md).

For repeated edits to a long document, try `PREFIX_CACHE_RETENTION_INTERVAL=8192`.
Changing a lookup code 90% through a 105K-token prompt took **3.31 s** on
median, down from **15.62 s**. Checkpoints use cache space that could otherwise
hold other sessions. Ordinary appends already reuse the prefix with the default.

### Global-layer prefill modes (`NVFP4_NATIVE_PREFILL`)

Stock FlashInfer FA2 dequantizes the NVFP4 global KV cache to BF16 and runs on
SM120's half-rate BF16/FP32-accum Tensor Cores (~219 TFLOPS). This recipe adds a
custom SM120 paged causal prefill kernel ([`image/sm120_nvfp4_prefill.cu`](image/sm120_nvfp4_prefill.cu))
for the 13 global attention layers while leaving all 39 sliding-window layers in
exact BF16:

- **`NVFP4_NATIVE_PREFILL=2` (default):** Quantizes `Q` as a 2-term residual
  NVFP4 sum (`Q ≈ Q_hi + Q_lo`) directly against the packed NVFP4 `K` cache on
  SM120 `mxf4nvf4` Tensor Cores, runs `P·V` on `FP8→FP16` Tensor Cores with FP32
  outer accumulation, and splits KV automatically on short follow-up tails.
  In the [v4 tests](docs/experiments.md#native-sm120-nvfp4-prefill), this reached **438 TFLOPS** per global layer (`2.00×` stock FA2) and cut 262K cold
  TTFT from **56.06 s to 39.08 s** (`1.43×`), 262K warm follow-ups from **692 ms
  to 415 ms** (`1.67×`), and 1M-token recall from **630.9 s to 357.9 s**
  (`1.76×`). In a paired 330-problem audit (BFCL, CRUXEval-O, MATH-500 L4–L5,
  AIME 2024, plus 14K–28K pure global-attention reasoning), it made **1** wrong
  answer vs **2** on stock FA2, with `+0.17%` prefill PPL (`+0.22%` beyond 2K).
- **`NVFP4_NATIVE_PREFILL=1` (max speed):** Single-pass NVFP4 `Q` (**498 TFLOPS**
  per layer, `2.27×`). In v4 this cut 262K cold TTFT to **37.49 s** (`1.50×`) and 1M recall
  to **329.8 s** (`1.92×`), at `+0.43%` prefill PPL (`+0.55%` beyond 2K) and
  minor accuracy drift on tight schema/character tasks (`29/30` BFCL, `98/100`
  CRUXEval-O vs `30/30` and `99/100` on modes `2` and `0`).
- **`NVFP4_NATIVE_PREFILL=0` (stock FA2):** Disables the custom prefill kernel
  and restores the stock FlashInfer FA2 BF16 dequantization path (and makes
  `NVFP4_SPLIT_KV_MIN_TOKENS` active again). Use when strict bit-for-bit
  global-attention parity with stock FA2 is required.

See [the kernel measurements and precision audit](docs/experiments.md#native-sm120-nvfp4-prefill).

## API notes

- **Sampling.** Meta recommends `temperature: 1.0`, `top_p: 0.95`, and `top_k: 64`.
- **Reasoning.** Parsed into `message.reasoning` with `usage.completion_tokens_details.reasoning_tokens` populated. Supports `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) and Anthropic `/v1/messages` `thinking.budget_tokens` (`>=1024`).
- **Structured outputs & tools.** Supports OpenAI `tools` and `response_format: {"type": "json_schema", ...}` alongside reasoning.
- **Vision.** Supports multi-image `image_url` inputs. Set `TEXT_ONLY=1` if you don't need vision.
- **Metrics.** Responses include `metrics` (`time_to_first_token_ms`, `mean_itl_ms`, `speculative_decoding`) and `usage.prompt_tokens_details.cached_tokens`. Pure decode speed is `1000 / mean_itl_ms`.

## Benchmarks

See the [v5 comparison and tuning notes](docs/v5.md) for results on the current image.

The following recipe v2 reference was measured on December 19, 2026
on a single dedicated RTX 5090 (driver `595.112.07`,
CUDA 13.2) with default settings (`30,792 / 32,607 MiB` peak VRAM, **1,876,428** GPU KV tokens).

### Single-stream decode (`C=1`, 1,024 max tokens)

Prose and code used `reasoning_effort: "low"`; reasoning used `"high"`.
Decode rate is pure decode (`1000 / mean_itl_ms`).

| Sampling | Workload | Decode (tok/s) | Accept len | Step time |
| --- | --- | ---: | ---: | ---: |
| `T=1.0, p=0.95, k=64` | Prose | **160.7** | 2.28 | 14.16 ms |
| `T=1.0, p=0.95, k=64` | Reasoning | **340.5–376.2** *(up to 433)* | 5.00–5.54 | 14.60 ms |
| `T=1.0, p=0.95, k=64` | Code | **256.1–295.6** | 3.68–4.25 | 14.36 ms |
| `T=0.0` (greedy) | Prose | **169.0** | 2.38 | 14.06 ms |
| `T=0.0` (greedy) | Reasoning | **387.2** | 5.62 | 14.52 ms |
| `T=0.0` (greedy) | Code | **220.1–240.0** | 3.19–3.43 | 14.31 ms |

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

Prefix-cached 55,616-token follow-up hit in **67 ms TTFT**.

### Concurrent decode (`C=4`, 512 tokens/stream, `T=0.0`)

**817.7–877.7 tok/s** aggregate decode (**246.4 tok/s** per stream, `17.43 ms/step`).

## License

Repository scripts and packaging are MIT licensed (see [LICENSE](LICENSE)).
Muse Glimmer 1.5 weights and upstream vLLM patches remain under their respective
Apache 2.0 licenses. The optional [split-KV kernel](image/sm120_swa_splitkv.py)
comes from [vLLM PR #75863](https://github.com/vllm-project/vllm/pull/75863)
under [Apache 2.0](image/LICENSE-Apache-2.0).
