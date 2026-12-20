<p align="center">
  <img src="assets/banner.jpeg" alt="Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090" width="100%">
</p>

# Muse Glimmer 1.5 30B NVFP4 on a single RTX 5090

Serve [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
with its [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on one 32 GB RTX 5090 with the full **1,048,576-token (1M) context**, NVFP4 global +
BF16 SWA/drafter KV cache, DFlash-2 speculative decoding, reasoning, tool calling,
structured outputs, and image vision.

The checkpoints run as published (Meta's ModelOpt NVFP4/W4A16/MXFP8 package,
nothing requantized). The container layers upstream
[vLLM PR #75696](https://github.com/vllm-project/vllm/pull/75696) and a small set of
SM120 speed, KV-cache, and API patches ([`image/`](image/)) on top of the pinned
`vllm/vllm-openai` nightly image (`v0.36.0rc1`, CUDA 13.2, FlashInfer 0.7.7).

| | Default configuration |
| --- | --- |
| Engine | vLLM `v0.36.0rc1` nightly (`bbeefbde4d`) + [PR #75696](https://github.com/vllm-project/vllm/pull/75696) + [`image/`](image/) patches, FlashInfer `0.7.7` |
| Checkpoints | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17.43 GB) + `-assistant` DFlash-2 drafter (1.87 GB) |
| Context & KV cache | **1,048,576** max context, **1,876,428** GPU KV tokens (`8.08 GiB` committed after warmup), NVFP4 global + BF16 SWA/drafter (`BLNHC`, 64-token prefix blocks) |
| Single-stream decode (`C=1`, `T=1.0`) | **161 tok/s** prose, **341–376 tok/s** reasoning (up to **433 tok/s**), **256–296 tok/s** code (`14.1–14.6 ms/step`) |
| Single-stream decode (`C=1`, `T=0`) | **169 tok/s** prose, **387 tok/s** reasoning, **220–240 tok/s** code (`14.1 ms/step`) |
| Cold prefill (`NVFP4_NATIVE_PREFILL=2`) | **10.8K tok/s** at 32K (`3.03 s`), **9.1K tok/s** at 105K (`11.56 s`), **6.7K tok/s** at 262K (`39.08 s`), **2.9K tok/s** at 1M (`357.1 s`) |
| Concurrency | 4 scheduler slots; **818–878 tok/s** aggregate decode (**246 tok/s** per stream at `C=4`, `17.4 ms/step`) |
| Features | Reasoning (`reasoning_effort`, `thinking.budget_tokens`), tool calls, `json_schema`, prefix caching, image vision (up to 4 images/prompt), optional GLP steering (`GLP_STEERING=1`) |
| Startup & VRAM | ~38 s warm-cache start (~4 min first run); **30,792 / 32,607 MiB** peak VRAM |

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

Upgrading from recipe v2 or v3? Run `./install.sh` to rebuild the image. The installer
reuses the pinned base image when present and verifies all six weight files
and 12 runtime files.
See [validation](docs/validation.md) for local
weight checks, API replay and benchmarks.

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
| `MAX_NUM_BATCHED_TOKENS` | `4032` | Prompt tokens per prefill step. 4,032 fills the global-attention kernel's passes on 170 SMs; 4,096 adds a nearly empty pass ([measurements](docs/experiments.md#prefill-chunk-size)) |
| `PROMPT_TOKEN_CACHE` | `1` | Reuse token IDs of the unchanged part of long prompts across requests. `0` tokenizes every prompt in full ([measurements](docs/experiments.md#follow-up-turns-on-long-prompts)) |
| `NVFP4_NATIVE_PREFILL` | `2` | Global-layer NVFP4 prefill kernel on SM120. `2` (default): 2-pass residual NVFP4 `Q·Kᵀ` + FP8→FP16 `P·V` with built-in split-KV (1.43× faster 262K cold prefill, 1.76× at 1M, effectively lossless). `1`: 1-pass NVFP4 `Q` (fastest: 1.50× at 262K, 1.92× at 1M, slight PPL/schema drift). `0`: stock FlashInfer FA2 BF16 dequantization path ([measurements](docs/experiments.md#native-sm120-nvfp4-prefill)) |
| `NVFP4_SPLIT_KV_MIN_TOKENS` | `0` | Only applies when `NVFP4_NATIVE_PREFILL=0`. Set to `8192` to enable FlashInfer split-KV for short prompt tails on contexts of at least that many tokens. Cuts follow-up TTFT about 5x at 262K; outputs differ from unsplit at BF16 rounding ([measurements](docs/experiments.md#short-tails-on-deep-context)) |
| `PREFILL_YIELD` | `off` | Set to `short` to let waiting requests and ongoing replies make progress during long prefills |
| `PREFIX_CACHE_RETENTION_INTERVAL` | `0` | Save sliding-window cache checkpoints every N prompt tokens for edits. Use multiples of 64 with this recipe |
| `SSE_KEEP_ALIVE_INTERVAL` | `15` | Seconds of silence before a streaming keep-alive comment on OpenAI chat and Anthropic Messages (`0` disables) |
| `GPU_UTIL` | `0.95` | `--gpu-memory-utilization` |
| `KV_CACHE_DTYPE` | `nvfp4` | Global-layer KV cache format (`nvfp4` or `auto` for BF16) |
| `DFLASH_TOKENS` | `15` | DFlash-2 draft length (`0` disables speculative decoding) |
| `LIMIT_MM_PER_PROMPT` | `{"image":4,"video":0}` | Multimodal limits (video disabled by default on 32 GB VRAM) |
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
  Reaches **438 TFLOPS** per global layer (`2.00×` stock FA2), cuts 262K cold
  TTFT from **56.06 s to 39.08 s** (`1.43×`), 262K warm follow-ups from **692 ms
  to 415 ms** (`1.67×`), and 1M-token recall from **630.9 s to 357.9 s**
  (`1.76×`). In a paired 330-problem audit (BFCL, CRUXEval-O, MATH-500 L4–L5,
  AIME 2024, plus 14K–28K pure global-attention reasoning), it made **1** wrong
  answer vs **2** on stock FA2, with `+0.17%` prefill PPL (`+0.22%` beyond 2K).
- **`NVFP4_NATIVE_PREFILL=1` (max speed):** Single-pass NVFP4 `Q` (**498 TFLOPS**
  per layer, `2.27×`). Cuts 262K cold TTFT to **37.49 s** (`1.50×`) and 1M recall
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
- **Vision.** Supports `image_url` inputs (up to 4 images per prompt). Set `TEXT_ONLY=1` if you don't need vision.
- **Metrics.** Responses include `metrics` (`time_to_first_token_ms`, `mean_itl_ms`, `speculative_decoding`) and `usage.prompt_tokens_details.cached_tokens`. Pure decode speed is `1000 / mean_itl_ms`.

## Benchmarks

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
Apache 2.0 licenses.
