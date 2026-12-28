# Changelog

## v6

Added exact-scale fused DFlash-2 context K/V and bit-faithful SM120 target
fusions for sandwich normalization, NVFP4 activation quantization, and
QK-norm/RoPE/KV-cache insert. Paired decode step latency fell by 4.48% at
`C=1` and 3.83% at `C=4`. The built image passed the live API and
vision checks. The capability audit recorded zero regressions. See the
[v6 comparison and audit](docs/v6.md).

The launcher now uses vLLM's default image limit of 999 per prompt, up from
four. Video stays disabled by default.

## v5

Pinned the December 22 vLLM nightly with native Glimmer 1.5 support, fused
vision normalization and hybrid prefix eviction fixes. Switched W4A16 from
Marlin to Humming and deferred eligible FlashInfer fallback plans. Kept four
slots and the 4,032-token scheduler budget after testing prompts up to 1M.
Final answers, tool arguments and JSON matched v4 in the serial replay, while
reasoning fingerprints varied with cache history and concurrency. See the
[v5 comparisons and tuning notes](docs/v5.md).

## v4

Made two-pass native SM120 NVFP4 global prefill the default. Compared with
stock FlashInfer FA2, 262K cold TTFT fell from 56.06 s to 39.08 s and 1M
recall wall time fell from 630.9 s to 357.9 s. The optional single-pass mode
cut 1M recall to 329.8 s with measurable perplexity and schema drift.
See the [prefill measurements and precision audit](EXPERIMENTS.md#native-sm120-nvfp4-prefill).
Added optional GLP activation steering with per-request alpha overrides.

## v3

Added opt-in bounded prefill turns, sliding-window checkpoints for document
edits, a host prompt-token cache, and current-turn reasoning parsing. Added
Anthropic SSE keep-alives, prompt-token usage details in echoed streams, and
a persistent CUDA compute cache.

In three paired trials with a 105K prefill already running, bounded turns cut
median time to 512 code tokens from 16.81 s to 3.35 s. The lookup took 17.05 s,
up from 15.61 s. With sliding-window checkpoints every 8,192 tokens, editing a code 90%
through a 105K prompt cut median completion time from 15.62 s to 3.31 s.
See the [serving experiments](EXPERIMENTS.md).

## v2

Extended the recipe to the native 1M context with BLNHC NVFP4 global KV and
BF16 sliding-window/drafter KV. Used probabilistic DFlash-2 sampling with
block rejection and added SM120 XQA, model fusions and API fixes.

The recipe v2 reference was measured on December 19, 2026, on a dedicated RTX 5090 (driver
`595.112.07`, CUDA 13.2) with default settings. Peak VRAM was
`30,792 / 32,607 MiB`, with **1,876,428** GPU KV tokens.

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

Unique prompts per trial (`cached_tokens = 0`), verifying exact 8-digit vault-code recall.

| Nominal | Prompt tokens | Needle | TTFT | Prefill (tok/s) | Decode (tok/s) | Step time |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1K | 1,284 | PASS | 0.11 s | **11,569** | 293.1 | 15.47 ms |
| 7K | 7,318 | PASS | 0.65 s | **11,322** | n/a | n/a |
| 8K | 9,075 | PASS | 0.82 s | **11,015** | 158.1 | 16.27 ms |
| 32K | 35,829 | PASS | 3.78 s | **9,481** | 222.2 | 17.69 ms |
| 56K | 55,948 | PASS | 6.52 s | **8,582** | n/a | n/a |
| 128K | 148,860 | PASS | 25.41 s | **5,858** | 257.5 | 19.24 ms |
| 300K | 345,924 | PASS | 98.00 s | **3,530** | 213.9 | 23.08 ms |

Prefix-cached 55,616-token follow-up hit in **67 ms TTFT**.

### Concurrent decode (`C=4`, 512 tokens/stream, `T=0.0`)

**817.7–877.7 tok/s** aggregate decode (**246.4 tok/s** per stream, `17.43 ms/step`).
