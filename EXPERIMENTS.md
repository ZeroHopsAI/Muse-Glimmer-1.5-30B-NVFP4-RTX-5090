# Muse Glimmer on four GB10s

## Plan, 2026-12-30

Start from recipe v8 at `72ca562`. Keep the pinned ModelOpt target and
assistant from `config.sh`. The existing launcher passed 32 mocked tests and
the benchmark client passed 29 tests. Replaying a GB10's `[N/A]` free-memory
response makes the RTX launcher fail before Docker starts. It also hardcodes
TP1. The RTX measurements in the main README are a separate hardware baseline.

The goal is one functioning, reproducible switchless TP4 text server on
spark1 through spark4. Preserve the existing network and other services. Work
on the four-node ring only when it is idle. Stop the test ranks after the run.
There is no throughput threshold. Record failures alongside successes.

1. **E01, transport.** Verify that every rank uses the same ARM64 image and
   patched NCCL, checks the two direct links, and computes correct reductions
   and gathers. Stop before loading weights on a mismatch.
2. **E02, target.** First serve NVFP4 without speculation, using BF16 KV and
   the native vLLM model. Require coherent text, a known-answer check and cold
   retrieval before measuring speed. Diagnose load, graph or collective
   failures separately.
3. **E03, assistant.** Enable chain DFlash-2. Test 7 and 15 draft tokens with
   otherwise matched settings if supported. Check output, reported acceptance,
   tokens per verification step and step latency. Keep the target-only path
   available. An invalid reply or missing speculation counters disqualify a
   speculative speed result.
4. **E04, context.** Check longer cold prompts after short-context success.
   Record the largest tested input separately from the server's admission limit.

Measure one request at a time. Exclude first-token time from decode and
include reasoning tokens. For cold prefill, use fresh cache salts, verify
zero cached tokens and require the expected answer. Report prompt tokens
divided by time to first token. Record the workload, settings, repetitions
and spread with results. Check that the 5090 launcher tests still pass.

## E01 | Verified on 2026-12-30

- Four GB10 hosts, one rank each, driver 580.178.04. Each host has 20
  logical CPUs and reported 39–41 °C idle. No other compute jobs or routes
  were active. The 1-minute host loads during installation were 0.81–1.25.
- Installed the `config.sh` revisions on local ext4, checked all 18 digests
  per node, used the ARM64 vLLM 5a75d5f1a base and the site NCCL 2.30.7
  pinned in `spark/build.sh`. The two PCI functions per cable share 200 Gb/s.
- `DFLASH_TOKENS=15 python3 spark/cluster.py preflight --weights` and
  `python3 spark/cluster.py smoke` passed on all ranks. Both image builds
  (IDs starting `5b48b698ffc6` and `0ec464ee2258`) passed all four BF16
  payload sizes in eager and CUDA graph replay. All data channels logged
  NET/IB. These checks cover arithmetic and routing, not throughput.

## E02a | Initial target pilot, superseded

Image `5b48b698ffc6`, 131,072 max length, 4,096 prefill chunk, four slots,
50% memory, BF16 KV, FlashAttention and default ModelOpt kernels. First
start took 93 s. The worker reported 3.97 GiB model memory, 6,733,196 KV
slots, 157 Humming and 104 FlashInfer CUTLASS linears. Only switchless NCCL
was mapped, but DeepEP's check rejected the different stock library on disk.

- `scripts/quality_gate.py --serial --cold` had 11/12 valid responses.
  All arithmetic and JSON answers matched. One tool response included
  extra prose. Reasoning fingerprints varied on all three probes, so this
  **failed** the strict check.
- One diagnostic pass of `scripts/benchmark.py --no-spec --repeats 1
  --max-tokens 256 --cases prefill-4096 prose:1:0 code:1:0 prefill-32768`
  completed 4/4 cases. Plain decode was 40.25 and 40.19 tok/s. Cold 4K
  and 32K retrieval passed at 4,688 and 4,461 tok/s. Image transfer
  overlapped this pilot. Exclude these numbers from matched comparisons.
- The next build points the wheel's NCCL path at the preloaded library.
  It restores the recipe's portable Triton decode patch (including the
  SM12x programmatic launch dependency guard) and rank-aware NVFP4 draft
  KV projection. DeepEP import, draft context scale propagation and both
  portable kernel regression tests then passed. This is a joint repair.
  It does not isolate a speed or quality contribution of any one change.

## Matched measurement plan

Use `0ec464ee2258` with 1,048,576 max length, unchanged slots, chunk size
and memory fraction. Recheck the serial cold gate and retrieval at each
setting. Record response validity and strict reasoning reproducibility
separately. Keep failures in the record. Test the default kernel selection
first. If quality or speed warrants it, compare Humming for the MLP on
the same input. A reproducibility failure needs its own control.

For C1 use the repository benchmark, seeds starting at 4020, five repetitions
of 512-token prose and code at T=0, prose, code and reasoning at T=1,
plus 4,096 and 32,768 cold prompt tokens. Check one short pilot first.
Record matched server-generation rates and client stream timing, median
and range. Use separate launches for incompatible speculation modes. For
long prompts report the number of trials, exact retrieval and first-token
latency. Do not equate any fixed-cap speed test with natural-stop quality.

## E02b | Target controls with the 1M limit

All tests from here use image `0ec464ee2258` unless stated. All ranks
reported only `/opt/switchless/libnccl.so.2` mapped. The base settings
and procedures above were held fixed, with `--stream-decode` on. These
are single 256-token screens before selecting the configuration for repeats.

| Linear backend for the MLP | Prose T=0 | Code T=0 | Cold 4K | Cold 32K | Valid serial responses |
| --- | ---: | ---: | ---: | ---: | ---: |
| FlashInfer CUTLASS (auto) | 39.85 | 39.83 | 4,659 | 4,417 | 11/12 |
| Humming | 40.93 | 40.88 | 4,241 | 4,155 | 12/12 |

Rates are tokens/s. The four retrieval answers across the two settings
were exact and the client and server decode rates agreed within 0.01 tok/s.
This screen is too small to decide a speed difference. The auto setting
again included visible text alongside one otherwise correct tool call.
An additional cold control repeated identical rendered token IDs and
still produced different reasoning at T=0. Switching the 104 MLP linears
to Humming gave the expected visible outputs for all probes, with varying
reasoning on arithmetic and JSON. Neither launch passed the strict gate.

The next trial keeps Humming and enables seven draft tokens. Treat the
serial gate as a separate strict result, and require correct visible
responses and genuine speculative counters for speculative measurements.
Investigate W4A16 and attention backend dependence of greedy variability.

## E03 | DFlash-2 with seven and fifteen drafts

Humming for both linear types, chain drafting, probabilistic proposals,
temperature scale 1.0 and block rejection. The target had 261 Humming
linears and the assistant had 23. Both launches returned 12/12 correct
visible responses in the cold serial gate. Both **failed** strict reasoning
repeatability, on arithmetic and JSON at seven drafts and arithmetic at
fifteen drafts. All final output hashes matched the plain Humming run.

A one-pass 256-token screen and the five repeats below ran on each launch.
All 70 measured cases passed. The two fixed-length runs used identical
prompts and seed schedules. Results are medians (min–max), in tokens/s.

| Case | Seven drafts | Fifteen drafts |
| --- | ---: | ---: |
| Prose T=0 | 76.9 (74.1–78.2) | 67.0 (60.3–68.9) |
| Code T=0 | 119.8 (107.7–127.9) | 130.1 (83.1–136.1) |
| Prose T=1 | 71.4 (69.6–78.9) | 64.9 (60.8–70.6) |
| Code T=1 | 129.8 (94.7–152.6) | 100.2 (91.0–129.6) |
| Reasoning T=1 | 133.0 (107.7–145.4) | 145.5 (138.1–169.5) |
| Cold 4,096 | 4,392 (4,291–4,426) | 4,285 (4,248–4,404) |
| Cold 32,768 | 4,139 (4,124–4,143) | 4,138 (4,118–4,156) |

Across the 15 sampled generations per setting, median step times were
32.35 and 36.98 ms. Median committed tokens per step were 3.96 and 3.70.
Median reported acceptance lengths by sampled workload (prose, code,
reasoning) were 2.32 / 4.21 / 4.29 and 2.41 / 3.74 / 5.38. The server
reported seven or fifteen verified drafts per step as configured. Client
and server decode rates agreed within 3% on every trial. The two 32K
prefills took 7.92 s to first token at the median. A separate 32K recall
run at fifteen drafts also found all three codes, with 32,640 cached
tokens on both follow-ups.

Prefer seven for general use given lower step latency and the observed
sampled prose and code medians. Keep fifteen selectable for reasoning.
With five runs and substantial variation in code, these results describe
the benchmark prompts and do not establish a universal winner.

## E02c | Matched plain decode

Repeated with both Humming backends and `DFLASH_TOKENS=0`, using
`--no-spec` on the same seven cases after E03. All 35 passed and
speculation counters were absent or zero. All 12 serial visible responses
matched, but the **strict gate failed** with three reasoning fingerprints
for the arithmetic probe.

| Case | Plain median (min–max), tokens/s |
| --- | ---: |
| Prose T=0 | 40.6 (40.5–40.8) |
| Code T=0 | 40.5 (40.5–40.6) |
| Prose T=1 | 40.5 (40.4–40.6) |
| Code T=1 | 40.4 (40.4–40.5) |
| Reasoning T=1 | 40.4 (40.2–40.4) |
| Cold 4,096 | 4,308 (4,263–4,399) |
| Cold 32,768 | 4,124 (4,118–4,142) |

Median sampled step time was 24.74 ms for one token. The seven-draft
setting improved median sampled generation by 1.76× on prose, 3.21×
on code and 3.29× on reasoning. The maximum difference between client
stream and server generation rates across all 75 decode trials was
0.026%. All 30 prefill trials had exact answers and zero cached tokens.
Local report stems are `e02-h0`, `e03-h7` and `e03-h15`, with suffixes
`-confirm.json` for rates and `-quality.json` for the cold gate.
The three launches used identical arguments apart from the speculative
configuration and counters. Across rank snapshots immediately before and
after the runs, temperatures were 47–55 °C, SM clocks 2,177–2,190 MHz and
one-minute CPU load 0.67–4.09 on 20 logical cores.

## E05 | Repeatability controls

The plain model also varied, so the first control replaces only the 157
W4A16 Humming projections in E02b's auto configuration with Marlin. Keep
the 104 native FP4 FlashInfer CUTLASS MLP linears. Repeat the strict cold
gate. For any promising setting, repeat 256-token greedy prose and code
three times each at the same seed (4020) with fresh cache salts. Check
full generated-token digests. Check DFlash separately against the resulting
plain reference, including the reasoning fingerprints. The aim is to find
a repeatable setting and quantify its cost. These controls cannot establish
which kernel operation caused an earlier difference.

The plain and seven-draft launches each **passed** the 12-sample serial
cold gate. The full 256-token digests matched within all four groups of
three repetitions. All 12 requests had zero cached tokens. The single
screen and the repetitions produced the same digest for each prompt.
At seven drafts all 23 assistant linears used Marlin.

| One 256-token screen | Prose T=0 | Code T=0 | Cold 4K | Cold 32K |
| --- | ---: | ---: | ---: | ---: |
| Marlin, plain | 39.20 | 39.10 | 4,599 | 4,332 |
| Marlin, seven drafts | 83.56 | 100.93 | 4,537 | 4,339 |

The strict **cross-mode** fingerprint comparison failed. Arithmetic
reasoning took 25 tokens with plain decode and 23 with seven drafts.
All visible output hashes, tool and JSON reasoning fingerprints matched
on the short probes. Long prose and code token sequences differed across
the two modes. This establishes repeatability only for the tested requests
within each configuration. Use the same configuration for comparisons.
The next step repeats the five-run protocol on the Marlin settings.

### DFlash comparison after the backend change

Fifteen drafts also passed the 12 serial cold checks and the six repeated
256-token generations. Its single screen measured 70.7 / 91.1 tok/s for
prose / code and 4,582 / 4,337 tok/s for cold 4K / 32K prefill. The
fingerprints differed from plain Marlin on arithmetic and JSON reasoning,
with the same final output hashes. A second plain launch passed against
the first plain reference.

| Five runs, tokens/s | Seven drafts | Fifteen drafts |
| --- | ---: | ---: |
| Prose T=0 | 70.7 (70.4–71.0) | 60.1 (59.9–60.4) |
| Code T=0 | 109.5 (109.0–110.0) | 118.2 (117.7–118.7) |
| Prose T=1 | 73.6 (70.1–80.3) | 63.1 (58.0–65.5) |
| Code T=1 | 91.3 (83.1–122.0) | 105.4 (102.5–137.0) |
| Reasoning T=1 | 124.7 (106.6–130.9) | 121.7 (111.3–134.7) |
| Cold 4,096 | 4,559 (4,543–4,623) | 4,554 (4,516–4,607) |
| Cold 32,768 | 4,334 (4,320–4,346) | 4,334 (4,317–4,363) |

Both settings passed all 35 measurements, with one unique token digest
per T=0 workload within each setting. The sampled step medians were
33.66 and 38.34 ms. Median committed tokens per step were 3.06 and
4.06. Median acceptance lengths for sampled prose, code and reasoning
were 2.49 / 3.10 / 4.22 and 2.43 / 4.07 / 4.73 respectively. Both took
7.56 s to first token on the median 32K request. The launcher defaults
to seven drafts for the shorter verification step and faster prose.
Fifteen had the better code median at both temperatures. The sampled
code distributions overlapped.

### Plain Marlin comparison

The matched plain launch passed 35/35 cases. The three configurations
each returned one unique digest per greedy workload across all five
512-token samples. Median step time was 25.69 ms for plain decode.
The seven-draft speedups were 1.89×, 2.35× and 3.21× for sampled prose,
code and reasoning. Across all 75 decode trials the maximum difference
between server and client rates was 0.031%. All 30 prefill cases had zero
cache hits and exact answers. The report stems for the matched runs are
`e05-m0b`, `e05-m7` and `e05-m15`.

| Five runs, tokens/s | Plain median (min–max) |
| --- | ---: |
| Prose T=0 | 39.0 (38.9–39.1) |
| Code T=0 | 39.0 (39.0–39.0) |
| Prose T=1 | 38.9 (38.8–38.9) |
| Code T=1 | 38.9 (38.9–39.0) |
| Reasoning T=1 | 38.9 (38.8–38.9) |
| Cold 4,096 | 4,591 (4,536–4,629) |
| Cold 32,768 | 4,364 (4,340–4,367) |

### Concurrency

Ran `scripts/quality_gate.py --cold --anthropic` once per draft count.
Each run returned 32/32 expected visible outputs over four probes, four
samples and two concurrency levels. All were uncached. All three **failed**
the strict comparison. The four concurrent requests varied on arithmetic
and Anthropic reasoning, plus JSON reasoning with plain decoding and
seven drafts. Tool fingerprints were stable. The serial subsets passed.
Reports use `e05-m0b-batches`, `e05-m7-batches` and `e05-m15-batches`.

## E06 | Native image input

Started with `TEXT_ONLY=0` and the seven-draft Marlin defaults. All ranks
remained healthy when the first client exited with signal 15 after five
responses. Discarded the incomplete check. Both live tests then passed,
including an inline PNG title transcription and a postal code preserved as
a string in the tool arguments. A fresh 12-sample cold serial gate passed
against the text-only reference, including reasoning fingerprints. No
video or multi-image capacity tests were run. The performance tables
use text-only launches.

## E07 | Rebuild the transport from public sources

The first source checkout used a local-only revision and failed to fetch.
Replaced it with public RiNGSiDE commit
`6606f7638aff044a8170e414818477679934a1c3`. Both patches had the same
SHA-256 digests as the originals. The fresh build verified the base tree,
both patched trees and the site listener change before compiling with
the CUDA 13.2 toolchain in the pinned Muse base image. A separate
`muse-glimmer-spark:source-v8` image kept the measured image unchanged.

- NCCL library SHA-256
  `9c43b531de8bdce03538141b5a7c34d07deb4401095d4f5a4165d14ab8896536`
- Image ID
  `f7829d9a797bd2237523e0b1bf2f6d4d4c9a9062c7e2f9109d2e1df85bdda7c8`
- Preflight and all four ranks passed the collective checks at four
  payload sizes. All 32 data channels logged NET/IB.
- All 12 serial cold probes passed against the seven-draft site reference.
  One 256-token screen produced identical generated-token hashes on both
  decode workloads and both retrieval cases. The new image measured 83.55
  and 100.76 tok/s for greedy prose and code and 4,507 and 4,319 tok/s
  cold at 4K and 32K. This single screen checks the rebuild. The matched
  performance numbers above use the original site library.

## E04 | Context sweep

Return to the site image, rerun the collective test and launch the CLI
defaults. For each exact size, run the repository's `recall-N` workload
with a new cache salt. The 10% lookup must be cold. The 50% and 90%
lookups must reuse at least 95% of the prompt. Verify input token IDs,
the exact code, a natural stop and the response token count. The largest
input reserves 640 tokens within the 1,048,576-token limit.

For a separate warm generation diagnostic, replace the question with the
benchmark prose or code prompt and trim or pad only the document tail to
preserve the exact rendered length. Use the same salt, require at least
95% cached and check the reported input length. Alternate the two tasks
for three runs each at T=1, with low reasoning effort, 512 output tokens
and seeds 4020, 4040 and 4060. Check the streamed rate against the server
rate and the speculation counters. The short and long generation prompts
differ in content. Draft acceptance can vary with both content and length.

Preflight, the four-rank collective test and all 12 serial cold checks
passed on the default launch. Each row below uses one document and three
lookups. Cold prefill is the input length divided by server time to first
token (TTFT). Warm decode columns show median tokens/s and ranges.

| Input tokens | Cold tok/s | TTFT | Min cached on repeat lookups | Warm prose | Warm code |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 4,354 | 7.53 s | 32,640 | 50.6 (47.9–51.3) | 83.6 (76.9–85.3) |
| 131,072 | 3,679 | 35.63 s | 130,944 | 29.0 (29.0–30.7) | 47.9 (45.0–51.6) |
| 524,288 | 2,288 | 229.17 s | 524,160 | 12.4 (11.9–12.5) | 16.8 (16.7–17.0) |
| 1,047,936 | 1,530 | 684.72 s | 1,047,808 | 6.4 (6.1–6.5) | 10.3 (9.7–11.5) |

All 12 exact lookups passed. The cold 1,047,936-token request used zero
cached tokens. The complete response arrived in 693.75 seconds. The
two follow-ups each reused 1,047,808 tokens. Their server TTFT was 0.45
seconds each, with 9.85 and 9.06 seconds to the complete response. This
is a retrieval check on one synthetic document per size. The other
32K rate in E05 uses five cold single-code prompts.

All 24 warm generations returned 512 tokens. The maximum difference
between server and streamed decode rates was 0.22%. The server recorded
zero preemptions. No GPU reported thermal throttling in the sampled
telemetry. The report stems are `e04-N`, where N is the input length.
These runs used a wrapper around the benchmark at `d531d3a` with
independent checks of the lookup responses and timing calculations.

## E08 | Reproduce the context probe and check the API

The CLI in `02d8b73` adds `--recall-decode-repeats`. It also checks
the exact prompt token IDs returned in every streamed generation. A fresh
`recall-32768` with three pairs at 512 output tokens reproduced all nine
prompt and output token hashes from E04, with the same cache counts.
Cold prefill was 4,359 tok/s and the warm prose and code medians were
50.0 and 83.7 tok/s. The report stem is `e08-verify`.

All four live API checks passed on this launch with a nominal 81,920-token
streaming prompt. OpenAI and Anthropic sent heartbeats during prefill. The
echo response included cache details and the numeric-looking postal code
remained a string in tool arguments.

The `final-c4` run used three repetitions of `prose:4:1 code:4:1` with
512 tokens per client. All 24 requests were cold. Each trial had overlapping
generation on all four streams. The aggregate rate counts tokens after
the first event in each stream over the span from earliest first to
latest last token event.

| Workload | Aggregate median tok/s (min–max) | Individual stream median tok/s |
| --- | ---: | ---: |
| Prose | 213.6 (212.1–215.8) | 55.2 |
| Code | 279.0 (227.1–308.3) | 77.6 |

## E09 | Split-KV for DFlash verification

In E04 the median prose verification step rose from 46.8 ms at 32K
to 206.6 ms at 512K. Median acceptance lengths were 2.35 and 2.57.
Try the existing Triton split-KV kernel on the 13 global layers. It packs
the eight query heads that share one KV head on a TP4 rank. The regular
SWA layers, DFlash draft attention and long prefill chunks stay on FA2.

First compare the unchanged kernel to a float32 reference on the actual
GB10 cache layout. Include irregular page tables, partial pages, padded
batches, CUDA graph replay with changed inputs, and a 1M-token sequence.
Compare kernel timing to FA2 on one rank. If sound, check dispatch and
repeat the serial gate, the short suite and the E04 context protocol on
the four-rank service. Compare the exact prompt digests. The selection
criteria are correct lookups and serial gate results, repeatable greedy
output within one configuration, improved long-context decode and no
substantial short-context regression. Compare strict cross-mode hashes
separately because the reduction order changes.

### Single-rank check

On spark1, use interleaved BF16 K and V with a token stride of 256,
128-token pages, head dimension 128 and query lengths 2 through 16.
The numerical checks passed against FP32 at absolute tolerance 0.004
plus relative tolerance 0.025. The 1,048,576-token case had RMS error
0.000352. A mixed batch passed after changing queries, page indices and
sequence lengths between CUDA graph replays. Peak PyTorch reserved
memory was 2.82 GiB. See `e09-one-gpu.log`.

The table gives median **microseconds for one global attention call**
over six groups of 12 CUDA graph replays per kernel. Whole-model rates
also include the remaining layers, projections, draft and collectives.

| KV length | FA2, 8 queries | Split-KV, 8 | FA2, 16 queries | Split-KV, 16 |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 49.56 | 26.84 | 49.57 | 28.86 |
| 32,768 | 721.90 | 59.57 | 745.35 | 67.07 |
| 131,072 | 2,907.91 | 328.35 | 2,907.66 | 324.32 |
| 524,288 | 11,689.37 | 1,156.17 | 11,822.33 | 1,176.10 |

### Four-rank verification

The Spark image `827805c93918` uses the site NCCL library from E01.
The [GPU test](tests/test_spark_attention.py) passed through the patched
vLLM dispatcher, including fallback on noncausal attention and replay
with changed query offsets. All four ranks passed the collective test,
logged eight NET/IB data channels each and selected global split-KV
with `SPARK_SPLIT_KV=1` and seven draft tokens.

The serial cold gate passed 12/12. Compared with E05 at the same draft
count, the 12 visible outputs matched. Arithmetic and JSON reasoning
hashes changed. The 35 five-run measurements all passed, and each
greedy task returned one unique digest across its five repetitions.

| Five runs, tokens/s | Seven drafts with split-KV | Fifteen drafts with split-KV |
| --- | ---: | ---: |
| Prose T=0 | 71.2 (71.0–71.5) | 69.6 (69.1–70.0) |
| Code T=0 | 112.9 (112.2–113.1) | 116.6 (116.1–117.3) |
| Prose T=1 | 70.8 (69.4–81.0) | 62.8 (60.0–71.6) |
| Code T=1 | 102.1 (97.3–119.3) | 115.5 (98.4–119.6) |
| Reasoning T=1 | 117.9 (108.9–128.5) | 142.0 (114.8–151.0) |
| Cold 4,096 | 4,583 (4,563–4,654) | 4,506 (4,420–4,675) |
| Cold 32,768 | 4,343 (4,329–4,349) | 4,343 (4,315–4,354) |

The fifteen-draft launch also logged the split-KV kernel on each rank
and all 32 NET/IB channels. It passed 35/35 measurements and returned a
single digest per greedy workload. All 12 serial answers and reasoning
hashes matched the equivalent E05 launch. The median sampled step was
38.47 ms and committed 4.44 tokens, compared with 33.76 ms and 3.43
tokens at seven drafts. Reports use `e09-s7-confirm` and `e09-s15-confirm`.

### Long documents

The `e09-s7-N` reports use the E08 CLI with the same prompts, seeds and
lengths as E04. Compare the median server rates of three 512-token runs
per workload. Check rendered prompt hashes for all nine requests at each
length and the visible answer hashes for all three lookups.

| Input tokens | Cold tok/s | TTFT | Warm prose tok/s | Warm code tok/s | Prose vs E04 | Code vs E04 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 4,344 | 7.54 s | 62.2 (60.6–71.8) | 105.9 (105.9–106.1) | 1.23× | 1.27× |
| 131,072 | 3,663 | 35.78 s | 59.3 (57.6–62.6) | 100.5 (97.4–105.1) | 2.04× | 2.10× |
| 524,288 | 2,284 | 229.56 s | 45.2 (43.1–49.4) | 79.2 (75.2–85.6) | 3.64× | 4.70× |
| 1,047,936 | 1,529 | 685.45 s | 32.3 (31.9–33.1) | 58.0 (49.8–59.2) | 5.04× | 5.62× |

All 36 rendered prompts matched E04, as did all 12 visible lookup answers.
The 24 warm generations each returned 512 tokens. Server and streamed
rates agreed within 1.09%. No preemptions occurred. The two follow-ups to
the largest document reached the first token in 0.46 s each and completed
in 3.74 and 3.50 s. Both reused 1,047,808 tokens.

The median verification step at 1M fell from about 375 ms to 71 ms.
Short sampled steps stayed near 34 ms (33.66 ms with standard FA2,
33.76 ms with split-KV). Acceptance varied with the generated text.
Use split-KV by default for the long-context gain. Preserve
`SPARK_SPLIT_KV=0` for direct comparison and plain decoding.

### Concurrency and visible outputs

The four E08 live API checks passed again. Three runs with four concurrent
512-token streams each measured aggregate 229.0 (223.0–231.2) tok/s for
prose and 256.4 (250.0–288.7) for code. Individual stream medians were
58.4 and 73.1 tok/s. The report stem is `e09-s7-c4`.

The combined cold gate **failed**. It passed 16/16 visible checks at one
request and 15/16 at four. One tool response added a sentence despite
instructions to return just the call. Its name, arguments, types and
finish reason were correct. Arithmetic, JSON and Anthropic reasoning
hashes varied concurrently. A separate ten-batch test repeated the same
tool probe with four clients, fresh cache salts and `tool_choice=auto`.
All 40 calls had the correct function and arguments, but 9 added text.
These results are stored as `e09-s7-batches` and `e09-s7-tool-repeat`.

With fifteen drafts, all 32 visible answers matched in the combined
test. The strict check failed on concurrent reasoning fingerprints for
arithmetic, JSON and Anthropic. A separate set of 40 concurrent tool
requests produced one extra sentence and 40 correct calls. The reports
are `e09-s15-batches` and `e09-s15-tool-repeat`. These small repeats
probe sensitivity to batching. They do not predict a production error rate.

The fifteen-draft run at 131,072 tokens passed all three lookups on the
same document as the seven-draft comparison. It measured 3,671 tok/s
cold with a 35.70 s TTFT, 55.6 tok/s warm prose and 103.7 tok/s warm
code (`e09-s15-131072`). Seven drafts gave the better prose median at
both short and 128K lengths. Fifteen gave faster short code and reasoning.

## E10 | Separate single-sequence and batched attention

Restart the seven-draft server with the same image `827805c93918` and
the same settings. Compare standard attention and forced split-KV on
the unmodified `quality_gate.py` tool prompt. Run 20 batches of four
requests per launch at temperature zero with a fresh salt per request.
All cache counts must be zero and response IDs unique. Count both
correct typed calls and compliance with the no-text instruction.

| Mode | Serial cold gate | Correct calls | Calls with extra text |
| --- | ---: | ---: | ---: |
| Standard FA2 | 12/12 | 80/80 | 0/80 |
| Forced split-KV | 12/12 | 80/80 | 19/80 |

Each restart reproduced its original serial fingerprints. The standard
launch also returned all 32 visible outputs in the combined test, with
variation in concurrent reasoning. The repeated probes use
`e10-stock`, `e10-stock-b`, `e10-split` and `e10-split-b`.

Two separate checks on the forced split-KV launch changed only the
requested tool selection. With `tool_choice="required"`, all 48 requests
across 12 batches passed. Naming the function also returned 8/8 correct
calls without text, but all eight had a different finish reason than
the gate requires. These are diagnostics. They do not replace the
automatic tool selection checks above.

### Automatic dispatch

Try `SPARK_SPLIT_KV=auto` for one represented sequence per attention
batch. Use standard FA2 for larger or padded batches. Two offsets in
`cu_seqlens_q` identify a single sequence without reading device data
back to the CPU. Retain the explicit modes for comparable measurements.
The single-GB10 checks passed for the new image `d820a35ea6b8`, including
automatic dispatch on single and mixed batches, the numerical reference,
and forced split-KV graph replay.

All four ranks passed the collective test and logged global split-KV.
The 12 cold serial fingerprints matched E09. All 32 visible answers in
the combined gate were correct. The strict comparison still failed
because four simultaneous clients produced different reasoning traces
for arithmetic, JSON and Anthropic Messages.

The same automatic tool probe now passed 80/80 across 20 batches of
four. A second check sent a tool request with three short generations
capped at 4, 12 and 24 tokens. The tool request finished last in each
of 12 trials. All 12 returned exactly the required call with no extra
text, even as the other requests finished early. All prompts were cold.
Reports use `e10-auto`, `e10-auto-batches`, `e10-auto-tool-repeat` and
`e10-auto-stagger`.

## E11 | Confirm the final image

Use the site library and image
`d820a35ea6b80a6d905e49c9b1e85011b10b054df8e40e5abe5127adfdf171d1`.
Use automatic attention selection for DFlash. The single-request
measurements follow E05 and E08. This is the source of the default
seven-draft row in the [performance tables](spark/README.md#measured-performance).
The plain comparator comes from E05 and the fifteen-draft comparator
comes from E09. Both use the same single-request kernel choices as the
corresponding modes in the final image. Only the seven-draft sweep was
repeated on the final image.

### Default seven-draft server

All 35 short cases passed and returned the same generated token hashes
as E09. Both greedy prompts returned identical tokens over five cold
repetitions each. The 25 decode measurements agreed with client
stream rates within 0.03%. The median sampled verification step took
33.91 ms with 3.43 committed tokens per step.

| Five runs, tokens/s | Seven drafts |
| --- | ---: |
| Prose T=0 | 71.0 (70.8–71.3) |
| Code T=0 | 112.7 (112.4–113.0) |
| Prose T=1 | 70.7 (68.9–80.6) |
| Code T=1 | 101.3 (97.2–118.6) |
| Reasoning T=1 | 117.7 (109.0–127.9) |
| Cold 4,096 | 4,510 (4,451–4,579) |
| Cold 32,768 | 4,323 (4,318–4,331) |

| Input tokens | Cold tok/s | TTFT | Warm prose tok/s | Warm code tok/s | Prose vs E04 | Code vs E04 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 4,322 | 7.58 s | 61.9 (60.1–71.2) | 105.7 (105.2–106.1) | 1.22× | 1.26× |
| 131,072 | 3,645 | 35.96 s | 58.8 (57.0–62.3) | 96.6 (95.9–103.9) | 2.03× | 2.02× |
| 524,288 | 2,268 | 231.15 s | 44.7 (42.5–48.9) | 78.1 (73.5–84.0) | 3.59× | 4.64× |
| 1,047,936 | 1,527 | 686.06 s | 32.7 (32.3–33.3) | 58.9 (50.1–59.4) | 5.09× | 5.70× |

All 36 prompt and generated-token hashes matched the forced split-KV run,
including all 12 exact lookups. The 24 streamed rates agreed with server
rates within 1.35%. The longest cold prompt had zero cached tokens.
Both follow-ups reused 1,047,808 tokens. The reports are
`e10-auto-confirm` and `e10-auto-N`.

### Prefix replay and streaming

We repeated the same 32,768-token lookup four times at temperature zero,
with seed 4020 and one fresh cache salt shared by the four requests.
The first request had zero cached tokens. The next three reused 32,640
tokens each. All four returned the exact answer and the same 51 generated
tokens. Time to first token fell from 7.601 s to a warm median of 80 ms
(75–83 ms). End-to-end time fell from 8.140 s to 0.610 s. This checks one
identical prompt. See `e11-prefix-32768.json`.

All four live streaming checks passed. In `e10-auto-c4`, four clients
each generated 512 tokens from a cold prompt at temperature one. We
measured three batches per workload. The aggregate rate counts tokens
after each stream's first event over the interval from the earliest
first token to the latest last token. Per-stream medians cover all
twelve requests per workload.

| Workload | Aggregate median (range), tok/s | Per-stream median, tok/s |
| --- | ---: | ---: |
| Prose | 220.8 (219.2–226.5) | 57.6 |
| Code | 252.9 (239.4–332.2) | 82.5 |

### Test scope

The selected host suites passed 119 tests with 12 skips, including the
mocked RTX launcher tests. Two GB10 dispatcher tests passed on spark1.
The portable vLLM image subset passed 37 tests with five skips. Ruff,
ShellCheck and Bash syntax checks passed.

The entire RTX suite cannot run in the Spark image. Six test modules
require missing RTX-specific components for body fusions, trees, the
two-stage head, KV offload, scheduling or SM120 decode. Four more
assertions depend on the RTX fusions or early tensor release. The bare
host also lacks the container's PyTorch and vLLM dependencies. The
original RTX deployment was not tested on live RTX hardware.

## E12–E15 | Where time goes on the switchless ring

These screens started from `13b5628` with seven drafts, Marlin, automatic
split-KV, BF16 KV, 4,096-token chunks, four slots and the 1M limit. The
weights and the four-node fabric were unchanged.

- **E12.** A CUDA graph node trace on spark1 captured 90,274 kernel
  executions across prose, code and prefill. In the short code burst
  the GPU was busy for 97.3% of elapsed time. The native FP4 MLP kernels
  accounted for 40.6% of summed kernel time, NCCL BF16 all-reduce 26.6%
  and Marlin 22.3%. Profiling perturbs timing. The serving comparisons
  below ran without a profiler.
- A 4,096-row BF16 reduction moves a 52 MiB tensor per rank. Two
  four-channel CUDA graph tests gave median times of 3.61 and 3.63 ms.
  Limiting NCCL to two channels took 6.38 ms. Forcing Simple protocol
  or changing the buffer size changed some BF16 results. We kept the
  original transport. A smaller split-KV attention tile also changed
  BF16 results. Unrolling the merge saved about 9–11 µs per global layer
  at 4K and 32K, under 0.15 ms across all 13 layers.
- **E13.** Restricting server containers to the ten higher-frequency CPU
  cores on each host preserved all nine token streams. It slowed all six
  paired 256-token decode runs and one of three 4K prefills.
- **E14.** Across 45 timed samples, changing the CUTLASS gate-up tactic
  gave 315.10 µs per MLP pair (312.00–341.89), against 316.13 µs
  (314.05–337.60). CuTe DSL gate-up with the original down projection
  took 307.71 µs against 316.10 µs and matched 12 synthetic cases.
  Several replacement down projections changed BF16 values under scale
  stress. We left the server kernels unchanged.
- **E14–E15.** A short arithmetic request arriving 300 ms into a 26K
  prefill waited 5.77–5.79 s for its first token. Setting vLLM's
  `--long-prefill-token-threshold 512` cut this to 1.68 s in one trial
  but slowed the long request by about 17% in both code streaming tests.
  The recipe's Muse scheduler delivered the arithmetic answer's first
  token in 0.73 s. This prompted the paired measurements in E17.

## E16 | Reusing a document after a correction

In the original image, the default retention interval of zero reused no
tokens in one 16K and one 32K edit. With
`--prefix-cache-retention-interval 4096`, the same prompts reused 12,288
and 28,672 tokens. The primer, corrected reply and cold control matched
the release token hashes in both pilot pairs.

We then used seeds 4100 through 4180 in increments of 20. Each trial
changed one digit about 90% through an exact-length prompt. A primer
and the edit shared a new salt. A separate cold control used identical
edited token IDs and its own salt. We alternated which corrected
request went first. All 30 replies stopped naturally with the expected
code. Each cell below gives the median and range in seconds. First
token uses server time from scheduling. Full reply uses client wall time.

| Tokens | Cold first token | Reused first token | Cold full reply | Reused full reply |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 3.68 (3.66–3.68) | 0.92 (0.91–0.93) | 4.33 (4.18–4.57) | 1.65 (1.45–1.84) |
| 32,768 | 7.55 (7.53–7.61) | 0.99 (0.98–0.99) | 8.29 (7.94–8.46) | 1.75 (1.40–1.92) |

Nine of ten edited outputs matched every cold output token. At 32K,
seed 4160 used 60 tokens with reuse and 56 cold. Two extra diagnostic
pairs, one per order, reproduced both hashes. A separate 131,072-token
trial reused 114,688 tokens, giving 5.29 s to first token and 6.13 s to
completion, versus 35.77 s and 36.58 s cold. That pair matched exactly.
All 12 serial cold checks and four standalone prompts matched the
original image, including reasoning. No preemptions occurred. The extra
checkpoints can displace other cached documents. We kept this opt-in.

## E17 | Short requests during a long prefill

We installed the same image (`f11546f67437`) on all four hosts under
`muse-glimmer-spark:interactive-v8`. All ranks passed the collective
smoke test. The launcher selected the same scheduler on every rank.
Each reported eight IB data channels and used automatic split-KV. We
left periodic checkpoints off for both schedulers.

For each workload we ran native scheduling on seeds 4100 and 4120,
then `PREFILL_YIELD=short` on all five seeds, then native on 4140,
4160 and 4180. Each group started with two warmups. Every measured
request had zero cached tokens. We verified actual overlap and used
client timestamps. The arithmetic question arrived 300 ms into a
26,431–26,529 token prefill. The two streaming cases used a 24,576-token
document and a 256-token code stream. The second request arrived 300 ms
after the document started or just after the first code token. Each
duration starts at that request's own submission.

| Client time in seconds, median (range) | Native | Short |
| --- | ---: | ---: |
| Short first token | 5.81 (5.76–5.89) | 0.74 (0.72–0.75) |
| Short full reply | 6.12 (6.08–6.21) | 0.94 (0.93–0.96) |
| Document with short reply | 6.76 (6.60–6.89) | 7.05 (7.02–7.18) |
| Code first, 128 tokens | 7.34 (7.29–7.50) | 3.31 (3.29–3.32) |
| Code first, 256 tokens | 8.84 (8.53–9.30) | 6.76 (6.73–6.77) |
| Document arriving second | 6.47 (6.34–6.74) | 9.36 (9.24–9.38) |
| Code second, 128 tokens | 7.04 (6.98–7.23) | 3.02 (2.99–3.03) |
| Code second, 256 tokens | 8.55 (8.46–8.63) | 6.47 (6.46–6.49) |
| Document arriving first | 6.20 (6.08–6.62) | 9.43 (9.36–9.52) |

When code arrived second, its first token came at 0.72 s instead of
5.39 s, but the median longest gap between streamed events grew from
54 ms to 1,003 ms. When code arrived first the gaps were similar at
986 ms and 999 ms. The scheduler exchanges faster interactive responses
for longer document completion times, particularly with sustained
generation. The launcher defaults to native scheduling.

### Quality checks

The 20 standalone references (four prompts at five seeds) matched
between schedulers. We compared each of the 30 overlapping responses
per mode with its standalone reference, counting both code arrival
orders. With `short`, **30/30** matched every generated token. With
native scheduling, 9/30 did, including none of the ten code streams.
All arithmetic and document answers were correct. Code samples reached
the requested 256 tokens. We compared the text without executing it.

Both modes matched all 12 strict serial results and all 32 visible
answers across one and four clients. Neither passed strict reasoning
repeatability under concurrency. In a separate single-request check,
all five 512-token generation digests and the 4K lookup matched between
schedulers. The 32K lookup gave the same correct answer and the same
61-token length but a different generated-token hash in both the pilot
and the installed image.

Four harder 8K lookups had a 1,024-token limit including reasoning.
We checked identical rendered prompts in each mode. A cutoff failed
the lookup. The separate-salt column still used four concurrent clients.

| Scheduler | Serial | Shared salt | Separate salts |
| --- | ---: | ---: | ---: |
| Native pilot | 2/4 | 3/4 | 2/4 |
| Short pilot | Untested | 1/4 | 4/4 |
| Native installed | 2/4 | 3/4 | 4/4 |
| Short installed | 4/4 | 4/4 | 4/4 |

These are repeated runs of the same four prompts. The counts varied
between runs. They do not establish an accuracy improvement.

## E18 | Two rounds of neighbor exchange

We tested sending unmodified BF16 contributions to both neighbors,
relaying half of the opposite host's values in each direction and
adding locally in the same order as the ring. This doubles the bytes
sent per rank. All four ranks matched NCCL bitwise on eager and changed
CUDA graph inputs. After an eight-second warmup we alternated paired
graphs with 24 operations per replay. Times are medians of the slowest
rank in each pair, in µs per operation.

| Point-to-point protocol | Pairs | Rows | NCCL ring | Neighbor exchange |
| --- | ---: | ---: | ---: | ---: |
| LL | 11 | 8 | 124.8 | 156.5 |
| LL | 11 | 16 | 115.6 | 198.7 |
| Simple | 31 | 8 | 94.8 | 99.0 |
| Simple | 31 | 16 | 139.1 | 211.5 |

One-row results were inconclusive. The alternative won 6/11 and 15/31
pairs. The two speculative verification shapes both favored the
existing ring, so the serving path retains NCCL all-reduce.

## E19 | Matched edits with retention off and on

We repeated the E16 trials on the same release image with the default
interval of zero. The new `--edit-control` option records the cold
control, alternates request order and checks rendered prompt IDs.
Each arm used ten documents and 30 requests. These comparisons pair
the same role across settings, keeping the edit in the primer's session.

| Input tokens | Checkpoint interval | Reused tokens | First token, median (range), s | Full reply, median (range), s |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 0 | 0 | 3.79 (3.74–3.80) | 4.49 (4.30–4.73) |
| 16,384 | 4,096 | 12,288 | 0.92 (0.91–0.93) | 1.65 (1.45–1.84) |
| 32,768 | 0 | 0 | 7.78 (7.76–7.80) | 8.57 (8.21–8.69) |
| 32,768 | 4,096 | 28,672 | 0.99 (0.98–0.99) | 1.75 (1.40–1.92) |

All 30 rendered prompt hashes and all 30 generated token hashes matched
across settings. Both arms showed the same discrepancy between the
edited and fresh-salt answers for seed 4160 at 32K, even when both
requests reused zero tokens. Switching on the checkpoints preserved
the results in this test. Simultaneous high-memory workloads remain
untested with periodic retention.

## E20 | Prefill lookahead

We tested whether the single in-flight prefill in `MuseScheduler` caused
the 32K reasoning difference in E17. We let the scheduler queue another
chunk and repeated the five E15 pilot cases at seed 4020. All eight
output hashes matched the original Muse scheduler, including the 32K
lookup that differed from native. The short answer took 1.87 s instead
of 0.93 s. Its document took 7.08 s instead of 7.07 s. Code arriving
second took 7.46 s instead of 6.46 s. We kept the one-chunk limit.

## E21 | Larger prefill chunks

We doubled the native scheduler budget to 8,192 tokens for one cold
trial per case. The 32K lookup slowed from 4,341 to 4,119 tok/s. The
answer was correct but the output hash changed. When a 24K document
arrived during code generation, the longest pause between code events
increased from 0.97 s to 2.02 s. We kept 4,096 as the default.

## E22 | Fuse the sandwich norm and NVFP4 input packing

Each 4,096-row chunk previously wrote a 52 MiB BF16 input and read it
back for the MLP's gate-up projection in each layer. We kept both RMS
reductions, BF16 rounding and the original CUTLASS GEMM. The new
[Triton kernel](spark/fused_prefill.py) emits the residual, packed
activation bytes and swizzled scales directly. Only one full prefill
in the tested TP4 configuration can use this path. It defaults to off.

The microbenchmark ran 45 shuffled CUDA graph samples with a 192 MiB
cache eviction. Median time per pair fell from 1,320 µs to 814 µs.
The residual, E2M1 payload and E4M3 scales matched bitwise on six
synthetic 4K cases. We then enabled comparisons after server warmup.
All **416** comparisons passed across four ranks, 52 layers and two
real chunks per rank. These comparisons ran separately from timing.

For the pilot we started three fresh servers using the E11 image.
Only the middle server had the new code in its disposable container.
We used native scheduling, no periodic checkpoints, seven drafts and
zero cache hits. The first server took seeds 4400, 4420 and 4440.
The second ran all five seeds. The third ran 4460 and 4480.

| Cold prompt | Original tok/s, median (range) | Fused tok/s, median (range) | Median first token, original → fused |
| ---: | ---: | ---: | ---: |
| 4,096 | 4,556 (4,524–4,626) | 4,718 (4,622–4,768) | 899 → 868 ms |
| 32,768 | 4,338 (4,320–4,356) | 4,461 (4,439–4,500) | 7,553 → 7,345 ms |

All ten pairs ran faster and matched every generated token. All 12
cold serial API checks matched the E11 image, including reasoning.

### Installed kernel

We installed image `3476c95deda7` as `muse-glimmer-spark:fused-v8`.
All four hosts passed preflight and the collective test. The 59
in-image tests passed on spark1, including changed-input GPU graph
replay. A negative check correctly detected the missing kernel on
the old image. All four ranks logged the new path with
`SPARK_FUSED_PREFILL=1`. Production dispatch uses the actual query
length and CPU offsets to exclude padded and mixed batches.

On the installed image, we ran the same five pairs with fusion on,
then off after a fresh start. Each arm used the native scheduler
and no periodic checkpoints. Every generated token matched, and all
ten lookups per arm returned the expected answer with zero cache hits.

| Input tokens | Off tok/s, median (range) | On tok/s, median (range) | Median first token, off → on | Faster pairs |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 4,570 (4,429–4,597) | 4,679 (3,753–4,763) | 896 → 875 ms | 4/5 |
| 32,768 | 4,366 (4,342–4,376) | 4,444 (4,422–4,472) | 7,505 → 7,373 ms | 5/5 |

The first full 4K chunk after startup took 1,091 ms to first token.
The benchmark warms up twice on short code requests, which do not
exercise the new kernel. The other four 4K calls took 860–878 ms.
We included the first measurement. Each arm matched the 12 serial
probes, including reasoning. Five separate 512-token generation
streams at seed 4020 matched E11 and their individual decode rates
were within 1% of the original rates. The fusion only affects prefill.

We repeated the E11 131,072-token document once. Cold time to first
token was 34.97 s versus 35.96 s in E11. All nine rendered prompts
and generated sequences matched the earlier run, including three
exact lookups and six 512-token follow-ups. All eight follow-ups
reused 130,944 tokens. We did not repeat the 512K and 1M comparisons.

Both settings reproduced all 32 visible E11 results across one and
four clients, including Anthropic Messages. Each reproduced 26/32
reasoning fingerprints against E11. Strict repeatability under
concurrency failed in both cases. Neither run showed preemptions.

## E23 | Shorter chunks for interactive scheduling

We repeated E17 on the same installed image with `PREFILL_YIELD=short`
and `MAX_NUM_BATCHED_TOKENS` set to 2,048 and then 1,024. All 30
requests in each column were cold. The same five seeds were used per
workload. The last two rows measure the longest gap between streamed
code events per request.

| Median client time in seconds | Native 4K | Short 4K | Short 2K | Short 1K |
| --- | ---: | ---: | ---: | ---: |
| Short first token | 5.81 | 0.74 | 0.27 | 0.28 |
| Short full reply | 6.12 | 0.94 | 0.47 | 0.50 |
| Document with short reply | 6.76 | 7.05 | 6.96 | 7.27 |
| Code first, 256 tokens | 8.84 | 6.76 | 4.77 | 3.97 |
| Document arriving second | 6.47 | 9.36 | 9.17 | 9.41 |
| Code second, 256 tokens | 8.55 | 6.47 | 4.50 | 3.88 |
| Document arriving first | 6.20 | 9.43 | 9.32 | 9.43 |
| Code first, longest pause | 0.986 | 0.999 | 0.509 | 0.278 |
| Code second, longest pause | 0.054 | 1.003 | 0.505 | 0.277 |

With 2K chunks the five short answers finished in 0.46–0.49 s and
the code streams finished in 4.76–4.79 s or 4.50–4.52 s, depending on
arrival order. All 30 generated sequences matched their 2K standalone
references. Compared with 4K standalone references, all five arithmetic
responses, all ten code samples and three of the 15 document responses
matched every token. All lookups returned the correct code. The strict
serial gate matched 12/12 including reasoning. These measurements do
not cover general model quality.

At 1K, all 30 responses matched their 1K standalone references.
Compared with 4K, all five arithmetic outputs, all ten code streams
and two of 15 document replies matched all tokens. All 15 document
replies returned the right code. All 12 serial checks
matched the release. In the single 32K prefill pilot, short scheduling
delivered 4,223 tok/s at 4K, 4,228 at 2K and 4,159 at 1K.

### Arrival time sensitivity

We repeated the two document-first cases once at each additional delay
with seed 4100. Each number is the full response time from submission
of the second request. All 24 responses matched standalone generation
at the same chunk size. The 300 ms results above depend on where the
arrival falls within a prefill chunk.

| Delay | Request | Short 4K | Short 2K | Short 1K |
| ---: | --- | ---: | ---: | ---: |
| 100 ms | Arithmetic | 1.16 s | 0.70 s | 0.46 s |
| 650 ms | Arithmetic | 0.58 s | 0.57 s | 0.38 s |
| 100 ms | Code | 6.68 s | 4.70 s | 3.83 s |
| 650 ms | Code | 6.14 s | 4.64 s | 3.71 s |

## E24 | Four simultaneous document edits

We submitted four independent 32,768-token prompts from E19 at once,
then four corrected prompts at once, then four fresh-salt controls.
Seeds were 4100, 4120, 4140 and 4160. Each original and correction
shared a unique session salt. Rendered prompt hashes matched the
serial run. Each batch had four distinct responses and all four
client time windows overlapped. A test driver stopped after the first
batch in the original run. We excluded it and restarted the three
batches with fresh salts. Both configurations below used the same
image, native scheduler, 4,096-token chunks and fusion off.

| One batch per setting | Retention off | Every 4,096 tokens |
| --- | ---: | ---: |
| Time to finish all four originals | 31.189 s | 31.985 s |
| Time to finish all four edits | 32.454 s | 5.415 s |
| Median individual edit time | 32.156 s | 5.019 s |
| Reused tokens per edit | 0 | 28,672 |
| Time to finish all four fresh-salt controls | 31.433 s | 31.965 s |

All 24 lookups returned the expected answers. Each setting reproduced
one of four full edited token sequences against its own fresh-salt
controls. Between settings, none of the four edited sequences matched
including reasoning. Original and control batches each matched one of
four sequences. Neither server reported preemption. This checks four
documents totaling 131,072 input tokens. It does not measure cache
capacity or eviction rates near the 1M limit.

### Combined settings

We also tested the 4,096-token checkpoints with `PREFILL_YIELD=short`,
`SPARK_FUSED_PREFILL=1` and 4,096-token chunks on the same image.
All four simultaneous edits reused 28,672 tokens each and finished in
6.05 s. All 12 answers were correct. None of the four corrections
matched its fresh-salt control including reasoning. No preemptions
occurred. We did not observe a further speedup on this batch.

For seeds 4100 and 4120, all 12 serial requests across the E19 16K
and 32K trials retained the original generated tokens. The 32K edits
took 0.96 s and 0.99 s to first token. The 12 overlapping requests
from E17 at those seeds all matched their standalone runs. The two
short replies finished in 0.91 s each. The combined profile passed
all 12 strict serial checks and returned the expected 32 visible
outputs across one and four clients. Concurrent reasoning varied.

## E25 | Intermediate draft lengths

We tested five and eleven DFlash drafts with a temporary launcher.
Both ran the same E11 image, native scheduler, block rejection sampler,
BF16 KV and automatic split-KV. We changed the draft count and its
graph cache directory. We confirmed the actual number of drafts
verified per step from the request counters. The shipping launcher
still accepts zero, seven and fifteen drafts.

Each cell is the median of five cold 512-token generations at the
same seeds as E11. We ran two seeds first, then three more per
setting. The step column covers all 15 sampled generations at each
setting. Rates exclude the first token. The seven and fifteen rows
come from E11 and E09 respectively.

| Drafts | Greedy prose | Greedy code | Sampled prose | Sampled code | Sampled reasoning | Step, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 76.8 | 109.6 | 70.2 | 103.2 | 120.0 | 32.74 |
| 7 | 71.0 | 112.7 | 70.7 | 101.3 | 117.7 | 33.91 |
| 11 | 57.3 | 87.5 | 66.9 | 109.7 | 125.4 | 37.37 |
| 15 | 69.6 | 116.6 | 62.8 | 115.5 | 142.0 | 38.47 |

Both experimental settings passed the 12 serial checks and matched
all 32 expected visible responses in the combined API check. Both
failed strict concurrent repeatability. Relative to seven drafts,
serial reasoning changed on arithmetic with five drafts and on JSON
with eleven. Neither setting reproduced any of the 25 complete
seven-draft generation sequences. Each greedy prompt was repeatable
within a setting. A higher rate on different output tokens does not
establish a speedup for identical work.

We checked the greedy prose result on six new prompts covering fiction,
science, a proposal, history, a field guide and dialogue. Each prompt
ran once per setting at each temperature with the same seed, no cached
tokens and 512 generated tokens. Five drafts beat seven on three of
six prompts at temperature zero and four of six at temperature one.
The median paired rate changes were +1.0% and +2.9% respectively.
At temperature one, five drafts lost 14.0% on the proposal and gained
12.5% on the history essay. All 12 pairs differed in generated tokens.
We did not score writing quality.
