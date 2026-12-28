# Serving experiments on one RTX 5090

These measurements cover recipe v3 scheduling and caching, and recipe v4
[native SM120 NVFP4 prefill](#native-sm120-nvfp4-prefill).

For mixed workloads, set `PREFILL_YIELD=short` before starting the server.
Leave it off for dedicated bulk jobs. The default uses vLLM's own scheduler.
Both modes keep the published target and DFlash-2 checkpoints, quantization,
KV formats, sampling and rejection method from v2.

## Where the time goes

![Median completion time of interactive and long requests, in seconds](assets/serving-latency.svg)

The left side measures what the interactive client waits. The right side
shows the cost to the long request. Each pair uses the same prompts on v2
and on v3 with `PREFILL_YIELD=short`.

- **Short reply.** A client submitted a simple arithmetic question 300 ms
  after the start of a cold vault-code lookup. There were five repetitions
  near 26K tokens and three near 105K. Both answers had to be exact.
- **Code.** A 512-token, greedy code reply ran alongside an exact 105,000-token
  lookup, three times in each arrival order. The code time ends on receipt
  of token 512 and includes hidden reasoning. Sending the code first means
  submitting the lookup as soon as the first code tokens arrive.
- **Tools and lookups.** Eight queued clients arrived over 7.8 seconds per
  lookup, repeated three times. The chart pools the 24 interactive durations.
  Tool names and typed arguments had to match. The model's output was never executed.
- **Warm follow-ups.** One or three clients reused a saved prefix of roughly
  28K to 34K tokens, leaving 51 to 59 new tokens. Each concurrency ran three
  times. The chart uses the median over three or nine interactive requests.

Longer replies cost the lookup more time. At 2,048 generated code tokens the
reply took 8.73 s with the lookup first and 8.85 s with code first. The same
v2 trials took 19.27 s and 17.94 s. The lookup itself took 19.45 s and
19.21 s with bounded turns, up from 15.62 s and 15.08 s. These longer
trials have just two repeats per order.

### Arrival time matters

We also varied the delay over 24 paired trials during roughly 53K-token
cold prefills. Each trial measured the slowest short reply. With one
client, median completion fell from 4.22 s to 0.21 s. With three clients
it fell from 4.21 s to 0.34 s. The longest wait across all 48 short
requests was 0.63 s with bounded turns. We confirmed the overlap from
client timestamps and server durations for every request.

### Why bounded turns help

With one chunked prefill in flight, the opt-in scheduler lets the engine
check for new arrivals before queuing the next chunk. At a boundary it can
give a waiting request a turn, including a long cached prefix with a short
uncached tail. vLLM still handles prefix lookup, allocation and verification.
The extra admission check rounds each prompt up to a whole KV block and
rechecks the next candidate after a skipped or admitted request. It also
allows room for up to two scheduling budgets of new output per request.
When the nominal sizes would exceed the pool, the scheduler asks the KV
allocator how many more blocks the request needs after prefix sharing.

Once prefill and decode overlap, the scheduler alternates up to 24 decode
steps with one prefill step. A decode step can deliver several tokens.
The earlier experiment that yielded for admission alone got the first
code tokens out quickly, then left the stream idle for about 15 seconds.
Time to 128 and 512 tokens exposed the stall. The policy cannot guarantee
latency when every slot is occupied or memory is exhausted.

The allocator tests also cover an oversized waiting prompt behind a
grammar that is still compiling. With the async engine, a skipped request
can reveal another candidate in the same scheduler pass. The test uses a
real vLLM KV allocator with synthetic model outputs. Results from this
fixture describe admission and preemptions. GPU timing requires a live run.

### When two prompts do not fit together

We set the context limit to 131,072 tokens and the KV budget to 1,100 MiB
for a repeatable pressure test. The resulting 138,533-token pool could hold
either cold 105,000-token lookup, but not both. The second arrived two
seconds after the first. An arithmetic request arrived at 4.2 seconds.
Timing bounds confirmed that the second lookup was still waiting when
the short request entered the queue. Each setting ran three times.

The short reply took a median of 26.62 s on v2 and 26.68 s on default v3.
With bounded turns, one group of short requests may pass a long waiter
once while another prefill is in progress. This cut the median to
**0.51 s** (0.45–0.62 s). The first lookup took 15.64 s and the second
took 28.97 s, compared with 15.53 s and 29.00 s on v2. Both versions
answered all nine questions correctly, with zero preemptions. Six of nine
output sequences matched v2 exactly. All three second lookups differed
in their generated tokens despite returning the same requested codes.

vLLM's full-input reservation checks whether a prompt can fit. It does
not allocate every prompt block up front. Turning it off increased the
short median to 29.48 s and caused 11 preemptions. A 2,048-token prefill
threshold alone gave 13.25 s with zero preemptions. Combining both changes
caused 15 preemptions. The second lookup had already started when the short
request arrived in all three combined trials, so they cannot measure the
same queue delay. Both settings remain at their upstream defaults.

The headroom check rolls forward as a response grows. It cannot reserve
arbitrarily long future generations. In a separate CPU stress test with
simulated acceptance of 15-token drafts and a small pool, a 720-token
generation still caused one preemption. The stock scheduler had two.

## Editing an existing prompt

![Median time to the updated answer with default retention and 8,192 or 4,096 tokens between checkpoints](assets/edit-reuse.svg)

The global KV cache can reuse a matching prefix only where the sliding-window
layers also have the state needed to resume. By default an unchanged document
followed by a new question reused 104,960 of 105,010 tokens. Changing one code
earlier in that document missed the cache entirely.

With `PREFIX_CACHE_RETENTION_INTERVAL=8192`, a change about 2,048 tokens
from the end reused 98,304 tokens. Median client completion fell from
15.66 s to 1.73 s. Edits at 75% and 25% took 6.23 s and 13.15 s respectively.
The 4,096-token setting reused 102,400 tokens near the end and finished in
0.91 s. All three configurations used `PREFILL_YIELD=short`, three repeats at
32K and 105K, and a separate check with a fresh cache salt. The edits branched
from the same document in order from latest to earliest, so earlier requests
could refresh shared blocks.

The separate `edit-105000` benchmark changes a code at 90% in a fresh session
for each pair. The median time to the updated answer fell from 15.62 s to
3.31 s, with 90,112 tokens reused. At 32K the corresponding times were 3.75 s
and 1.28 s. Each measurement used three trials and required the exact new code.
Including the six pairs of original and edited lookups, all 43 output sequences
per configuration matched the control token for token, including reasoning.

### Keeping two large documents active

We loaded two 262,130-token documents with independent cache salts, then
sent one follow-up to each and changed a code at 75% in each document.
The six requests ran serially. All ordinary follow-ups reused 262,080 tokens
at every setting and finished in 1.05 to 1.15 seconds.

At 8,192 tokens between checkpoints, both edits reused 188,416 tokens.
They took 26.08 s and 26.05 s. With the default or the denser 4,096-token
checkpoints, both edits missed and took 62.40 to 62.49 s. All six output
sequences per setting matched. This is one run per setting with a fixed
request order. Denser checkpoints help some single-document edits but can
evict useful state when several documents share the pool.

## How to reproduce the measurements

See [validation](docs/validation.md). Use one model process at a time, an idle
GPU, an identical cache history for shared-prefix tests and a fresh cache
salt for each cold request. Run the scripts from the same checkout against
both images. The performance screen uses two warmups, five repetitions and
512 tokens per decode. Its client wall rate includes prefill. The historical
[1,024-token v2 runs](CHANGELOG.md#v2) use a different cap.

Hardware and software for this run were an RTX 5090, driver 595.112.07,
vLLM `bbeefbde4` and FlashInfer 0.7.7. The server used a 1,048,576-token limit,
four slots, a 4,096-token scheduling budget unless stated, BLNHC layout, NVFP4 global KV,
BF16 sliding-window and draft KV, and 15 probabilistic DFlash-2 proposals
with block rejection. Each tested image had 1,876,428 GPU KV tokens with
vision enabled and these settings. vLLM initially reported 10.24 GiB
available. After graph capture and warmup it committed 33,104 blocks of
256 KiB each, or 8.08 GiB. This pool can hold one full window. Two
independent full windows require more capacity.

## At the native context limit

These runs used 4,096-token chunks. With vision enabled and
`PREFILL_YIELD=short`, we sent a 1,047,936-token document and reserved 640
output tokens. Three questions asked for exact
eight-digit codes at 10%, 50% and 90% of the document. All three answers
were correct. The cold lookup completed in 721.2 s. The two follow-ups
each reused 1,047,872 tokens and completed in 4.68 s and 4.66 s. Their
server TTFT was about 0.91 s. The client also had to send the full prompt
and receive its token IDs.

In a second cold lookup, three groups of three arithmetic requests arrived
6.0 s, 324.4 s and 598.4 s after submission. The slowest replies in those
groups took 0.25 s, 1.50 s and 2.97 s. All nine answers were correct and
arrived before the lookup's first generated token. The lookup finished
in 721.9 s with the same output token IDs as the solo run. No preemptions
were reported. This is one pair of runs.

On v2 the same three groups waited for the whole lookup. Their slowest
replies took 715.4 s, 397.5 s and 123.8 s, all after the lookup finished
at 722.1 s. All nine answers were correct. The v2 solo lookup took 721.6 s
and matched the v3 output token IDs on all three recall questions.

Three warm 512-token greedy code requests at 1,047,968 prompt tokens
reached a median 91.4 tok/s and 35.6 ms per step. The first request had
64 fewer cache hits than the next two and produced a different token
sequence. These are throughput probes. We did not execute the generated code.

## Prefill chunk size

The default scheduling budget is now 4,032 tokens. The global-attention
prefill kernel launches two blocks for every eight prompt positions, and the
RTX 5090 runs 340 of them at a time on its 170 SMs. A 4,096-token chunk needs
1,024 blocks. The last four run as a pass of their own.

One global layer at 262,144 tokens of depth took 92.8 ms for 4,096 query
tokens and 78.1 ms for 4,032. It took 78.0 ms for 4,080 and 92.7 ms for
4,088. The same sweep measured 16.9 ms for 170 blocks, 26.3 ms for 340 and
42.0 ms for 342. Outputs were bitwise stable across seven repetitions at
every size. This is a synthetic single-layer benchmark that reuses KV addresses.

On the server, three cold prefills per size gave these medians. The 4,096
control pools two server starts.

| Prompt tokens | 4,096 | 4,032 | 4,080 |
| ---: | ---: | ---: | ---: |
| 32,768 | 3.39 s | 3.38 s | 3.41 s |
| 105,000 | 15.17 s | 14.60 s | 14.57 s |
| 262,144 | 61.57 s | 56.60 s | 56.33 s |

The 1,047,936-token cold lookup finished in 630.9 s with 4,032-token chunks,
down from 721.2 s. All three codes were exact and both follow-ups reused
1,047,872 tokens. This is one run. The gain grows with depth because global
attention takes a larger share of each chunk. We chose 4,032 over 4,080 because
it is a whole number of 64-token cache blocks and the two measured the same
within 0.5%.

A prompt of exactly 4,096 tokens now takes two steps. Its cold time rose from
340 ms to 368 ms over five runs. Decode was unchanged at 14.04 ms per step.
The serial and cold contract probes matched the v2 token IDs with both chunk
sizes. With `PREFILL_YIELD=short` and 8,192-token checkpoints, the 105K edit
reused 90,112 tokens with either size, and the short reply beside a 26K
lookup took 182 ms against 186 ms.

Two kernel changes produced bitwise-identical attention outputs and stayed
outside the image. Converting packed FP4 values with SM120's native
instruction made the kernel 2.4–2.8% faster from 32K to 1M with full chunks.
It made no difference on a 3,456-token final chunk and was 4.7% slower at 4K.
Computing page offsets once per 64-token page gained under 1%. Each used two
runs per arm in ABBA order.

We also checked whether the attention projections would run faster as dense
BF16 matrix multiplies. At 4,096 rows the Marlin kernel took 1.01–1.15 ms per
projection and cuBLAS took 0.94–1.05 ms, before the cost of unpacking weights
for each call. We left Marlin in place.

## Follow-up turns on long prompts

A follow-up reuses the cached prefix, so its GPU work is small. A profile of
the API process showed where the rest of the time went. Tokenizing the
prompt again cost about 1.55 ms per 1,000 tokens, and the reasoning parser
decoded the whole prompt back to text twice per request. JSON parsing, the
chat template and block hashing together stayed under 45 ms at 1M tokens.

`PROMPT_TOKEN_CACHE=1` (the default) keeps the token IDs of the last eight
long prompts in the API process. A new prompt reuses the IDs up to the last
position that is a safe split inside the text it shares with an earlier one,
then encodes the rest. Two kinds of position are safe for the pinned Muse
tokenizer: the start of a special token, and a letter that follows a line
feed. The cache checks the tokenizer properties those rules rely on and falls
back to the stock path for any other tokenizer, for prompts under 8,192
characters, and for requests that truncate, pad or return offsets.
[`tests/test_token_cache.py`](tests/test_token_cache.py) compares it with
the stock tokenizer at every candidate position and over random edits.

The Glimmer reasoning parser only reads the text after the last assistant
opener. It now decodes from the last `<|start|>` token and falls back to the
whole prompt when that tail has no assistant opener.
[`tests/test_reasoning_turn.py`](tests/test_reasoning_turn.py) checks the
result against a full decode on random turns.

Each recall case sends a cold lookup and two follow-ups that share all but
the question. Medians of three, client wall time for the first follow-up,
with prompt token IDs returned:

| Prompt tokens | Before | Token cache | Token cache and parser |
| ---: | ---: | ---: | ---: |
| 32,768 | 341 ms | 306 ms | 302 ms |
| 105,000 | 628 ms | 471 ms | 441 ms |
| 262,144 | 1,129 ms | 730 ms | 680 ms |

All 27 requests in each arm produced the same prompt and output token IDs.
The serial and cold contract probes matched the v2 token IDs in every arm.

The parser cost more with structured outputs, where vLLM asks it about every
drafted token while the model is still reasoning. With a 30,784-token prompt
and a JSON schema, 400 tokens streamed at 23.9 tok/s before the change and
148.1 tok/s after it. The same request without a schema ran at 154.6 and
154.3 tok/s. With a 245,047-token prompt the schema request went from 4.9 tok/s
to 231.4 tok/s. These are one warm request per arm.

At 1,047,936 tokens the two follow-ups completed in 1.70 s and 1.69 s, down
from 4.34 s and 4.11 s, with the same output token IDs and 1,047,872 reused
tokens. The cold lookup took 629.4 s. This is one run. About 0.9 s of each
follow-up is the first GPU step, which the next section covers.

Long prompts also reach the engine sooner, which moves where they land
against a running stream. The scheduler gives a stream 24 decode steps
between prefill chunks, so an earlier arrival can put one more 0.4 s chunk
ahead of a given token. In the code-first test the 105K prompt follows a code
stream by 47 ms and was already tokenized by the previous case. It reached the
engine about 85 ms after the stream started instead of 260 ms. The stream's
128th token then arrived at 1.27 s instead of 0.90 s and its last token at
3.42 s instead of 3.00 s. Delaying the prompt on the same image restores the
old numbers:

| Engine arrival after stream start | 128th token | Last token | 105K done |
| ---: | ---: | ---: | ---: |
| 82 ms | 1.27 s | 3.42 s | 16.3 s |
| 164 ms | 1.27 s | 3.01 s | 16.3 s |
| 300 ms | 0.90 s | 3.01 s | 16.2 s |

The stream takes the same 104 steps in every row.

## Short tails on deep context

After the host fixes, a follow-up at 245K tokens still waited about 250 ms
on the GPU before its first token. FlashInfer 0.7.7 turns split-KV off for
every NVFP4 cache on SM120 as an empirical workaround for corrupted outputs
whose cause was never confirmed. Without it the prefill kernel launches two
blocks per eight query positions and each block walks the whole context. A
36-token tail uses 10 of the 340 block slots, and one global layer takes
16.5 ms at 262,144 tokens and 66.1 ms at 1,047,936.

`NVFP4_SPLIT_KV_MIN_TOKENS=N` lifts the workaround and asks for a split when
a request in the step holds at least `N` KV tokens. The default `0` keeps
the stock plan, and the same image with `0` reproduced all 27 recall outputs
of the unsplit build. The planner splits while a step has at most 680
prompt tokens, where two or more KV ranges per query tile still fit in the
block slots. Larger steps plan the same either way.

We could not reproduce the corruption on this build with 128-wide heads.
One synthetic layer was checked against an FP32 reference for random
queries, and with queries built to select a single key. The selected keys
sat on both sides of every split boundary, at the ends of the context and
at random positions, for 15 shapes from 8,192 to 1,047,936 tokens,
including three batches of two to four requests and lengths that end inside
a page. Split and unsplit returned the selected value to within 1e-4 on 14
shapes. On the 15th, 300 query tokens at 1M, they stayed within 0.016 and
0.023 of it and within 0.008 of each other. Every output was bitwise stable
over three launches. With random
queries the split output differed from the unsplit one by at most 0.008,
one BF16 step at that magnitude. The same layer took 0.81 ms instead of
16.5 ms at 262,144 tokens and 3.1 ms instead of 66.1 ms at 1,047,936.

Split outputs are not bitwise equal to unsplit ones, because partial
results are rounded to BF16 before they are merged. On the server with
`NVFP4_SPLIT_KV_MIN_TOKENS=8192`:

| Prompt tokens | Server TTFT, unsplit | Server TTFT, split | First follow-up wall, unsplit | Split |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 47 ms | 22 ms | 302 ms | 291 ms |
| 105,000 | 107 ms | 26 ms | 441 ms | 333 ms |
| 262,144 | 242 ms | 42 ms | 680 ms | 489 ms |
| 1,047,936 | 913 ms | 111 ms | 1,697 ms | 971 ms |

The first three rows are medians of three recall cases, and the last is one
run. Wall time includes sending the prompt and receiving its token IDs. All
30 recall answers were exact, and the contract probes matched v2. A plain
streaming follow-up at 245,028 tokens reached its first token in 109 ms
against 303 ms.

Greedy outputs changed on 22 of the 27 recall requests. To size that, we
sent eight questions about one document with `logprobs` and compared runs
token by token up to the first difference:

| Comparison | Prompt | Identical | Logprob shift p99 | Max |
| --- | ---: | ---: | ---: | ---: |
| Unsplit, repeated | 30,777 | 8 of 8 | 0 | 0 |
| Unsplit alone against unsplit beside three streams | 30,777 | 0 of 8 | 0.23 | 0.41 |
| Unsplit alone against unsplit beside three streams | 245,040 | 3 of 8 | 0.28 | 0.43 |
| Unsplit against split, both alone | 30,777 | 3 of 8 | 0.25 | 0.35 |
| Unsplit against split, both alone | 245,040 | 1 of 8 | 0.18 | 0.25 |

BF16 logits near 16 to 32 move in steps of 0.125, and every first difference
fell where the two best tokens were at most 0.5 apart. The stock recipe
already shifts this much when other streams share a decode step, because
the decode kernel picks its own split count from the batch size. Both
lookup codes were correct in every run. We left the default at `0` so that
a lone request keeps the v2 token IDs.

## Precision and behavior

We verified all five target safetensors shards and the single assistant file
against their published SHA-256 digests. The tokenizer, template and ten other
runtime files matched the pinned snapshots. Nothing was re-quantized.
Verification covers the files on disk. Identical weights alone cannot prove
that two batched runs produce identical tokens.

- On the contract probes, serial v3 replay matched v2 on all 16 samples
  with the same cache history and all 16 with fresh cache salts. The probes
  include OpenAI reasoning, tool arguments, structured JSON and Anthropic
  thinking. A separate set of 30 cold, single-request decode and prefill
  trials also matched all v2 output token IDs.
- The strict four-way fingerprint check **fails on v2 and v3**, including
  with cold prompts. The same greedy question can have multiple reasoning
  traces even when every final answer is correct. The diagnostic reports
  those differences. Compare serial cases under the same prefix-cache
  history and keep the concurrent failure visible.
- The vision tests passed on seven color and ordering prompts and six
  readings from two benchmark screenshots. The server also handled
  cancellations followed by new requests on both APIs.
- In the mixed code test, the 12 generated sequences with bounded turns
  matched the same prompts run alone, including hidden token IDs. Stock
  v2 matched two. In the 27-request tool and lookup test, every answer
  passed on both versions. All 27 v3 sequences matched solo runs, compared
  with 13 on v2. These tests cover a limited set of prompts.

## Streaming

A roughly 158K-token retrieval took about 28 seconds before the first
generated token. With a 15-second interval, the longest observed silence
was 15 seconds on both OpenAI chat and Anthropic Messages, down from about
28 seconds on v2. Both returned the exact code. The comments carry no
generated tokens. A client or proxy that buffers responses can still time
out. The two OpenAI echo probes now include prompt-token details when
continuous usage is enabled.

## What limited throughput

The steady-state Nsight Systems trace covered 160 steps across greedy and
sampled single-stream prose, a four-stream greedy tutorial and single-stream
decode after a 32K prompt. We excluded prefill, batch changes and two steps
at either end of each window. Using the union of GPU activity intervals,
the device was busy for 98.97–99.20% of wall time. The target graph used
75–83% and the drafter graph used 13–18%. Both DFlash-2 phases were already
captured. MLP matrix multiplies alone took 43–52% of each step.

The FP4 quantizer and MLP projections already overlapped by 0.73–1.09 µs
per pair. The gaps between NVFP4 KV writes and XQA averaged 0.45–0.46 µs
per global layer. Across 13 layers, removing those gaps would save about
6 µs per step. The larger MLP weight group is about 143 MiB per layer,
which exceeds the 96 MiB L2. We left dependent launches and bulk L2
prefetch unchanged. The trace did not record cache hit rates.

We also tested a different CUDA grid order for NVFP4 XQA. The change put
query tiles reading the same KV addresses next to each other in the grid.
It preserved the split count and reduction order. Two runs per variant in
ABBA order used CUDA graph replay, one request, 16 query tokens, two KV
heads and 21 splits per head. The BF16 output bytes matched at all five
tested lengths from 2K to 1M.

At 2K the kernel took 13.0 µs instead of 15.4 µs. At 32K it took 61.8 µs
instead of 65.4 µs. Multiplying the difference by 13 global layers gives
an estimated saving of 0.03–0.05 ms per step. At 262K and 1M the difference
was under 0.2%. This isolated test reuses KV addresses and can favor warm
cache. The image keeps the upstream grid order.

## Speculative decoding experiments

- **Adaptive verification** failed at startup. The pinned FlashInfer
  backend on SM120 plans XQA query lengths and masks on the CPU. Adaptive
  verification changes the lengths on the GPU. The other available
  backends rejected the target's global NVFP4 cache. We kept the backend
  validation in place.
- **Seven proposals** cut step time by about 1.6% compared with 15, but
  emitted fewer tokens per step. At temperature 1 the geometric mean of
  paired decode rates fell 6.1% for code, 1.4% for prose and 14.9% for
  reasoning. Each category used four prompts and three seeds, with a
  single request at a time and 512 generated tokens per trial.
- **Copy proposals** used an exact eight-token suffix within the same
  request's last 8,192 committed tokens. A hit supplied 15 draft tokens
  and their matching point-mass probabilities. Keeping the original neural
  probabilities would invalidate rejection sampling. Across five
  text-only trials per workload at temperature 1, median copied-prose
  throughput rose from 866 to 974 tok/s. Python edits fell from 1,034 to
  1,004 and JSONL fell from 1,013 to 971. A 24-token match also failed
  to improve both coding cases. These experiments stayed outside the image.

## Native SM120 NVFP4 prefill

Above roughly 100K tokens, cold prefill becomes dominated by the 13 global
attention layers. Stock FlashInfer FA2 unpacks the paged NVFP4 KV cache back to
BF16 and computes `Q·Kᵀ` and `P·V` on SM120's half-rate BF16/FP32-accum Tensor
Cores, peaking near 259 TFLOPS and sustaining 214–219 TFLOPS at 32K–262K tokens.
On the same RTX 5090, native `mxf4nvf4` FP4 Tensor Cores peak at 2,038 TFLOPS
(`7.9×`) and `FP8→FP16` Tensor Cores peak at 1,025 TFLOPS (`4.0×`).

We added a standalone SM120 CUDA kernel
([`image/sm120_nvfp4_prefill.cu`](image/sm120_nvfp4_prefill.cu)) wired into
vLLM's FlashInfer backend for global causal BF16-query / NVFP4-KV prefill layers.
All 39 sliding-window layers stay on stock exact BF16 attention, and uniform
DFlash-2 decode verification stays on CUDA-graphed FlashInfer decode.

### Kernel design

- **`Q·Kᵀ` on native `mxf4nvf4` Tensor Cores (`m16n8k64 -> FP32`):** Reads the
  packed NVFP4 `K` cache and its per-16 E4M3 scales directly without dequantizing
  `K`. In mode `2` (default), `Q` is encoded as a 2-term residual NVFP4 sum
  `Q ≈ Q_hi + Q_lo` so `Q·Kᵀ` runs two FP4 MMAs per KV tile, cutting attention
  error ~3.5× below FP8 attention (`CosSim ~0.9995` vs FP32 on Muse-shaped
  random keys, `0.99978` on single-key needle retrieval). Mode `1` uses a single
  NVFP4 pass on `Q`.
- **`P·V` on `FP8→FP16` Tensor Cores (`m16n8k32 -> FP16` inner, FP32 outer):**
  Uses overflow-proof per-row `P` scaling (`min(256, 128 / max(row_sum, 1e-6))`),
  zero-SMEM register `P` via bijective token permutation, and 48 KB shared memory
  per CTA (2 CTAs/SM, 128 registers/thread).
- **Built-in split-KV:** Automatically splits KV across SMs with an FP32 LSE
  merge when `total_q_tiles * num_kv_heads < sm_count` and `max_kv_len >= 1024`,
  handling short follow-up tails on deep prefixes without external split flags.

### Single global-layer throughput (`head_dim=128`, 32Q/2KV heads)

| Shape | Stock FA2 (`0`) | 2-Pass (`2`, default) | 1-Pass (`1`, fast) |
| --- | ---: | ---: | ---: |
| `Q=4032, KV=32,768` | 9.48 ms (214 TF) | **4.73 ms** (430 TF, **2.00×**) | **4.04–4.20 ms** (483–502 TF, **2.26–2.35×**) |
| `Q=4032, KV=131,072` | 39.03 ms (218 TF) | **19.44 ms** (439 TF, **2.01×**) | **16.57–17.05 ms** (500–515 TF, **2.29–2.37×**) |
| `Q=4032, KV=262,144` | 78.43 ms (219 TF) | **39.27 ms** (438 TF, **2.00×**) | **34.29–34.80 ms** (494–501 TF, **2.25–2.30×**) |
| `Q=36, KV=262,144` (tail) | 16.54 ms unsplit / 0.81 ms split | **0.427 ms** (**38.7×** unsplit) | **0.354–0.380 ms** (**43.5–46.8×** unsplit) |

### End-to-end 52-layer prefill, warm follow-up, and 1M recall

Measured with `scripts/benchmark.py --cases recall-N` (`4,032`-token chunks,
3-needle exact vault-code verification; every run returned 3/3 exact codes):

| Context | Stock FA2 (`0`) | 2-Pass (`2`, default) | 1-Pass (`1`, fast) |
| --- | ---: | ---: | ---: |
| **32K** (`32,768` tok) cold TTFT | 3.28 s (9,983 tok/s) | **3.03 s** (10,829 tok/s, **1.08×**) | **3.02 s** (10,865 tok/s, **1.09×**) |
| **105K** (`105,000` tok) cold TTFT | 14.28 s (7,355 tok/s) | **11.56 s** (9,079 tok/s, **1.23×**) | **11.35 s** (9,250 tok/s, **1.26×**) |
| **262K** (`262,144` tok) cold TTFT | 56.06 s (4,677 tok/s) | **39.08 s** (6,707 tok/s, **1.43×**) | **37.49 s** (6,992 tok/s, **1.50×**) |
| **262K** warm follow-up wall (mean of 2) | 692 ms | **415 ms** (**1.67×**) | **439 ms** (**1.58×**) |
| **1M** (`1,047,936` tok) cold TTFT / wall | 630.2 s / 630.9 s (1,663 tok/s) | **357.1 s / 357.9 s** (2,935 tok/s, **1.76×**) | **329.1 s / 329.8 s** (3,185 tok/s, **1.92×**) |

At 32K and below, prefill is dominated by the dense 25.2B-active MLP/linear
projections (~85% of step time), so attention speedups move total latency by
~8–9%. Above 100K, quadratic global attention dominates and end-to-end throughput
scales up toward the 2.0×–2.3× kernel speedup.

### Precision and 330-problem hard-reasoning audit

All three modes (`0`, `2`, `1`) were compared on the exact same container image
(`T=0`, native `reasoning_effort="xhigh"`, `DFLASH_TOKENS=15`). In addition to
the standard contract gate and teacher-forced prefill perplexity over 38,572
tokens of repository prose and code (`echo=True`), we ran a paired 9-suite audit
covering 260 standard reasoning/tool problems plus 70 pure global-attention
long-context problems placed 14K–28K tokens before the question (strictly beyond
the 2,048-token sliding window so the 39 BF16 SWA layers cannot see the target):

| Check | Stock FA2 (`0`) | 2-Pass (`2`, default) | 1-Pass (`1`, fast) |
| --- | :---: | :---: | :---: |
| `quality_gate.py --serial --cold --anthropic` | PASS (0 issues) | **PASS (0 issues)** | **PASS (0 issues)** |
| 38.5K prefill PPL (overall / deep `>2K`, `n=30,380`) | ref (`3.4429` / `3.0215`) | **`+0.17%` / `+0.22%`** | `+0.43%` / `+0.55%` |
| 1,350-step `logits` (`KL` / top-1 / bounded `dPPL`) | ref | `0.0204` / `94.9%` / **`-0.16%`** | `0.0216` / `95.5%` / `+0.57%` |
| **BFCL** (30 multi-turn tool + strict JSON schema) | **30 / 30** | **30 / 30** | 29 / 30 (`-1`: enum miss) |
| **CRUXEval-O** (100 Python execution trace, `2K` cap) | **99 / 100** | **99 / 100** | 98 / 100 (`-1`: 1 char typo) |
| **MATH-500 L4–L5** (100, `8K` cap, strict / verified) | 88 / **100** | 86 / **99** (`0` wrong, `1` len-cap) | 87 / **100** |
| **AIME 2024** (30 Olympiad, `16K` cap) | **28 / 30** | **28 / 30** (identical misses) | **28 / 30** |
| **Long-VT 28K** (20 × 5-hop chains, `avg 27.6K` tok) | **20 / 20** | **20 / 20** | **20 / 20** |
| **Long-CRUX 14K** (30 × Python trace, `avg 14.4K` tok) | 29 / 30 (`1` wrong) | **29 / 30** (`0` wrong, `1` len-cap) | **30 / 30** |
| **Long-MATH 14K** (20 × L4–L5, `avg 14.4K` tok, strict / verified) | 17 / **20** | 17 / **20** | 17 / **20** |
| **Total wrong answers across all 330 problems** | 2 | **1** | 3 |
| **Total length-capped across all 330 problems** | 2 | 4 | 2 |

Every non-truncated `MATH-500` and `Long-MATH` miss under the strict string
grader on all three modes was a LaTeX spacing or notation variant (such as
`(0,9)\cup(9,36)` vs `(0,9) \cup (9,36)` or `11\sqrt{2}` vs `11\sqrt2`).
Completion token medians on `2-Pass` were flat or shorter than stock FA2
(`MATH-500` median 1,035 vs 1,125; `AIME` mean 4,887 vs 5,181; `Long-MATH 14K`
mean 1,294 vs 1,566).

`serve.sh` defaults to `NVFP4_NATIVE_PREFILL=2`, capturing ~88% of `1-Pass`'s
end-to-end speedup with 2.5× lower prefill PPL drift and zero extra wrong
answers across all 330 problems. Use `NVFP4_NATIVE_PREFILL=1` for maximum
cold-prefill speed when slight schema/perplexity drift is acceptable, or
`NVFP4_NATIVE_PREFILL=0` to revert to stock FlashInfer FA2 BF16 prefill.
