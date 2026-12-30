# Muse Glimmer on four DGX Sparks

Run from the repository root on spark1. Each GB10 hosts one tensor-parallel
rank. spark1 serves the OpenAI API on port 8895. The workers run headless.
The launcher leaves the gateway and network configuration alone.

`DFLASH_TOKENS=7` is the default. In the Marlin runs, `DFLASH_TOKENS=15`
gave the highest code median. Set `DFLASH_TOKENS=0` for plain decode.

```text
spark1 ── p1 ── spark2
  │               │
  p0              p0
  │               │
spark4 ── p1 ── spark3
```

## Requirements

- Four Linux ARM64 hosts with Docker, NVIDIA Container Toolkit, Python 3.10+,
  Bash, `ip`, `ss`, `findmnt` and passwordless SSH from spark1.
  Register the three Ethernet host keys
  in advance. The default SSH user is `spark` and management NIC is `enP7s7`.
- Two direct 200 Gb/s cables per host. Each physical port exposes two PCI
  functions. [fabric.py](fabric.py) checks this site's 10.100 and 10.101
  addresses, one /24 per lane, with IPv4 RoCE v2 at GID 3. New sites must
  match the port map and use a compatible NCCL build.
- **Switchless NCCL 2.30.7** for both lane ranges. Use the existing site
  build or compile it on spark1 as described below. Docker BuildKit must
  support named build contexts.
- Local storage on **each** host for the checkpoints (19.3 GB), image
  (28.1 GB uncompressed), Docker transfer workspace and compilation caches.
  The installer needs a shared staging directory at the same path on all
  hosts (`SPARK_STAGE`, default `/mnt/beegfs`). Inference uses local disks.
- Access to both pinned Hugging Face repositories in [config.sh](../config.sh).
  Export `HF_TOKEN` on spark1 before downloading. The token stays on spark1.

## Setup

Put the four **Ethernet IPv4** addresses in ring order in the ignored
`spark/site.env`. Replace the documentation addresses below.

```bash
export SPARK_HOSTS="192.0.2.1 192.0.2.2 192.0.2.3 192.0.2.4"
```

The default image build verifies the existing CUDA 13.0 library in
`~/.local/share/glm53-ringside/shared/image-builds/site-10101`. On a fresh
system run `./spark/build-nccl.sh` first and append the two printed exports
to `spark/site.env`. They select the build directory and its SHA-256.
The [source build](build-nccl.sh) fetches
[NCCL](https://github.com/NVIDIA/nccl/tree/73cf112295c33aee2b895f329f592f2a9b4b0f97),
applies the two pinned [RiNGSiDE patches](https://github.com/othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE/tree/6606f7638aff044a8170e414818477679934a1c3/patches/nccl),
allows 10.101 listener addresses and checks the resulting tree
`43275549b147f5fbb2634673763fc2d93f6f542d` before compiling for SM121.
It needs Git on spark1. Set `RINGSIDE` to an existing checkout to reuse
the patches. Set `NCCL_BUILD_IMAGE` to override the CUDA build image.

On an idle cluster run the following from the repository root.

```bash
source spark/site.env
./spark/install.sh
python3 spark/cluster.py preflight --weights
python3 spark/cluster.py smoke
```

The installer builds one image, distributes it by image ID, verifies the
target and assistant with the original SHA-256 manifest, and removes its
temporary transfer files. Use the `image` or `weights` argument to prepare
just one component. The installer uses the same absolute path on every
host, defaulting to spark1's `$HOME/models`. Export `MODEL_ROOT` in
`spark/site.env` to select another common path. Use a fresh directory
if an existing checkpoint has a different revision.

Preflight checks the live fabric, GPU availability, image identity, ports,
local checkpoint revisions and shard index. The weightless smoke test
checks BF16 all-reduce and all-gather on changing inputs in eager execution
and CUDA graph replay, then checks every rank's NCCL data transport.

To check the kernels on an idle spark1, run the GPU tests in the image
built from this revision. The attention test compares a mixed batch to
FP32. The prefill test checks residual, activation and scale bits against
the original kernels. Both exercise CUDA graph replay with changed inputs.

```bash
docker run --rm --init --network none --gpus all -v "$PWD/tests:/tests:ro" \
  -e LD_PRELOAD=/opt/switchless/libnccl.so.2 -e OMP_NUM_THREADS=2 -e MUSE_TEST_GB10=1 \
  --entrypoint python3 "${SPARK_IMAGE:-muse-glimmer-spark:tp4-v8}" \
  -B -m pytest -q -p no:cacheprovider /tests/test_spark_attention.py \
  /tests/test_spark_fused_prefill.py
```

## Serve and stop

```bash
source spark/site.env
python3 spark/cluster.py start --dry-run
python3 spark/cluster.py start
python3 spark/cluster.py status

curl -fsS http://127.0.0.1:8895/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "muse-glimmer-1.5-30b-nvfp4",
    "messages": [{"role":"user","content":"Add 17 and 25. Answer in digits."}],
    "reasoning_effort":"low", "temperature":0, "max_tokens":512
  }'

python3 spark/cluster.py logs --tail 30
python3 spark/cluster.py stop
```

Start waits for the health check and model ID. On failure it prints logs
and removes only containers from that launch. Stop targets the labeled
Muse TP4 containers. Add `--smoke` to status, logs or stop for the transport
test. The API listens on all interfaces. Use it on a trusted network.
After a crash, inspect `python3 spark/cluster.py logs` and run
`python3 spark/cluster.py stop` to remove any exited ranks before restarting.

## Configuration

| Environment variable | Default | Purpose |
| --- | ---: | --- |
| `SPARK_IMAGE` | `muse-glimmer-spark:tp4-v8` | Docker tag for installation and launch, derived from the recipe version |
| `DFLASH_TOKENS` | 7 | DFlash-2 chain length. Use 15 for longer drafts or 0 for plain decoding. |
| `SPARK_SPLIT_KV` | auto | Split-KV for single-sequence verification. Use 0 for standard FlashAttention or 1 to include batches. |
| `SPARK_FUSED_PREFILL` | 0 | Set to 1 to fuse normalization and NVFP4 input packing on full 4,096-token prefill chunks. Requires the updated Spark image. |
| `TEXT_ONLY` | 1 | Set to 0 for native image input. Video stays disabled. |
| `MAX_MODEL_LEN` | 1048576 | Combined input and output token limit |
| `MAX_NUM_SEQS` | 4 | Concurrent sequences |
| `MAX_NUM_BATCHED_TOKENS` | 4096 | Scheduler token budget per iteration |
| `PREFILL_YIELD` | off | Set to `short` to let interactive requests run between long prefill chunks. Requires an image containing the Muse scheduler. |
| `GPU_UTIL` | 0.5 | Memory fraction per rank |
| `KV_CACHE_DTYPE` | auto | BF16 on this checkpoint |
| `NVFP4_W4A16_BACKEND` | marlin | W4A16 attention, output head and draft projections |
| `NVFP4_MLP_BACKEND` | auto | Target W4A4 MLP. The pinned image selects FlashInfer CUTLASS. |
| `PORT`, `MASTER_PORT`, `SMOKE_PORT` | 8895, 25164, 25165 | API and rendezvous ports |

Use the same settings for preflight and start. For example, after stopping
the current server, `DFLASH_TOKENS=0 python3 spark/cluster.py start` mounts
only the target. Each rank runs the native vLLM model with eight query
heads and one KV head. Each of the two target KV heads serves a pair of
ranks. The image reuses the recipe's pinned vLLM build, portable Triton
kernels, parser fixes and DFlash prefix handling. The 5090-specific
SM120a binaries, tree decoding, inline steering and Thinkingless adapter
are outside this port.

For a single sequence, the [Spark patch](patch_global_splitkv.patch)
uses the original [Triton kernel](../image/sm120_swa_splitkv.py) on
the 13 global layers. It groups the eight query heads that share a KV
head and splits the context across GPU thread blocks. The 39 sliding
window layers, draft attention and long prefill chunks use FlashAttention.
In `auto` mode, batches containing more than one sequence also use
FlashAttention. This decision applies per step, so a request can switch
to split-KV as other requests finish. Check the startup logs for
`Using Muse Spark TP4 global Split-KV attention` on all four ranks.
Plain decoding always disables this optimization.

For an image-capable launch, stop the text service, then run
`TEXT_ONLY=0 python3 spark/cluster.py start`. This skips multimodal
memory profiling. The live test covers one inline PNG. Run it with
`MUSE_LIVE_BASE_URL=http://127.0.0.1:8895 python3 -m pytest -q tests/test_live_muse.py`.

## Measured performance

These are **single-request** median tokens/s on four GB10s. Decode
uses five 512-token samples per workload at temperature 1, includes
reasoning, and excludes the first token. Prefill uses five exact cold
lookups per length and reports input tokens divided by server time to
first token. The seven-draft row uses the final automatic setting.
The plain and fifteen-draft measurements come from the earlier
E05 and E09 runs using the same single-request attention paths.

| Draft tokens | Prose | Code | Reasoning | Cold 4K | Cold 32K |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 38.9 | 38.9 | 38.9 | 4,591 | 4,364 |
| **7** | **70.7** | **101.3** | **117.7** | **4,510** | **4,323** |
| 15 | 62.8 | 115.5 | 142.0 | 4,506 | 4,343 |

With seven drafts, median time to first token was 0.91 s at 4K and
7.58 s at 32K. Generation speed varies with the prompt and how many
proposals the target accepts. Sampled code ranged from 97 to 119 tok/s
with seven drafts. At temperature zero, median code rates were 112.7
and 116.6 tok/s with seven and fifteen drafts. Fifteen drafts also
produced the highest reasoning median. Seven gave the faster prose
responses and shorter steps. Seven and fifteen matched on the 12 serial
visible checks and three 128K lookups. The longer generated token
sequences differed. These checks leave overall quality equivalence
unproven. [Tests with five and eleven drafts](../EXPERIMENTS.md#e25--intermediate-draft-lengths)
also found that the fastest setting depended on the prompt.

### Long documents with seven drafts

This sweep used one cold document per size. The model found the exact
codes near 10%, 50% and 90% in all four documents. The first lookup
was uncached. Both follow-ups reused all but 128 prompt tokens. Prose
and code are the medians of three more 512-token runs on each cached
document. The 32K prompt here differs from the five cold trials above.

| Input tokens | Cold tok/s | First token | Warm prose tok/s | Warm code tok/s | Prose / code with split-KV off |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 4,322 | 7.58 s | 61.9 | 105.7 | 50.6 / 83.6 |
| 131,072 | 3,645 | 35.96 s | 58.8 | 96.6 | 29.0 / 47.9 |
| 524,288 | 2,268 | 231.15 s | 44.7 | 78.1 | 12.4 / 16.8 |
| 1,047,936 | 1,527 | 686.06 s | 32.7 | 58.9 | 6.4 / 10.3 |

At the largest input size, the cold lookup took 11 min 26 s to first
token. The repeat lookups saw the first token in 0.46 and 0.45 s. The
full replies took 3.69 and 3.44 s, respectively. Split-KV improved generation
at this length by 5.1× for prose and 5.7× for code. The comparison used
the same rendered prompts and sampling seeds.

When reusing a document, put the stable instructions and document first.
Put the changing question at the end. Keep the same cache salt within
a trusted session. The benchmark uses a new salt for each cold trial.
On an identical 32K lookup, prefix caching cut time to first token from
7.60 s to a median of 80 ms. All three replays matched the original
51 generated tokens exactly.

### Faster cold prefill

`SPARK_FUSED_PREFILL=1` packs NVFP4 activations directly after normalization.
It saves one write and one read of a 52 MiB temporary tensor per layer
and rank. The [kernel](fused_prefill.py) runs on GB10 for one 4,096-token
FlashAttention prefill chunk with the ModelOpt CUTLASS MLP. Smaller
chunks, mixed batches and decode use the original kernels. The KV cache
stays BF16. Check each rank's logs for `Spark fused prefill dispatched`
after a full chunk. See [installation](#installing-the-optional-optimizations)
and the [cold comparison](../EXPERIMENTS.md#e22--fuse-the-sandwich-norm-and-nvfp4-input-packing).

On the same rebuilt image, median cold prefill rose from 4,570 to
4,679 tok/s at 4K and from 4,366 to 4,444 tok/s at 32K. All ten
paired responses matched token for token. The first 4K request after
startup took an extra 167 ms. The next four saved 18–36 ms apiece.
For a latency-sensitive service, send one 4K warmup after startup.

### Editing a document

For repeated edits on the same server, keep the same session salt and
enable periodic checkpoints. This works with the original Spark v8 image.
This example starts the server on an idle cluster.

```bash
source spark/site.env
SPARK_EXTRA_ARGS='--prefix-cache-retention-interval 4096' python3 spark/cluster.py start
```

We changed one digit 90% through each document. The table compares
the same edit with the default and 4,096-token checkpoint intervals
on the original image, using five documents per length. The default
reused zero tokens in these trials. First-token times come from the
server. Full reply times include client overhead.

| Input tokens | Tokens reused at 4,096 | Default first token | Checkpoint first token | Default full reply | Checkpoint full reply |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 12,288 | 3.79 s | 0.92 s | 4.49 s | 1.65 s |
| 32,768 | 28,672 | 7.78 s | 0.99 s | 8.57 s | 1.75 s |

All ten edits returned the new code. All 30 generated sequences matched
between settings, including the original lookups and fresh-salt controls.
One 32K edit differed from its own fresh-salt control in both modes.
In [one batch of four simultaneous 32K edits](../EXPERIMENTS.md#e24--four-simultaneous-document-edits),
time to finish the batch fell from 32.45 s to 5.41 s. All answers
were correct, but concurrent reasoning varied between runs.
Periodic checkpoints retain extra sliding-window cache blocks. Other documents
compete for that space and can evict them. The default keeps checkpoints
at replay and shared-prefix boundaries only. Keep salts separate across
trust boundaries.

### Serving short requests during long prefills

The optional Muse scheduler checks for new requests between prefill
chunks. It can run up to 24 decode steps between chunks when short and
long requests overlap. This prioritizes interactive latency at a cost
to the longer request. The default `PREFILL_YIELD=off` keeps the native
vLLM scheduler.

Across five cold pairs, a short arithmetic question arriving 300 ms
into a 26K prefill took a median **0.94 s** to finish with `short`,
down from 6.12 s. The document took 7.05 s instead of 6.76 s.
With a 256-token code stream and a 24K document, code finished about
24% sooner in either arrival order. The document took 45–52% longer.
Code arriving second also saw longer pauses between streamed events,
up to about a second. With `short`, all 30 overlapping replies matched
their solo token sequences. With native scheduling, 9 of 30 matched.
Both modes passed the visible API checks. Generated tokens can still
differ, including on a separate isolated 32K lookup.
See [E17](../EXPERIMENTS.md#e17--short-requests-during-a-long-prefill)
for the comparison and retrieval failures.

For shorter pauses, combine `PREFILL_YIELD=short` with
`MAX_NUM_BATCHED_TOKENS=2048`. In the [same five pairs](../EXPERIMENTS.md#e23--shorter-chunks-for-interactive-scheduling)
the short reply finished in 0.47 s. Code arriving second finished in
4.50 s with a longest pause of 0.50 s by median. The document took
9.32 s, up from 6.20 s with native scheduling. The smaller budget
changed some reasoning tokens and prevents the 4K fusion from running.
At 1,024 tokens per chunk the same stream finished in 3.88 s and its
longest pause was 0.28 s. The document took 9.43 s. The advantage for
short questions depended on when they arrived within a chunk.

### Installing the optional optimizations

Older `tp4-v8` images lack the scheduler and fused kernel. On an idle
cluster, install this revision under a separate tag once. Use that tag
for future launches. Periodic checkpoints also work on the original image.

```bash
source spark/site.env
export SPARK_IMAGE=muse-glimmer-spark:fused-v8
./spark/install.sh image
python3 spark/cluster.py preflight --weights
python3 spark/cluster.py smoke
SPARK_FUSED_PREFILL=1 python3 spark/cluster.py start
```

For interactive workloads, add `PREFILL_YIELD=short` to the launch
command. Stop the previous server before switching settings.

### Repeatability

All three modes passed the serial cold checks in the Marlin configuration.
At the default settings all 32 visible results matched for arithmetic,
JSON, tools and Anthropic Messages across one and four clients.
**Strict reasoning fingerprints varied under concurrency and across
draft and attention settings.** Use the same configuration for comparisons.

Automatic dispatch passed 80/80 tool-only prompts in batches of four
and 12/12 with staggered completions. Forcing split-KV on all eligible
batches (`SPARK_SPLIT_KV=1`) added a sentence to 19 of 80 otherwise
correct calls with seven drafts. Standard attention returned only the
call in all 80. If the application requires a tool call, setting
`tool_choice="required"` also passed 48/48 on the forced configuration.
The [experiment record](../EXPERIMENTS.md) includes ranges, validation
failures and the earlier Humming runs.

## Reproduce the checks

Run against the idle, ready endpoint. Use a fresh report directory for
each server configuration. Add `--no-spec` to the benchmark for plain decode.

```bash
source config.sh
url=http://127.0.0.1:8895
reports=$(mktemp -d)
python3 scripts/quality_gate.py --base-url "$url" --model "$MODEL_ID" \
  --serial --cold --output "$reports/quality.json"
python3 scripts/benchmark.py --base-url "$url" --model "$MODEL_ID" \
  --stream-decode --repeats 5 --max-tokens 512 --output "$reports/rates.json" \
  --cases prefill-4096 prose:1:0 code:1:0 prose:1:1 code:1:1 reasoning:1:1 prefill-32768
python3 scripts/benchmark.py --base-url "$url" --model "$MODEL_ID" \
  --repeats 1 --stream-decode --recall-decode-repeats 3 --max-tokens 512 \
  --cases recall-32768 --output "$reports/recall.json"
python3 scripts/benchmark.py --base-url "$url" --model "$MODEL_ID" \
  --edit-control --repeats 5 --seed 4100 --cases edit-16384 edit-32768 \
  --output "$reports/edits.json"
python3 scripts/benchmark.py --base-url "$url" --model "$MODEL_ID" \
  --stream-decode --max-tokens 256 --repeats 5 --seed 4100 \
  --cases mixed code-first prefill-first --output "$reports/mixed.json"
```

To reproduce the [installed fusion comparison](../EXPERIMENTS.md#installed-kernel),
run this command first after each fresh launch. Use the same image, start
with `SPARK_FUSED_PREFILL=1`, then repeat with `SPARK_FUSED_PREFILL=0`.
Leave the scheduler and retention interval at their defaults and
choose a fresh report directory for each run.

```bash
source config.sh
url=http://127.0.0.1:8895
reports=$(mktemp -d)
python3 scripts/benchmark.py --base-url "$url" --model "$MODEL_ID" \
  --stream-decode --max-tokens 256 --repeats 5 --seed 4400 \
  --cases prefill-4096 prefill-32768 --output "$reports/cold.json"
```

For the complete context sweep, use `--cases recall-32768 recall-131072
recall-524288 recall-1047936` on the recall command and choose a fresh
output path. Omit `--recall-decode-repeats 3` to run only the three
lookups per document. See the [benchmark protocol](../docs/validation.md)
for cache and timing checks.
