# Validate a Muse Glimmer installation

Run these commands from the repository root. The live checks use Python 3 and an already
running, ready server. Set `URL` and `MODEL` to match its port and served model ID.

```bash
URL=http://127.0.0.1:8032
MODEL=muse-glimmer-1.5-30b-nvfp4
REPORTS=$(mktemp -d)
```

## Verify the weights

```bash
./scripts/verify_weights.sh
```

The installer runs this check on both newly downloaded and reused snapshots before
building the image. It uses GNU `sha256sum`. The script honors
`MODEL_ROOT`, `MODEL_DIR`, and `DRAFT_DIR` from `config.sh` and verifies
the pinned revisions and SHA-256 digests of five target shards, one draft shard
and 12 runtime files. The latter include the tokenizer, chat template, processor,
sampling defaults, weight indexes and both models' quantization settings.
Missing files, revision or shard count mismatches, and checksum errors fail the check.
`filefrag` extent counts are informational. A failed check leaves existing files
untouched. To retry a damaged snapshot without replacing it, point its directory
override at a fresh location when running the installer and the server.

## Check response quality

Capture a serial reference on the previous recipe, then compare the candidate.
Set `BASELINE_URL` for a separate reference endpoint. If both builds use `URL`,
switch the running server after saving the reference and before replaying the gate.

```bash
python3 scripts/quality_gate.py --base-url "${BASELINE_URL:-$URL}" --model "$MODEL" \
  --serial --output "$REPORTS/baseline-serial.json"
python3 scripts/quality_gate.py --base-url "$URL" --model "$MODEL" --serial \
  --baseline "$REPORTS/baseline-serial.json" --output "$REPORTS/candidate-serial.json"
```

Start each shared-cache replay with the same request history. To compare cold
requests, add `--cold` to **both** serial commands and use fresh report paths.
Each sample then gets its own cache salt and must report zero cached tokens.
Keep the shared-cache results. A different prompt that populated a shared prefix
can change subsequent reasoning even at `C=1`.

Run the strict concurrency diagnostic separately on the server under test.

```bash
python3 scripts/quality_gate.py --base-url "$URL" --model "$MODEL" \
  --output "$REPORTS/strict.json"
```

The gate checks reasoning and its token counts, tool calls, and structured JSON at `T=0`.
It takes four samples per probe at each selected concurrency, with synchronized starts
at `C=4`. Add `--anthropic` to include the Messages API and use it in both comparison runs.
Baselines must pass and match the model, probe set, cache mode and concurrency levels.
The strict gate flags reasoning variation at `T=0` under `C=4` even if all final answers match.
API or response validation errors, changes to reasoning or output fingerprints or
reported OpenAI reasoning counts, and invalid baselines fail the gate. The JSON report
records issues and hashes. Exit status is `0` for pass, `1` for failure, and `2` for CLI
or report-writing errors.

## Run the benchmark

See [GitHub Releases](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/releases)
for release benchmark numbers and [GitHub Issues](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/issues)
for experiment logs.

```bash
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --output "$REPORTS/benchmark.json"
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --cases mixed --size 98304 --repeats 3 --output "$REPORTS/mixed-105k.json"
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --cases prefill-first code-first --size 105000 --repeats 3 --output "$REPORTS/sustained.json"
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --stream-decode --cases tutorial:4:0 prose:4:1 --output "$REPORTS/streamed.json"
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --cases edit-32768 edit-105000 --repeats 3 --output "$REPORTS/edits.json"
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --cases fanout-32768 isolated-32768 --repeats 3 --output "$REPORTS/fanout.json"
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --cases recall-1047936 --repeats 1 --output "$REPORTS/recall.json"
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --cases recall-32768 --repeats 1 --stream-decode --recall-decode-repeats 3 \
  --max-tokens 512 --output "$REPORTS/recall-decode.json"
```

The default sweep makes 45 attempts across nine cases and five repeats after two warmup
requests. It covers six decode cases, exact 4,096- and 32,768-token cold prefills,
and a mixed probe with a nominal size of 24,576 and about 26K actual prompt tokens.
The optional mixed command above uses a nominal size of 98,304 for about 105K actual
tokens. The report gives the measured count in `long_tokens`. Use a fresh output path.
If a warmup fails, the report records `warmup_error` and the script exits before
timing any trials. During the sweep, failed attempts stay in the report and
make the command exit nonzero. Only successful trials contribute to medians.

Cold requests use a fresh prefix-cache salt and must report zero cached prompt tokens.
The prefill cases size the chat prompt via `/tokenize` outside the timed request and
require the reported length and the exact vault code. Prefill throughput divides prompt
tokens by server time to first token (TTFT), measured from scheduling with queue time
reported separately. Decode cases require the full token cap and DFlash-2 metrics.
`decode_tps` excludes one first token per request and divides by summed server generation
time. `decode_ms_per_token` divides the same generation time in milliseconds by the
same token count. `wall_tps` at `C=4` is aggregate client-wall throughput and includes
prefill.

For a plain decode baseline, disable speculation on the server and add `--no-spec`.
Decode cases still require the full token cap and timing metrics. They accept absent
or zero speculation counters and omit `step_ms`, `acceptance`, and `verified_per_step`.
The report records the mode in `plan.no_spec`. Match cases, seeds, token caps, and
streaming mode when comparing the two runs.

`--stream-decode` also reports `stream_decode_tps` for decode cases. It counts all
generated token IDs, including reasoning, after each stream's first token-bearing
event. It divides their sum by the interval from the earliest such first event to
the latest token-bearing event across the batch. The streams must overlap. This
measures what a client receives, including any delays between streams. Compare
streaming runs with streaming runs.

Each `edit-N` trial primes a fresh session with an exact `N`-token prompt, changes
one digit of a code about 90% through it and repeats the lookup with the same
salt. Both answers must be exact. The benchmark compares rendered token IDs
with the IDs returned by each completion and bounds the reported hit count
by their common prefix. A zero-hit edit is a valid cache miss. Compare
`edited_cached_tokens`, `edited_ttft_ms` and `edited_wall_ms` across servers.

Add `--edit-control` to send the same corrected prompt with a fresh salt
and require zero hits. The edit goes first on the first repeat, then the
order alternates. The report always lists the primer, edit and cold control
in that order. Compare `control_ttft_ms` and `control_wall_ms` with the edit.
The `edit_tokens_match` summary counts exact generated-token matches out
of successful pairs, including reasoning. Different reasoning can lower
the count even when both answers are correct. Wrong answers fail the trial.

To reproduce the RTX cache comparison, keep `PREFILL_YIELD=short` on both launches.
Run the edit command above first with `PREFIX_CACHE_RETENTION_INTERVAL=0`, then
restart with `PREFIX_CACHE_RETENTION_INTERVAL=8192` and use a new output file.
Use a multiple of the scheduler block size (64 tokens on the default recipe).
Each additional checkpoint can retain sliding-window KV blocks. Test multiple
active documents when deciding how often to save them.
For TP4 see the [Spark edit measurements and settings](../spark/README.md#editing-a-document).

`fanout-N` submits four concurrent lookups with a fresh shared cache salt.
`isolated-N` uses the same rendered prompts and a separate salt per client.
Both allow up to 1,024 completion tokens per lookup, including reasoning.
An exact answer must finish naturally. A length cutoff fails the trial.
Each prompt has `N` tokens, with about 640 differing tokens at the end.
All four clients must overlap in wall time and return their own exact codes.
The benchmark verifies every prompt token ID, requires at least one cold
request in each group and checks that isolated requests have no cache hits.

Compare `group_wall_ms` and `duplicated_shared_prefix_tokens`. The latter
counts common-prefix tokens billed as uncached beyond the first copy. It
does not include internal retries after preemption. Client overlap alone
cannot establish simultaneous GPU execution.

`recall-N` checks codes about 10%, 50% and 90% through a document of 2,048 to
1,047,936 prompt tokens. It reserves 640 tokens for reasoning and the answer.
One fresh salt covers the cold lookup and two follow-ups. Both follow-ups must
reuse at least 95% of the prompt. Every lookup must match the IDs from
`/tokenize`, return its exact code and stop naturally. The nonstreaming client
reports server TTFT and wall time including prompt ID transfer. A recall-only
run skips the two warmup requests. Use `recall-32768` for a short rehearsal.

Add `--stream-decode --recall-decode-repeats 3` to alternate three pairs
of prose and code generations after the lookups. Each generation uses
temperature 1 and low reasoning effort. The benchmark changes the document
tail to fit the new instructions at exactly `N` tokens. It checks every
streamed prompt ID and requires at least 95% prefix reuse. Pick an output
length from 2 to 640 tokens with `--max-tokens`. Use `--no-spec` for plain
decoding. Keep `--repeats 1` for one cold document per size.

The report includes `cold_prefill_tps` from server time to first token
and median `warm_prose_decode_tps` and `warm_code_decode_tps` for each
document. The corresponding `stream_decode_tps` fields measure client
receipt. A failed generation sets `decode_error`, omits incomplete decode
medians and returns a failing exit status. Completed lookups and successful
generation rows remain in the report.

The sustained cases pair a 512-token greedy code reply with an exact-size cold
retrieval. Both stream. `prefill-first` starts the code request after `--delay`
seconds. `code-first` starts retrieval after the first code token event and checks
that prefill began before the code stream finished. Compare time to 128 IDs
(`code_128_ms`), time to all generated IDs (`code_last_ms`), the longest gap
between token events (`code_max_gap_ms`), and total retrieval time
(`long_wall_ms`). IDs include reasoning. A short wait for the first token alone
can hide a stalled stream.

Mixed sends a short streamed arithmetic probe after a default 0.30-second delay and
requires both exact answers. The short client TTFT starts just before the HTTP request
and ends when the first token IDs arrive. The overlap check bounds events on the client
clock using server durations converted to seconds.

- Latest long scheduling time is long client end minus long server TTFT and generation time.
- Earliest long first token is long client start plus long server queue time and TTFT.
- Latest short enqueue time is short client start plus short client TTFT minus short
  server queue time and TTFT.

Overlap requires this order within the long client interval. The long scheduling bound
is strictly before short client start, which is at or before the short enqueue bound,
which is strictly before the long first-token bound.
Unconfirmed overlap, API errors, incomplete replies or metrics, cache hits, and failed
answer or length checks fail trials. Any failed trial gives exit `1`. The JSON records
failures and summarizes successful trials only. A warmup error aborts before the sweep.

## Check streaming on the live server

```bash
MUSE_LIVE_BASE_URL="$URL" MUSE_LIVE_MODEL="$MODEL" \
  python3 -m unittest discover -s tests -p test_live_streaming.py -v
```

These opt-in checks exercise OpenAI chat and Anthropic Messages with about 158K
input tokens each. The default 15-second heartbeat must arrive before generated
content. Each stream must finish with the correct code and usage. A separate echo
request checks prompt-token details in continuous usage. If the server finishes
prefill faster than the heartbeat interval, increase `MUSE_LIVE_PROMPT_SIZE` or
set a shorter `SSE_KEEP_ALIVE_INTERVAL` when launching it.

## Run tests in the built image without a GPU

```bash
source ./config.sh
docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void \
  -v "$PWD:/repo:ro" -v "$MODEL_DIR:/model:ro" -e MODEL_DIR=/model \
  -w /repo --entrypoint python3 "$IMAGE" \
  -B -m pytest -p no:cacheprovider tests
```

The tokenizer mount lets the prompt token cache and reasoning parser tests
compare against the installed Muse tokenizer. Without it they are skipped.

## Check the DFlash-2 batch taper

On v8, compare `DFLASH_TOKENS_PER_BATCH_SIZE=` with
`DFLASH_TOKENS_PER_BATCH_SIZE=auto` (default, alias `taper`). Keep `DFLASH_TOKENS=15`
on both launches. Run paired decode cases at client concurrency 1, 4, and 8.
Use `MAX_NUM_SEQS=4` for the one- and four-stream cases and `MAX_NUM_SEQS=8`
for eight streams. Compare `wall_tps` and per-stream `decode_tps`, and repeat
the serial quality gate with the same cache mode.

The preset sets one draft length for each scheduled batch and caps it at
`DFLASH_TOKENS`. Custom schedules use JSON such as
`DFLASH_TOKENS_PER_BATCH_SIZE='[[1,4,15],[5,8,7]]'`. Ranges are inclusive
and disjoint and must start at batch size 1. A range can set K to 0 to skip
speculation. vLLM clips the schedule to `MAX_NUM_SEQS` and carries the
previous K through gaps and beyond the final range. The launcher rejects
the schedule with `DFLASH=0`, `DFLASH_TOKENS=0`, `DFLASH_TREE=1`, or any
enabled `SUFFIX_CASCADE` mode.

For single-stream decode near 1M context, compare static `DFLASH_TOKENS=7`
with `15` and leave the batch taper empty. Keep 15 for short single-stream decode.

## Check the GPU suffix cascade

Run the cascade tests in the built image with GPU access:

```bash
source ./config.sh
docker run --rm --gpus "device=${GPU:-0}" --network none \
  -v "$PWD:/repo:ro" -w /repo --entrypoint python3 "$IMAGE" \
  -B -m pytest -p no:cacheprovider -v tests/test_suffix_cascade.py \
  tests/test_dflash2_two_stage_head.py tests/test_spec_sampler_xqa_warmup.py
```

The cascade tests cover head retention after rollover, request-slot reuse,
exact probability cache updates, and context KV writes across a skipped
neural query pass. For serving comparisons, match the workload and launch
settings across `SUFFIX_CASCADE=0`, `1`, and `skip`. Use the serial quality
gate above and include repetitive edits and non-repetitive decode.

## Check host KV offload

Use the built image from `config.sh` (`source ./config.sh`).

| Variable | Default | Purpose |
| --- | --- | --- |
| `KV_OFFLOAD_GIB` | `0` | Maximum host KV capacity in GiB. A positive value enables native CPU offload. |
| `KV_OFFLOAD_DYNAMIC` | `1` | Allocate anonymous pinned slabs on demand. Set `0` for vLLM's eager shared-memory allocation. |
| `KV_OFFLOAD_RAM_RESERVE_GB` | `12` | Linux `MemAvailable` reserve in GiB. Elastic offload evicts idle slabs below this reserve. |

Run `tests/test_kv_offload.py` in `$IMAGE` to check compatibility,
slab growth, pressure eviction, and the 128-token prompt-logprob chunk limit.
The CUDA round-trip test requires GPU access and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Test vision encoder preparation and CUDA graphs

Run the vision tests in the patched image with GPU access.

```bash
source ./config.sh
docker run --rm --gpus "device=${GPU:-0}" --network none \
  -v "$PWD:/repo:ro" -w /repo --entrypoint python3 "$IMAGE" \
  -B -m pytest -p no:cacheprovider tests/test_muse_vision_accel.py -v
```

For live comparisons, restart with the same settings and toggle `VIT_CUDAGRAPH`
between `0` and `1`. `VIT_CUDAGRAPH_MAX_TOKENS` caps the automatic graph budget.
Batches above the budget run eagerly. Uncapped `VIT_CUDAGRAPH=1` eliminates the
cold first-image JIT spike at the cost of ~1.35 GiB graph memory (~314K fewer KV
tokens) and ~8 s longer startup on 32 GB RTX 5090, so `VIT_CUDAGRAPH=0` remains
the default.

The checkpoint uses MXFP8 for the ViT attention projections and the second MLP
projection. vLLM's default SM120 route selects FlashInfer CUTLASS explicitly.
The cuDNN ranking backport applies to FlashInfer calls with `backend="auto"`.

## Test the SM120 native NVFP4 prefill kernel on GPU

```bash
source ./config.sh
docker run --rm --gpus "device=${GPU:-0}" --network none \
  -v "$PWD:/repo:ro" -w /repo --entrypoint python3 "$IMAGE" \
  -B -m pytest -p no:cacheprovider tests/test_sm120_nvfp4_prefill.py -v
```

This checks the compiled `/usr/local/lib/libmuse_sm120_nvfp4_prefill.so` kernel
against an FP32 reference across `NVFP4_NATIVE_PREFILL=2` and `1`, mixed
decode+prefill `kv_indptr` offsets, non-contiguous `Q`/`O` strides, HND layout,
and split-KV merges. To compare server modes end to end, run `quality_gate.py`
and `benchmark.py --cases recall-32768 recall-105000 recall-262144` with
`NVFP4_NATIVE_PREFILL=2` (default), `1`, and `0` (stock FlashInfer FA2).

## Verify v5 tool calls, vision and attention

Use a running server with vision enabled. The two requests check a numeric
postal code declared as a string and transcription of the repository banner.
The client inspects the tool arguments without calling the tool.

```bash
MUSE_LIVE_BASE_URL="$URL" MUSE_LIVE_MODEL="$MODEL" \
  python3 -m unittest discover -s tests -p test_live_muse.py -v
```

For an eight-stream comparison, start the server with `MAX_NUM_SEQS=8` and
run the following command. The wall rate includes prompt processing. The
decode rate is per stream. Use `--stream-decode` for aggregate client decode.

```bash
python3 scripts/benchmark.py --base-url "$URL" --model "$MODEL" \
  --cases tutorial:4:0 tutorial:8:0 --repeats 3 --output "$REPORTS/eight.json"
```

With the server stopped, check the optional sliding-window kernel on a free
5090. This compares causal target and noncausal draft attention with a dense
FP32 reference and FA2, including uneven batches and CUDA graph replay.

```bash
source ./config.sh
docker run --rm --gpus "device=${GPU:-0}" --network none \
  -v "$PWD:/repo:ro" -w /repo --entrypoint python3 "$IMAGE" \
  -B scripts/benchmark_swa.py
```

## Test SM120 CuTe NVFP4 decode

Run the kernel checks in the built image (`source ./config.sh`) with GPU access:

```bash
source ./config.sh
docker run --rm --gpus "device=${GPU:-0}" --network none \
  -v "$PWD:/repo:ro" -w /repo --entrypoint python3 "$IMAGE" \
  -B -m pytest -p no:cacheprovider -v tests/test_sm120_cute_nvfp4_decode.py \
  tests/test_sm120_nvfp4_prefill.py tests/test_dflash2_tree.py
```

Set `NVFP4_DECODE_BACKEND=xqa` to force FlashInfer XQA instead of the
default `sm120_cute` backend on this image. `sm120_cute` reads the existing
NVFP4 pages in place for causal, global, uniform BF16 decode with up to 16
query tokens per request. Tree batches, ragged batches, wider queries, and
unsupported layouts fall back to XQA automatically. The split and merge
kernels use the GPU sequence lengths on each CUDA graph replay. The test
replays one graph through the 1M-token limit and compares against eager and
FP32.

## Test inline Thinkingless compression

Run the Thinkingless loader, effort-gating, and SM120 `muse_rank1_add` CUDA
kernel tests in the built image with GPU access:

```bash
source ./config.sh
docker run --rm --gpus "device=${GPU:-0}" --network none \
  -v "$PWD:/repo:ro" -w /repo --entrypoint python3 "$IMAGE" \
  -B -m pytest -p no:cacheprovider -v tests/test_thinkingless.py \
  tests/test_glp_steering.py tests/test_sm120_fusions.py
```

This checks fail-closed safetensors validation, bit-exact zero-scale copy,
strided packed `gate` slicing at layer 51, CUDA graph replay with in-place
per-token scale updates, opening-system-turn effort detection (including
prompt-injection resistance), and KV `cache_salt` isolation (`tl:0` vs `tl:1`).
To test coexistence with GLP steering live, start with
`GLP_STEERING=1 THINKINGLESS=1 ./start.sh` and send concurrent requests across
`vllm_xargs.glp_alpha` and `vllm_xargs.thinkingless_scale`.
