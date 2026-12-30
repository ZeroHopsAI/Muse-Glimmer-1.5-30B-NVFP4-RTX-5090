#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
PORT="${PORT:-8032}"
SERVED_MODEL_ID="${SERVED_MODEL_ID:-$MODEL_ID}"
GPU="${GPU_UUID:-${GPU:-0}}"
BIND_ADDRESS="${BIND_ADDRESS:-127.0.0.1}"
SSE_KEEP_ALIVE_INTERVAL="${SSE_KEEP_ALIVE_INTERVAL:-15}"
FORCE_INCLUDE_USAGE="${FORCE_INCLUDE_USAGE:-0}"
CHAT_DATE="${CHAT_DATE:-}"
PIN_CHAT_DATE="${PIN_CHAT_DATE:-${CHAT_DATE:+1}}"
PIN_CHAT_DATE="${PIN_CHAT_DATE:-0}"
PREFIX_CACHE_RETENTION_INTERVAL="${PREFIX_CACHE_RETENTION_INTERVAL:-0}"
PROMPT_TOKEN_CACHE="${PROMPT_TOKEN_CACHE:-1}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
KV_OFFLOAD_GIB="${KV_OFFLOAD_GIB:-0}"
KV_OFFLOAD_DYNAMIC="${KV_OFFLOAD_DYNAMIC:-1}"
KV_OFFLOAD_RAM_RESERVE_GB="${KV_OFFLOAD_RAM_RESERVE_GB:-}"
NVFP4_SPLIT_KV_MIN_TOKENS="${NVFP4_SPLIT_KV_MIN_TOKENS:-0}"
NVFP4_NATIVE_PREFILL="${NVFP4_NATIVE_PREFILL:-2}"
NVFP4_DECODE_BACKEND="${NVFP4_DECODE_BACKEND:-sm120_cute}"
SPLIT_SWA="${SPLIT_SWA:-0}"
SM120_FUSIONS="${SM120_FUSIONS:-1}"
VIT_CUDAGRAPH="${VIT_CUDAGRAPH:-0}"
VIT_CUDAGRAPH_MAX_TOKENS="${VIT_CUDAGRAPH_MAX_TOKENS:-}"
DFLASH_TREE="${DFLASH_TREE:-0}"
DFLASH_TOKENS="${DFLASH_TOKENS:-15}"
DFLASH_TOKENS_PER_BATCH_SIZE_SET=0
if [[ "${DFLASH_TOKENS_PER_BATCH_SIZE+x}" == x ]]; then
  DFLASH_TOKENS_PER_BATCH_SIZE_SET=1
fi
DFLASH_TOKENS_PER_BATCH_SIZE="${DFLASH_TOKENS_PER_BATCH_SIZE-}"
DFLASH_TWO_STAGE_HEAD="${DFLASH_TWO_STAGE_HEAD:-1}"
SUFFIX_CASCADE="${SUFFIX_CASCADE:-0}"
SUFFIX_CASCADE_TOKENS="${SUFFIX_CASCADE_TOKENS:-}"
SUFFIX_HEAD_KEEP="${SUFFIX_HEAD_KEEP:-8192}"
NVFP4_MLP_BACKEND="${NVFP4_MLP_BACKEND:-auto}"
NVFP4_W4A16_BACKEND="${NVFP4_W4A16_BACKEND:-auto}"
GLP_VECTOR="${GLP_VECTOR:-}"
GLP_STEERING="${GLP_STEERING:-${GLP_VECTOR:+1}}"
GLP_STEERING="${GLP_STEERING:-0}"
GLP_ALPHA="${GLP_ALPHA:-}"
GLP_LAYERS="${GLP_LAYERS:-}"
THINKINGLESS_ADAPTER="${THINKINGLESS_ADAPTER:-}"
THINKINGLESS="${THINKINGLESS:-${THINKINGLESS_ADAPTER:+1}}"
THINKINGLESS="${THINKINGLESS:-0}"
THINKINGLESS_SCALE="${THINKINGLESS_SCALE:-}"
THINKINGLESS_EFFORTS="${THINKINGLESS_EFFORTS:-}"
die() { echo "[muse-glimmer] $*" >&2; exit 1; }

kv_offload_size_kind() {
  [[ "$1" =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?$ ]] || return 1
  LC_ALL=C awk -v value="$1" 'BEGIN {
    if (value * 1073741824 > 1.7976931348623157e308) exit 1
    print (value + 0 > 0 ? "positive" : "zero")
  }'
}

KV_OFFLOAD_SIZE_KIND="$(kv_offload_size_kind "$KV_OFFLOAD_GIB")" \
  || die "KV_OFFLOAD_GIB must be a finite non-negative size in GiB"
[[ "$KV_OFFLOAD_DYNAMIC" =~ ^[01]$ ]] || die "KV_OFFLOAD_DYNAMIC must be 0 or 1"
if [[ -n "$KV_OFFLOAD_RAM_RESERVE_GB" ]]; then
  kv_offload_size_kind "$KV_OFFLOAD_RAM_RESERVE_GB" >/dev/null \
    || die "KV_OFFLOAD_RAM_RESERVE_GB must be a finite non-negative size in GiB"
fi

[[ "$GPU" != *,* ]] || die "Serve on exactly one GPU"
[[ "$SSE_KEEP_ALIVE_INTERVAL" =~ ^[0-9]+$ ]] || die "SSE_KEEP_ALIVE_INTERVAL must be a non-negative integer in seconds"
[[ "$FORCE_INCLUDE_USAGE" =~ ^[01]$ ]] || die "FORCE_INCLUDE_USAGE must be 0 or 1"
[[ "$PIN_CHAT_DATE" =~ ^[01]$ ]] || die "PIN_CHAT_DATE must be 0 or 1"
if [[ "$PIN_CHAT_DATE" == "1" ]]; then
  CHAT_DATE="${CHAT_DATE:-$(date +%Y-%m-%d)}"
  [[ "$CHAT_DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ && "$CHAT_DATE" != 0000-* &&
     "$(date -u -d "$CHAT_DATE" +%Y-%m-%d 2>/dev/null)" == "$CHAT_DATE" ]] \
    || die "CHAT_DATE must be a valid calendar date in YYYY-MM-DD format"
fi
[[ "$PROMPT_TOKEN_CACHE" =~ ^[01]$ ]] || die "PROMPT_TOKEN_CACHE must be 0 or 1"
[[ "$NVFP4_SPLIT_KV_MIN_TOKENS" =~ ^(0|[1-9][0-9]{0,6})$ ]] || die "NVFP4_SPLIT_KV_MIN_TOKENS must be an integer from 0 to 9999999"
[[ "$NVFP4_NATIVE_PREFILL" =~ ^[012]$ ]] || die "NVFP4_NATIVE_PREFILL must be 0, 1, or 2"
[[ "$NVFP4_DECODE_BACKEND" =~ ^(xqa|sm120_cute)$ ]] || die "NVFP4_DECODE_BACKEND must be xqa or sm120_cute"
[[ "$SPLIT_SWA" =~ ^[01]$ ]] || die "SPLIT_SWA must be 0 or 1"
[[ "$SM120_FUSIONS" =~ ^[01]$ ]] || die "SM120_FUSIONS must be 0 or 1"
[[ "$VIT_CUDAGRAPH" =~ ^[01]$ ]] || die "VIT_CUDAGRAPH must be 0 or 1"
if [[ -n "$VIT_CUDAGRAPH_MAX_TOKENS" ]]; then
  [[ "$VIT_CUDAGRAPH_MAX_TOKENS" =~ ^(6[4-9]|[7-9][0-9]|[1-9][0-9]{2,})$ ]] \
    || die "VIT_CUDAGRAPH_MAX_TOKENS must be an integer of at least 64 without leading zeros"
fi
[[ "$DFLASH_TREE" =~ ^[01]$ ]] || die "DFLASH_TREE must be 0 or 1"
[[ "$DFLASH_TOKENS" =~ ^(0|[1-9][0-9]*)$ ]] || die "DFLASH_TOKENS must be a non-negative decimal integer without leading zeros"
[[ "$DFLASH_TWO_STAGE_HEAD" =~ ^[01]$ ]] || die "DFLASH_TWO_STAGE_HEAD must be 0 or 1"
[[ "$SUFFIX_CASCADE" =~ ^(0|1|skip)$ ]] || die "SUFFIX_CASCADE must be 0, 1, or skip"
if [[ "$DFLASH_TOKENS_PER_BATCH_SIZE_SET" == 0 && "${DFLASH:-1}" != 0 && "$DFLASH_TOKENS" != 0 && "$DFLASH_TREE" == 0 && "$SUFFIX_CASCADE" == 0 ]]; then
  DFLASH_TOKENS_PER_BATCH_SIZE="auto"
fi
if [[ -n "$DFLASH_TOKENS_PER_BATCH_SIZE" ]]; then
  [[ "${DFLASH:-1}" != 0 && "$DFLASH_TOKENS" != 0 ]] \
    || die "DFLASH_TOKENS_PER_BATCH_SIZE requires DFlash-2 with positive DFLASH_TOKENS"
  [[ "$DFLASH_TREE" == 0 ]] || die "DFLASH_TOKENS_PER_BATCH_SIZE conflicts with DFLASH_TREE=1"
  [[ "$SUFFIX_CASCADE" == 0 ]] || die "DFLASH_TOKENS_PER_BATCH_SIZE conflicts with SUFFIX_CASCADE=$SUFFIX_CASCADE"
  [[ "${MAX_NUM_SEQS:-4}" =~ ^[1-9][0-9]*$ ]] \
    || die "DFLASH_TOKENS_PER_BATCH_SIZE requires a positive decimal MAX_NUM_SEQS without leading zeros"
  command -v python3 >/dev/null || die "DFLASH_TOKENS_PER_BATCH_SIZE requires python3 on the host"
  DFLASH_TOKENS_PER_BATCH_SIZE="$(python3 -I - "$DFLASH_TOKENS_PER_BATCH_SIZE" "$DFLASH_TOKENS" <<'PY'
import json
import sys

value, draft_tokens = sys.argv[1:]
try:
    cap = int(draft_tokens)
    if value in ("auto", "taper"):
        schedule = [
            [start, end, min(k, cap)]
            for start, end, k in ((1, 2, 15), (3, 4, 11), (5, 8, 7))
        ]
    else:
        schedule = json.loads(value)
except (ValueError, RecursionError):
    sys.exit("Expected auto, taper, or a valid JSON schedule with integer values")

if not isinstance(schedule, list) or not schedule:
    sys.exit("Expected a non-empty JSON array of [min_batch, max_batch, k] entries")
for entry in schedule:
    if not isinstance(entry, list) or len(entry) != 3 or any(type(n) is not int for n in entry):
        sys.exit("Each [min_batch, max_batch, k] entry must contain exactly three integers")
    start, end, k = entry
    if not 1 <= start <= end:
        sys.exit("Each batch-size range must satisfy 1 <= min_batch <= max_batch")
    if not 0 <= k <= cap:
        sys.exit("Each k must satisfy 0 <= k <= DFLASH_TOKENS")

schedule.sort(key=lambda entry: entry[0])
if schedule[0][0] != 1:
    sys.exit("The first batch-size range must start at 1")
if any(left[1] >= right[0] for left, right in zip(schedule, schedule[1:])):
    sys.exit("Batch-size ranges must not overlap")
print(json.dumps(schedule, separators=(",", ":")))
PY
  )" || die "Invalid DFLASH_TOKENS_PER_BATCH_SIZE"
fi
if [[ -n "$SUFFIX_CASCADE_TOKENS" ]]; then
  [[ "$SUFFIX_CASCADE_TOKENS" =~ ^(1[5-9]|[2-5][0-9]|6[0-4])$ ]] \
    || die "SUFFIX_CASCADE_TOKENS must be an integer from 15 to 64"
fi
[[ "$SUFFIX_HEAD_KEEP" =~ ^(0|[1-9][0-9]*)$ ]] || die "SUFFIX_HEAD_KEEP must be a non-negative integer without leading zeros"
if [[ "$SUFFIX_CASCADE" != 0 ]]; then
  [[ "${DFLASH:-1}" != 0 && "$DFLASH_TOKENS" != 0 ]] || die "SUFFIX_CASCADE requires DFlash-2"
  [[ "$DFLASH_TREE" == 0 ]] || die "SUFFIX_CASCADE conflicts with DFLASH_TREE=1"
  [[ "$DFLASH_TOKENS" =~ ^([1-9]|1[0-5])$ ]] || die "SUFFIX_CASCADE requires 1 to 15 DFLASH_TOKENS"
fi
if [[ "$SUFFIX_CASCADE" == skip ]]; then
  [[ "$DFLASH_TOKENS" == 15 && "${SUFFIX_CASCADE_TOKENS:-15}" == 15 ]] \
    || die "SUFFIX_CASCADE=skip requires SUFFIX_CASCADE_TOKENS and DFLASH_TOKENS to be 15"
fi
[[ "$NVFP4_MLP_BACKEND" =~ ^(auto|flashinfer_cutlass|flashinfer_b12x)$ ]] || die "NVFP4_MLP_BACKEND must be auto, flashinfer_cutlass or flashinfer_b12x"
[[ "$NVFP4_W4A16_BACKEND" =~ ^(auto|marlin|humming)$ ]] || die "NVFP4_W4A16_BACKEND must be auto, marlin or humming"
[[ "$GLP_STEERING" =~ ^[01]$ ]] || die "GLP_STEERING must be 0 or 1"
if [[ -n "$GLP_ALPHA" ]]; then
  [[ "$GLP_ALPHA" =~ ^-?([0-9]+(\.[0-9]*)?|\.[0-9]+)$ ]] || die "GLP_ALPHA must be a finite decimal number"
fi
if [[ -n "$GLP_LAYERS" ]]; then
  [[ "$GLP_LAYERS" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || die "GLP_LAYERS must be comma-separated layer IDs or a-b spans"
fi
[[ "$THINKINGLESS" =~ ^[01]$ ]] || die "THINKINGLESS must be 0 or 1"
if [[ -n "$THINKINGLESS_SCALE" ]]; then
  [[ "$THINKINGLESS_SCALE" =~ ^-?([0-9]+(\.[0-9]*)?|\.[0-9]+)$ ]] || die "THINKINGLESS_SCALE must be a finite decimal number"
fi
if [[ -n "$THINKINGLESS_EFFORTS" ]]; then
  [[ "$THINKINGLESS_EFFORTS" =~ ^(all|(low|medium|high|xhigh)(,(low|medium|high|xhigh))*)$ ]] \
    || die "THINKINGLESS_EFFORTS must be 'all' or comma-separated efforts from low,medium,high,xhigh"
fi
[[ "$PREFIX_CACHE_RETENTION_INTERVAL" =~ ^[0-9]+$ ]] || die "PREFIX_CACHE_RETENTION_INTERVAL must be a non-negative integer in tokens"
[[ -f "$MODEL_DIR/.installed-revision" && "$(cat "$MODEL_DIR/.installed-revision")" == "$MODEL_REVISION" ]] \
  || die "Run $SCRIPT_DIR/install.sh first (missing model $MODEL_REPO@$MODEL_REVISION)"
[[ "$(docker image inspect -f '{{index .Config.Labels "muse-glimmer.base-image"}}' "$IMAGE" 2>/dev/null)" == "$BASE_IMAGE" ]] \
  || die "Image $IMAGE is missing or not built from the pinned base; run $SCRIPT_DIR/install.sh"
[[ "$(docker image inspect -f '{{index .Config.Labels "muse-glimmer.recipe-version"}}' "$IMAGE" 2>/dev/null)" == "$RECIPE_VERSION" ]] \
  || die "Image $IMAGE is outdated (expected recipe v$RECIPE_VERSION); run $SCRIPT_DIR/install.sh"

GLP_VECTOR_PATH=""
if [[ "$GLP_STEERING" == "1" ]]; then
  if [[ -n "$GLP_VECTOR" ]]; then
    [[ -f "$GLP_VECTOR" ]] || die "GLP_VECTOR file not found: $GLP_VECTOR"
    GLP_VECTOR_PATH="$(cd "$(dirname "$GLP_VECTOR")" && pwd)/$(basename "$GLP_VECTOR")"
  else
    GLP_VECTOR_PATH="$GLP_DIR/$GLP_FILENAME"
    if [[ ! -f "$GLP_DIR/.installed-revision" || "$(cat "$GLP_DIR/.installed-revision")" != "$GLP_REVISION" || ! -f "$GLP_VECTOR_PATH" ]]; then
      if [[ -z "${HF_TOKEN:-}" && -f "$HOME/.cache/huggingface/token" ]]; then
        HF_TOKEN="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
        export HF_TOKEN
      fi
      [[ -n "${HF_TOKEN:-}" ]] \
        || die "GLP_STEERING=1 needs HF_TOKEN to download gated repo $GLP_REPO (accept the Responsible Use Agreement at https://huggingface.co/$GLP_REPO first, or pass GLP_VECTOR=/path/to/file.gguf)"
      mkdir -p "$GLP_DIR"
      echo "[muse-glimmer] fetching $GLP_REPO@$GLP_REVISION into $GLP_DIR" >&2
      docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_TOKEN \
        -v "$GLP_DIR:/model" -v "$SCRIPT_DIR/scripts/fetch_model.py:/opt/fetch_model.py:ro" \
        --entrypoint python3 "$IMAGE" -I /opt/fetch_model.py "$GLP_REPO" "$GLP_REVISION" /model >&2
    fi
    printf '%s  %s\n' "$GLP_SHA256" "$GLP_VECTOR_PATH" | sha256sum --check --strict >/dev/null \
      || die "GLP vector checksum mismatch for $GLP_VECTOR_PATH (expected $GLP_SHA256)"
  fi
fi

THINKINGLESS_ADAPTER_PATH=""
if [[ "$THINKINGLESS" == "1" ]]; then
  if [[ -n "$THINKINGLESS_ADAPTER" ]]; then
    [[ -f "$THINKINGLESS_ADAPTER" ]] || die "THINKINGLESS_ADAPTER file not found: $THINKINGLESS_ADAPTER"
    THINKINGLESS_ADAPTER_PATH="$(cd "$(dirname "$THINKINGLESS_ADAPTER")" && pwd)/$(basename "$THINKINGLESS_ADAPTER")"
  else
    THINKINGLESS_ADAPTER_PATH="$THINKINGLESS_DIR/$THINKINGLESS_FILENAME"
    if [[ ! -f "$THINKINGLESS_DIR/.installed-revision" || "$(cat "$THINKINGLESS_DIR/.installed-revision")" != "$THINKINGLESS_REVISION" || ! -f "$THINKINGLESS_ADAPTER_PATH" ]]; then
      if [[ -z "${HF_TOKEN:-}" && -f "$HOME/.cache/huggingface/token" ]]; then
        HF_TOKEN="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
        export HF_TOKEN
      fi
      mkdir -p "$THINKINGLESS_DIR"
      echo "[muse-glimmer] fetching $THINKINGLESS_REPO@$THINKINGLESS_REVISION ($THINKINGLESS_FILENAME) into $THINKINGLESS_DIR" >&2
      docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp ${HF_TOKEN:+-e HF_TOKEN} \
        -v "$THINKINGLESS_DIR:/model" -v "$SCRIPT_DIR/scripts/fetch_model.py:/opt/fetch_model.py:ro" \
        --entrypoint python3 "$IMAGE" -I /opt/fetch_model.py "$THINKINGLESS_REPO" "$THINKINGLESS_REVISION" /model "$THINKINGLESS_FILENAME" >&2
    fi
    printf '%s  %s\n' "$THINKINGLESS_SHA256" "$THINKINGLESS_ADAPTER_PATH" | sha256sum --check --strict >/dev/null \
      || die "Thinkingless adapter checksum mismatch for $THINKINGLESS_ADAPTER_PATH (expected $THINKINGLESS_SHA256)"
  fi
fi

# Clean up any orphaned container for this port whose docker client died.
while read -r NAME CLIENT_PID; do
  [[ -n "$NAME" ]] || continue
  [[ "$(ps -o args= -p "$CLIENT_PID" 2>/dev/null)" == *"--name $NAME "* ]] || docker rm -f "$NAME" >/dev/null
done < <(docker ps -a --filter "label=muse-glimmer.port=$PORT" --format '{{.Names}} {{.Label "muse-glimmer.client-pid"}}')

if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
  die "Port $PORT is occupied by another server"
fi

for ((ATTEMPT=0; ATTEMPT<=30; ATTEMPT++)); do
  FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  [[ "$FREE_MIB" -ge "${MIN_FREE_MIB:-30000}" ]] && break
  (( ATTEMPT < 30 )) || die "Insufficient free VRAM on GPU $GPU ($FREE_MIB MiB)"
  sleep 1
done

KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-nvfp4}"
KV_CACHE_SKIP_LAYERS="${KV_CACHE_SKIP_LAYERS:-sliding_window}"
KV_CACHE_LAYOUT="${KV_CACHE_LAYOUT:-BLNHC}"
# Keep the long-context budget. See the 4,032 vs 4,096 sweep in docs/v5.md.
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4032}"
TEXT_ONLY="${TEXT_ONLY:-0}"
SKIP_MM_PROFILING="${SKIP_MM_PROFILING:-1}"

ARGS=(/models/Muse-Glimmer-1.5-30B-NVFP4
  --served-model-name "$SERVED_MODEL_ID"
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1
  --max-model-len "${MAX_MODEL_LEN:-1048576}"
  --max-num-seqs "${MAX_NUM_SEQS:-4}"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "${GPU_UTIL:-0.95}"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --reasoning-parser muse_glimmer
  --enable-auto-tool-choice
  --tool-call-parser muse_glimmer
  --sse-keep-alive-interval "$SSE_KEEP_ALIVE_INTERVAL"
  --enable-per-request-metrics
  --enable-prompt-tokens-details)

LINEAR_BACKENDS=""
if [[ "$NVFP4_MLP_BACKEND" != "auto" ]]; then
  LINEAR_BACKENDS="\"nvfp4_w4a4\":\"$NVFP4_MLP_BACKEND\""
fi
if [[ "$NVFP4_W4A16_BACKEND" != "auto" ]]; then
  LINEAR_BACKENDS+="${LINEAR_BACKENDS:+,}\"nvfp4_w4a16\":\"$NVFP4_W4A16_BACKEND\""
fi
if [[ -n "$LINEAR_BACKENDS" ]]; then
  ARGS+=(--kernel-config "{\"linear_backend_per_quant\":{$LINEAR_BACKENDS}}")
fi

case "${PREFILL_YIELD:-off}" in
  off) ;;
  short) ARGS+=(--scheduler-cls vllm.v1.core.sched.muse_scheduler.MuseScheduler) ;;
  *) die "PREFILL_YIELD must be off or short" ;;
esac

if [[ -n "$KV_CACHE_SKIP_LAYERS" ]]; then
  ARGS+=(--kv-cache-dtype-skip-layers "$KV_CACHE_SKIP_LAYERS")
fi

if [[ "$PREFIX_CACHE_RETENTION_INTERVAL" =~ [1-9] ]]; then
  ARGS+=(--prefix-cache-retention-interval "$PREFIX_CACHE_RETENTION_INTERVAL")
fi

if [[ "$FORCE_INCLUDE_USAGE" == "1" ]]; then
  ARGS+=(--enable-force-include-usage)
fi

if [[ "$PIN_CHAT_DATE" == "1" ]]; then
  ARGS+=(--default-chat-template-kwargs "{\"current_date\":\"$CHAT_DATE\"}")
fi

if [[ "$TEXT_ONLY" == "1" ]]; then
  ARGS+=(--language-model-only)
else
  DEFAULT_MM_LIMIT='{"video":0}'
  ARGS+=(--limit-mm-per-prompt "${LIMIT_MM_PER_PROMPT:-$DEFAULT_MM_LIMIT}")
  if [[ "$SKIP_MM_PROFILING" == "1" ]]; then
    ARGS+=(--skip-mm-profiling)
  fi
  if [[ "$VIT_CUDAGRAPH" == "1" ]]; then
    VIT_CUDAGRAPH_CAP=""
    if [[ -n "$VIT_CUDAGRAPH_MAX_TOKENS" ]]; then
      VIT_CUDAGRAPH_CAP=",\"encoder_cudagraph_max_token_budget\":$VIT_CUDAGRAPH_MAX_TOKENS"
    fi
    ARGS+=(--compilation-config "{\"cudagraph_mm_encoder\":true$VIT_CUDAGRAPH_CAP}")
  fi
fi

DOCKER_VOLUMES=(
  -v "$MODEL_DIR:/models/Muse-Glimmer-1.5-30B-NVFP4:ro"
  -v "$CACHE_VOLUME:/root/.cache"
)
DOCKER_ENV=()

if [[ "$KV_OFFLOAD_SIZE_KIND" == positive ]]; then
  ARGS+=(--kv-offloading-backend native --kv-offloading-size "$KV_OFFLOAD_GIB")
  DOCKER_ENV+=(-e VLLM_MUSE_KV_OFFLOAD_DYNAMIC="$KV_OFFLOAD_DYNAMIC")
  if [[ -n "$KV_OFFLOAD_RAM_RESERVE_GB" ]]; then
    DOCKER_ENV+=(-e VLLM_MUSE_KV_OFFLOAD_RAM_RESERVE_GB="$KV_OFFLOAD_RAM_RESERVE_GB")
  fi
fi

if [[ -n "$PYTORCH_CUDA_ALLOC_CONF" ]]; then
  DOCKER_ENV+=(-e PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF")
fi

_CACHE_SUFFIX=""
if [[ "$GLP_STEERING" == "1" ]]; then
  DOCKER_VOLUMES+=(-v "$GLP_VECTOR_PATH:/models/glp.gguf:ro")
  _CACHE_SUFFIX+="-glp"
  DOCKER_ENV+=(-e VLLM_MUSE_GLP_PATH=/models/glp.gguf)
  if [[ -n "$GLP_ALPHA" ]]; then
    DOCKER_ENV+=(-e VLLM_MUSE_GLP_ALPHA="$GLP_ALPHA")
  fi
  if [[ -n "$GLP_LAYERS" ]]; then
    DOCKER_ENV+=(-e VLLM_MUSE_GLP_LAYERS="$GLP_LAYERS")
  fi
fi

if [[ "$THINKINGLESS" == "1" ]]; then
  DOCKER_VOLUMES+=(-v "$THINKINGLESS_ADAPTER_PATH:/models/thinkingless.safetensors:ro")
  _CACHE_SUFFIX+="-tl"
  DOCKER_ENV+=(-e VLLM_MUSE_THINKINGLESS_PATH=/models/thinkingless.safetensors)
  if [[ -n "$THINKINGLESS_SCALE" ]]; then
    DOCKER_ENV+=(-e VLLM_MUSE_THINKINGLESS_SCALE="$THINKINGLESS_SCALE")
  fi
  if [[ -n "$THINKINGLESS_EFFORTS" ]]; then
    DOCKER_ENV+=(-e VLLM_MUSE_THINKINGLESS_EFFORTS="$THINKINGLESS_EFFORTS")
  fi
fi

if [[ "$SM120_FUSIONS" == "0" ]]; then
  _CACHE_SUFFIX+="-nofuse"
fi

if [[ -n "$_CACHE_SUFFIX" ]]; then
  # Isolate the AOT compile cache when toggling compile-time graph branches.
  DOCKER_ENV+=(-e VLLM_CACHE_ROOT="/root/.cache/vllm$_CACHE_SUFFIX")
fi

DFLASH_SAMPLE_METHOD="${DFLASH_SAMPLE_METHOD:-probabilistic}"
DFLASH_TEMP_SCALE="${DFLASH_TEMP_SCALE:-1.0}"
if [[ "$DFLASH_TOKENS" != 0 ]]; then
  SPEC_CONFIG_EXTRA=""
  SPEC_TOKENS="$DFLASH_TOKENS"
  if [[ "$DFLASH_TREE" == 1 ]]; then
    [[ "$DFLASH_TOKENS" =~ ^([1-9]|1[0-5])$ ]] || die "DFLASH_TREE requires 1 to 15 draft tokens"
    DFLASH_REJECTION_METHOD="${DFLASH_REJECTION_METHOD:-standard}"
    [[ "$DFLASH_REJECTION_METHOD" == standard ]] || die "DFLASH_TREE requires DFLASH_REJECTION_METHOD=standard"
    SPEC_CONFIG_EXTRA=',"dflash2_selector":"tree"'
  else
    DFLASH_REJECTION_METHOD="${DFLASH_REJECTION_METHOD:-block}"
  fi
  if [[ "$SUFFIX_CASCADE" != 0 ]]; then
    SPEC_CONFIG_EXTRA=",\"suffix_cascade_min_match\":6,\"suffix_cascade_neural_tokens\":$DFLASH_TOKENS,\"suffix_head_keep\":$SUFFIX_HEAD_KEEP"
    if [[ "$SUFFIX_CASCADE" == skip ]]; then
      SPEC_CONFIG_EXTRA+=',"suffix_lookup_skip":true,"suffix_cascade_min_valid":15'
    else
      SPEC_TOKENS="${SUFFIX_CASCADE_TOKENS:-32}"
      SPEC_CONFIG_EXTRA+=",\"num_speculative_tokens_per_batch_size\":[[1,2,$SPEC_TOKENS],[3,8,15]]"
    fi
  elif [[ -n "$DFLASH_TOKENS_PER_BATCH_SIZE" ]]; then
    SPEC_CONFIG_EXTRA=",\"num_speculative_tokens_per_batch_size\":$DFLASH_TOKENS_PER_BATCH_SIZE"
  fi
  [[ -f "$DRAFT_DIR/.installed-revision" && "$(cat "$DRAFT_DIR/.installed-revision")" == "$DRAFT_REVISION" ]] \
    || die "Run $SCRIPT_DIR/install.sh first (missing drafter $DRAFT_REPO@$DRAFT_REVISION)"
  DOCKER_VOLUMES+=(-v "$DRAFT_DIR:/models/Muse-Glimmer-1.5-30B-NVFP4-assistant:ro")
  ARGS+=(
    --speculative-config "{\"method\":\"dflash\",\"model\":\"/models/Muse-Glimmer-1.5-30B-NVFP4-assistant\",\"num_speculative_tokens\":$SPEC_TOKENS,\"draft_sample_method\":\"$DFLASH_SAMPLE_METHOD\",\"draft_temperature_scale\":$DFLASH_TEMP_SCALE,\"rejection_sample_method\":\"$DFLASH_REJECTION_METHOD\"$SPEC_CONFIG_EXTRA}"
    --per-request-spec-decode-metrics summary
  )
fi

exec docker run --rm --name "muse-glimmer-1.5-$PORT-$$" \
  --label "muse-glimmer.port=$PORT" --label "muse-glimmer.client-pid=$$" \
  --gpus "device=$GPU" --ipc=host -p "$BIND_ADDRESS:$PORT:8000" \
  "${DOCKER_VOLUMES[@]}" \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0 \
  -e VLLM_KV_CACHE_LAYOUT="$KV_CACHE_LAYOUT" \
  -e TRITON_CACHE_DIR=/root/.cache/triton \
  -e CUDA_CACHE_PATH=/root/.cache/nv-compute -e CUDA_CACHE_MAXSIZE=4294967296 \
  -e VLLM_MUSE_PROMPT_TOKEN_CACHE="$PROMPT_TOKEN_CACHE" \
  -e VLLM_MUSE_NVFP4_SPLIT_KV_MIN_TOKENS="$NVFP4_SPLIT_KV_MIN_TOKENS" \
  -e VLLM_MUSE_NVFP4_NATIVE_PREFILL="$NVFP4_NATIVE_PREFILL" \
  -e VLLM_MUSE_NVFP4_DECODE_BACKEND="$NVFP4_DECODE_BACKEND" \
  -e VLLM_MUSE_SPLIT_SWA="$SPLIT_SWA" \
  -e VLLM_MUSE_SM120_FUSIONS="$SM120_FUSIONS" \
  -e VLLM_MUSE_DFLASH_TWO_STAGE_HEAD="$DFLASH_TWO_STAGE_HEAD" \
  "${DOCKER_ENV[@]}" \
  "$IMAGE" "${ARGS[@]}"
