#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
PORT="${PORT:-8032}"
SERVED_MODEL_ID="${SERVED_MODEL_ID:-$MODEL_ID}"
GPU="${GPU_UUID:-${GPU:-0}}"
BIND_ADDRESS="${BIND_ADDRESS:-127.0.0.1}"
SSE_KEEP_ALIVE_INTERVAL="${SSE_KEEP_ALIVE_INTERVAL:-15}"
PREFIX_CACHE_RETENTION_INTERVAL="${PREFIX_CACHE_RETENTION_INTERVAL:-0}"
PROMPT_TOKEN_CACHE="${PROMPT_TOKEN_CACHE:-1}"
NVFP4_SPLIT_KV_MIN_TOKENS="${NVFP4_SPLIT_KV_MIN_TOKENS:-0}"
NVFP4_NATIVE_PREFILL="${NVFP4_NATIVE_PREFILL:-2}"
die() { echo "[muse-glimmer] $*" >&2; exit 1; }

[[ "$GPU" != *,* ]] || die "Serve on exactly one GPU"
[[ "$SSE_KEEP_ALIVE_INTERVAL" =~ ^[0-9]+$ ]] || die "SSE_KEEP_ALIVE_INTERVAL must be a non-negative integer in seconds"
[[ "$PROMPT_TOKEN_CACHE" =~ ^[01]$ ]] || die "PROMPT_TOKEN_CACHE must be 0 or 1"
[[ "$NVFP4_SPLIT_KV_MIN_TOKENS" =~ ^(0|[1-9][0-9]{0,6})$ ]] || die "NVFP4_SPLIT_KV_MIN_TOKENS must be an integer from 0 to 9999999"
[[ "$NVFP4_NATIVE_PREFILL" =~ ^[012]$ ]] || die "NVFP4_NATIVE_PREFILL must be 0, 1, or 2"
[[ "$PREFIX_CACHE_RETENTION_INTERVAL" =~ ^[0-9]+$ ]] || die "PREFIX_CACHE_RETENTION_INTERVAL must be a non-negative integer in tokens"
[[ -f "$MODEL_DIR/.installed-revision" && "$(cat "$MODEL_DIR/.installed-revision")" == "$MODEL_REVISION" ]] \
  || die "Run $SCRIPT_DIR/install.sh first (missing model $MODEL_REPO@$MODEL_REVISION)"
[[ "$(docker image inspect -f '{{index .Config.Labels "muse-glimmer.base-image"}}' "$IMAGE" 2>/dev/null)" == "$BASE_IMAGE" ]] \
  || die "Image $IMAGE is missing or not built from the pinned base; run $SCRIPT_DIR/install.sh"
[[ "$(docker image inspect -f '{{index .Config.Labels "muse-glimmer.recipe-version"}}' "$IMAGE" 2>/dev/null)" == "$RECIPE_VERSION" ]] \
  || die "Image $IMAGE is outdated (expected recipe v$RECIPE_VERSION); run $SCRIPT_DIR/install.sh"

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
# 4,032 tokens launch 1,008 global-attention blocks, within three passes of
# 340 on the 170 SMs. At 4,096 the four extra blocks cost a fourth pass.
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

if [[ "$TEXT_ONLY" == "1" ]]; then
  ARGS+=(--language-model-only)
else
  DEFAULT_MM_LIMIT='{"image":4,"video":0}'
  ARGS+=(--limit-mm-per-prompt "${LIMIT_MM_PER_PROMPT:-$DEFAULT_MM_LIMIT}")
  if [[ "$SKIP_MM_PROFILING" == "1" ]]; then
    ARGS+=(--skip-mm-profiling)
  fi
fi

DOCKER_VOLUMES=(
  -v "$MODEL_DIR:/models/Muse-Glimmer-1.5-30B-NVFP4:ro"
  -v "$CACHE_VOLUME:/root/.cache"
)

DFLASH_TOKENS="${DFLASH_TOKENS:-15}"
DFLASH_SAMPLE_METHOD="${DFLASH_SAMPLE_METHOD:-probabilistic}"
DFLASH_TEMP_SCALE="${DFLASH_TEMP_SCALE:-1.0}"
DFLASH_REJECTION_METHOD="${DFLASH_REJECTION_METHOD:-block}"
[[ "$DFLASH_TOKENS" =~ ^(0|[1-9][0-9]*)$ ]] || die "DFLASH_TOKENS must be a non-negative decimal integer without leading zeros"
if [[ "$DFLASH_TOKENS" != 0 ]]; then
  [[ -f "$DRAFT_DIR/.installed-revision" && "$(cat "$DRAFT_DIR/.installed-revision")" == "$DRAFT_REVISION" ]] \
    || die "Run $SCRIPT_DIR/install.sh first (missing drafter $DRAFT_REPO@$DRAFT_REVISION)"
  DOCKER_VOLUMES+=(-v "$DRAFT_DIR:/models/Muse-Glimmer-1.5-30B-NVFP4-assistant:ro")
  ARGS+=(
    --speculative-config "{\"method\":\"dflash\",\"model\":\"/models/Muse-Glimmer-1.5-30B-NVFP4-assistant\",\"num_speculative_tokens\":$DFLASH_TOKENS,\"draft_sample_method\":\"$DFLASH_SAMPLE_METHOD\",\"draft_temperature_scale\":$DFLASH_TEMP_SCALE,\"rejection_sample_method\":\"$DFLASH_REJECTION_METHOD\"}"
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
  "$IMAGE" "${ARGS[@]}"
