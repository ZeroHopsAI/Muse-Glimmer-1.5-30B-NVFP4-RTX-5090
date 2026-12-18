#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
PORT="${PORT:-8032}"
SERVED_MODEL_ID="${SERVED_MODEL_ID:-$MODEL_ID}"
GPU="${GPU_UUID:-${GPU:-0}}"
BIND_ADDRESS="${BIND_ADDRESS:-127.0.0.1}"
die() { echo "[muse-glimmer] $*" >&2; exit 1; }

[[ "$GPU" != *,* ]] || die "Serve on exactly one GPU"
[[ -f "$MODEL_DIR/.installed-revision" && "$(cat "$MODEL_DIR/.installed-revision")" == "$MODEL_REVISION" ]] \
  || die "Run $SCRIPT_DIR/install.sh first (missing model $MODEL_REPO@$MODEL_REVISION)"
[[ "$(docker image inspect -f '{{index .Config.Labels "muse-glimmer.base-image"}}' "$IMAGE" 2>/dev/null)" == "$BASE_IMAGE" ]] \
  || die "Image $IMAGE is missing or not built from the pinned base; run $SCRIPT_DIR/install.sh"

# Clean up any orphaned container for this port whose docker client died.
while read -r NAME CLIENT_PID; do
  [[ -n "$NAME" ]] || continue
  ps -o args= -p "$CLIENT_PID" 2>/dev/null | grep -qF -- "--name $NAME " || docker rm -f "$NAME" >/dev/null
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

ARGS=(/models/Muse-Glimmer-1.5-30B-NVFP4
  --served-model-name "$SERVED_MODEL_ID"
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1
  --max-model-len "${MAX_MODEL_LEN:-1048576}"
  --max-num-seqs "${MAX_NUM_SEQS:-4}"
  --gpu-memory-utilization "${GPU_UTIL:-0.95}"
  --kv-cache-dtype "${KV_CACHE_DTYPE:-nvfp4_swa_fp8}"
  --limit-mm-per-prompt "${LIMIT_MM_PER_PROMPT:-{\"image\":4,\"video\":0}}"
  --reasoning-parser muse_glimmer
  --enable-auto-tool-choice
  --tool-call-parser muse_glimmer
  --enable-per-request-metrics
  --enable-prompt-tokens-details)

DOCKER_VOLUMES=(
  -v "$MODEL_DIR:/models/Muse-Glimmer-1.5-30B-NVFP4:ro"
  -v "$CACHE_VOLUME:/root/.cache"
)

DFLASH_TOKENS="${DFLASH_TOKENS:-15}"
[[ "$DFLASH_TOKENS" =~ ^[0-9]+$ ]] || die "DFLASH_TOKENS must be a non-negative integer"
if (( DFLASH_TOKENS > 0 )); then
  [[ -f "$DRAFT_DIR/.installed-revision" && "$(cat "$DRAFT_DIR/.installed-revision")" == "$DRAFT_REVISION" ]] \
    || die "Run $SCRIPT_DIR/install.sh first (missing drafter $DRAFT_REPO@$DRAFT_REVISION)"
  DOCKER_VOLUMES+=(-v "$DRAFT_DIR:/models/Muse-Glimmer-1.5-30B-NVFP4-assistant:ro")
  ARGS+=(
    --speculative-config "{\"method\":\"dflash\",\"model\":\"/models/Muse-Glimmer-1.5-30B-NVFP4-assistant\",\"num_speculative_tokens\":$DFLASH_TOKENS}"
    --per-request-spec-decode-metrics summary
  )
fi

exec docker run --rm --name "muse-glimmer-1.5-$PORT-$$" \
  --label "muse-glimmer.port=$PORT" --label "muse-glimmer.client-pid=$$" \
  --gpus "device=$GPU" --ipc=host -p "$BIND_ADDRESS:$PORT:8000" \
  "${DOCKER_VOLUMES[@]}" \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0 \
  -e TRITON_CACHE_DIR=/root/.cache/triton \
  "$IMAGE" "${ARGS[@]}"
