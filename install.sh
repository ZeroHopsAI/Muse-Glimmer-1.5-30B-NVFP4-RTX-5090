#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"
command -v docker >/dev/null || { echo "[muse-glimmer] Docker is required" >&2; exit 1; }

# The base is content-addressed. A local match needs no registry request.
if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
  docker pull "$BASE_IMAGE"
fi
mkdir -p "$MODEL_DIR" "$DRAFT_DIR"
fetch() {
  local repo="$1" rev="$2" dir="$3" file="${4:-}"
  if [[ -f "$dir/.installed-revision" && "$(cat "$dir/.installed-revision")" == "$rev" ]]; then
    echo "[muse-glimmer] reusing $repo@$rev in $dir"
    return 0
  fi
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$dir:/model" -v "$SCRIPT_DIR/scripts/fetch_model.py:/opt/fetch_model.py:ro" \
    --entrypoint python3 "$BASE_IMAGE" -I /opt/fetch_model.py "$repo" "$rev" /model ${file:+"$file"}
}
fetch "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR"
fetch "$DRAFT_REPO" "$DRAFT_REVISION" "$DRAFT_DIR"
if [[ "${INSTALL_GLP:-0}" == "1" ]]; then
  if [[ -z "${HF_TOKEN:-}" && -f "$HOME/.cache/huggingface/token" ]]; then
    HF_TOKEN="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
    export HF_TOKEN
  fi
  mkdir -p "$GLP_DIR"
  fetch "$GLP_REPO" "$GLP_REVISION" "$GLP_DIR"
  printf '%s  %s\n' "$GLP_SHA256" "$GLP_DIR/$GLP_FILENAME" | sha256sum --check --strict
fi
if [[ "${INSTALL_THINKINGLESS:-0}" == "1" ]]; then
  if [[ -z "${HF_TOKEN:-}" && -f "$HOME/.cache/huggingface/token" ]]; then
    HF_TOKEN="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
    export HF_TOKEN
  fi
  mkdir -p "$THINKINGLESS_DIR"
  fetch "$THINKINGLESS_REPO" "$THINKINGLESS_REVISION" "$THINKINGLESS_DIR" "$THINKINGLESS_FILENAME"
  printf '%s  %s\n' "$THINKINGLESS_SHA256" "$THINKINGLESS_DIR/$THINKINGLESS_FILENAME" | sha256sum --check --strict
fi
# Reused snapshots also need a content check before replacing the serving image.
bash "$SCRIPT_DIR/scripts/verify_weights.sh"

docker build --pull=false --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --label "muse-glimmer.base-image=$BASE_IMAGE" \
  --label "muse-glimmer.recipe-version=$RECIPE_VERSION" \
  -t "$IMAGE" "$SCRIPT_DIR/image"
docker volume create "$CACHE_VOLUME" >/dev/null
echo "[muse-glimmer] installed $MODEL_REPO@$MODEL_REVISION + $DRAFT_REPO@$DRAFT_REVISION and built $IMAGE (recipe v$RECIPE_VERSION)"
