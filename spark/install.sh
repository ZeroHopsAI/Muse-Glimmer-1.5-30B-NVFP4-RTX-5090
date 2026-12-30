#!/usr/bin/env bash
# Prepare on spark1. The shared directory is for transfer only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ./config.sh
mode=${1:-all}
case "$mode" in
  all|image|weights) ;;
  *) echo "Usage: $0 [all|image|weights]" >&2; exit 2 ;;
esac
image="${SPARK_IMAGE:-muse-glimmer-spark:tp4-v$RECIPE_VERSION}"
stage_root="${SPARK_STAGE:-/mnt/beegfs}"
user="${SPARK_USER:-spark}"
read -ra hosts <<< "${SPARK_HOSTS:?Set SPARK_HOSTS to the four Ethernet IPv4 addresses in ring order}"
[[ ${#hosts[@]} == 4 ]] || { echo "Expected four IPv4 addresses on one line" >&2; exit 2; }
python3 -B - <<'PY'
import os
import sys

from spark.cluster import Cluster

try:
    Cluster(os.environ).require_local_head()
except (ValueError, OSError, RuntimeError) as error:
    sys.exit(str(error))
PY
[[ "$MODEL_DIR" == "$MODEL_ROOT/$MODEL_REPO" && "$DRAFT_DIR" == "$MODEL_ROOT/$DRAFT_REPO" ]] ||
  { echo "For TP4 set MODEL_ROOT instead of individual model directories" >&2; exit 2; }
[[ "$MODEL_ROOT" == /* && "$stage_root" == /* ]] || { echo "Use absolute paths" >&2; exit 2; }
if [[ "$stage_root" == /mnt/beegfs ]]; then
  [[ -d "$stage_root/." ]] && findmnt -rn -T "$stage_root" -t beegfs >/dev/null || { echo "BeeGFS unavailable" >&2; exit 1; }
fi

if [[ "$mode" != weights ]]; then
  ./spark/build.sh
fi

fetch() {
  local repo=$1 revision=$2 dir=$3
  if [[ -f "$dir/.installed-revision" ]]; then
    [[ "$(<"$dir/.installed-revision")" == "$revision" ]] ||
      { echo "Different revision in $dir. Choose another MODEL_ROOT" >&2; exit 1; }
    return
  fi
  : "${HF_TOKEN:?Export HF_TOKEN on spark1 to download the pinned checkpoints}"
  mkdir -p "$dir"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_TOKEN \
    -v "$dir:/model" -v "$PWD/scripts/fetch_model.py:/opt/fetch_model.py:ro" \
    --entrypoint python3 "$BASE_IMAGE" -I /opt/fetch_model.py "$repo" "$revision" /model
}
if [[ "$mode" != image ]]; then
  fetch "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR"
  fetch "$DRAFT_REPO" "$DRAFT_REVISION" "$DRAFT_DIR"
  ./scripts/verify_weights.sh
fi

stage=$(mktemp -d "$stage_root/muse-tp4.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
id=''
if [[ "$mode" != weights ]]; then
  id=$(docker image inspect -f '{{.Id}}' "$image")
  docker save "$image" | dd of="$stage/image.tar" bs=16M iflag=fullblock status=none
fi
if [[ "$mode" != image ]]; then
  mkdir "$stage/scripts"
  cp config.sh "$stage/"
  cp scripts/verify_weights.sh "$stage/scripts/"
  tar -C "$MODEL_ROOT" --exclude=.cache -cf "$stage/weights.tar" "$MODEL_REPO" "$DRAFT_REPO"
fi

install_worker() {
  local rank=$1 args
  printf -v args '%q ' "$stage" "$image" "$id" "$MODEL_ROOT" "$mode"
  ssh -4 -T -b "${hosts[0]}" -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=10 \
    "$user@${hosts[rank]}" "bash -s -- $args" <<'REMOTE'
set -euo pipefail
stage=$1 image=$2 id=$3
export MODEL_ROOT=$4
if [[ -n "$id" ]]; then
  if [[ "$(docker image inspect -f '{{.Id}}' "$image" 2>/dev/null || true)" != "$id" ]]; then
    dd if="$stage/image.tar" bs=16M status=none | docker load
  fi
  [[ "$(docker image inspect -f '{{.Id}}' "$image")" == "$id" ]]
fi
if [[ "$5" != image ]]; then
  source "$stage/config.sh"
  mkdir -p "$MODEL_ROOT"
  tmp=$(mktemp -d "$MODEL_ROOT/.muse-tp4.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  if [[ -e "$MODEL_DIR" && -e "$DRAFT_DIR" ]]; then
    bash "$stage/scripts/verify_weights.sh"
  else
    tar -C "$tmp" -xf "$stage/weights.tar"
    target=$MODEL_DIR draft=$DRAFT_DIR
    [[ -e "$target" ]] || target="$tmp/$MODEL_REPO"
    [[ -e "$draft" ]] || draft="$tmp/$DRAFT_REPO"
    MODEL_DIR="$target" DRAFT_DIR="$draft" bash "$stage/scripts/verify_weights.sh"
    for repo in "$MODEL_REPO" "$DRAFT_REPO"; do
      mkdir -p "$MODEL_ROOT/${repo%/*}"
      if [[ ! -e "$MODEL_ROOT/$repo" ]]; then
        mv -T "$tmp/$repo" "$MODEL_ROOT/$repo"
      fi
    done
  fi
fi
REMOTE
  echo "spark$((rank+1)) prepared"
}

pids=()
for rank in 1 2 3; do
  install_worker "$rank" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
