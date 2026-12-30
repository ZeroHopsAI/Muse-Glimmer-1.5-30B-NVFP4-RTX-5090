#!/usr/bin/env bash
# Build once on spark1. The NCCL library comes from the site's two-lane build.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ./config.sh
site="${SPARK_NCCL_DIR:-$HOME/.local/share/glm53-ringside/shared/image-builds/site-10101}"
sha="${SPARK_NCCL_SHA256:-8d9b71b109f7bf0861d3b97e82c7ca5d1f1b490ca7199c77b772f113c6dc241d}"
image="${SPARK_IMAGE:-muse-glimmer-spark:tp4-v$RECIPE_VERSION}"

if [[ ! -f "$site/libnccl.so.2.30.7" ]]; then
    echo "Missing switchless NCCL in $site. Run ./spark/build-nccl.sh and set the two printed exports." >&2
    exit 1
fi
[[ "$sha" =~ ^[0-9a-f]{64}$ ]] || { echo "Invalid SPARK_NCCL_SHA256" >&2; exit 1; }
printf '%s  %s\n' "$sha" "$site/libnccl.so.2.30.7" | sha256sum --strict -c -
docker build --platform linux/arm64 --pull=false -f spark/Dockerfile \
    --build-context "site-nccl=$site" --build-arg "BASE_IMAGE=$BASE_IMAGE" \
    --build-arg "NCCL_SHA256=$sha" --label "muse-glimmer.base-image=$BASE_IMAGE" \
    --label "muse-glimmer.nccl=$sha" --label "muse-glimmer.recipe-version=$RECIPE_VERSION" \
    -t "$image" .
