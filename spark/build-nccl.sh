#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: spark/build-nccl.sh [OUTPUT_ROOT]

Build the two-lane switchless NCCL library in a fresh directory under
OUTPUT_ROOT (default: ~/.local/share/muse-glimmer-tp4/nccl).
RINGSIDE points to a local copy of the RiNGSiDE patches, if available.
NCCL_BUILD_IMAGE selects a Linux ARM64 builder with CUDA, make and Python 3.
It defaults to the pinned Muse base image. A CUDA 13.0 builder also works.
HELP
}

die() {
    printf '%s\n' "$1" >&2
    exit 1
}

fetch_checkout() {
    local dir=$1 url=$2 revision=$3
    git init -q --object-format=sha1 "$dir"
    git -C "$dir" fetch -q --depth=1 --no-tags "$url" "$revision"
    git -C "$dir" -c core.autocrlf=false checkout -q --detach "$revision"
}

expect_tree() {
    local expected=$1 step=$2 actual
    actual=$(git -C "$nccl" write-tree)
    [[ $actual == "$expected" ]] || die "$step produced tree $actual, expected $expected"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    usage >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
# shellcheck source-path=SCRIPTDIR source=../config.sh
source "$root/config.sh"
builder=${NCCL_BUILD_IMAGE:-$BASE_IMAGE}
output_root=${1:-$HOME/.local/share/muse-glimmer-tp4/nccl}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
nccl="$work/nccl"
ringside=${RINGSIDE:-$work/ringside}

if [[ -z ${RINGSIDE:-} ]]; then
    fetch_checkout "$ringside" https://github.com/othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE.git \
        6606f7638aff044a8170e414818477679934a1c3
fi
patches=$(cd -- "$ringside/patches/nccl" && pwd -P)
fetch_checkout "$nccl" https://github.com/NVIDIA/nccl.git 73cf112295c33aee2b895f329f592f2a9b4b0f97
expect_tree 3e7de6f92f0190d1afe9f05642e634cbf43ae4c9 'NCCL checkout'
git -C "$nccl" -c core.autocrlf=false apply --index -- "$patches/0001-switchless-ring-setup-and-listener-hardening.patch"
expect_tree 560ba01b9becbc7d3daa1677f0216503fc3be631 'RiNGSiDE patch 0001'
git -C "$nccl" -c core.autocrlf=false apply --index -- "$patches/0002-dual-pf-four-gid-routing.patch"
expect_tree 9edccf0677e35c9b451eb2f5e037dfb9e6677a93 'RiNGSiDE patch 0002'

# The second PCI root uses 10.101.<cable>.<host>.
listener=src/transport/net_ib/tp4_listener_contract.h
sed -i 's/gids\[i\]\[13\] != 100 ||/(gids[i][13] != 100 \&\& gids[i][13] != 101) ||/' "$nccl/$listener"
git -C "$nccl" -c core.autocrlf=false add -- "$listener"
expect_tree 43275549b147f5fbb2634673763fc2d93f6f542d '10.101 lane adaptation'
git -C "$nccl" -c core.autocrlf=false diff --quiet -- || die 'NCCL worktree differs from the verified index'

mkdir -p -- "$output_root"
output_root=$(cd -- "$output_root" && pwd -P)
output=$(mktemp -d "$output_root/build.XXXXXXXX")
printf 'Building NCCL with %s. Log at %s/build.log\n' "$builder" "$output" >&2
docker run --rm --platform linux/arm64 --network none \
    --user "$(id -u):$(id -g)" --env HOME=/tmp \
    --mount "type=bind,src=$nccl,dst=/nccl" --workdir /nccl --entrypoint make "$builder" \
    -j16 src.build CUDA_HOME=/usr/local/cuda NVCC_GENCODE='-gencode=arch=compute_121,code=sm_121' \
    >"$output/build.log" 2>&1 || die "NCCL build failed. See $output/build.log"

library=libnccl.so.2.30.7
install -m 0644 -- "$nccl/build/lib/$library" "$output/$library"
digest=$(sha256sum < "$output/$library")
printf 'export SPARK_NCCL_DIR=%q\nexport SPARK_NCCL_SHA256=%s\n' "$output" "${digest%% *}"
