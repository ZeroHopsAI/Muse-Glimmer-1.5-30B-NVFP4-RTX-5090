#!/usr/bin/env bash
MODEL_REPO="meta-models/Muse-Glimmer-1.5-30B-NVFP4"
MODEL_REVISION="10be8b0abc62ea899ac715f7d9ad29517b203604"
DRAFT_REPO="meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
DRAFT_REVISION="29586efd3008f8df8f0c6fd573ec283e3cd85e43"
MODEL_ID="muse-glimmer-1.5-30b-nvfp4"
MODEL_ROOT="${MODEL_ROOT:-$HOME/models}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/$MODEL_REPO}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/$DRAFT_REPO}"
# vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22 (2026-12-18)
BASE_IMAGE="vllm/vllm-openai@sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e"
RECIPE_VERSION="3"
IMAGE="${IMAGE:-muse-glimmer-1.5-30b-nvfp4-rtx5090:pr75696}"
CACHE_VOLUME="${CACHE_VOLUME:-muse-glimmer-1.5-30b-nvfp4-cache}"
