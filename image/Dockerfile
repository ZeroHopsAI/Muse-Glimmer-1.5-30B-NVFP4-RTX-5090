ARG BASE_IMAGE=vllm/vllm-openai@sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e
FROM ${BASE_IMAGE}
COPY pr75696_muse_glimmer_1_5.patch /tmp/pr75696_muse_glimmer_1_5.patch
COPY patch_nvfp4_kv_page.py /tmp/patch_nvfp4_kv_page.py
COPY patch_muse_api.py /tmp/patch_muse_api.py
COPY patch_xqa_splits.py /tmp/patch_xqa_splits.py
COPY patch_muse_fusions.py /tmp/patch_muse_fusions.py
COPY muse_scheduler.py /tmp/muse_scheduler.py
COPY patch_muse_token_cache.py /tmp/patch_muse_token_cache.py
COPY muse_token_cache.py /tmp/muse_token_cache.py
COPY patch_nvfp4_split_kv.py /tmp/patch_nvfp4_split_kv.py
RUN set -eux; \
    SITE_PACKAGES="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    patch -d "${SITE_PACKAGES}" -p1 --forward < /tmp/pr75696_muse_glimmer_1_5.patch; \
    python3 -I /tmp/patch_nvfp4_kv_page.py; \
    python3 -I /tmp/patch_muse_api.py; \
    python3 -I /tmp/patch_xqa_splits.py; \
    python3 -I /tmp/patch_muse_fusions.py; \
    mv /tmp/muse_scheduler.py "${SITE_PACKAGES}/vllm/v1/core/sched/"; \
    mv /tmp/muse_token_cache.py "${SITE_PACKAGES}/vllm/renderers/"; \
    python3 -I /tmp/patch_muse_token_cache.py; \
    python3 -I /tmp/patch_nvfp4_split_kv.py; \
    python3 -m py_compile \
      "${SITE_PACKAGES}/vllm/model_executor/models/muse_glimmer.py" \
      "${SITE_PACKAGES}/vllm/model_executor/models/qwen3_dflash.py" \
      "${SITE_PACKAGES}/vllm/v1/core/kv_cache_planning.py" \
      "${SITE_PACKAGES}/vllm/v1/core/sched/muse_scheduler.py" \
      "${SITE_PACKAGES}/vllm/renderers/muse_token_cache.py" \
      "${SITE_PACKAGES}/vllm/renderers/hf.py" \
      "${SITE_PACKAGES}/vllm/reasoning/muse_reasoning_parser.py" \
      "${SITE_PACKAGES}/vllm/v1/structured_output/__init__.py" \
      "${SITE_PACKAGES}/vllm/entrypoints/anthropic/serving.py" \
      "${SITE_PACKAGES}/vllm/entrypoints/anthropic/api_router.py" \
      "${SITE_PACKAGES}/vllm/entrypoints/openai/chat_completion/serving.py" \
      "${SITE_PACKAGES}/vllm/v1/attention/backends/flashinfer.py" \
      "${SITE_PACKAGES}/flashinfer/prefill.py" \
      "${SITE_PACKAGES}/flashinfer/xqa.py"; \
    rm -f /tmp/pr75696_muse_glimmer_1_5.patch /tmp/patch_*.py
