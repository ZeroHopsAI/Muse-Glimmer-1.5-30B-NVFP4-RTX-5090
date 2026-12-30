ARG BASE_IMAGE=vllm/vllm-openai@sha256:c99338b3803c0e18f6f7d46994a286a14585694f00c35e424049df3219ae1964
FROM ${BASE_IMAGE}
COPY patch_vllm_startup.patch patch_muse_decode_kernels.patch patch_dflash_prefix_reuse.patch patch_dflash_prefill_skip.patch /tmp/
COPY patch_nvfp4_kv_page.py /tmp/patch_nvfp4_kv_page.py
COPY patch_muse_api.py /tmp/patch_muse_api.py
COPY patch_muse_tool_parser.patch /tmp/patch_muse_tool_parser.patch
COPY patch_xqa_splits.py /tmp/patch_xqa_splits.py
COPY patch_muse_fusions.py /tmp/patch_muse_fusions.py
COPY patch_dflash2_body_fusions.patch patch_dflash2_two_stage_head.patch /tmp/
COPY muse_dflash2_head.cu muse_dflash2_head.py /tmp/
COPY muse_scheduler.py /tmp/muse_scheduler.py
COPY patch_muse_token_cache.py /tmp/patch_muse_token_cache.py
COPY muse_token_cache.py /tmp/muse_token_cache.py
COPY patch_nvfp4_split_kv.py /tmp/patch_nvfp4_split_kv.py
COPY patch_sm120_swa.py sm120_swa_splitkv.py patch_dflash2_tree.patch /tmp/
COPY LICENSE-Apache-2.0 /usr/local/share/licenses/muse-swa/LICENSE
COPY sm120_nvfp4_prefill.cu /tmp/sm120_nvfp4_prefill.cu
COPY muse_sm120_nvfp4_prefill.py /tmp/muse_sm120_nvfp4_prefill.py
COPY patch_sm120_nvfp4_prefill.py /tmp/patch_sm120_nvfp4_prefill.py
COPY muse_glp.py /tmp/muse_glp.py
COPY patch_muse_glp.py /tmp/patch_muse_glp.py
COPY muse_thinkingless.py /tmp/muse_thinkingless.py
COPY patch_muse_thinkingless.py /tmp/patch_muse_thinkingless.py
COPY muse_sm120_fusions.cu /tmp/muse_sm120_fusions.cu
COPY muse_sm120_fusions.py /tmp/muse_sm120_fusions.py
COPY patch_sm120_fusions.py /tmp/patch_sm120_fusions.py
COPY patch_muse_vision.patch patch_flashinfer_mxfp8_cudnn.patch /tmp/
RUN set -eux; \
    SITE_PACKAGES="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_vllm_startup.patch; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_muse_decode_kernels.patch; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_dflash_prefix_reuse.patch; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_dflash_prefill_skip.patch; \
    python3 -I /tmp/patch_nvfp4_kv_page.py; \
    python3 -I /tmp/patch_muse_api.py; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_muse_tool_parser.patch; \
    python3 -I /tmp/patch_xqa_splits.py; \
    python3 -I /tmp/patch_muse_fusions.py; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_dflash2_body_fusions.patch; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_dflash2_two_stage_head.patch; \
    nvcc -O3 -std=c++20 -shared -Xcompiler -fPIC \
      -gencode arch=compute_120a,code=sm_120a \
      /tmp/muse_dflash2_head.cu -o /usr/local/lib/libmuse_dflash2_head.so; \
    mv /tmp/muse_dflash2_head.py "${SITE_PACKAGES}/vllm/model_executor/models/"; \
    mv /tmp/muse_glp.py "${SITE_PACKAGES}/vllm/models/muse_glimmer/common/"; \
    python3 -I /tmp/patch_muse_glp.py; \
    nvcc -O3 -std=c++20 -shared -Xcompiler -fPIC \
      -gencode arch=compute_120a,code=sm_120a \
      /tmp/muse_sm120_fusions.cu -o /usr/local/lib/libmuse_sm120_fusions.so; \
    mv /tmp/muse_sm120_fusions.py "${SITE_PACKAGES}/vllm/models/muse_glimmer/common/"; \
    python3 -I /tmp/patch_sm120_fusions.py; \
    mv /tmp/muse_thinkingless.py "${SITE_PACKAGES}/vllm/models/muse_glimmer/common/"; \
    python3 -I /tmp/patch_muse_thinkingless.py; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_muse_vision.patch; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_flashinfer_mxfp8_cudnn.patch; \
    mv /tmp/muse_scheduler.py "${SITE_PACKAGES}/vllm/v1/core/sched/"; \
    mv /tmp/muse_token_cache.py "${SITE_PACKAGES}/vllm/renderers/"; \
    python3 -I /tmp/patch_muse_token_cache.py; \
    python3 -I /tmp/patch_nvfp4_split_kv.py; \
    nvcc -O3 -std=c++20 -shared -Xcompiler -fPIC \
      -gencode arch=compute_120a,code=sm_120a --use_fast_math \
      /tmp/sm120_nvfp4_prefill.cu -o /usr/local/lib/libmuse_sm120_nvfp4_prefill.so; \
    mv /tmp/muse_sm120_nvfp4_prefill.py "${SITE_PACKAGES}/vllm/v1/attention/backends/"; \
    python3 -I /tmp/patch_sm120_nvfp4_prefill.py; \
    mv /tmp/sm120_swa_splitkv.py "${SITE_PACKAGES}/vllm/v1/attention/ops/"; \
    python3 -I /tmp/patch_sm120_swa.py; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_dflash2_tree.patch; \
    python3 -m py_compile \
      "${SITE_PACKAGES}/vllm/v1/core/sched/output.py" \
      "${SITE_PACKAGES}/vllm/v1/core/sched/scheduler.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/input_batch.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py" \
      "${SITE_PACKAGES}/vllm/utils/flashinfer.py" \
      "${SITE_PACKAGES}/vllm/v1/kv_cache_interface.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/warmup.py" \
      "${SITE_PACKAGES}/vllm/models/muse_glimmer/common/kernels.py" \
      "${SITE_PACKAGES}/vllm/models/muse_glimmer/common/model.py" \
      "${SITE_PACKAGES}/vllm/models/muse_glimmer/common/muse_glp.py" \
      "${SITE_PACKAGES}/vllm/models/muse_glimmer/common/muse_thinkingless.py" \
      "${SITE_PACKAGES}/vllm/models/muse_glimmer/common/muse_sm120_fusions.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/model_runner.py" \
      "${SITE_PACKAGES}/vllm/v1/engine/input_processor.py" \
      "${SITE_PACKAGES}/vllm/v1/request.py" \
      "${SITE_PACKAGES}/vllm/model_executor/models/qwen3_dflash.py" \
      "${SITE_PACKAGES}/vllm/model_executor/models/qwen3_dflash2.py" \
      "${SITE_PACKAGES}/vllm/model_executor/models/muse_dflash2_head.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/dflash2/tree_builder.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/dflash2/tree_commit.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/tree_rejection_sampler.py" \
      "${SITE_PACKAGES}/vllm/models/common/ops/draft_context_kv.py" \
      "${SITE_PACKAGES}/vllm/v1/core/single_type_kv_cache_manager.py" \
      "${SITE_PACKAGES}/vllm/v1/core/kv_cache_planning.py" \
      "${SITE_PACKAGES}/vllm/v1/core/sched/muse_scheduler.py" \
      "${SITE_PACKAGES}/vllm/renderers/muse_token_cache.py" \
      "${SITE_PACKAGES}/vllm/renderers/hf.py" \
      "${SITE_PACKAGES}/vllm/reasoning/muse_reasoning_parser.py" \
      "${SITE_PACKAGES}/vllm/tool_parsers/muse_glimmer_tool_parser.py" \
      "${SITE_PACKAGES}/vllm/tool_parsers/muse_tool_parser.py" \
      "${SITE_PACKAGES}/vllm/parser/engine/parser_engine.py" \
      "${SITE_PACKAGES}/vllm/parser/engine/streaming_parser_engine.py" \
      "${SITE_PACKAGES}/vllm/parser/abstract_parser.py" \
      "${SITE_PACKAGES}/vllm/v1/structured_output/__init__.py" \
      "${SITE_PACKAGES}/vllm/entrypoints/anthropic/serving.py" \
      "${SITE_PACKAGES}/vllm/entrypoints/anthropic/api_router.py" \
      "${SITE_PACKAGES}/vllm/entrypoints/openai/chat_completion/serving.py" \
      "${SITE_PACKAGES}/vllm/entrypoints/openai/responses/streaming_events.py" \
      "${SITE_PACKAGES}/vllm/v1/attention/backends/flashinfer.py" \
      "${SITE_PACKAGES}/vllm/v1/attention/backends/flash_attn.py" \
      "${SITE_PACKAGES}/vllm/v1/attention/ops/sm120_swa_splitkv.py" \
      "${SITE_PACKAGES}/vllm/v1/attention/backends/muse_sm120_nvfp4_prefill.py" \
      "${SITE_PACKAGES}/flashinfer/prefill.py" \
      "${SITE_PACKAGES}/flashinfer/gemm/gemm_base.py" \
      "${SITE_PACKAGES}/flashinfer/xqa.py"; \
    rm -f /tmp/patch_*.py /tmp/patch_*.patch /tmp/sm120_nvfp4_prefill.cu /tmp/muse_sm120_fusions.cu /tmp/muse_dflash2_head.cu

COPY patch_spec_sampler_xqa_warmup.patch /tmp/
RUN set -eux; \
    SITE_PACKAGES="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_spec_sampler_xqa_warmup.patch; \
    python3 -m py_compile \
      "${SITE_PACKAGES}/vllm/v1/attention/backends/flashinfer.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/model_runner.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/sample/sampler.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/sample/topk_topp_triton.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/draft_early_exit.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/utils.py"; \
    rm /tmp/patch_spec_sampler_xqa_warmup.patch

COPY LICENSE-MIT-kv-offload /usr/local/share/licenses/muse-kv-offload/LICENSE
COPY patch_kv_offload_and_prompt_logprob.patch /tmp/
RUN set -eux; \
    SITE_PACKAGES="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_kv_offload_and_prompt_logprob.patch; \
    python3 -m py_compile \
      "${SITE_PACKAGES}/vllm/config/kv_transfer.py" \
      "${SITE_PACKAGES}/vllm/config/vllm.py" \
      "${SITE_PACKAGES}/vllm/v1/kv_offload/cpu/dynamic_ram.py" \
      "${SITE_PACKAGES}/vllm/v1/kv_offload/cpu/endpoints/local.py" \
      "${SITE_PACKAGES}/vllm/v1/kv_offload/cpu/manager.py" \
      "${SITE_PACKAGES}/vllm/v1/kv_offload/cpu/spec.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/sample/prompt_logprob.py"; \
    rm /tmp/patch_kv_offload_and_prompt_logprob.patch

COPY patch_suffix_cascade.patch /tmp/
RUN set -eux; \
    SITE_PACKAGES="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_suffix_cascade.patch; \
    python3 -m py_compile \
      "${SITE_PACKAGES}/vllm/config/speculative.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/model_runner.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/__init__.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/dflash/config.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/suffix/cascade.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/suffix/config.py" \
      "${SITE_PACKAGES}/vllm/v1/worker/gpu/spec_decode/suffix/speculator.py"; \
    rm /tmp/patch_suffix_cascade.patch

COPY LICENSE-Apache-2.0 /usr/local/share/licenses/muse-sm120-cute-decode/LICENSE
COPY muse_sm120_cute_nvfp4_decode /tmp/muse_sm120_cute_nvfp4_decode
COPY patch_sm120_cute_nvfp4_decode.patch /tmp/
RUN set -eux; \
    SITE_PACKAGES="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    BACKENDS="${SITE_PACKAGES}/vllm/v1/attention/backends"; \
    mv /tmp/muse_sm120_cute_nvfp4_decode "${BACKENDS}/"; \
    patch --batch --forward --fuzz=0 -p1 -d "${SITE_PACKAGES}" < /tmp/patch_sm120_cute_nvfp4_decode.patch; \
    python3 -m py_compile "${BACKENDS}/flashinfer.py" "${BACKENDS}"/muse_sm120_cute_nvfp4_decode/*.py; \
    rm /tmp/patch_sm120_cute_nvfp4_decode.patch
