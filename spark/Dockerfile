ARG BASE_IMAGE=vllm/vllm-openai@sha256:c99338b3803c0e18f6f7d46994a286a14585694f00c35e424049df3219ae1964
FROM ${BASE_IMAGE}

# Reuse the portable kernels and TP-aware draft KV scales. The Spark
# FlashAttention patch selects global verification at the TP4 head counts.
COPY image/patch_vllm_startup.patch image/patch_muse_decode_kernels.patch \
     image/patch_dflash_prefix_reuse.patch image/patch_muse_fusions.py \
     image/patch_dflash_prefill_skip.patch image/patch_muse_api.py \
     image/sm120_swa_splitkv.py spark/patch_global_splitkv.patch image/muse_scheduler.py \
     image/patch_muse_tool_parser.patch spark/fused_prefill.py spark/patch_fused_prefill.patch /tmp/muse/
RUN set -eu; \
    site="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    cd /tmp/muse; \
    for patch_name in vllm_startup muse_decode_kernels dflash_prefix_reuse dflash_prefill_skip global_splitkv; do \
        patch --batch --forward --fuzz=0 -p1 -d "$site" < "patch_${patch_name}.patch"; \
    done; \
    install -m 0644 sm120_swa_splitkv.py "$site/vllm/v1/attention/ops/"; \
    install -m 0644 muse_scheduler.py "$site/vllm/v1/core/sched/"; \
    python3 -I patch_muse_api.py; \
    patch --batch --forward --fuzz=0 -p1 -d "$site" < patch_muse_tool_parser.patch; \
    python3 -I patch_muse_fusions.py; \
    patch --batch --forward --fuzz=0 -p1 -d "$site" < patch_fused_prefill.patch; \
    install -m 0644 fused_prefill.py "$site/vllm/models/muse_glimmer/common/"; \
    cd /; rm -r /tmp/muse

COPY --from=site-nccl libnccl.so.2.30.7 /opt/switchless/libnccl.so.2
ARG NCCL_SHA256
# DeepEP compares the wheel's library with the one loaded by PyTorch.
RUN set -eu; \
    echo "$NCCL_SHA256  /opt/switchless/libnccl.so.2" | sha256sum --strict -c -; \
    wheel="$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/nccl/lib/libnccl.so.2"; \
    test -f "$wheel"; \
    ln -sf /opt/switchless/libnccl.so.2 "$wheel"; \
    LD_PRELOAD=/opt/switchless/libnccl.so.2 python3 -c 'import torch; assert torch.cuda.nccl.version() == (2, 30, 7)'
COPY spark/collective.py /opt/muse/collective.py
ENV HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_ENGINE_READY_TIMEOUT_S=900
