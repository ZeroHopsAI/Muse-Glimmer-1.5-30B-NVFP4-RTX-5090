ARG BASE_IMAGE=vllm/vllm-openai@sha256:2abda28d50bf84be954eb207cbe0f0bae70579b7c457761cdf0b4131b86e0c1e
FROM ${BASE_IMAGE}
COPY pr75696_muse_glimmer_1_5.patch /tmp/pr75696_muse_glimmer_1_5.patch
RUN set -eux; \
    SITE_PACKAGES="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent.parent)')"; \
    patch -d "${SITE_PACKAGES}" -p1 --forward < /tmp/pr75696_muse_glimmer_1_5.patch; \
    python3 -m py_compile "${SITE_PACKAGES}/vllm/model_executor/models/muse_glimmer.py"; \
    rm -f /tmp/pr75696_muse_glimmer_1_5.patch
