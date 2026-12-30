# Credits

This recipe builds on work from the following projects and contributors:

- The [switchless Spark port](spark/README.md) uses [NVIDIA NCCL](https://github.com/NVIDIA/nccl) and [RiNGSiDE's TP4 patches](https://github.com/othexmr/GLM-5.3-Flash-NVFP4-2x-4x-DGX-Sparks-RiNGSiDE/tree/6606f7638aff044a8170e414818477679934a1c3/patches/nccl) from the SparkRing contributors, Alex Ellis / OpenFaaS and othexmr.
- **Meta:** [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) and [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) DFlash-2 drafter (Apache 2.0).
- **vLLM project:** [vllm-project/vllm](https://github.com/vllm-project/vllm) serving engine (Apache 2.0), including native Glimmer 1.5 support ([PR #75696](https://github.com/vllm-project/vllm/pull/75696)), fused vision normalization ([PR #76099](https://github.com/vllm-project/vllm/pull/76099)), hybrid cache eviction ([PR #63851](https://github.com/vllm-project/vllm/pull/63851)), and the optional sliding-window split-KV kernel in [image/sm120_swa_splitkv.py](image/sm120_swa_splitkv.py) from [PR #75863](https://github.com/vllm-project/vllm/pull/75863) ([Apache 2.0](image/LICENSE-Apache-2.0)).
- **vLLM startup backports:** [PR #78304](https://github.com/vllm-project/vllm/pull/78304) for offline XQA detection, [PR #76653](https://github.com/vllm-project/vllm/pull/76653) for draft-pass warmup limits, and [PR #76240](https://github.com/vllm-project/vllm/pull/76240) for cached KV page layout metadata (Apache 2.0).
- **vLLM vision backports:** [PR #76625](https://github.com/vllm-project/vllm/pull/76625) by S.J. Lee for layout caching and single-window preparation, and [PR #77590](https://github.com/vllm-project/vllm/pull/77590) by GalaxyLu for image encoder CUDA graphs ([Apache 2.0](image/LICENSE-Apache-2.0)).
- **vLLM prefix-cache backport:** [PR #78095](https://github.com/vllm-project/vllm/pull/78095) for DFlash draft KV reuse on shorter follow-ups (Apache 2.0).
- **vLLM DFlash prefill backport:** [PR #77665](https://github.com/vllm-project/vllm/pull/77665) by Mo Helmy for skipping out-of-window context projection during chunked prefill (Apache 2.0).
- **vLLM DFlash body fusions:** [PR #70697](https://github.com/vllm-project/vllm/pull/70697) by Fergus Finn for grouped convolution, residual add and RMSNorm, and QK norm with RoPE (Apache 2.0).
- **vLLM DFlash-2 tree backport:** [PR #78331](https://github.com/vllm-project/vllm/pull/78331) for calibrated tree drafting and lossless target sampling, and [PR #71940](https://github.com/vllm-project/vllm/pull/71940) for tree verification hooks (Apache 2.0).
- **vLLM dynamic speculative decoding:** `num_speculative_tokens_per_batch_size` from [PR #76086](https://github.com/vllm-project/vllm/pull/76086) ([Apache 2.0](image/LICENSE-Apache-2.0)).
- **vLLM GPU suffix cascade:** [PR #76995](https://github.com/vllm-project/vllm/pull/76995) for GPU suffix matching ahead of a neural drafter and exact one-hot proposal logits ([Apache 2.0](image/LICENSE-Apache-2.0)).
- **satellitedown/mengine:** Lookup-Skip concept from [`92e9e1f`](https://github.com/satellitedown/mengine/commit/92e9e1fb94502730114c658696eb7b29f14e734) (Apache 2.0).
- **tu95/pico-thor:** 8,192-token head retention concept from [`e7f8642`](https://github.com/tu95/pico-thor/commit/e7f86423b3ef8dfd512c1deccbb8449775e53b4c) (MIT). The Triton ring is implemented in this recipe.
- **vLLM speculative sampling backports:** [PR #74674](https://github.com/vllm-project/vllm/pull/74674) for fused draft counts and in-place FP32 logits processing, [PR #75765](https://github.com/vllm-project/vllm/pull/75765) for residual-mass block skipping, and [PR #76302](https://github.com/vllm-project/vllm/pull/76302) for Triton top-p mass reduction ([Apache 2.0](image/LICENSE-Apache-2.0)).
- **vLLM NVFP4 XQA warmup backport:** [PR #73568](https://github.com/vllm-project/vllm/pull/73568) for compiling FlashInfer decode variants during startup ([Apache 2.0](image/LICENSE-Apache-2.0)).
- **vLLM Muse parser backports:** [PR #78333](https://github.com/vllm-project/vllm/pull/78333) for incremental ATEM arguments, [PR #77307](https://github.com/vllm-project/vllm/pull/77307) for forced-tool XGrammar constraints, [PR #76621](https://github.com/vllm-project/vllm/pull/76621) for multi-call handling, and [PR #75744](https://github.com/vllm-project/vllm/pull/75744) for escaped parameter names (Apache 2.0).
- **tonyd2wild:** streaming parser initialization cache pattern from [streaming_parser_engine.py.diff](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090/blob/main/patches/streaming_parser_engine.py.diff) (Apache 2.0).
- **[tonyd2wild](https://github.com/tonyd2wild):** concurrency taper concept from `adaptive_verification.diff` ([Apache 2.0](image/LICENSE-Apache-2.0)).
- **aktor-lab:** The two-stage DFlash-2 head was inspired by [aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare](https://github.com/aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare) (Apache 2.0).
- **FlashInfer:** [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) attention and GEMM kernels.
- **FlashInfer MXFP8 backport:** [PR #11292](https://github.com/flashinfer-ai/flashinfer/pull/11292) by pengyanai for large-M SM12x cuDNN dispatch ranking ([Apache 2.0](image/LICENSE-Apache-2.0)).
- **FlashInfer SM120 NVFP4 decode:** CuTe-DSL kernel by @emcthye with Muse adaptations for strided pages and global scales. [PR #11414](https://github.com/flashinfer-ai/flashinfer/pull/11414), [Apache 2.0](image/LICENSE-Apache-2.0).
- **Matt Suiche:** optional GLP v3 steering vector [msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP](https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP).
- **Ash Eriga:** optional 234 KiB zero-training rank-1 Thinkingless reasoning-compression adapter [Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless).
- **tu95/pico-thor:** fused norm and inline projection ideas from `muse/kernels.cu` and `muse/abliterate.hpp` in [tu95/pico-thor](https://github.com/tu95/pico-thor) (MIT).
- **NevermindNilas and ApatheticMioz:** `current_date` pinning idea from [NevermindNilas/glimmer-turbo at `b8068df`](https://github.com/NevermindNilas/glimmer-turbo/commit/b8068df) (MIT) and [ApatheticMioz/glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win) (MIT).
- **jakubjasionka:** RTX 5090 allocator setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` inspired by [start_muse_glimmer.sh](https://github.com/jakubjasionka/muse-glimmer-1.5-30b-rtx5090-vllm/blob/HEAD/start_muse_glimmer.sh) (MIT). Elastic 256 MiB host KV slabs, the `KVCacheAccess.IN_PROCESS` exemption, and the local KV consumer fix adapted from [the dynamic offload patch](https://github.com/jakubjasionka/muse-glimmer-1.5-30b-rtx5090-vllm/blob/5dfaa280640b5edf36abae5e754169fe457ec556/patches/muse_glimmer_dynamic_kv_offload.patch) ([MIT](image/LICENSE-MIT-kv-offload)).
- **tonyd2wild:** The 128-token `prompt_logprob` OOM guard was inspired by [Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark/commit/8716dadcf5fdba35ac9b812168a957b29f14e734) ([Apache 2.0](image/LICENSE-Apache-2.0)).

## Missing a credit?

Local inference recipes move fast and pull ideas, patches, checkpoints, and
fixes from many repos, forks, and PRs, so provenance can be hard to track
perfectly. If we missed your work or got an attribution wrong, please open a PR
and we will gladly merge it. No need to make a fuss online claiming we stole
anything over an honest oversight.
