# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and startup coverage for the vLLM sampling and XQA backports."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("vllm")

import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.attention.backends import flashinfer as fi
from vllm.v1.attention.backends.utils import PerLayerParameters
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout, KVQuantMode
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.topk_topp_triton import apply_top_k_top_p_triton
from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rs_utils
from vllm.v1.worker.gpu.spec_decode import utils
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)
requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120 for NVFP4 XQA",
)
PAGE = 64
HEAD_DIM = 128
NUM_Q_HEADS = 32
NUM_KV_HEADS = 2
QUERY_WIDTH = 16
SCHEMA = {"type": "object"}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("bonus,capped", [(1, False), (1, True), (2, True)])
def test_fused_draft_counts(device, bonus, capped, monkeypatch):
    if device == "cpu":
        import triton
        import triton.language as tl
        from triton.runtime.interpreter import InterpretedFunction

        monkeypatch.setattr(utils, "triton", triton)
        monkeypatch.setattr(utils, "tl", tl)
        monkeypatch.setattr(
            tl, "sum", lambda x, axis: tl.reduce(x, axis, tl.standard._sum_combine)
        )
        kernel = utils._drafted_verified_kernel
        monkeypatch.setattr(
            utils,
            "_drafted_verified_kernel",
            InterpretedFunction(getattr(kernel, "fn", kernel)),
        )

    drafts = torch.tensor(
        [[8, 3, 5, 6, 9], [-1, -1, -1, -1, -1], [1, -1, -1, 2, 4], [4, -1, 8, 9, -1]],
        device=device,
    )
    slots = torch.tensor([2, -1, 1, 0], dtype=torch.int32, device=device)
    cu_rows = torch.tensor([0, 1, 4, 5, 10], dtype=torch.int32, device=device)
    cap = (
        torch.tensor([4, 0, 2, 1], dtype=torch.int32, device=device) if capped else None
    )
    expected = drafts[slots].ne(-1).sum(dim=-1)
    if cap is not None:
        expected = torch.minimum(expected, cap[slots])
    got = utils.get_num_drafted_and_verified(drafts, slots, cu_rows, bonus, cap)
    torch.testing.assert_close(got[0], expected)
    torch.testing.assert_close(got[1], torch.minimum(cu_rows.diff() - bonus, expected))
    assert all(
        x.numel() == 0
        for x in utils.get_num_drafted_and_verified(
            drafts, slots[:0], cu_rows[:1], bonus, cap
        )
    )


@pytest.mark.parametrize("layout", ["fp32", "bf16", "padded", "single_padded"])
def test_apply_sampling_params_uses_only_canonical_fp32_storage(layout):
    sampler = object.__new__(Sampler)
    sampler.needs_logits_processing = np.array([True, False])
    sampler.logits_processors = []
    sampler.thinking_budget_state = SimpleNamespace(apply=lambda logits, ctx: None)
    sampler.sampling_states = SimpleNamespace(
        apply_temperature=lambda logits, *_: logits[0].mul_(2),
        apply_min_p=lambda logits, *_: None,
    )
    padded = layout in ("padded", "single_padded")
    rows = 1 if layout == "single_padded" else 2
    dtype = torch.bfloat16 if layout == "bf16" else torch.float32
    logits = torch.ones(rows, 5 if padded else 4, dtype=dtype)[:, :4]
    idx = torch.arange(rows, dtype=torch.int32)
    args = idx, idx, idx.numpy(), idx, idx, idx, np.ones(rows)

    reference = sampler.apply_sampling_params(logits, *args, skip_top_k_top_p=True)
    torch.testing.assert_close(logits, torch.ones_like(logits))
    result = sampler.apply_sampling_params(
        logits, *args, skip_top_k_top_p=True, in_place=True
    )
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    assert (result.data_ptr() == logits.data_ptr()) == (layout == "fp32")
    assert result.dtype == torch.float32
    assert result.stride() == (4, 1)


def _json_mask(vocab_size):
    import xgrammar as xgr

    # Place the only initial JSON token away from index zero so sampling can
    # distinguish a masked row from an unmasked greedy row.
    tokens = ["x"] * vocab_size
    tokens[29:33] = ["{", "}", '"', ":"]
    tokens[-1] = "</s>"
    tokenizer = xgr.TokenizerInfo(tokens, stop_token_ids=[vocab_size - 1])
    grammar = xgr.GrammarCompiler(tokenizer).compile_json_schema(SCHEMA)
    mask = xgr.allocate_token_bitmask(1, vocab_size)
    xgr.GrammarMatcher(grammar).fill_next_token_bitmask(mask, 0)
    return mask


@requires_cuda
@pytest.mark.parametrize("logprobs_mode", [None, "raw_logprobs", "processed_logprobs"])
def test_linear_rejection_mixed_grammar_batch_matches_copy(logprobs_mode, monkeypatch):
    device = torch.device("cuda")
    i32 = dict(dtype=torch.int32, device=device)
    vocab = 128
    states = RequestState(
        max_num_reqs=2,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=2,
        vocab_size=vocab,
        device=device,
    )
    states.prefill_len.np[:] = 1
    states.prefill_len.copy_to_uva()
    sampler = Sampler(
        SimpleNamespace(reasoning_config=None, speculative_config=None),
        2,
        vocab,
        device,
        states,
        logprobs_mode=logprobs_mode or "raw_logprobs",
    )
    sampler.add_request(
        1,
        SamplingParams(
            temperature=1.0,
            seed=24,
            top_k=64,
            top_p=0.95,
            logit_bias={7: 2},
        ),
    )
    sampler.add_request(
        0,
        SamplingParams(
            temperature=1.0,
            seed=3,
            top_k=64,
            top_p=0.95,
            logprobs=3 if logprobs_mode else None,
            structured_outputs=StructuredOutputsParams(json=SCHEMA),
            logit_bias={29: 1},
        ),
    )
    sampler.apply_staged_writes()

    batch = SimpleNamespace(
        req_ids=["drafts", "json"],
        num_reqs=2,
        idx_mapping=torch.tensor([1, 0], **i32),
        idx_mapping_np=np.array([1, 0], dtype=np.int32),
        expanded_idx_mapping=torch.tensor([1, 1, 1, 0], **i32),
        expanded_local_pos=torch.tensor([0, 1, 2, 0], **i32),
        cu_num_logits=torch.tensor([0, 3, 4], **i32),
        cu_num_logits_np=np.array([0, 3, 4], dtype=np.int32),
        input_ids=torch.tensor([0, 4, 8, 0], **i32),
        positions=torch.tensor([10, 11, 12, 10], device=device),
        logits_indices=torch.arange(4, device=device),
        seq_lens=torch.tensor([13, 11], **i32),
        seq_lens_cpu_upper_bound=torch.tensor([13, 11], dtype=torch.int32),
    )
    rng = torch.Generator(device=device).manual_seed(7)
    logits = torch.randn(4, vocab, generator=rng, device=device)
    StructuredOutputsWorker(vocab, mask_stride=1).apply_grammar_bitmask(
        logits,
        batch,
        ["json"],
        _json_mask(vocab).numpy(),
    )
    assert logits[3].isneginf().any() and logits[3, 29].isfinite()
    cache = DraftLogitsCache(2, 2, vocab, dtype=torch.float32, fill=0, device=device)
    cache.values.normal_(generator=rng)
    draft_before = cache.values.clone()
    reject = rs.RejectionSampler(
        sampler,
        SimpleNamespace(
            num_speculative_tokens=2,
            enable_adaptive_verification=False,
            rejection_sample_method="block",
            fly_entropy_threshold=0.3,
            fly_entropy_top_k=3,
        ),
        device,
    )
    # Exercise chunks with zero and nonzero row offsets.
    monkeypatch.setattr(rs, "get_max_chunk_logits", lambda _: 3)
    process = sampler.apply_sampling_params
    with monkeypatch.context() as m:
        m.setattr(
            sampler,
            "apply_sampling_params",
            lambda *args, **kw: process(*args, **{**kw, "in_place": False}),
        )
        expected = reject(logits.clone(), batch, cache)
    actual_input = logits.clone()
    actual = reject(actual_input, batch, cache)
    torch.testing.assert_close(actual.num_sampled, expected.num_sampled)
    torch.testing.assert_close(actual.num_rejected, expected.num_rejected)
    valid = torch.arange(3, device=device) < actual.num_sampled[:, None]
    torch.testing.assert_close(
        actual.sampled_token_ids[valid], expected.sampled_token_ids[valid]
    )
    assert actual.sampled_token_ids[1, 0].item() == 29
    torch.testing.assert_close(cache.values, draft_before, rtol=0, atol=0)
    if logprobs_mode:
        torch.testing.assert_close(actual_input, logits, rtol=0, atol=0)
        torch.testing.assert_close(
            actual.logprobs_tensors.logprobs,
            expected.logprobs_tensors.logprobs,
            rtol=0,
            atol=0,
            equal_nan=True,
        )
        torch.testing.assert_close(
            actual.logprobs_tensors.logprob_token_ids,
            expected.logprobs_tensors.logprob_token_ids,
        )
    else:
        assert actual.logprobs_tensors is None
        torch.testing.assert_close(
            actual_input[3, 29], logits[3, 29] + 1, rtol=0, atol=0
        )
        assert actual_input[3].isneginf().equal(logits[3].isneginf())


def _reference_top_k_top_p(rows, k, p):
    sorted_scores, order = rows.sort(descending=True, stable=True)
    if k is not None:
        sorted_scores = sorted_scores.masked_fill(
            torch.arange(rows.shape[1], device=rows.device) >= k[:, None], -torch.inf
        )
    weights = sorted_scores.double().softmax(-1)
    keep = (weights.cumsum(-1) - weights) < p.double()[:, None]
    return torch.full_like(rows, -torch.inf).scatter_(
        1, order, sorted_scores.masked_fill(~keep, -torch.inf)
    )


@requires_cuda
@pytest.mark.parametrize("with_top_k", [False, True])
def test_triton_top_p_exact_support(with_top_k):
    device = "cuda"
    logits = (-0.25 * torch.arange(16, device=device, dtype=torch.float32)).repeat(
        3, 1024
    )
    logits[2, 9000:] = -torch.inf
    vocab = logits.shape[-1]
    k = (
        torch.tensor([vocab, vocab // 2, 64], device=device, dtype=torch.int32)
        if with_top_k
        else None
    )
    p = torch.tensor([0.5, 0.5, 0.95], device=device)
    expected = _reference_top_k_top_p(logits, k, p)
    actual = apply_top_k_top_p_triton(logits.clone(), k, p)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_cuda
def test_block_residual_mass_matches_dense_reference():
    device = "cuda"
    block, vocab = 8192, 2 * 8192 + 19
    nblocks = 3
    rng = torch.Generator(device=device).manual_seed(17)
    cases = torch.randn(7, vocab, generator=rng, device=device)
    cases[1] = cases[1].masked_fill(cases[1] < cases[1].topk(64).values[-1], -torch.inf)
    cases[2:3] = _reference_top_k_top_p(
        cases[2:3], None, torch.tensor([0.95], device=device)
    )
    cases[3, block : 2 * block] = -torch.inf
    grammar = _json_mask(vocab).to(device)
    ids = torch.arange(vocab, device=device)
    allowed = ((grammar[0, ids // 32] >> (ids % 32)) & 1).bool()
    cases[4:5] = _reference_top_k_top_p(
        cases[4:5].masked_fill(~allowed, -torch.inf),
        torch.tensor([64], device=device),
        torch.tensor([0.95], device=device),
    )
    cases[5].fill_(-torch.inf)
    # Row 6 is unmasked but its previous draft had zero target probability.
    prefix = torch.tensor([0.71] * 6 + [0.0], device=device)

    batch = cases.size(0)
    target = cases.repeat_interleave(3, dim=0)
    draft = torch.randn(batch, 2, vocab - 9, generator=rng, device=device)
    rows = target.size(0)
    probs = cases.softmax(-1).nan_to_num() * prefix[:, None]
    draft_probs = torch.nn.functional.pad(draft[:, 1].softmax(-1), (0, 9))
    residual = (probs - draft_probs).clamp_min(0)
    padded = torch.nn.functional.pad(residual, (0, nblocks * block - vocab))
    expected = padded.view(batch, nblocks, block).sum(-1)

    argmax = torch.empty((rows, nblocks), dtype=torch.int64, device=device)
    stats = [torch.empty((rows, nblocks), device=device) for _ in range(4)]
    outputs = [argmax, *stats]
    stats_args = [arg for tensor in outputs for arg in (tensor, tensor.stride(0))]
    req = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(3)
    step = torch.arange(3, dtype=torch.int32, device=device).repeat(batch)
    temp = torch.ones(batch, device=device)
    rs_utils._compute_local_logits_stats_kernel[(rows, nblocks)](
        *stats_args,
        target,
        target.stride(0),
        draft,
        *draft.stride()[:2],
        draft.size(-1),
        None,
        req,
        step,
        temp,
        vocab,
        rows,
        BLOCK_SIZE=block,
        HAS_DRAFT_LOGITS=True,
        draft_temp_ptr=temp,
    )
    actual = torch.full((rows, nblocks), torch.nan, device=device)
    target_max, target_sum, draft_max, draft_sum = stats
    rs_utils._compute_local_residual_mass_kernel[(rows, nblocks)](
        actual,
        actual.stride(0),
        prefix.log().repeat_interleave(3),
        target,
        target.stride(0),
        target_max,
        target_max.stride(0),
        target_sum,
        target_sum.stride(0),
        draft,
        *draft.stride()[:2],
        draft.size(-1),
        None,
        draft_max,
        draft_max.stride(0),
        draft_sum,
        draft_sum.stride(0),
        torch.zeros(rows, dtype=torch.int32, device=device),
        req,
        step,
        temp,
        vocab,
        rows,
        nblocks,
        BLOCK_SIZE=block,
        PADDED_VOCAB_NUM_BLOCKS=4,
        draft_temp_ptr=temp,
    )
    torch.testing.assert_close(actual[1::3], expected, atol=2e-6, rtol=2e-5)
    zero_blocks = expected == 0
    assert torch.equal(actual[1::3][zero_blocks], expected[zero_blocks])
    assert torch.isnan(actual[0::3]).all() and torch.isnan(actual[2::3]).all()


def test_xqa_registry_enumerates_muse_variants(monkeypatch):
    kernel = fi._FLASHINFER_NVFP4_XQA_DECODE_KERNEL
    compile_variant = Mock()
    monkeypatch.setattr(kernel, "compile", compile_variant)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        for _ in range(2):
            kernel.register_warmup(
                q_dtype=torch.bfloat16,
                num_qo_heads=NUM_Q_HEADS,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                page_size=PAGE,
                kv_layout="NHD",
                use_sliding_windows=(False, True),
                max_q_len=QUERY_WIDTH,
            )
    assert len(registry) == 1
    registry.warmup()
    keys = [args[0] for args, _ in compile_variant.call_args_list]
    assert len(keys) == 2 * (1 + 2 * (QUERY_WIDTH - 1))
    assert {(key.q_len, key.ragged, key.use_sliding_window) for key in keys} == {
        (width, ragged, window)
        for width in range(1, QUERY_WIDTH + 1)
        for ragged in (False, True)
        if width > 1 or not ragged
        for window in (False, True)
    }
    assert all(
        (
            key.num_qo_heads // key.num_kv_heads,
            key.head_dim,
            key.kv_layout,
            key.page_size,
        )
        == (16, HEAD_DIM, "NHD", PAGE)
        and key.q_dtype == torch.bfloat16
        for key in keys
    )


@requires_sm120
def test_nvfp4_xqa_builder_warms_offline_muse_decode(monkeypatch):
    from flashinfer.xqa import _get_xqa_module_cached

    from vllm.config import (
        AttentionConfig,
        CompilationConfig,
        ParallelConfig,
        set_current_vllm_config,
    )
    from vllm.config.compilation import CUDAGraphMode
    from vllm.utils import flashinfer as fi_utils

    device = torch.device("cuda")
    spec = fi.FlashInferBackend.customize_spec(
        AttentionSpec(
            block_size=PAGE,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_DIM,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.NVFP4,
        )
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="nvfp4",
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            max_model_len=4 * PAGE,
            is_mm_prefix_lm=False,
            get_num_attention_heads=lambda _: NUM_Q_HEADS,
        ),
        attention_config=AttentionConfig(),
        compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.NONE),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=32),
        parallel_config=ParallelConfig(),
        speculative_config=SimpleNamespace(
            speculator_config=SimpleNamespace(drafts_trees=True),
            num_speculative_tokens=QUERY_WIDTH - 1,
            max_num_new_slots_for_drafting=0,
            enable_adaptive_verification=False,
        ),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        num_speculative_tokens=QUERY_WIDTH - 1,
        diffusion_config=None,
    )
    monkeypatch.setattr(
        fi,
        "get_per_layer_parameters",
        lambda *_: {
            "layer": PerLayerParameters(
                window_left=-1, logits_soft_cap=0, sm_scale=HEAD_DIM**-0.5
            ),
        },
    )
    # The SM120 backend must select XQA even with artifact downloads unavailable.
    artifact_probe = Mock(
        side_effect=AssertionError("SM120 XQA requires no artifactory probe")
    )
    monkeypatch.setattr(fi_utils, "has_nvidia_artifactory", artifact_probe)
    fi_utils.supports_trtllm_attention.cache_clear()
    try:
        disabled = JitWarmupRegistry(config)
        with disabled.activate(), set_current_vllm_config(config):
            fi.FlashInferMetadataBuilder(spec, ["layer"], config, device)
        assert len(disabled) == 0

        config.kernel_config.enable_jit_warmup = True
        registry = JitWarmupRegistry(config)
        with registry.activate(), set_current_vllm_config(config):
            builder = fi.FlashInferMetadataBuilder(spec, ["layer"], config, device)
        assert builder.use_xqa and builder.is_kvcache_nvfp4
        assert builder.reorder_batch_threshold == QUERY_WIDTH
        assert len(registry) == 1
        kernel = fi._FLASHINFER_NVFP4_XQA_DECODE_KERNEL
        compile_variant = Mock(wraps=kernel.compile)
        monkeypatch.setattr(kernel, "compile", compile_variant)
        registry.warmup()
        assert {args[0].q_len for args, _ in compile_variant.call_args_list} == set(
            range(1, QUERY_WIDTH + 1)
        )
        misses = _get_xqa_module_cached.cache_info().misses
        pages = torch.zeros(
            (2, PAGE, 2 * NUM_KV_HEADS, fi.nvfp4_kv_cache_full_dim(HEAD_DIM)),
            dtype=torch.uint8,
            device=device,
        ).transpose(1, 2)
        kv, scales, layout = fi._nvfp4_kv_views(pages, NUM_KV_HEADS, HEAD_DIM)
        for sizes in ([1, 1], [QUERY_WIDTH, QUERY_WIDTH], [QUERY_WIDTH, 1]):
            width = max(sizes)
            mask = cu = None
            if sizes[0] != sizes[1]:
                cu = torch.tensor(
                    [0, sizes[0], sum(sizes)], dtype=torch.int32, device=device
                )
                # A non-linear mask row can share the warmed ragged XQA module.
                tree_masks = torch.ones(
                    (2, QUERY_WIDTH), dtype=torch.int32, device=device
                )
                mask = fi._pack_xqa_tree_mask(
                    tree_masks,
                    cu,
                    torch.empty((sum(sizes), 2), dtype=torch.uint16, device=device),
                    sum(sizes),
                    width,
                    ragged=True,
                )
            elif width > 1:
                mask = fi._make_xqa_draft_block_mask(width, True, device)
                mask = mask.expand(2, -1, -1).contiguous()
            out = fi.flashinfer_xqa_batch_decode_with_kv_cache(
                query=torch.zeros(
                    (sum(sizes), NUM_Q_HEADS, HEAD_DIM),
                    dtype=torch.bfloat16,
                    device=device,
                ),
                kv_cache=kv,
                kv_cache_sf=scales,
                kv_layout=layout,
                workspace_buffer=fi._get_trtllm_workspace_buffer(),
                block_tables=torch.tensor([[0], [1]], dtype=torch.int32, device=device),
                seq_lens=torch.full((2,), PAGE, dtype=torch.int32, device=device),
                max_seq_len=PAGE,
                q_len_per_req=width,
                mask=mask,
                q_cu_seq_lens=cu,
            )
            assert torch.isfinite(out).all()
        assert _get_xqa_module_cached.cache_info().misses == misses
        artifact_probe.assert_not_called()
    finally:
        fi_utils.supports_trtllm_attention.cache_clear()
