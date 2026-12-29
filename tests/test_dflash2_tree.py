# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree verification contracts adapted from vLLM PRs #78331 and #71940."""

from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("vllm")

import torch
from vllm.config.vllm import VllmConfig
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
)
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferMetadataBuilder,
    NVFP4AttentionSpec,
    _nvfp4_kv_views,
    _pack_xqa_tree_mask,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.attn_utils import check_spec_tree_support
from vllm.v1.worker.gpu.input_batch import InputBuffers, SpecTreeInputs
from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as dflash2
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2TreeSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_builder import (
    CalibratedTreeBuilder,
    build_calibrated_tree_cpu,
)
from vllm.v1.worker.gpu.spec_decode.speculator_config import get_speculator_config_class

requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires an SM120 GPU",
)
PARENTS = (
    (-1, 0, 0, 1, 2, 3, 5, 6, 2, 7, 8, 10, 10, 11, 12, 13),
    (-1, 0, 0, 0, 1, 2, 4, 5, 6, 3, 9, 10, 11, 12, 11, 14),
)
HEAD_DIM = 128
PAGE = 64
WINDOW = 4096
SCALE = HEAD_DIM**-0.5


def test_tree_builder_cpu():
    ids = [[9, 4], [12, 3], [15, 20]]
    scores = [[[0.0, 0.0], [0.0, 0.0]]] * len(ids)
    tokens, parents, depths, probs = build_calibrated_tree_cpu(ids, scores, 7, 32)
    assert (tokens, parents, depths, probs) == (
        [7, 4, 9, 3], [-1, 0, 0, 1], [0, 1, 1, 2], [1.0, 0.5, 0.5, 0.25]
    )
    tokens, parents, _, _ = build_calibrated_tree_cpu(ids, scores, -1, 4)
    assert (tokens, parents) == ([0, 0, 0, 0], [-1, -2, -2, -2])


def test_target_samples_select_branch_on_cpu(monkeypatch):
    import triton.language as tl
    from triton.runtime.interpreter import InterpretedFunction
    from vllm.v1.worker.gpu.spec_decode import tree_rejection_sampler as tree

    # Execute the production accept kernel on CPU with fixed target samples.
    monkeypatch.setattr(tree, "tl", tl)
    monkeypatch.setattr(tl, "sum", lambda x: tl.reduce(x, 0, tl.standard._sum_combine))
    monkeypatch.setattr(tl, "min", lambda x: tl.reduce(x, 0, tl.standard._elementwise_min))
    kernel = InterpretedFunction(getattr(tree._tree_accept_kernel, "fn", tree._tree_accept_kernel))
    path = torch.empty((2, 4), dtype=torch.int32)
    sampled = torch.empty((2, 4), dtype=torch.int64)
    counts = torch.empty(2, dtype=torch.int32)
    parents = torch.tensor([[-1, 0, 0, 2]] * 2, dtype=torch.int32)
    kernel[(2,)](
        path, 4, counts, sampled, 4,
        torch.tensor([5, 6, 8, 11] * 2),
        torch.tensor([0, 4, 5, 8] * 2),
        torch.tensor([10, 11, 11, 12] * 2),
        torch.arange(8), torch.tensor([0, 4, 8], dtype=torch.int32),
        parents, 4, torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([8, 20], dtype=torch.int32),
        TREE_SIZE=4, PADDED_TREE_SIZE=4,
    )
    assert counts.tolist() == [3, 1]
    assert path[0, :3].tolist() == [0, 2, 3]
    assert sampled[0, :3].tolist() == [5, 8, 11]
    assert sampled[1, 0] == 5


def test_tree_config_and_target_backend_support():
    spec = SimpleNamespace(
        custom_method=None,
        method="dflash",
        dflash2_selector="tree",
        num_speculative_tokens=15,
        draft_model_config=SimpleNamespace(
            speculator_config_class=(
                "vllm.v1.worker.gpu.spec_decode.dflash2.config.DFlash2SpeculatorConfig"
            )
        ),
        target_model_config=None,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
    )
    spec.speculator_config = get_speculator_config_class(spec)
    assert spec.speculator_config is DFlash2TreeSpeculatorConfig
    DFlash2TreeSpeculatorConfig.apply_options(spec)
    fake_config = SimpleNamespace(
        speculative_config=spec,
        model_config=None,
        watermark_config=None,
        parallel_config=SimpleNamespace(
            use_ubatching=False, enable_batch_sharded_sampling=False,
            pipeline_parallel_size=1, prefill_context_parallel_size=1,
        ),
    )
    VllmConfig._check_supports_spec_trees(fake_config)
    spec.rejection_sample_method = "block"
    with pytest.raises(ValueError, match="rejection_sample_method"):
        VllmConfig._check_supports_spec_trees(fake_config)

    global_layers = SimpleNamespace(layer_names=["global"], backend=FlashInferBackend)
    swa_layers = SimpleNamespace(layer_names=["swa"], backend=FlashAttentionBackend)
    class UnsupportedBackend(FlashAttentionBackend):
        @staticmethod
        def get_name():
            return "UNSUPPORTED"

    unsupported = SimpleNamespace(layer_names=["draft"], backend=UnsupportedBackend)
    check_spec_tree_support([[global_layers, swa_layers, unsupported]], {"global", "swa"})
    with pytest.raises(ValueError, match="UNSUPPORTED"):
        check_spec_tree_support([[global_layers, swa_layers, unsupported]], None)


def test_backends_fail_closed():
    builder = object.__new__(FlashInferMetadataBuilder)
    builder.use_xqa = False
    common = SimpleNamespace(
        num_reqs=1, num_actual_tokens=16, causal=True,
        spec_tree_anc_masks=torch.ones((1, 16), dtype=torch.int64),
    )
    with pytest.raises(NotImplementedError, match="global NVFP4 XQA"):
        builder.build(0, common)
    builder.use_xqa = True
    builder.window_left = 4095
    with pytest.raises(NotImplementedError, match="global NVFP4 XQA"):
        builder.build(0, common)

    attn = object.__new__(FlashAttentionImpl)
    attn._muse_split_swa_supported = False
    with pytest.raises(NotImplementedError, match="BF16 SWA"):
        attn._forward_spec_tree(
            None, None, None,
            SimpleNamespace(spec_tree_anc_masks=None, spec_tree_depths=None, spec_tree_parents=None),
        )


@pytest.mark.parametrize(
    "kwargs,eligible",
    [
        ({"logprobs": 5, "prompt_logprobs": 5}, True),
        ({"structured_outputs": {"json": {"type": "object"}}}, False),
        ({"repetition_penalty": 1.2}, False),
        ({"frequency_penalty": 0.3}, False),
        ({"presence_penalty": 0.3}, False),
        ({"bad_words": ["cedar"]}, False),
        ({"thinking_token_budget": 10}, False),
        ({"logprob_token_ids": [5, 6]}, False),
    ],
)
def test_request_validation_and_draft_admission(kwargs, eligible, monkeypatch):
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.input_processor import InputProcessor

    if "structured_outputs" in kwargs:
        kwargs = dict(kwargs, structured_outputs=StructuredOutputsParams(**kwargs["structured_outputs"]))
    params = SamplingParams(**kwargs)
    native_validation = Mock()
    monkeypatch.setattr(SamplingParams, "verify", native_validation)
    processor = SimpleNamespace()
    processor.model_config = SimpleNamespace(
        is_diffusion=False, return_sampling_mask=False, enable_trace_replay=False,
    )
    processor.speculative_config = SimpleNamespace(speculator_config=DFlash2TreeSpeculatorConfig)
    processor.structured_outputs_config = None
    processor.tokenizer = None
    processor.vllm_config = SimpleNamespace(reasoning_config=SimpleNamespace(enabled=True))
    processor.validate_logits_processors_params = Mock()
    processor.resolve_watermarking = Mock(return_value=None)
    assert InputProcessor._validate_params(processor, params, ("generate",)) is None
    native_validation.assert_called_once()

    request = SimpleNamespace(
        sampling_params=params, is_finished=lambda: False, is_prefill_chunk=False,
        spec_token_ids=[], num_output_placeholders=0, num_output_placeholder_steps=0,
    )
    drafts = [5, 6]
    scheduler = object.__new__(AsyncScheduler)
    scheduler.drafts_spec_trees = True
    scheduler.requests = {"req": request}
    scheduler.structured_output_manager = SimpleNamespace(trim_spec_tokens=lambda req, ids: ids)
    scheduler.update_draft_token_ids(SimpleNamespace(req_ids=["req"], draft_token_ids=[drafts]))
    assert request.spec_token_ids == (drafts if eligible else [])

    monkeypatch.setattr(Scheduler, "_update_after_schedule", lambda self, output: None)
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.current_step = 0
    scheduler.decode_stagger = 1
    scheduler._update_after_schedule(SimpleNamespace(
        scheduled_spec_decode_tokens={}, num_spec_tokens_to_schedule=2,
        pending_structured_output_tokens=False, has_structured_output_spec_decode=False,
        num_scheduled_tokens={"req": 1}, has_structured_output_requests=False,
    ))
    assert request.spec_token_ids == ([-1, -1] if eligible else [])


def test_pure_prefill_uses_stock_fa2(monkeypatch):
    from vllm.v1.attention.backends import flash_attn
    from vllm.v1.worker.gpu.input_batch import InputBatch

    i32 = dict(dtype=torch.int32)
    buffers = InputBuffers(max_num_reqs=1, max_num_tokens=32, device=torch.device("cpu"))
    tree = SpecTreeInputs(torch.arange(-1, 15, **i32).view(1, 16), buffers)
    prefill = InputBatch.make_dummy(1, 32, buffers, is_prefill=True)
    tree.apply(prefill, dummy=False)
    assert prefill.spec_tree_anc_masks is None
    decode_capture = InputBatch.make_dummy(1, 16, buffers, capture_spec_tree=True)
    tree.apply(decode_capture, dummy=True)
    assert decode_capture.spec_tree_anc_masks is not None

    fa2 = Mock()
    monkeypatch.setattr(flash_attn, "_FA4_DENSE_ATTENTION_KERNEL", fa2)
    attn = object.__new__(FlashAttentionImpl)
    attn.vllm_flash_attn_version = 2
    attn.attn_type = "decoder"
    attn.head_size = HEAD_DIM
    attn.num_kv_heads = 2
    attn.dcp_world_size = 1
    attn.kv_cache_dtype = "auto"
    attn.supports_quant_query_input = False
    attn.sliding_window = (WINDOW - 1, 0)
    attn.scale = SCALE
    attn.alibi_slopes = None
    attn.logits_soft_cap = 0
    attn.sinks = None
    attn._muse_split_swa = False
    attn._forward_spec_tree = Mock(side_effect=AssertionError("unexpected tree dispatch"))
    layer = SimpleNamespace(
        _k_scale=torch.ones(1), _k_scale_float=1.0,
        _v_scale=torch.ones(1), _v_scale_float=1.0,
    )
    q = torch.empty(32, 32, HEAD_DIM, dtype=torch.bfloat16)
    raw = torch.empty(1, 2, PAGE, 2 * HEAD_DIM, dtype=torch.bfloat16)
    metadata = FlashAttentionMetadata(
        num_actual_tokens=32, max_query_len=32, query_start_loc=prefill.query_start_loc,
        max_seq_len=32, seq_lens=prefill.seq_lens, block_table=torch.zeros(1, 1, **i32),
        slot_mapping=None, spec_tree_anc_masks=prefill.spec_tree_anc_masks,
    )
    attn.forward(layer, q, None, None, raw, metadata, torch.empty_like(q))
    fa2.assert_called_once()
    assert fa2.call_args.kwargs["fa_version"] == 2
    assert fa2.call_args.kwargs["max_seqlen_q"] == 32


def test_tree_uses_two_stage_candidate_head(monkeypatch):
    from vllm.model_executor.models import qwen3_dflash2

    monkeypatch.setenv("VLLM_MUSE_DFLASH_TWO_STAGE_HEAD", "1")
    rows, top_k, hidden_size = 15, 4, 8
    ids = torch.arange(rows * top_k).view(rows, top_k)
    logits = ids.float()
    screened = Mock(return_value=(ids, logits))
    monkeypatch.setattr(qwen3_dflash2, "try_candidates", screened)
    head = SimpleNamespace(
        _two_stage_head=object(),
        lm_head=object(),
        candidate_logits_processor=object(),
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=top_k)),
    )
    head.compute_candidates = DFlash2Qwen3ForCausalLM.compute_candidates.__get__(head)
    spec = object.__new__(dflash2.DFlash2TreeSpeculator)
    spec.num_speculative_steps = rows
    spec.top_k = top_k
    spec.model = head
    spec.sample_indices = torch.arange(rows)
    spec.to_head_dtype = lambda x: x
    spec._score_candidates = Mock(return_value=logits)
    actual_ids, actual_logits = spec._prepare_candidates(torch.zeros(rows, hidden_size), 1)
    assert screened.call_args.args[0] is head._two_stage_head
    assert screened.call_args.args[-1] == top_k
    torch.testing.assert_close(actual_ids, ids[None])
    assert actual_logits is logits


def _commit_inputs(device):
    gqa = dict(num_kv_heads=2, head_size=HEAD_DIM)
    # The scheduler page is four times larger than the XQA kernel page.
    nvfp4 = NVFP4AttentionSpec(block_size=4 * PAGE, dtype=torch.uint8, **gqa)
    swa = AttentionSpec(block_size=PAGE, dtype=torch.bfloat16, **gqa)
    raw = torch.arange(3 * PAGE * 4 * 72, device=device).remainder(251).to(torch.uint8)
    raw = raw.view(3, PAGE, 4, 72).transpose(1, 2)
    bf16 = torch.arange(3 * PAGE * 2 * 256, device=device).remainder(199).to(torch.bfloat16)
    bf16 = bf16.view(3, PAGE, 2, 256).transpose(1, 2)
    layers = {"xqa": SimpleNamespace(kv_cache=raw), "swa": SimpleNamespace(kv_cache=bf16)}
    groups = [
        SimpleNamespace(layer_names=["xqa"], kv_cache_specs={"xqa": nvfp4}),
        SimpleNamespace(layer_names=["swa", "draft"], kv_cache_specs={"swa": swa, "draft": swa}),
    ]
    slots = torch.tensor([62, 63, 128, 129, 130, 131, 132, 133], device=device)
    spec = object.__new__(dflash2.DFlash2TreeSpeculator)
    spec.target_layers = layers
    spec.kv_cache_config = SimpleNamespace(kv_cache_groups=groups)
    spec.block_tables = SimpleNamespace(slot_mappings=[slots, slots])
    spec.num_speculative_steps = 3
    return spec, raw, bf16, slots


def test_nvfp4_commit_binds_separate_components_on_cpu(monkeypatch):
    spec, raw, bf16, slots = _commit_inputs("cpu")
    factory = Mock()
    monkeypatch.setattr(dflash2, "PagedKVCommit", factory)
    spec._bind_commits()
    views, mappings, width = factory.call_args.args
    assert width == 4
    assert all(mapping is slots for mapping in mappings)
    assert views[-1] is bf16
    assert [view.shape[-1] for view in views[:-1]] == [64, 8, 64, 8]
    assert [view.storage_offset() - raw.storage_offset() for view in views[:-1]] == [
        0, 2 * PAGE * 64, 2 * PAGE * 72, 2 * PAGE * (72 + 64)
    ]


@requires_sm120
def test_nvfp4_commit_cross_page_and_bf16_parity():
    spec, raw, bf16, slots = _commit_inputs("cuda")
    spec._bind_commits()
    components = NVFP4AttentionSpec(
        block_size=PAGE, dtype=torch.uint8, num_kv_heads=2, head_size=HEAD_DIM
    ).split(raw)
    originals = [*components.values(), bf16]
    expected = [data.clone() for data in originals]
    for data in expected:
        data[0, :, 63].copy_(data[2, :, 0])  # row 2 -> row 1
        data[2, :, 0].copy_(data[2, :, 1])   # row 3 -> row 2
        data[2, :, 3].copy_(data[2, :, 5])   # second request, row 3 -> row 1
    i32 = dict(dtype=torch.int32, device="cuda")
    batch = SimpleNamespace(
        spec_tree_path=torch.tensor([[0, 2, 3, 0], [0, 3, 0, 0]], **i32),
        query_start_loc=torch.tensor([0, 4, 8], **i32),
        num_reqs=2,
    )
    spec.commit_spec_tree(batch, torch.tensor([3, 2], **i32))
    for data, ref in zip(originals, expected, strict=True):
        torch.testing.assert_close(data, ref, rtol=0, atol=0)


@requires_sm120
def test_tree_builder_gpu_matches_cpu():
    generator = torch.Generator().manual_seed(7)
    ids = torch.randperm(60, generator=generator).view(15, 4)
    scores = torch.randn((15, 4, 4), generator=generator)
    parents = torch.empty((1, 16), dtype=torch.int32, device="cuda")
    tokens = torch.empty((1, 15), dtype=torch.int64, device="cuda")
    builder = CalibratedTreeBuilder(1, 15, 4, 64, torch.device("cuda"))
    builder.build(
        ids[None].cuda(), scores[None].cuda(), torch.tensor([63], device="cuda"),
        torch.zeros(15, device="cuda", dtype=torch.int64), tokens, parents, num_reqs=1,
    )
    ref_tokens, ref_parents, _, _ = build_calibrated_tree_cpu(
        ids.tolist(), scores.tolist(), 63, 64
    )
    assert tokens[0].tolist() == ref_tokens[1:]
    assert parents[0].tolist() == ref_parents


def _tree_tables(parents):
    depths, masks = [], []
    for tree in parents:
        d, m = [0], [1]
        for row, parent in enumerate(tree[1:], 1):
            d.append(d[parent] + 1)
            m.append(m[parent] | (1 << row))
        depths.append(d)
        masks.append(m)
    return depths, masks


def _dense_attention(q, k, v, blocks, q_lens, seq_lens, parents, window=None):
    outputs = []
    for req, (q_len, seq_len) in enumerate(zip(q_lens, seq_lens, strict=True)):
        if not q_len:
            continue
        physical = blocks[req, : (seq_len + PAGE - 1) // PAGE]
        k_req = k[physical].flatten(0, 1)[:seq_len].float()
        v_req = v[physical].flatten(0, 1)[:seq_len].float()
        copies = q.shape[1] // k_req.shape[1]
        k_req = k_req.repeat_interleave(copies, dim=1)
        v_req = v_req.repeat_interleave(copies, dim=1)
        ctx = seq_len - q_len
        kp = torch.arange(seq_len, device=q.device)
        if q_len <= len(parents[req]):
            depths, masks = _tree_tables([parents[req][:q_len]])
            qp = torch.tensor(depths[0], device=q.device) + ctx
            bits = torch.tensor(masks[0], device=q.device)[:, None]
            allowed = (kp < ctx) | ((bits >> (kp - ctx).clamp(min=0)) & 1).bool()
            kp[ctx:] = qp
        else:
            qp = kp[ctx:]
            allowed = qp[:, None] >= kp
        if window is not None:
            allowed = allowed & ((qp[:, None] - kp) < window)
        q_start = sum(q_lens[:req])
        scores = torch.einsum("qhd,khd->hqk", q[q_start:q_start + q_len].float(), k_req)
        weights = (scores * SCALE).masked_fill(~allowed, -float("inf")).softmax(-1)
        outputs.append(torch.einsum("hqk,khd->qhd", weights, v_req))
    return torch.cat(outputs).to(q.dtype)


def _paged_batch(q_lens, seq_lens):
    pages_per_req = (max(seq_lens) + PAGE - 1) // PAGE
    pages = len(q_lens) * pages_per_req
    blocks = torch.randperm(pages, device="cuda", dtype=torch.int32).view(len(q_lens), -1)
    cu = torch.tensor([0, *accumulate(q_lens)], device="cuda", dtype=torch.int32)
    seq = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    return pages, blocks, cu, seq


def _check_graph_replay(run, out, updates, expected):
    run()
    capture = torch.cuda.Stream()
    capture.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture):
        run()
    torch.cuda.current_stream().wait_stream(capture)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture):
        run()
    old_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        # Capture used different ancestors. Replays must read the updated buffers.
        for dest, src in updates:
            dest.copy_(src)
        for _ in range(20):
            graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode(old_mode)
    torch.testing.assert_close(out, expected, atol=0.012, rtol=0.025)


@requires_sm120
@pytest.mark.parametrize("ragged", [False, True])
def test_nvfp4_xqa_tree_mask_parity_and_graph(ragged):
    from flashinfer.decode import xqa_batch_decode_with_kv_cache

    torch.manual_seed(88)
    q_lens = (16, 9, 0) if ragged else (16, 16)
    seq_lens = (147, 81, 0) if ragged else (147, 81)
    parents = (*PARENTS, PARENTS[0]) if ragged else PARENTS
    pages, blocks, cu, seq = _paged_batch(q_lens, seq_lens)
    # Construct exact signed unit FP4 values and independently dequantize them.
    raw = torch.empty((pages, PAGE, 4, 72), dtype=torch.uint8, device="cuda").transpose(1, 2)
    kv, scales, layout = _nvfp4_kv_views(raw, 2, HEAD_DIM)
    dense = []
    for data, scale in zip(kv, scales, strict=True):
        signs = torch.randint(0, 2, (*data.shape[:-1], HEAD_DIM), device="cuda", dtype=torch.uint8)
        nibbles = signs * 8 + 2
        data.copy_(nibbles[..., ::2] | (nibbles[..., 1::2] << 4))
        linear_scale = torch.where(
            torch.rand(scale.shape, device="cuda") < 0.5, 0.5, 1.0
        ).to(torch.bfloat16)
        scale.copy_(linear_scale.to(scale.dtype))
        dense.append((1 - 2 * signs.to(torch.bfloat16)) * linear_scale.repeat_interleave(16, dim=-1))
    q = torch.randint(-1, 2, (sum(q_lens), 32, HEAD_DIM), device="cuda").to(torch.bfloat16)
    out = torch.empty_like(q)
    chain = [tuple(range(-1, 15))] * len(q_lens)
    ancestors = torch.tensor(_tree_tables(chain)[1], device="cuda", dtype=torch.int64)
    updated = torch.tensor(_tree_tables(parents)[1], device="cuda", dtype=torch.int64)
    buffer = torch.empty((sum(q_lens) + 32, 2), dtype=torch.uint16, device="cuda")
    workspace = torch.zeros(64 * 1024**2, dtype=torch.uint8, device="cuda")

    def run():
        mask = _pack_xqa_tree_mask(ancestors, cu, buffer, sum(q_lens), 16, ragged=ragged)
        xqa_batch_decode_with_kv_cache(
            q, kv, workspace, blocks, seq, max(seq_lens), bmm1_scale=SCALE,
            kv_layout=layout, out=out, mask=mask, q_len_per_req=16,
            q_cu_seq_lens=cu if ragged else None, kv_cache_sf=scales,
        )

    ref = _dense_attention(q, *dense, blocks, q_lens, seq_lens, parents)
    _check_graph_replay(run, out, [(ancestors, updated)], ref)
    packed = buffer[:sum(q_lens)].tolist()
    assert packed == [[value, 0] for row, length in zip(updated.tolist(), q_lens) for value in row[:length]]
    run()
    torch.testing.assert_close(out, ref, atol=0.012, rtol=0.025)


@requires_sm120
@pytest.mark.parametrize("q_lens", [(16, 11), (16, 25), (16, 1, 0)], ids=["swa", "mixed", "padded"])
def test_swa_tree_attention_parity(q_lens):
    torch.manual_seed(89)
    seq_lens = (4113, 4122, 0)[:len(q_lens)]
    parents = (*PARENTS, PARENTS[0])[:len(q_lens)]
    pages, blocks, cu, seq = _paged_batch(q_lens, seq_lens)
    raw = torch.randn(pages, PAGE, 2, 2 * HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    q = torch.randn(sum(q_lens), 32, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    k, v = raw.split(HEAD_DIM, dim=-1)
    # Concentrate attention around the oldest prefix token visible to the root.
    # This key is outside the window of every descendant.
    boundary = seq_lens[0] - q_lens[0] - (WINDOW - 1)
    k[blocks[0, boundary // PAGE], boundary % PAGE].fill_(3)
    v[blocks[0, boundary // PAGE], boundary % PAGE].fill_(20)
    q[:q_lens[0]].add_(0.5)

    chain = [tuple(range(-1, 15))] * len(q_lens)
    depths, masks = _tree_tables(chain)
    depths = torch.tensor(depths, dtype=torch.int32, device="cuda")
    masks = torch.tensor(masks, dtype=torch.int64, device="cuda")
    new_depths, new_masks = _tree_tables(parents)
    new_depths = depths.new_tensor(new_depths)
    new_masks = masks.new_tensor(new_masks)
    metadata = FlashAttentionMetadata(
        num_actual_tokens=q.shape[0], max_query_len=max(q_lens), query_start_loc=cu,
        max_seq_len=max(seq_lens), seq_lens=seq, block_table=blocks, slot_mapping=None,
        spec_tree_parents=torch.tensor(parents, dtype=torch.int32, device="cuda"),
        spec_tree_depths=depths, spec_tree_anc_masks=masks,
    )
    attn = object.__new__(FlashAttentionImpl)
    attn.vllm_flash_attn_version = 2
    attn._muse_split_swa_supported = True
    attn._muse_split_swa = False
    attn.sliding_window = (WINDOW - 1, 0)
    attn.attn_type = "decoder"
    attn.head_size = HEAD_DIM
    attn.scale = SCALE
    attn.batch_invariant_enabled = False

    def run():
        attn.forward(None, q, None, None, raw.transpose(1, 2), metadata, out)

    ref = _dense_attention(q, k, v, blocks, q_lens, seq_lens, parents, WINDOW)
    if max(q_lens) <= 16:
        _check_graph_replay(run, out, [(depths, new_depths), (masks, new_masks)], ref)
    depths.copy_(new_depths)
    masks.copy_(new_masks)
    run()
    torch.testing.assert_close(out, ref, atol=0.012, rtol=0.025)


@requires_sm120
@pytest.mark.parametrize(
    "temperature,top_k,top_p,logprobs_mode,mixed",
    [
        (1.0, 0, 1.0, "raw_logprobs", False),
        (0.7, 8, 0.9, "raw_logprobs", False),
        (0.7, 8, 0.9, "processed_logprobs", False),
        (0.0, 0, 1.0, "raw_logprobs", True),
    ],
)
def test_tree_verify_samples_like_nonspec_decoding(
    temperature, top_k, top_p, logprobs_mode, mixed, monkeypatch,
):
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode import tree_rejection_sampler
    from vllm.v1.worker.gpu.states import RequestState

    device = torch.device("cuda")
    i32 = dict(dtype=torch.int32, device=device)
    vocab_size, tree_req, fallback_req = 64, 1, 0
    req_states = RequestState(
        max_num_reqs=2, max_model_len=64, max_num_batched_tokens=16,
        num_speculative_steps=3, vocab_size=vocab_size, device=device,
    )
    req_states.prefill_len.np[:] = 8
    req_states.prefill_len.copy_to_uva()
    sampler = Sampler(
        vllm_config=SimpleNamespace(reasoning_config=None, speculative_config=None),
        max_num_reqs=2, vocab_size=vocab_size, device=device, req_states=req_states,
        logprobs_mode=logprobs_mode,
    )
    sampler.add_request(
        tree_req, SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p,
                                 seed=7, logprobs=5, prompt_logprobs=5),
    )
    if mixed:
        sampler.add_request(
            fallback_req, SamplingParams(
                temperature=0.0, logprob_token_ids=[29, 30],
                structured_outputs=StructuredOutputsParams(json={"type": "object"}),
            ),
        )
        # Exercise branch remapping across multiple sampler chunks.
        monkeypatch.setattr(tree_rejection_sampler, "get_max_chunk_logits", lambda vocab: 4)
    sampler.apply_staged_writes()

    logits = torch.randn(
        5 if mixed else 4, vocab_size, device=device,
        generator=torch.Generator(device).manual_seed(0),
    )
    if mixed:
        # The runner has applied the grammar mask before calling the sampler.
        logits[4].fill_(-float("inf"))
        logits[4, 29:31] = torch.tensor([2.0, 1.0], device=device)

    def nonspec_sample(row, pos, req=tree_req):
        batch = SimpleNamespace(
            num_reqs=1,
            idx_mapping=torch.tensor([req], **i32),
            idx_mapping_np=np.array([req], dtype=np.int32),
            expanded_idx_mapping=torch.tensor([req], **i32),
            expanded_local_pos=torch.tensor([0], **i32),
            cu_num_logits=torch.tensor([0, 1], **i32),
            cu_num_logits_np=np.array([0, 1], dtype=np.int32),
            positions=torch.tensor([pos], device=device),
            logits_indices=torch.tensor([0], device=device),
            input_ids=torch.tensor([0], **i32),
            seq_lens=torch.tensor([pos + 1], **i32),
            seq_lens_cpu_upper_bound=torch.tensor([pos + 1], dtype=torch.int32),
        )
        return sampler(logits[row : row + 1], batch)

    # Root -> row 2 -> row 3. Row 1 is a rejected sibling of row 2.
    reference = [nonspec_sample(row, pos) for row, pos in [(0, 10), (2, 11), (3, 12)]]
    expected = [int(result.sampled_token_ids) for result in reference]
    drafts = [0, (expected[0] + 1) % vocab_size, expected[0], expected[1]]
    if mixed:
        reference.append(nonspec_sample(4, 19, fallback_req))
        drafts.append(0)

    parents_by_req = torch.arange(-1, 3, **i32).repeat(2, 1)
    parents_by_req[tree_req] = torch.tensor([-1, 0, 0, 2])
    tree = SpecTreeInputs(
        parents_by_req, InputBuffers(max_num_reqs=2, max_num_tokens=16, device=device)
    )
    reqs = [tree_req, fallback_req] if mixed else [tree_req]
    cu_rows = [0, 4, 5] if mixed else [0, 4]
    seq_lens = [14, 20] if mixed else [14]
    batch = SimpleNamespace(
        num_reqs=len(reqs),
        num_reqs_after_padding=len(reqs),
        num_draft_tokens=3,
        idx_mapping=torch.tensor(reqs, **i32),
        idx_mapping_np=np.array(reqs, dtype=np.int32),
        expanded_idx_mapping=torch.tensor([tree_req] * 4 + ([fallback_req] if mixed else []), **i32),
        expanded_local_pos=torch.tensor([0, 1, 2, 3] + ([0] if mixed else []), **i32),
        query_start_loc=torch.tensor(cu_rows, **i32),
        cu_num_logits=torch.tensor(cu_rows, **i32),
        cu_num_logits_np=np.array(cu_rows, dtype=np.int32),
        positions=torch.tensor([10, 11, 12, 13] + ([19] if mixed else []), device=device),
        logits_indices=torch.arange(len(drafts), device=device),
        input_ids=torch.tensor(drafts, **i32),
        seq_lens=torch.tensor(seq_lens, **i32),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        spec_tree_parents=None,
    )
    tree.apply(batch, dummy=False)
    output = tree_rejection_sampler.TreeRejectionSampler(sampler, 2, 4, device)(logits, batch)

    assert output.num_sampled.tolist() == ([3, 1] if mixed else [3])
    assert output.sampled_token_ids[0, :3].tolist() == expected
    assert batch.spec_tree_path[0, :3].tolist() == [0, 2, 3]
    assert output.logprobs_tensors.cu_num_generated_tokens == cu_rows
    if mixed:
        assert output.sampled_token_ids[1, 0] == reference[-1].sampled_token_ids[0, 0]
    accepted_rows = [0, 1, 2, 4] if mixed else [0, 1, 2]
    for row, ref in zip(accepted_rows, reference, strict=True):
        expected_logprobs = ref.logprobs_tensors
        actual = output.logprobs_tensors
        cols = expected_logprobs.logprobs.shape[1]
        torch.testing.assert_close(actual.logprob_token_ids[row, :cols], expected_logprobs.logprob_token_ids[0])
        torch.testing.assert_close(actual.logprobs[row, :cols], expected_logprobs.logprobs[0], atol=0, rtol=0)
        torch.testing.assert_close(actual.selected_token_ranks[row], expected_logprobs.selected_token_ranks[0])
