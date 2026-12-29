"""Parity, dispatch and dynamic-depth graph tests for SM120 CuTe NVFP4 decode."""

from dataclasses import replace
from itertools import accumulate
from math import ceil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.config import AttentionConfig, CompilationConfig, ParallelConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends import flashinfer as fi
from vllm.v1.attention.backends.muse_sm120_cute_nvfp4_decode import backend
from vllm.v1.attention.backends.muse_sm120_nvfp4_prefill import (
    DEFAULT_SO_PATH,
    Sm120Nvfp4PrefillRunner,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

PAGE, HEADS, KV_HEADS, DIM = 64, 32, 2, 128
# The fused QK path folds Muse's qk_scale_factor into the attention scale.
SCALE, K_SCALE, V_SCALE = 3.87 * DIM**-0.5, 0.73, 1.31
BLNHC = KVCacheLayout.BLNHC
MAX_CONTEXT = 1_048_576
SM120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires an SM120 GPU",
)


def _spec(*, managed=False, padded=True):
    return fi.FlashInferBackend.customize_spec(kvi.AttentionSpec(
        block_size=4 * PAGE if managed else PAGE,
        num_kv_heads=KV_HEADS,
        head_size=DIM,
        dtype=torch.uint8,
        kv_quant_mode=kvi.KVQuantMode.NVFP4,
        page_size_padded=4 * 32768 if managed and padded else None,
    ))


def _layer_views(pages, device, layers=(0, 5), *, layout=BLNHC, padded=True):
    num_layers = 13
    blocks = ceil(pages / 4)
    spec = _spec(managed=True, padded=padded)
    shape = kvi.compute_layer_kv_cache_shape_bytes(spec, blocks, PAGE)
    strides = kvi.compute_layout_strides(spec, blocks, num_layers, layout, PAGE)
    raw = torch.empty(blocks * num_layers * spec.page_size_bytes, dtype=torch.uint8, device=device)
    return [raw.as_strided(shape, strides[1:], layer * strides[0]) for layer in layers]


def _fill(cache):
    kv, scales, layout = fi._nvfp4_kv_views(cache, KV_HEADS, DIM)
    assert layout == "NHD"
    for data, scale in zip(kv, scales, strict=True):
        data.random_(0, 256)
        scale.view(torch.uint8).random_(0x20, 0x2E)
    return kv, scales


def _tensor(values, device="cuda"):
    return torch.tensor(values, dtype=torch.int32, device=device)


def _query(rows):
    return torch.randn(rows, HEADS, DIM, dtype=torch.bfloat16, device="cuda")


def _reference(query, kv, scales, table, lengths, *, k_scale=K_SCALE, v_scale=V_SCALE):
    """Chunked FP32 reference. Keep each KV head shared across its query heads."""
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
                       device=query.device, dtype=torch.float32)
    width = query.shape[0] // len(lengths)

    def decode(data, scale, pages):
        packed = data[pages]
        values = torch.stack((lut[(packed & 15).long()], lut[(packed >> 4).long()]), -1)
        factors = scale.view(torch.uint8)[pages].view(scale.dtype).float()
        decoded = values.reshape(-1, KV_HEADS, DIM) * factors.reshape(
            -1, KV_HEADS, DIM // 16
        ).repeat_interleave(16, dim=-1)
        return decoded.transpose(0, 1)

    result = []
    for row, length in enumerate(lengths):
        q = query[row * width:(row + 1) * width].float()
        grouped = q.reshape(width, KV_HEADS, HEADS // KV_HEADS, DIM)
        grouped = grouped.permute(1, 0, 2, 3).reshape(KV_HEADS, -1, DIM)
        qpos = length - width + torch.arange(width, device=query.device)
        qpos = qpos.repeat_interleave(HEADS // KV_HEADS)
        max_score = torch.full_like(grouped[..., :1], -torch.inf)
        total = torch.zeros_like(max_score)
        acc = torch.zeros_like(grouped)
        for start in range(0, length, 512 * PAGE):
            end = min(start + 512 * PAGE, length)
            pages = table[row, start // PAGE:ceil(end / PAGE)].long()
            k, v = (decode(data, scale, pages)[:, :end - start]
                    for data, scale in zip(kv, scales, strict=True))
            scores = torch.bmm(grouped, k.transpose(1, 2)) * (SCALE * k_scale)
            kpos = torch.arange(start, end, device=query.device)
            scores.masked_fill_(kpos > qpos[:, None], -torch.inf)
            maximum = torch.maximum(max_score, scores.amax(dim=-1, keepdim=True))
            old_weight = (max_score - maximum).exp()
            probs = (scores - maximum).exp()
            total = total * old_weight + probs.sum(dim=-1, keepdim=True)
            acc = acc * old_weight + torch.bmm(probs, v)
            max_score = maximum
        out = (acc / total * v_scale).view(KV_HEADS, width, -1, DIM)
        result.append(out.transpose(0, 1).reshape_as(q))
    return torch.cat(result)


def _rel_l2(actual, expected):
    return (actual.float() - expected.float()).norm() / expected.float().norm()


@pytest.fixture
def fp32_math():
    original = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(original)


def _make_builder(monkeypatch, *, tree=False, max_width=16, full_graph=False, warmup=False):
    from vllm.v1.attention.backends.utils import PerLayerParameters

    device = torch.device("cuda")
    monkeypatch.setattr(fi, "get_per_layer_parameters", lambda *_: {
        "layer": PerLayerParameters(window_left=-1, logits_soft_cap=0, sm_scale=SCALE),
    })
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="nvfp4", get_resolved_kv_cache_layout=lambda: BLNHC,
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, max_model_len=MAX_CONTEXT, is_mm_prefix_lm=False,
            get_num_attention_heads=lambda _: HEADS,
        ),
        attention_config=AttentionConfig(),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE if full_graph else CUDAGraphMode.NONE,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128),
        parallel_config=ParallelConfig(),
        speculative_config=SimpleNamespace(
            speculator_config=SimpleNamespace(drafts_trees=tree),
            num_speculative_tokens=max_width - 1, max_num_new_slots_for_drafting=0,
            enable_adaptive_verification=False,
        ),
        kernel_config=SimpleNamespace(enable_jit_warmup=warmup),
        num_speculative_tokens=max_width - 1,
        diffusion_config=None,
    )
    registry = JitWarmupRegistry(config)
    with registry.activate(), set_current_vllm_config(config):
        builder = fi.FlashInferMetadataBuilder(_spec(), ["layer"], config, device)
    return builder, registry


def _metadata(builder, q_lens, lengths, table, *, ancestors=None):
    starts = _tensor(list(accumulate(q_lens, initial=0)), "cpu")
    return builder.build(0, CommonAttentionMetadata(
        query_start_loc=starts.cuda(),
        query_start_loc_cpu=starts,
        seq_lens=_tensor(lengths),
        num_reqs=len(q_lens),
        num_actual_tokens=sum(q_lens),
        max_query_len=max(q_lens),
        max_seq_len=max(lengths),
        block_table_tensor=table,
        slot_mapping=torch.empty(sum(q_lens), dtype=torch.int64, device="cuda"),
        spec_tree_anc_masks=ancestors,
    ))


def _forward(builder, cache, meta, query, *, window=None, k_scale=K_SCALE, v_scale=V_SCALE):
    with set_current_vllm_config(builder.vllm_config):
        impl = fi.FlashInferImpl(HEADS, DIM, SCALE, KV_HEADS, None, window, "nvfp4")
    layer = SimpleNamespace(_k_scale_float=k_scale, _v_scale_float=v_scale, _q_scale=None)

    def run(out, metadata=meta):
        return impl.forward(layer, query, None, None, cache, metadata, out)

    return run


@pytest.mark.parametrize("layout,padded,stride", [
    (BLNHC, True, 425984),
    (KVCacheLayout.LBNHC, True, 32768),
    (KVCacheLayout.LBNHC, False, 18432),
])
def test_vllm_page_base(layout, padded, stride):
    for layer, cache in zip(
        (0, 5), _layer_views(8, "cpu", layout=layout, padded=padded), strict=True
    ):
        kv, sf, _ = fi._nvfp4_kv_views(cache, KV_HEADS, DIM)
        base = backend._page_base(kv, sf)
        assert base is not None and base.data_ptr() == cache.data_ptr() == kv[0].data_ptr()
        assert kv[0].stride(0) == stride
        if layout is BLNHC:
            assert base.storage_offset() == layer * 32768
        assert backend._page_base(kv[::-1], sf) is None
        assert backend._page_base(kv, sf[::-1]) is None
        hnd = tuple(x.transpose(1, 2) for x in (*kv, *sf))
        assert backend._page_base(hnd[:2], hnd[2:]) is None


@pytest.mark.parametrize("stride,offset", [(18448, 0), (18431, 0), (18433, 0), (18432, 1)])
def test_page_stride_and_base_alignment(stride, offset):
    raw = torch.empty(3 * stride + 18432, dtype=torch.uint8)
    cache = raw.as_strided((3, 4, PAGE, 72), (stride, 72, 4 * 72, 1), offset)
    kv, sf, _ = fi._nvfp4_kv_views(cache, KV_HEADS, DIM)
    assert (backend._page_base(kv, sf) is not None) == (stride == 18448 and offset == 0)


@SM120
@pytest.mark.parametrize("width", [1, 8, 16])
@pytest.mark.parametrize("batch", [1, 4])
def test_blnhc_cute_and_xqa_parity(monkeypatch, fp32_math, width, batch):
    torch.manual_seed(906)
    monkeypatch.setenv("VLLM_MUSE_NVFP4_DECODE_BACKEND", "sm120_cute")
    builder, _ = _make_builder(monkeypatch)
    lengths = (4147, 3281, 128, 233)[:batch]
    query = _query(width * batch)
    table_width = ceil(max(lengths) / PAGE)
    pages = batch * table_width
    table = torch.randperm(pages, dtype=torch.int32, device="cuda").view(batch, table_width)
    meta = _metadata(builder, (width,) * batch, lengths, table)
    assert meta.decode.use_sm120_cute and meta.decode.q_cu_seq_lens is None
    xqa_meta = replace(meta, decode=replace(meta.decode, use_sm120_cute=False))
    for cache in _layer_views(pages, "cuda"):
        kv, scales = _fill(cache)
        run = _forward(builder, cache, meta, query)
        with monkeypatch.context() as m:
            m.setattr(fi, "flashinfer_xqa_batch_decode_with_kv_cache",
                      Mock(side_effect=AssertionError("eligible BLNHC decode fell back to XQA")))
            cute = run(torch.empty_like(query))
        xqa = run(torch.empty_like(query), xqa_meta)
        ref = _reference(query, kv, scales, table, lengths)
        assert _rel_l2(cute, ref) < 0.006
        assert _rel_l2(xqa, ref) < 0.012
        assert _rel_l2(cute, xqa) < 0.014


@SM120
@pytest.mark.parametrize("padded", [False, True])
def test_lbnhc_cache_decode(monkeypatch, fp32_math, padded):
    torch.manual_seed(814)
    monkeypatch.setenv("VLLM_MUSE_NVFP4_DECODE_BACKEND", "sm120_cute")
    builder, _ = _make_builder(monkeypatch)
    cache, = _layer_views(8, "cuda", (5,), layout=KVCacheLayout.LBNHC, padded=padded)
    kv, scales = _fill(cache)
    table = _tensor([[5, 1, 7, 0]])
    meta = _metadata(builder, (8,), (233,), table)
    meta.kv_cache_layout = KVCacheLayout.LBNHC
    query = _query(8)
    run = _forward(builder, cache, meta, query)
    monkeypatch.setattr(fi, "flashinfer_xqa_batch_decode_with_kv_cache",
                        Mock(side_effect=AssertionError("LBNHC must run in place")))
    out = run(torch.empty_like(query))
    assert _rel_l2(out, _reference(query, kv, scales, table, (233,))) < 0.006


@SM120
def test_full_cuda_graph_dynamic_depth(monkeypatch, fp32_math):
    torch.manual_seed(41)
    monkeypatch.setenv("VLLM_MUSE_NVFP4_DECODE_BACKEND", "sm120_cute")
    builder, _ = _make_builder(monkeypatch, full_graph=True)
    width = 16
    pages = MAX_CONTEXT // PAGE
    cache, = _layer_views(pages, "cuda", (5,))
    kv, scales = _fill(cache)
    table = torch.zeros((1, pages), dtype=torch.int32, device="cuda")
    meta = _metadata(builder, (width,), (width,), table)
    assert meta.decode.use_sm120_cute and meta.decode.max_seq_len == width
    monkeypatch.setattr(fi, "flashinfer_xqa_batch_decode_with_kv_cache",
                        Mock(side_effect=AssertionError("eligible graph decode fell back to XQA")))
    query = _query(width)
    out = torch.empty_like(query)
    graph = torch.cuda.CUDAGraph()
    run = _forward(builder, cache, meta, query)
    run(out)
    torch.cuda.synchronize()

    old_mode = torch.cuda.get_sync_debug_mode()
    with torch.cuda.graph(graph):
        torch.cuda.set_sync_debug_mode("error")
        try:
            run(out)
        finally:
            torch.cuda.set_sync_debug_mode(old_mode)

    for depth in (64, 8192, 32768, 262144, 983040, MAX_CONTEXT):
        table.copy_(torch.randperm(pages, dtype=torch.int32, device="cuda").view_as(table))
        meta.decode.seq_lens.fill_(depth)
        # Leave the captured host max_seq_len at the dummy value.
        eager_meta = replace(meta, decode=replace(meta.decode, max_seq_len=depth))
        eager = run(torch.empty_like(query), eager_meta)
        ref = _reference(query, kv, scales, table, (depth,))
        assert _rel_l2(eager, ref) < 0.006, depth
        for _ in range(20):
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out, eager), depth

    # A fully padded replay must neither read a page nor write output.
    meta.decode.seq_lens.zero_()
    table.fill_(-1)
    out.fill_(7)
    graph.replay()
    assert torch.all(out == 7)


@SM120
@pytest.mark.parametrize("mode", ["default", "xqa", "tree", "ancestors", "ragged", "wide", "window"])
def test_dispatch_falls_back_to_xqa_on_the_same_cache(monkeypatch, mode):
    if mode == "default":
        monkeypatch.delenv("VLLM_MUSE_NVFP4_DECODE_BACKEND", raising=False)
    else:
        monkeypatch.setenv(
            "VLLM_MUSE_NVFP4_DECODE_BACKEND", "xqa" if mode == "xqa" else "sm120_cute"
        )
    width = 32 if mode == "wide" else 16
    builder, _ = _make_builder(monkeypatch, tree=mode in ("tree", "ancestors"), max_width=width)
    q_lens = (16, 8) if mode == "ragged" else (width, width)
    table = _tensor([[1, 2], [3, 0]])
    ancestors = _tensor([[1] * 16] * 2).long() if mode == "ancestors" else None
    meta = _metadata(builder, q_lens, (112, 80), table, ancestors=ancestors)
    cache, = _layer_views(4, "cuda", (5,))
    query = _query(sum(q_lens))
    out = torch.empty_like(query)
    cute = Mock(side_effect=AssertionError("unsupported decode reached CuTe"))
    xqa = Mock()
    monkeypatch.setattr(backend, "try_decode", cute)
    monkeypatch.setattr(fi, "flashinfer_xqa_batch_decode_with_kv_cache", xqa)
    run = _forward(builder, cache, meta, query, window=64 if mode == "window" else None)
    assert run(out) is out
    cute.assert_not_called()
    xqa.assert_called_once()
    expected_kv, expected_sf, _ = fi._nvfp4_kv_views(cache, KV_HEADS, DIM)
    args = xqa.call_args.kwargs
    assert [t.data_ptr() for t in args["kv_cache"]] == [t.data_ptr() for t in expected_kv]
    assert [t.data_ptr() for t in args["kv_cache_sf"]] == [t.data_ptr() for t in expected_sf]
    assert args["q_len_per_req"] == width
    assert (args["q_cu_seq_lens"] is not None) == (mode == "ragged")


@SM120
def test_builder_registers_cute_warmup(monkeypatch):
    from vllm.v1.attention.backends.muse_sm120_cute_nvfp4_decode import kernel

    monkeypatch.setenv("VLLM_MUSE_NVFP4_DECODE_BACKEND", "sm120_cute")
    builder, registry = _make_builder(monkeypatch, warmup=True)
    assert builder.use_sm120_cute and len(registry) == 2
    monkeypatch.setattr(fi._FLASHINFER_NVFP4_XQA_DECODE_KERNEL, "compile", Mock())
    cached_kernels = kernel.get_kernels
    get_kernels = Mock(wraps=cached_kernels)
    monkeypatch.setattr(kernel, "get_kernels", get_kernels)
    registry.warmup()
    assert [call.args[0] for call in get_kernels.call_args_list] == list(range(1, 17))
    misses = cached_kernels.cache_info().misses
    for width in range(1, 17):
        cached_kernels(width, torch.device("cuda", torch.cuda.current_device()))
    assert cached_kernels.cache_info().misses == misses


@SM120
@pytest.mark.skipif(not Path(DEFAULT_SO_PATH).is_file(), reason="requires native NVFP4 prefill")
def test_causal_tail_and_native_prefill_share_blnhc(monkeypatch, fp32_math):
    torch.manual_seed(167)
    monkeypatch.setenv("VLLM_MUSE_NVFP4_DECODE_BACKEND", "sm120_cute")
    builder, _ = _make_builder(monkeypatch)
    cache, = _layer_views(8, "cuda", (5,))
    kv, scales = _fill(cache)
    table = _tensor([[5, 1]])
    width, length = 16, 113
    meta = _metadata(builder, (width,), (length,), table)
    query = _query(width)
    run = _forward(builder, cache, meta, query, k_scale=1.0, v_scale=1.0)
    cute = run(torch.empty_like(query))

    runner = Sm120Nvfp4PrefillRunner(query.device)
    plan = runner.plan(
        _tensor([0, width], "cpu"), _tensor([0, 2], "cpu"), table[0],
        _tensor([length % PAGE], "cpu"), _tensor([length], "cpu"),
        num_kv_heads=KV_HEADS, page_size=PAGE, q_passes=2, is_hnd=False,
    )
    prefill = torch.empty_like(query)
    runner.run(plan, query, *kv, *scales, prefill, sm_scale=SCALE)
    ref = _reference(query, kv, scales, table, (length,), k_scale=1.0, v_scale=1.0)
    assert _rel_l2(cute, ref) < 0.006
    assert torch.nn.functional.cosine_similarity(prefill.float().flatten(), ref.flatten(), dim=0) > 0.998

    # Only the last query can see the final token's value.
    kv[1][1, length % PAGE - 1].fill_(0x77)
    updated = run(torch.empty_like(query))
    assert torch.equal(updated[:-1], cute[:-1])
    assert not torch.equal(updated[-1], cute[-1])
