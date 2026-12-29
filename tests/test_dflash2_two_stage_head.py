# SPDX-License-Identifier: Apache-2.0
"""DFlash-2 screened head dispatch, Humming parity and CUDA graph contracts."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_VLLM = importlib.util.find_spec("vllm") is not None
if HAS_VLLM:
    import torch
    from vllm.model_executor.models import muse_dflash2_head as head
else:
    spec = importlib.util.spec_from_file_location("muse_dflash2_head", ROOT / "image/muse_dflash2_head.py")
    head = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(head)

requires_image = pytest.mark.skipif(not HAS_VLLM, reason="requires the built vLLM image")
requires_sm120 = pytest.mark.skipif(
    not HAS_VLLM or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires the built image and SM120",
)


def test_enablement(monkeypatch):
    monkeypatch.delenv(head.ENV_FLAG, raising=False)
    assert head.enabled(False, (12, 0))
    assert not head.enabled(True, (12, 0))
    assert not head.enabled(False, None)
    assert not head.enabled(False, (10, 0))
    assert not head.enabled(False, (12, 1))
    monkeypatch.setenv(head.ENV_FLAG, "0")
    assert not head.enabled(False, (12, 0))


def test_dispatch_requires_matching_head_and_input(monkeypatch):
    hidden = object()
    weight = SimpleNamespace(device="cuda")
    layer = SimpleNamespace(weight=weight)
    processor = object()
    state = SimpleNamespace(weight=weight, hidden=6656, candidates=Mock(return_value=("ids", "logits")))
    guard = Mock(return_value=True)
    monkeypatch.setattr(head, "supports_input", guard)
    assert head.try_candidates(state, layer, processor, hidden, 16) == ("ids", "logits")
    guard.assert_called_once_with(hidden, "cuda", 6656)
    state.candidates.assert_called_once_with(hidden, processor, 16)

    assert head.try_candidates(None, layer, processor, hidden, 16) is None
    assert head.try_candidates(state, SimpleNamespace(weight=object()), processor, hidden, 16) is None
    guard.return_value = False
    assert head.try_candidates(state, layer, processor, hidden, 16) is None
    state.candidates.assert_called_once()


@requires_image
def test_compute_candidates_falls_back_on_cpu():
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM

    hidden = torch.empty(15, 6656, dtype=torch.bfloat16)
    layer = SimpleNamespace(weight=torch.empty(64, 64))
    processor = SimpleNamespace(get_top_k_tokens=Mock(return_value=("stock ids", "stock logits")))
    model = SimpleNamespace(
        lm_head=layer, model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=16)),
        candidate_logits_processor=processor,
    )
    DFlash2Qwen3ForCausalLM.prepare_two_stage_head(model)
    assert model._two_stage_head is None
    assert DFlash2Qwen3ForCausalLM.compute_candidates(model, hidden) == ("stock ids", "stock logits")
    processor.get_top_k_tokens.assert_called_once_with(layer, hidden, 16)


@requires_image
def test_build_after_shared_head_is_attached(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    lm_head = object()
    model = SimpleNamespace(prepare_two_stage_head=Mock())
    target = SimpleNamespace(lm_head=lm_head)

    def attach(self, target_model, layer_names):
        assert layer_names == {"attention"}
        model.lm_head = target_model.lm_head
        return model

    monkeypatch.setattr(DFlashSpeculator, "load_draft_model", attach)
    speculator = object.__new__(DFlash2Speculator)
    speculator.context_kv_only = False
    def check_shared_head():
        assert model.lm_head is lm_head

    model.prepare_two_stage_head.side_effect = check_shared_head
    assert speculator.load_draft_model(target, {"attention"}) is model
    model.prepare_two_stage_head.assert_called_once()
    speculator.context_kv_only = True
    assert speculator.load_draft_model(target, {"attention"}) is model
    model.prepare_two_stage_head.assert_called_once()


@pytest.fixture(scope="module")
def humming_head():
    from humming import dtypes, ops
    from humming.layer import HummingLayer
    from humming.schema import HummingWeightSchema

    torch.manual_seed(1729)
    device = torch.device("cuda")
    vocab, hidden = 280 * 64 - 7, 512
    planted = torch.randint(0, 2, (60, hidden), device=device, dtype=torch.uint8)
    x = (1 - 2 * planted.float()).to(torch.bfloat16)
    codes = torch.randint(0, 16, (vocab, hidden), device=device, dtype=torch.uint8)
    scales = torch.rand((vocab, hidden // 16), device=device) + 0.5
    planted_scales = torch.arange(64, 80, device=device, dtype=torch.uint8)
    planted_scales = planted_scales.view(torch.float8_e4m3fn).float().flip(0)
    for row in range(len(x)):
        start = (4 * row + 1) * 64
        codes[start:start + 16] = planted[row] * 8 + 5
        scales[start:start + 16] = planted_scales[:, None]

    layer = HummingLayer(
        shape_n=vocab,
        shape_k=hidden,
        weight_config=HummingWeightSchema(
            b_dtype=dtypes.float4e2m1,
            bs_dtype=dtypes.float8e4m3,
            weight_scale_group_size=16,
            weight_scale_2_type="tensor",
        ),
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        torch_dtype=torch.bfloat16,
    ).to(device)
    packed = ops.pack_weight(codes, 4)
    layer.weight.copy_(packed)
    layer.weight_scale.copy_(scales.to(torch.float8_e4m3fn))
    layer.weight_scale_2.fill_(0.001)
    layer.transform()

    # Real Humming's two nibble layouts share the same scale layout.
    software = ops.repack_weight(
        inputs=torch.nn.functional.pad(packed, (0, 0, 0, -vocab % 64)),
        weight_bits=4, activation_bits=16,
        is_weight_packed=True, use_native_dequant=False,
    ).squeeze(0)
    return layer, software, x, codes, vocab


@pytest.fixture(scope="module")
def state(humming_head):
    from vllm.model_executor.kernels.linear.nvfp4.humming import HummingNvFp4LinearKernel

    layer, _, _, _, vocab = humming_head
    kernel = object.__new__(HummingNvFp4LinearKernel)
    kernel.humming = SimpleNamespace(
        layer_config=layer.humming_config,
        input_scale=None,
        hadamard_block_size=0,
        tensors={
            "weight": layer.weight,
            "weight_scale": layer.weight_scale,
            "weight_scale_2": layer.weight_scale_2,
            "input_scale_2": None,
        },
    )
    lm_head = SimpleNamespace(
        quant_method=SimpleNamespace(kernel=kernel),
        weight=layer.weight,
        tp_size=1,
        shard_indices=SimpleNamespace(org_vocab_start_index=0),
        org_vocab_size=vocab,
        input_size=layer.shape_k,
    )
    processor = SimpleNamespace(head_dtype=None, scale=1.0, org_vocab_size=vocab)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(head.ENV_FLAG, "1")
        result = head.prepare_head(lm_head, processor, 16)
        assert result is not None
        monkeypatch.setenv(head.ENV_FLAG, "0")
        assert head.prepare_head(lm_head, processor, 16) is None
    return result


@requires_sm120
@pytest.mark.parametrize("native", [True, False])
def test_exact_humming_parity_and_padding(humming_head, state, native):
    layer, software, x, _, vocab = humming_head
    if not native:
        # Keep Humming's software-repacked pointer resident just as in production.
        other = head.TwoStageHead(
            software, layer.weight_scale, layer.weight_scale_2, vocab, native=False
        )
        torch.testing.assert_close(other.select(x, other.stream()), state.select(x, state.stream()))
        state = other
    else:
        assert layer.humming_config.use_native_dequant
        assert state.weight.data_ptr() == layer.weight.data_ptr()

    tiles = torch.tensor([279, 1, 21, 100, 79], device=x.device, dtype=torch.int32)
    cols = (tiles[:, None] * 64 + torch.arange(64, device=x.device)).flatten()
    valid = cols < vocab
    logits = state.exact(x, tiles, state.stream())
    stock = layer(x)[:, cols[valid]].float()
    screened = logits[:, valid].float()
    assert torch.isneginf(logits[:, ~valid]).all()
    max_abs = (screened - stock).abs().max()
    cosine = torch.nn.functional.cosine_similarity(screened, stock, dim=1).min()
    assert max_abs <= 0.008, max_abs
    assert cosine > 0.99999, cosine


@requires_sm120
@pytest.mark.parametrize("m,u", [(15, 192), (60, 256)])
def test_screen_tile_union_and_top16(humming_head, state, m, u):
    from vllm.model_executor.layers.logits_processor import _topk

    layer, _, x, codes, vocab = humming_head
    x = x[:m]
    tiles = state.select(x, state.stream()).clone()
    assert tiles.shape == (u,)
    assert (tiles[:-1] < tiles[1:]).all()
    assert tiles[0] >= 0 and tiles[-1] < state.tiles

    signs = 1 - 2 * (codes >> 3).float()
    score = 127 * (x.float() @ signs.T)
    expected_scores = torch.nn.functional.pad(score, (0, -vocab % 64), value=-float("inf"))
    expected_scores = expected_scores.view(m, -1, 64).amax(dim=-1)
    actual_scores = state.tile_scores.flatten()[:m * state.tiles].view_as(expected_scores)
    torch.testing.assert_close(actual_scores, expected_scores, rtol=0, atol=0)
    per_row = expected_scores.argsort(dim=1, descending=True, stable=True)[:, :u // m]
    assert torch.isin(per_row, tiles).all()
    torch.testing.assert_close(state.select(x, state.stream()), tiles)

    values, stock = _topk(layer(x)[:, :vocab].contiguous(), 16)
    processor = SimpleNamespace(scale=0.375, soft_cap=2.0)
    ids, logits = state.candidates(x, processor, 16)
    assert ids.dtype == torch.int64 and logits.dtype == torch.float32
    assert (ids[:, 0] == stock[:, 0]).float().mean() >= 0.995
    recall = (ids[:, :, None] == stock[:, None, :]).any(dim=-1).float().mean()
    assert recall >= 0.995
    torch.testing.assert_close(logits, torch.tanh(values.float() * 0.375 / 2.0) * 2.0)
    assert (logits[:, :-1] >= logits[:, 1:]).all()
    assert head.supports_input(x, state.weight.device, state.hidden)
    assert not head.supports_input(x[:0], state.weight.device, state.hidden)
    assert not head.supports_input(x.new_empty(65, state.hidden), state.weight.device, state.hidden)
    assert not head.supports_input(x.float(), state.weight.device, state.hidden)


@requires_sm120
@pytest.mark.parametrize("m", [15, 60])
def test_graph_replays_updated_inputs_without_host_sync(humming_head, state, m):
    _, _, x, _, _ = humming_head
    processor = SimpleNamespace(scale=1.0, soft_cap=None)
    x = x[:m].clone()
    inputs = (x.clone(), x.roll(1, dims=0).contiguous())
    expected = [state.candidates(a, processor, 16) for a in inputs]

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        state.candidates(x, processor, 16)
    torch.cuda.current_stream().wait_stream(capture_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        ids, logits = state.candidates(x, processor, 16)

    results = []
    torch.cuda.set_sync_debug_mode("error")
    try:
        for i in range(20):
            x.copy_(inputs[i % 2])
            graph.replay()
            results.append((ids.clone(), logits.clone()))
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for i, result in enumerate(results):
        torch.testing.assert_close(result, expected[i % 2], rtol=0, atol=0)
