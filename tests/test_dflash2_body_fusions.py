"""Parity and graph contracts for the Muse decode and drafter kernels."""

import ast
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest

import pytest

if find_spec("vllm") is None:
    raise SkipTest("requires the Muse Glimmer vLLM image")

import torch
from vllm import _custom_ops as ops
from vllm import ir
from vllm.config import CompilationConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3Attention,
    dflash_sm120_fusions_enabled,
)
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3DecoderLayer,
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
    DFlashGroupedConv,
    dflash2_grouped_conv,
)
from vllm.models.muse_glimmer.common import kernels

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)
requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


@pytest.fixture
def eager_vllm_config():
    config = SimpleNamespace(
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, custom_ops=["all"]
        )
    )
    with set_current_vllm_config(config):
        yield


def test_pdl_is_off_on_sm120_and_released_after_stores():
    tree = ast.parse(Path(kernels.__file__).read_text())
    for name in ("_weightless_qk_norm_rope_kernel", "_sandwich_norm_kernel"):
        kernel = next(node for node in tree.body if getattr(node, "name", None) == name)
        stores = [
            node.lineno
            for node in ast.walk(kernel)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "tl.store"
        ]
        (release,) = [
            node.lineno
            for node in ast.walk(kernel)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) == "tl.extra.cuda.gdc_launch_dependents"
        ]
        assert max(stores) < release
    guards = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword) and node.arg == "launch_pdl"
    ]
    assert len(guards) == 2
    assert all(
        "not current_platform.is_device_capability_family(120)" in ast.unparse(guard)
        for guard in guards
    )


def _capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    return graph, output


def _gate_inputs(device, rows):
    width = 4096
    packed = torch.randn(rows, width * 2 + 2048, device=device, dtype=torch.bfloat16)
    gate = packed[:, width : width * 2]
    x = torch.randn_like(gate).contiguous()
    return x, gate


def test_gate_in_place_cpu_fallback(monkeypatch):
    x, gate = _gate_inputs("cpu", 3)
    expected = x * gate.sigmoid()
    monkeypatch.setenv("VLLM_MUSE_SM120_FUSIONS", "0")
    assert kernels.apply_packed_gate(x, gate) is x
    assert torch.equal(x, expected)


@requires_cuda
@pytest.mark.parametrize("enabled", [True, False])
def test_gate_parity_and_replay(monkeypatch, enabled):
    monkeypatch.setenv("VLLM_MUSE_SM120_FUSIONS", str(int(enabled)))
    if not enabled:
        monkeypatch.setattr(kernels, "_apply_gate_kernel", None)
    x, gate = _gate_inputs("cuda", 16)
    # Exercise all finite BF16 gate inputs, including subnormal and saturated values.
    gate_bits = torch.arange(1 << 16, device="cuda", dtype=torch.int32)
    gate_bits = torch.where((gate_bits & 0x7F80) == 0x7F80, 0, gate_bits)
    gate.copy_(gate_bits.to(torch.int16).view(torch.bfloat16).reshape_as(gate))
    out = torch.empty_like(x)

    def call():
        out.copy_(x)
        return kernels.apply_packed_gate(out, gate)

    assert call() is out
    assert torch.equal(out, x * gate.sigmoid())
    graph, captured = _capture(call)
    assert captured is out
    for _ in range(20):
        x.neg_()
        graph.replay()
        assert torch.equal(out, x * gate.sigmoid())


def _new_module(cls):
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    return module


def _conv_module(width, device):
    conv = _new_module(DFlashGroupedConv)
    conv.block_size, conv.taps, conv.group_size = 16, 2, 16
    conv.num_groups = width // conv.group_size
    conv.base_kernel = torch.nn.Parameter(
        torch.randn(2, 2, width, device=device, dtype=torch.bfloat16),
        requires_grad=False,
    )
    conv.kernel_projection = torch.nn.Linear(
        width, 4 * conv.num_groups, bias=False, device=device, dtype=torch.bfloat16
    )
    return conv


def _draft_body(device):
    width = 64

    def norm():
        layernorm = RMSNorm(width, dtype=torch.bfloat16).to(device)
        layernorm.weight.uniform_(0.75, 1.25)
        return layernorm

    model = _new_module(DFlash2Qwen3Model)
    model.norm = norm()
    model.layers = torch.nn.ModuleList()
    for _ in range(2):
        layer = _new_module(DFlash2Qwen3DecoderLayer)
        layer.input_layernorm = norm()
        layer.post_attention_layernorm = norm()
        layer.attention_conv = _conv_module(width, device)
        layer.mlp_conv = _conv_module(width, device)
        layer.self_attn = lambda positions, hidden_states: hidden_states.neg()
        layer.mlp = torch.nn.Identity()
        model.layers.append(layer)
    return model


def _unfused_body(model, x, positions):
    hidden, residual = x.clone(), None
    for layer in model.layers:
        if residual is None:
            residual = hidden
            hidden = layer.input_layernorm(hidden)
        else:
            hidden, residual = layer.input_layernorm(hidden, residual)
        hidden, coefficients = layer.attention_conv.prepare(hidden)
        hidden = layer.self_attn(positions, hidden)
        hidden = layer.attention_conv.finish(hidden, coefficients)
        hidden, residual = layer.post_attention_layernorm(hidden, residual)
        hidden, coefficients = layer.mlp_conv.prepare(hidden)
        hidden = layer.mlp_conv.finish(layer.mlp(hidden), coefficients)
    hidden, _ = model.norm(hidden, residual)
    return hidden


@torch.inference_mode()
def test_cpu_drafter_falls_back_to_stock_order(monkeypatch, eager_vllm_config):
    model = _draft_body("cpu")
    x = torch.randn(16, 64, dtype=torch.bfloat16)
    positions = torch.arange(16)
    expected = _unfused_body(model, x, positions)
    for enabled in ("1", "0"):
        monkeypatch.setenv("VLLM_MUSE_SM120_FUSIONS", enabled)
        assert not dflash_sm120_fusions_enabled(x)
        assert torch.equal(model._forward_layers(x.clone(), positions, False), expected)


@requires_sm120
@torch.inference_mode()
def test_drafter_body_dispatch_and_graph_preserve_external_embeddings(
    monkeypatch, eager_vllm_config
):
    model = _draft_body("cuda")
    x = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
    original = x.clone()
    positions = torch.arange(32, device=x.device)

    def body():
        return model._forward_layers(x, positions, owns_hidden_states=False)

    with (
        ir.ops.rms_norm.set_priority(["vllm_c"]),
        ir.ops.fused_add_rms_norm.set_priority(["vllm_c"]),
    ):
        with monkeypatch.context() as disabled:
            disabled.setenv("VLLM_MUSE_SM120_FUSIONS", "0")
            disabled.setattr(torch.ops.vllm, "dflash2_conv_residual_norm", None)
            assert not dflash_sm120_fusions_enabled(x)
            fallback = model._forward_layers(
                x.clone(), positions, owns_hidden_states=False
            )
        assert torch.equal(fallback, _unfused_body(model, x, positions))

        monkeypatch.setenv("VLLM_MUSE_SM120_FUSIONS", "1")
        assert dflash_sm120_fusions_enabled(x)
        eager = body()
        graph, captured = _capture(body)
        for _ in range(20):
            graph.replay()
            assert torch.equal(captured, eager)
        assert torch.equal(x, original)
        torch.testing.assert_close(eager, fallback, rtol=0.008, atol=0.001)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_conv_residual_norm_parity_and_replay(dtype):
    torch.manual_seed(42)
    rows, width, group, taps, query_len = 33, 6656, 16, 2, 16
    hidden = torch.randn(rows, width, device="cuda", dtype=dtype)
    coefficients = torch.randn(
        rows, 2, taps, width // group, device="cuda", dtype=dtype
    )[:, 1]
    base = torch.randn(taps, width, device="cuda", dtype=dtype)
    weight = torch.randn(width, device="cuda", dtype=dtype)
    start_residual = torch.randn_like(hidden)
    residual = torch.empty_like(start_residual)
    eps = 1e-5

    def reference():
        expected = dflash2_grouped_conv(hidden, coefficients, base, query_len, group)
        expected_residual = start_residual.clone()
        ops.fused_add_rms_norm(expected, expected_residual, weight, eps)
        return expected, expected_residual

    def call():
        residual.copy_(start_residual)
        return torch.ops.vllm.dflash2_conv_residual_norm(
            hidden, coefficients, base, residual, weight, eps, query_len, group
        )

    eager = call()
    eager_residual = residual.clone()
    expected, expected_residual = reference()
    if dtype == torch.bfloat16:
        # Triton tl.sum vs vllm_c RMSNorm reduction can differ by 1 BF16 ULP.
        torch.testing.assert_close(eager, expected, rtol=0.008, atol=2e-6)
        assert torch.equal(eager_residual, expected_residual)
    else:
        torch.testing.assert_close(eager, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            eager_residual, expected_residual, rtol=1e-5, atol=1e-5
        )
    graph, captured = _capture(call)
    for _ in range(20):
        graph.replay()
        assert torch.equal(captured, eager)
        assert torch.equal(residual, eager_residual)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_neox, rotary_dim", [(True, 128), (False, 64)])
def test_qk_norm_rope_parity_and_replay(dtype, is_neox, rotary_dim, eager_vllm_config):
    torch.manual_seed(99)
    rows, q_heads, k_heads, head_dim = 17, 32, 8, 128
    q_width, k_width = q_heads * head_dim, k_heads * head_dim
    qkv = torch.randn(rows, q_width + 2 * k_width, device="cuda", dtype=dtype)
    q, k, _ = qkv.split([q_width, k_width, k_width], dim=-1)
    weights = torch.randn(2, head_dim, device="cuda", dtype=dtype)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64) * 13 + 1
    eps = 1e-5
    rope = get_rope(
        head_dim,
        max_position=512,
        is_neox_style=is_neox,
        rope_parameters={
            "rope_theta": 500000.0,
            "partial_rotary_factor": rotary_dim / head_dim,
        },
        dtype=dtype,
    ).to("cuda")
    cache = rope.cos_sin_cache
    assert cache.shape[1] == rotary_dim

    def reference():
        q_norm, k_norm = [
            torch.empty(x.shape, device=x.device, dtype=dtype) for x in (q, k)
        ]
        for x, out, weight, heads in zip(
            (q, k), (q_norm, k_norm), weights, (q_heads, k_heads), strict=True
        ):
            ops.rms_norm(
                out.view(rows, heads, head_dim),
                x.view(rows, heads, head_dim),
                weight,
                eps,
            )
        ops.rotary_embedding(positions, q_norm, k_norm, head_dim, cache, is_neox)
        return q_norm, k_norm

    def call():
        return torch.ops.vllm.dflash_qk_norm_rope(
            q,
            k,
            *weights.unbind(),
            eps,
            positions,
            cache,
            head_dim,
            rotary_dim,
            is_neox,
        )

    eager = call()
    rtol, atol = (2e-6, 2e-6) if dtype == torch.float32 else (0.008, 0.005)
    for actual, expected in zip(eager, reference(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    graph, captured = _capture(call)
    for _ in range(20):
        graph.replay()
        assert all(torch.equal(a, b) for a, b in zip(captured, eager, strict=True))


@requires_sm120
@torch.inference_mode()
def test_qk_opt_out_passes_stock_q_and_k(monkeypatch, eager_vllm_config):
    attention = _new_module(DFlashQwen3Attention)
    attention.head_dim = 128
    attention.q_size = attention.kv_size = 256
    attention.q_norm = RMSNorm(128, dtype=torch.bfloat16).cuda()
    attention.k_norm = RMSNorm(128, dtype=torch.bfloat16).cuda()
    attention.rotary_emb = get_rope(128, max_position=64, dtype=torch.bfloat16).cuda()
    attention.fuse_qknorm_rope_kv_insert = False
    attention.v_scale = None
    attention.qkv_proj = lambda hidden: (hidden, None)
    attention.attn = lambda q, k, v: torch.cat((q, k, v), dim=-1)
    attention.o_proj = lambda output: (output, None)
    positions = torch.arange(16, device="cuda")
    packed = torch.randn(16, 768, device="cuda", dtype=torch.bfloat16)
    with (
        ir.ops.rms_norm.set_priority(["vllm_c"]),
        ir.ops.rotary_embedding.set_priority(["vllm_c"]),
    ):
        q, k, _ = packed.split(256, dim=-1)
        monkeypatch.setenv("VLLM_MUSE_SM120_FUSIONS", "1")
        assert attention._can_use_fused_qk_norm_rope(q, k, positions)
        fused = attention(positions, packed)
        monkeypatch.setenv("VLLM_MUSE_SM120_FUSIONS", "0")
        assert not attention._can_use_fused_qk_norm_rope(q, k, positions)
        fallback = attention(positions, packed)
    assert torch.equal(fused[:, 512:], packed[:, 512:])
    torch.testing.assert_close(fused, fallback, rtol=0.008, atol=0.005)


def _top16_logits(device):
    logits = torch.full((3, 202048), -torch.inf, dtype=torch.bfloat16, device=device)
    cols = torch.arange(32, device=device) * 6113 + 5
    logits[:, cols] = torch.arange(32, dtype=logits.dtype, device=device)
    logits[1, cols[15:19]] = 16  # Four tied for the last three spots.
    return logits


def _candidate_head(logits):
    processor = _new_module(LogitsProcessor)
    processor._apply_head = lambda head, hidden, bias: hidden.clone()
    processor.scale = 1.0
    processor.soft_cap = None
    processor.org_vocab_size = logits.shape[-1]
    head = SimpleNamespace(
        tp_size=1,
        shard_indices=SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=0),
    )
    return SimpleNamespace(
        lm_head=head,
        candidate_logits_processor=processor,
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=16)),
    )


def _check_top16(logits, ids, values):
    expected_values, expected_ids = torch.topk(logits, 16)
    assert torch.equal(values, expected_values.float())
    assert torch.equal(values, logits.gather(-1, ids).float())
    assert torch.equal(ids[[0, 2]], expected_ids[[0, 2]])
    ordered_ids = ids.sort(dim=-1).values
    assert bool((ordered_ids[:, 1:] > ordered_ids[:, :-1]).all())


def test_candidate_top16_cpu_matches_torch():
    logits = _top16_logits("cpu")
    ids, values = DFlash2Qwen3ForCausalLM.compute_candidates(
        _candidate_head(logits), logits
    )
    _check_top16(logits, ids, values)
    assert torch.equal(ids, torch.topk(logits, 16).indices)


@requires_cuda
@torch.inference_mode()
def test_candidate_top16_cuda_values_ties_and_replay():
    logits = _top16_logits("cuda")
    model = _candidate_head(logits)

    def call():
        return DFlash2Qwen3ForCausalLM.compute_candidates(model, logits)

    ids, values = call()
    _check_top16(logits, ids, values)
    graph, (captured_ids, captured_values) = _capture(call)
    for _ in range(20):
        graph.replay()
        assert torch.equal(captured_ids, ids)
        assert torch.equal(captured_values, values)
