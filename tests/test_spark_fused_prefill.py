"""Checks for the Spark prefill epilogue installed in the vLLM image."""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("MUSE_TEST_GB10") != "1",
    reason="requires the Spark image and an idle GB10",
)

_ATTENTION = "model.layers.0.self_attn.attn"


@pytest.fixture
def fused_prefill():
    from vllm.models.muse_glimmer.common import fused_prefill

    return fused_prefill


def _context(torch, offsets, actual, max_query, split_decodes=0, padding=None):
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    empty = torch.empty(0, dtype=torch.int32)
    query_offsets = (
        None if offsets is None else torch.tensor(offsets, dtype=torch.int32)
    )
    metadata = FlashAttentionMetadata(
        num_actual_tokens=actual,
        max_query_len=max_query,
        query_start_loc=query_offsets if query_offsets is not None else empty,
        max_seq_len=actual,
        seq_lens=empty,
        block_table=empty,
        slot_mapping=empty,
        num_split_decodes=split_decodes,
    )
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={_ATTENTION: metadata},
        slot_mapping={},
        query_start_loc_cpu=query_offsets,
        is_padding=padding,
    )


@pytest.mark.parametrize(
    ("offsets", "actual", "max_query", "split_decodes", "expected"),
    [
        ([0, 4096], 4096, 4096, 0, True),
        ([0, 4095], 4095, 4095, 0, False),
        ([0, 16], 16, 16, 0, False),
        (list(range(0, 4097, 16)), 4096, 16, 0, False),
        ([0, 16, 4096], 4096, 4080, 1, False),
        ([0, 2048, 4096], 4096, 2048, 0, False),
        ([0, 4096], 4096, 4096, 1, False),
        (None, 4096, 4096, 0, False),
    ],
)
def test_fused_prefill_metadata(
    fused_prefill, offsets, actual, max_query, split_decodes, expected
):
    import torch
    from vllm.forward_context import override_forward_context

    ctx = _context(torch, offsets, actual, max_query, split_decodes)
    with override_forward_context(ctx):
        assert fused_prefill._is_single_prefill(_ATTENTION) is expected
    with override_forward_context(None):
        assert not fused_prefill._is_single_prefill(_ATTENTION)


def _tp4_cutlass_gate_up(torch, device):
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        FlashInferCutlassNvFp4LinearKernel,
    )
    from vllm.model_executor.layers.fusion.quant_activation import (
        expose_input_quant_key,
    )
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.modelopt import (
        FormatScheme,
        ModelOptLinearMethod,
    )

    # Fill just the loaded gate-up metadata that the feature and prepare_input use,
    # without creating a real process group or allocating other model layers.
    gate_up = object.__new__(MergedColumnParallelLinear)
    torch.nn.Module.__init__(gate_up)
    method = object.__new__(ModelOptLinearMethod)
    method.fmt = FormatScheme()
    method.kernel = object.__new__(FlashInferCutlassNvFp4LinearKernel)
    gate_up.quant_method = method
    gate_up.prefix = "model.layers.0.mlp.gate_up_proj"
    gate_up.tp_rank = 0
    gate_up.tp_size = 4
    gate_up.input_size_per_partition = 6656
    gate_up.output_size_per_partition = 9984
    gate_up.weight = torch.empty((9984, 3328), dtype=torch.uint8, device=device)
    gate_up.weight_scale = torch.empty(
        (9984, 416), dtype=torch.float8_e4m3fn, device=device
    )
    gate_up.input_global_scale_inv = torch.tensor(21.9428558, device=device)
    expose_input_quant_key(gate_up, method.kernel)
    return gate_up


def test_fused_prefill_bitwise_and_graph_replay(fused_prefill):
    import torch
    from vllm.forward_context import override_forward_context
    from vllm.models.muse_glimmer.common.kernels import fused_sandwich_norm

    assert torch.cuda.is_available(), "requires CUDA"
    assert torch.cuda.get_device_capability() == (12, 1), "requires SM121"
    assert "GB10" in torch.cuda.get_device_name(), "requires GB10"
    assert hasattr(torch.ops._C, "scaled_fp4_quant"), (
        "requires vLLM's NVFP4 activation quantizer"
    )

    device = torch.device("cuda")
    rows, width = fused_prefill.FUSED_PREFILL_SHAPE
    gen = torch.Generator(device=device).manual_seed(8874)
    x = torch.randn((rows, width), device=device, dtype=torch.bfloat16, generator=gen)
    residual = torch.randn(x.shape, device=device, dtype=x.dtype, generator=gen)
    w1 = torch.randn(width, device=device, dtype=torch.bfloat16, generator=gen) * 0.25
    w2 = torch.randn(width, device=device, dtype=torch.bfloat16, generator=gen) * 0.25
    gate_up = _tp4_cutlass_gate_up(torch, device)
    consumer = gate_up.quant_method.kernel
    eps = 1e-8, 1e-5

    def stock():
        y, output_residual = fused_sandwich_norm(x, residual, w1, w2, *eps)
        return consumer.prepare_input(gate_up, y), output_residual

    def route(activation=x, post_eps=eps[0]):
        return fused_prefill.try_spark_fused_prefill(
            activation, residual, w1, w2, post_eps, eps[1], gate_up, _ATTENTION
        )

    def assert_exact(reference, candidate):
        assert candidate is not None
        ref, ref_residual = reference
        output, output_residual = candidate
        assert output.orig_shape == x.shape
        assert output.orig_dtype == x.dtype
        assert output.quant_key == consumer.input_quant_key()
        assert torch.equal(
            output_residual.view(torch.int16), ref_residual.view(torch.int16)
        )
        assert torch.equal(output.data, ref.data)
        assert torch.equal(output.scale.view(torch.uint8), ref.scale.view(torch.uint8))
        consumed = consumer.prepare_input(gate_up, output)
        assert consumed.data.data_ptr() == output.data.data_ptr()
        assert consumed.scale.data_ptr() == output.scale.data_ptr()

    with torch.inference_mode():
        with override_forward_context(_context(torch, [0, 16, rows], rows, rows - 16)):
            assert route() is None

        padding = torch.zeros(rows, device=device, dtype=torch.bool)
        padding[-1] = True
        with override_forward_context(
            _context(torch, [0, rows - 1], rows - 1, rows - 1, padding=padding)
        ):
            assert route() is None
        with override_forward_context(_context(torch, None, rows, rows)):
            assert route() is None

        padding.zero_()
        with override_forward_context(
            _context(torch, [0, rows], rows, rows, padding=padding)
        ):
            assert_exact(stock(), route())
            assert route(x[:16]) is None
            assert route(post_eps=1e-6) is None
            gate_up.requires_unquantized_input = True
            assert route() is None
            gate_up.requires_unquantized_input = False
            gate_up.tp_size = 1
            assert route() is None
            gate_up.tp_size = 4

            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                reference = stock()
                candidate = route()

            graph.replay()
            assert_exact(reference, candidate)

            x[:, ::53].mul_(17)
            x[:, 256:288].zero_()
            residual[:, 256:288].zero_()
            gate_up.input_global_scale_inv.fill_(38.4)
            graph.replay()
            assert_exact(reference, candidate)
