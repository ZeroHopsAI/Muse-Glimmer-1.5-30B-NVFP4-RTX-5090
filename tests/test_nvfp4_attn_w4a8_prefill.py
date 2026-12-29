# SPDX-License-Identifier: Apache-2.0
"""Muse attention backend selection, canonical storage and graph replay."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("vllm")
import torch
from vllm.models.muse_glimmer.common import muse_nvfp4_attn as hybrid

SM120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
requires_sm120 = pytest.mark.skipif(not SM120, reason="requires SM120")
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/model"))
SHAPES = [(8704, 6656), (6656, 4096)]
MODE_ENV = "VLLM_MUSE_NVFP4_ATTN_PREFILL_MODE"


@pytest.mark.parametrize("mode", [None, "w4a16", "w4a8_2pass"])
def test_text_only_dispatch(monkeypatch, mode):
    from vllm.config import CompilationConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.config.kernel import KernelConfig
    from vllm.distributed import parallel_state
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        FlashInferCutlassNvFp4LinearKernel,
    )
    from vllm.model_executor.kernels.linear.nvfp4.humming import HummingNvFp4LinearKernel
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig
    from vllm.model_executor.model_loader.utils import configure_quant_config
    from vllm.models.muse_glimmer.common import model
    from vllm.platforms import PlatformEnum, current_platform
    from vllm.platforms.interface import DeviceCapability

    checkpoint = MODEL_DIR / "config.json"
    if not checkpoint.is_file():
        pytest.skip("requires the installed Muse config")

    if mode is None:
        monkeypatch.delenv(MODE_ENV, raising=False)
    else:
        monkeypatch.setenv(MODE_ENV, mode)
    config_json = json.loads(checkpoint.read_text())
    text = SimpleNamespace(**config_json["text_config"])
    quant = ModelOptMixedPrecisionConfig.from_config(config_json["quantization_config"])
    configure_quant_config(quant, model.MuseGlimmerForCausalLM)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, quantization_config=None),
        compilation_config=CompilationConfig(mode=CompilationMode.NONE, custom_ops=["all"]),
        kernel_config=KernelConfig(linear_backend="auto"),
        quant_config=quant,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        lora_config=None,
    )
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(model, "Attention", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(model, "SiluAndMul", torch.nn.Identity)
    monkeypatch.setattr(model, "get_rope", lambda *args, **kwargs: None)
    monkeypatch.setattr(model._muse_sm120_fusions, "sm120_fusions_available", lambda: False)
    monkeypatch.setattr(current_platform, "_enum", PlatformEnum.CUDA)
    if not SM120:
        for precision in ("fp8", "fp4"):
            monkeypatch.setattr(
                torch.ops._C, f"cutlass_scaled_mm_supports_{precision}",
                lambda capability: capability == 120, raising=False,
            )
    expected = hybrid.MuseNvfp4AttentionKernel if mode == "w4a8_2pass" else HummingNvFp4LinearKernel

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with (
            set_current_vllm_config(config),
            patch.object(type(current_platform), "get_device_capability", return_value=DeviceCapability(12, 0)),
            torch.device("meta"),
        ):
            for i in range(text.num_hidden_layers):
                prefix = f"model.layers.{i}"
                attn = model.MuseGlimmerAttention(
                    text, quant_config=quant, prefix=f"{prefix}.self_attn", pack_output_gate=True,
                )
                assert type(attn.qkv_proj.quant_method.kernel) is expected
                assert type(attn.o_proj.quant_method.kernel) is expected
                mlp = model.MuseGlimmerMLP(
                    text.hidden_size, text.intermediate_size, text.hidden_activation,
                    quant_config=quant, prefix=f"{prefix}.mlp",
                )
                for projection in (mlp.gate_up_proj, mlp.down_proj):
                    assert type(projection.quant_method.kernel) is FlashInferCutlassNvFp4LinearKernel

            head = model.ParallelLMHead(text.vocab_size, text.hidden_size,
                                        quant_config=quant, prefix="lm_head")
            assert type(head.quant_method.kernel) is HummingNvFp4LinearKernel
            vision = config_json["vision_config"]
            fc1 = model.ColumnParallelLinear(
                vision["hidden_size"], vision["intermediate_size"], quant_config=quant,
                prefix="vision_encoder.transformer.0.mlp.c_fc",
            )
            assert type(fc1.quant_method.kernel) is HummingNvFp4LinearKernel
    finally:
        torch.set_default_dtype(old_dtype)


@pytest.fixture(scope="module", params=SHAPES, ids=["qkv", "o_proj"])
def projection(request):
    from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig

    n, k = request.param
    generator = torch.Generator(device="cuda").manual_seed(7)
    weights = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=generator)
    scales = torch.rand((n, k // 16), device="cuda", generator=generator).to(torch.float8_e4m3fn)
    global_scale = torch.full((1,), 0.125, dtype=torch.float32, device="cuda")
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weights, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
    layer.weight_global_scale = torch.nn.Parameter(global_scale, requires_grad=False)
    layer.output_size_per_partition = n
    kernel = hybrid.MuseNvfp4AttentionKernel(NvFp4LinearLayerConfig(activation_quant_key=None))
    kernel.process_weights_after_loading(layer)
    return kernel, layer, scales


def _dequantize(codes, scale_rows):
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
                       device=codes.device)
    pairs = torch.stack((codes & 15, codes >> 4), dim=-1).long()
    values = lut[pairs].reshape(*scale_rows.shape, 16)
    return (values * scale_rows.float().unsqueeze(-1)).flatten(-2)


def _assert_accuracy(actual, reference, min_snr):
    actual, reference = actual.float().flatten(), reference.float().flatten()
    snr = 20 * torch.log10(reference.norm() / (reference - actual).norm())
    cosine = torch.nn.functional.cosine_similarity(actual, reference, dim=0)
    assert snr >= min_snr, f"SNR {float(snr):.3f} dB"
    assert cosine >= 0.99995


def _input(m, k):
    generator = torch.Generator(device="cuda").manual_seed(23)
    return torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=generator)


@requires_sm120
def test_canonical_weight_storage(projection):
    _, layer, original_scales = projection
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale

    packed = hybrid.get_b12x_blockscaled().pack_weight(
        layer.weight, layer.weight_scale, recipe="nvfp4", global_scale=layer.weight_global_scale,
    )
    assert packed.values.data_ptr() == layer.weight.data_ptr()
    assert packed.scale_mma.data_ptr() == layer.weight_scale.data_ptr()
    assert packed.global_scale.data_ptr() == layer.weight_global_scale.data_ptr()
    assert torch.equal(layer.weight_scale.view(torch.uint8), swizzle_blockscale(original_scales).view(torch.uint8))
    n, packed_k = layer.weight.shape
    _, plans = hybrid._prepare_decode(layer.weight.device, n, packed_k * 2)
    assert plans
    assert all(plan.prepared.state.workspace is None for plan in plans.values())


@requires_sm120
@pytest.mark.parametrize("m", [1, 64, 65, 127, 128, 4032])
@pytest.mark.parametrize("outliers", [False, True])
def test_projection_snr(projection, m, outliers):
    kernel, layer, raw_scales = projection
    k = layer.weight.shape[1] * 2
    x = _input(m, k)
    if outliers:
        x[0, :2] = torch.tensor([256, -256], device="cuda")

    dense = _dequantize(layer.weight, raw_scales) * layer.weight_global_scale
    ref = x.float() @ dense.T
    result = kernel.apply_weights(layer, x)
    _assert_accuracy(result, ref, min_snr=40 if m > hybrid.DECODE_LIMIT else 50)


@requires_sm120
@pytest.mark.parametrize("shape", [(0, 16), (1, 0), (1, 16), (129, 80)])
def test_quantizer_zero_and_padding(shape):
    x = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    scale = torch.ones(1, device="cuda")
    for codes, scales, alpha in hybrid.DualNvfp4Scratch().quantize(x, scale):
        assert codes.shape == (shape[0], shape[1] // 2)
        assert not codes.any()
        assert not scales.view(torch.uint8).any()
        assert alpha.shape == (1,)
        assert alpha.dtype == torch.float32 and alpha.is_cuda
        assert not alpha.any()


@requires_sm120
def test_quantizer_nonfinite_activations():
    x = _input(3, 80)
    x[0, :4] = torch.tensor([256, torch.nan, torch.inf, -torch.inf], device="cuda")
    clean = torch.where(torch.isfinite(x), x, 0)
    scale = torch.full((1,), 0.25, device="cuda")
    actual = hybrid.DualNvfp4Scratch().quantize(x, scale)
    expected = hybrid.DualNvfp4Scratch().quantize(clean, scale)
    for result, ref in zip(actual, expected):
        for tensor, expected_tensor in zip(result, ref):
            assert torch.equal(tensor.view(torch.uint8), expected_tensor.view(torch.uint8))
    torch.testing.assert_close(actual[0][2], clean.float().abs().amax().reshape(1) * scale / 2688)
    torch.testing.assert_close(actual[1][2], actual[0][2] * 0.2)


@requires_sm120
@pytest.mark.parametrize("m", [1, 16, 33, 64, 66, 128, 4032])
def test_graph_replays_updated_inputs_without_host_sync(projection, m):
    kernel, layer, _ = projection
    x = _input(m, layer.weight.shape[1] * 2)
    inputs = (x.clone(), x.mul(-0.5))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        kernel.apply_weights(layer, x)
    torch.cuda.current_stream().wait_stream(stream)
    if m in (33, 66):
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        graph = BreakableCUDAGraphCapture()
        with torch.cuda.stream(stream), graph:
            projected = kernel.apply_weights(layer, x)
            graph.add_eager(lambda: projected.relu_())
            out = projected.clone()
        torch.cuda.current_stream().wait_stream(stream)
        assert graph.num_graphs == 2 and graph.num_eager_breaks == 1
    else:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = kernel.apply_weights(layer, x)

    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        expected = [kernel.apply_weights(layer, v) for v in inputs]
        if m in (33, 66):
            expected = [y.relu_() for y in expected]
        expected = [y.view(torch.int16) for y in expected]
        exact = torch.ones((), dtype=torch.bool, device="cuda")
        for i in range(20):
            x.copy_(inputs[i % 2])
            graph.replay()
            exact.logical_and_((out.view(torch.int16) == expected[i % 2]).all())
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert exact
