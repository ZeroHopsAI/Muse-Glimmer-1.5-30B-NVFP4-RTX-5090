"""Layout caching and CUDA graph contracts for the Muse vision backports."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import SkipTest

import pytest

if find_spec("vllm") is None:
    raise SkipTest("requires the Muse Glimmer vLLM image")

import numpy as np
import torch
from flashinfer.gemm import gemm_base
from torch import nn
from vllm.config import CompilationConfig, set_current_vllm_config
from vllm.config.attention import AttentionConfig
from vllm.config.compilation import CompilationMode
from vllm.config.kernel import KernelConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor import parameter
from vllm.model_executor.layers.attention import mm_encoder_attention
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
from vllm.models.muse_glimmer.common import model as muse
from vllm.utils import torch_utils
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager


@pytest.fixture
def vision_model(monkeypatch):
    def make(device, dtype, layers=2):
        monkeypatch.setattr(muse, "is_vit_use_data_parallel", lambda *_: True)
        monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(
            parameter, "get_tensor_model_parallel_world_size", lambda: 1
        )
        if device.type == "cpu":
            monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
            monkeypatch.setattr(
                mm_encoder_attention,
                "get_vit_attn_backend",
                lambda **_: AttentionBackendEnum.TORCH_SDPA,
            )
            for op in (FusedMMInputNorm, muse.ApplyRotaryEmb):
                monkeypatch.setattr(op, "forward_cuda", op.forward_native)
        hidden_size = 192
        comp = CompilationConfig(
            mode=CompilationMode.NONE,
            custom_ops=["all"],
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=[16, 32],
            encoder_cudagraph_max_vision_items_per_batch=4,
        )
        config = SimpleNamespace(
            attention_config=AttentionConfig(),
            compilation_config=comp,
            kernel_config=KernelConfig(),
            model_config=SimpleNamespace(
                multimodal_config=MultiModalConfig(limit_per_prompt={"video": 0})
            ),
        )
        vision_config = SimpleNamespace(
            hidden_size=hidden_size,
            num_attention_heads=2,
            intermediate_size=256,
            patch_size=2,
            patch_temporal=2,
            merge_size=2,
            pos_emb_height=4,
            pos_emb_width=4,
            use_ij_pos_encoding=True,
            num_hidden_layers=layers,
            layer_types=["window_attention", "full_attention"] * (layers // 2),
        )
        model = muse.MuseGlimmerForCausalLM.__new__(muse.MuseGlimmerForCausalLM)
        nn.Module.__init__(model)
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with set_current_vllm_config(config), torch.device(device):
                model.vision_encoder = muse.MuseGlimmerVisionEncoder(
                    SimpleNamespace(
                        out_hidden_size=4 * hidden_size, vision_config=vision_config
                    ),
                    input_norm=FusedMMInputNorm([0.5] * 3, [0.5] * 3, 1 / 255),
                )
                model.vision_adapter = nn.Linear(
                    4 * hidden_size, hidden_size, bias=False
                )
                model.vision_projection = nn.Linear(hidden_size, 64, bias=False)
                model.text_config = SimpleNamespace(hidden_size=64, rms_norm_eps=1e-5)
                for name, weight in model.named_parameters():
                    if weight.ndim == 2:
                        nn.init.uniform_(weight, -0.02, 0.02)
                    elif name.endswith(".bias"):
                        nn.init.zeros_(weight)
        finally:
            torch.set_default_dtype(old_dtype)
        return model.eval(), config

    return make


def _inputs(model, rows):
    encoder = model.vision_encoder
    grid = torch.tensor(rows)
    pixels = torch.randint(
        0,
        256,
        (int(grid.prod(-1).sum()), encoder.conv1_linear.in_features),
        dtype=torch.uint8,
        device=encoder.conv1_linear.weight.device,
    )
    return {"pixel_values": pixels, "image_grid_thw": grid}


@pytest.mark.parametrize("ij", [True, False])
def test_cached_layouts_match_reference_and_stay_read_only(ij):
    indices, weights = muse._pos_emb_layout(4, 10, 3, 8, ij)
    again = muse._pos_emb_layout(4, 10, 3, 8, ij)
    assert again[0] is indices and again[1] is weights
    pos = torch.arange(24, dtype=torch.float32).reshape(1, 1, 3, 8)
    expected = nn.functional.interpolate(
        pos, size=(4, 10) if ij else (10, 4), mode="bilinear", align_corners=False
    ).flatten()
    # Interior patches agree with bilinear interpolation. This encoder applies
    # zero padding at the position grid boundary, like grid_sample.
    interior = weights.sum(axis=0) == 1
    torch.testing.assert_close(
        torch.from_numpy((pos.flatten().numpy()[indices] * weights).sum(axis=0))[
            interior
        ],
        expected[interior],
    )
    assert np.any(~interior)

    order, inverse, lengths, identity = muse._sparse_permutation_layout(4, 6, 4, 4)
    assert lengths == (16, 8) and not identity
    np.testing.assert_array_equal(order[:4], [0, 1, 2, 3])
    np.testing.assert_array_equal(order[inverse], np.arange(24))
    assert muse._sparse_permutation_layout(4, 6, 4, 4)[0] is order
    one_order, _, one_lengths, one_identity = muse._sparse_permutation_layout(
        2, 4, 4, 4
    )
    assert one_lengths == (8,) and one_identity
    np.testing.assert_array_equal(one_order, np.arange(8))
    shuffle = muse._pixel_shuffle_order(2, 4, 2)
    assert muse._pixel_shuffle_order(2, 4, 2) is shuffle
    np.testing.assert_array_equal(shuffle, [0, 1, 4, 5, 2, 3, 6, 7])
    for array in (indices, weights, order, inverse, one_order, shuffle):
        assert not array.flags.writeable


@pytest.mark.parametrize("rows", [[[1, 2, 4], [1, 4, 4]], [[1, 4, 8], [1, 2, 4]]])
@torch.inference_mode()
def test_cpu_graph_metadata_and_single_window_parity(vision_model, rows):
    model, config = vision_model(torch.device("cpu"), torch.float32)
    encoder = model.vision_encoder
    kwargs = _inputs(model, rows)
    pixels, grid_thw = kwargs["pixel_values"], kwargs["image_grid_thw"]
    grids = encoder._get_grids(grid_thw)
    assert supports_encoder_cudagraph(model)
    assert model.get_encoder_cudagraph_config().modalities == []
    specs = model.get_encoder_cudagraph_item_specs(kwargs)
    lengths = grid_thw.prod(-1).tolist()
    assert [spec.output_tokens for spec in specs] == [size // 4 for size in lengths]
    selected = model.select_encoder_cudagraph_items(kwargs, [1, 0])
    torch.testing.assert_close(selected["image_grid_thw"], grid_thw.flip(0))
    torch.testing.assert_close(
        selected["pixel_values"], torch.cat(pixels.split(lengths)[::-1])
    )

    with set_current_vllm_config(config):
        eager = encoder.prepare_encoder_metadata(grids)
        graph = encoder.prepare_encoder_metadata(grids, force_sparse_permutation=True)
        if rows[0][2] <= 4:
            assert "permutation" not in eager and "cu_window_seqlens" not in eager
            torch.testing.assert_close(graph["permutation"], torch.arange(sum(lengths)))
            torch.testing.assert_close(graph["cu_window_seqlens"], graph["cu_seqlens"])
        replay = model.prepare_encoder_cudagraph_replay_buffers(kwargs, 4, 0).values
        for key in replay.keys() - {"pixel_values"}:
            torch.testing.assert_close(replay[key], graph[key])
        capture = model.prepare_encoder_cudagraph_capture_inputs(
            32, 4, 0, torch.device("cpu"), torch.float32
        ).values
        assert capture["pixel_values"].shape == (128, pixels.shape[1])
        assert capture["pixel_values"].dtype == torch.uint8
        assert capture["cu_seqlens"].shape == (5,)
        assert replay.keys() == capture.keys() - {"max_seqlen", "max_seqlen_window"}
        result = model.encoder_cudagraph_forward({**graph, "pixel_values": pixels})
        torch.testing.assert_close(result, model.encoder_eager_forward(kwargs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_gpu_graph_replays_50_layers_with_padding_and_eager_fallback(vision_model):
    device = torch.device("cuda")
    model, config = vision_model(device, torch.bfloat16, layers=50)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with set_current_vllm_config(config), torch.cuda.stream(stream):
        manager = EncoderCudaGraphManager(config, device, torch.bfloat16, model)
        assert manager.supports_modality("image")
        assert not manager.supports_modality("video")
        manager.capture(torch.cuda.graph_pool_handle())

        for rows, budget in (
            ([[1, 2, 4], [1, 4, 4]], 16),
            ([[1, 4, 4], [1, 4, 16]], 32),
            ([[1, 4, 4]], 16),
            ([[1, 4, 48]], None),
        ):
            kwargs = _inputs(model, rows)
            expected = model.embed_multimodal(**kwargs)
            prior_hits = manager.graph_hits
            actual = manager.execute(kwargs)
            assert manager.graph_hits - prior_hits == (len(rows) if budget else 0)
            for got, want in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, want, atol=0.03, rtol=0.03)
        assert manager.graph_misses == 1


@pytest.mark.parametrize(
    ("m", "n", "available", "suitable", "expected"),
    [
        (1024, 128, True, ["b12x", "cutlass", "cudnn"], ["b12x", "cutlass", "cudnn"]),
        (1025, 128, True, ["b12x", "cutlass", "cudnn"], ["cudnn", "b12x", "cutlass"]),
        (1025, 129, True, ["b12x", "cutlass", "cudnn"], ["b12x", "cutlass", "cudnn"]),
        (1025, 128, False, ["b12x", "cutlass", "cudnn"], ["b12x", "cutlass"]),
        (1025, 128, True, ["b12x", "cutlass"], ["b12x", "cutlass"]),
        (1025, 128, True, ["b12x", "cudnn"], ["cudnn", "b12x"]),
    ],
)
def test_flashinfer_mxfp8_sm12x_auto_heuristic(
    monkeypatch, m, n, available, suitable, expected
):
    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", available)
    a = torch.empty((m, 128), dtype=torch.float8_e4m3fn)
    b = torch.empty((n, 128), dtype=torch.float8_e4m3fn).t()
    scale = torch.empty(0, dtype=torch.uint8)
    assert gemm_base._heuristic_func_mm_mxfp8(suitable, a, b, scale, scale) == expected
