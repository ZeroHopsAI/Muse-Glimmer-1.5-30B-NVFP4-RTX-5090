"""Offline behavior checks against the vLLM installed in the recipe image."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason="requires the recipe image"
)


def run_isolated(check, **env):
    # Triton interpreter mode and the CUDA stub must be set before imports.
    subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]]()",
            str(Path(__file__).resolve()), check.__name__,
        ],
        env=os.environ | env,
        check=True,
        timeout=120,
    )


def test_nan_draft_logits_resample_from_nonzero_target_token():
    run_isolated(_check_rejection_sampler, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1")


def _check_rejection_sampler():
    import torch

    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    # Span both 8,192-wide statistics tiles. A NaN tail shares a tile with
    # masked lanes, so the reduction must carry the NaN past the padding.
    vocab_size, target_token = 9001, 9000
    target = torch.full((2, vocab_size), float("-inf"))
    target[:, target_token] = 50
    for invalid in ("nan", "-inf", "tail"):
        draft = DraftLogitsCache(
            1, 1, vocab_size, dtype=torch.float32, fill=float("-inf"), device="cpu"
        )
        if invalid == "tail":
            draft.values[..., 0] = 0
            draft.values[..., 8192:] = float("nan")
        else:
            draft.values.fill_(float(invalid))
        for block in (False, True):
            sampled, count = rejection_sample(
                target_logits=target,
                draft_logits_cache=draft,
                draft_sampled=torch.tensor([1, 0], dtype=torch.int64),
                cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
                pos=torch.tensor([4, 5], dtype=torch.int64),
                idx_mapping=torch.tensor([0], dtype=torch.int32),
                expanded_idx_mapping=torch.tensor([0, 0], dtype=torch.int32),
                expanded_local_pos=torch.tensor([0, 1], dtype=torch.int32),
                temperature=torch.tensor([0.6]),
                seed=torch.tensor([678], dtype=torch.int64),
                num_speculative_steps=1,
                use_block_verification=block,
            )
            assert (count.item(), sampled[0, 0].item()) == (1, target_token), (
                invalid, block, count, sampled
            )


@pytest.mark.parametrize(
    "capability, reachable, decode, prefill, probes",
    [
        (90, False, True, False, 0),
        (120, False, True, False, 0),
        (121, False, True, False, 0),
        (100, False, False, False, 2),
        (100, True, True, True, 2),
        (89, True, False, False, 0),
    ],
)
def test_trtllm_artifactory_probe_matches_backend(
    monkeypatch, capability, reachable, decode, prefill, probes
):
    from vllm.utils import flashinfer

    monkeypatch.setattr(flashinfer.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        flashinfer.current_platform, "is_device_capability", lambda cap: cap == capability
    )
    monkeypatch.setattr(
        flashinfer.current_platform, "is_device_capability_family",
        lambda cap: cap // 10 == capability // 10,
    )
    supports = flashinfer.supports_trtllm_attention
    supports.cache_clear()
    try:
        with patch.object(flashinfer, "has_nvidia_artifactory", return_value=reachable) as probe:
            assert supports(is_prefill=False) is decode
            assert supports(is_prefill=True) is prefill
            assert probe.call_count == probes
    finally:
        supports.cache_clear()


@pytest.mark.parametrize(
    "max_model_len, spread, draft_width",
    [(262144, True, 16), (16, False, 16), (262144, True, 15), (262144, True, None)],
)
def test_mixed_warmup_respects_draft_pass_budget(
    monkeypatch, max_model_len, spread, draft_width
):
    import torch

    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.worker.gpu.warmup import run_mixed_prefill_decode_warmup

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    layer = FullAttentionManager.layer_config(
        AttentionSpec(block_size=64, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    )
    group = KVCacheGroup.from_layers({"layer": layer})
    runner = SimpleNamespace(
        is_pooling_model=False,
        max_num_reqs=171,
        max_num_tokens=2048,
        decode_query_len=16,
        speculative_config=SimpleNamespace(
            max_num_new_slots_for_drafting=0,
            speculator_config=SimpleNamespace(
                max_num_draft_seqs=lambda tokens: tokens // draft_width if draft_width else None
            ),
        ),
        kv_cache_config=KVCacheConfig(
            num_blocks=4096, kv_cache_tensors=[], kv_cache_groups=[group]
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=16,
            num_scheduled_spec_tokens=15,
            parallel_config=SimpleNamespace(max_dcp_size=1),
        ),
        max_model_len=max_model_len,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64),
        model_state=SimpleNamespace(),
        adaptive_verification=None,
        rejection_sampler=None,
        kv_connector=SimpleNamespace(set_disabled=lambda _: None),
        block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
    )
    outputs = []
    assert run_mixed_prefill_decode_warmup(
        runner, outputs.append, lambda _: None, runner.max_num_tokens, spread_prefills=spread
    )
    mixed = outputs[-2]
    assert len(mixed.num_scheduled_tokens) == 2048 // (draft_width or runner.decode_query_len)


@pytest.mark.parametrize("hnd", [False, True])
def test_nvfp4_views_reuse_metadata_across_layer_offsets(hnd):
    import torch

    from vllm.v1.attention.backends.flashinfer import _nvfp4_kv_views
    from vllm.v1.kv_cache_interface import _component_layout

    heads, states, head_dim = 2, 8, 128
    # Two nonadjacent layer pages per block. The second layer uses fewer blocks.
    storage = torch.zeros((3, 2, heads * states * (head_dim + head_dim // 8)), dtype=torch.uint8)
    _component_layout.cache_clear()
    for layer, blocks in enumerate((3, 2)):
        raw = storage[:blocks, layer]
        if hnd:
            page = raw.view(blocks, heads, states, -1)
        else:
            page = raw.view(blocks, states, heads, -1).transpose(1, 2)
        data, scales, layout = _nvfp4_kv_views(page, heads, head_dim)
        assert layout == ("HND" if hnd else "NHD")
        offset = 0
        for marker, view in enumerate((data[0], scales[0], data[1], scales[1]), 1):
            view = view.view(torch.uint8)
            assert view.shape[:3] == ((blocks, heads, states) if hnd else (blocks, states, heads))
            size = view[0].numel()
            assert view.stride(0) == raw.stride(0)
            view.fill_(marker)
            assert raw[:, offset : offset + size].eq(marker).all()
            offset += size
    assert _component_layout.cache_info().misses == 1
    assert _component_layout.cache_info().hits == 1
    assert storage[2, 1].eq(0).all()


def test_breakable_decode_dispatches_sm120_and_all_down_projection_fusions(tmp_path):
    model_dir = os.environ.get("MODEL_DIR")
    if not model_dir:
        pytest.skip("set MODEL_DIR to the target checkpoint")
    # Load the image's real CUDA extension with the toolkit's driver stub.
    # This allows checking its registered ops with no GPU driver in the container.
    (tmp_path / "libcuda.so.1").symlink_to("/usr/local/cuda/lib64/stubs/libcuda.so")
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    run_isolated(
        _check_target_fusions,
        CUDA_VISIBLE_DEVICES="",
        LD_LIBRARY_PATH=f"{tmp_path}:{ld_path}" if ld_path else str(tmp_path),
    )


def _check_target_fusions():
    import torch

    import vllm._C  # Registers the CUDA op without launching it.
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.config.compilation import CompilationMode
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig
    from vllm.platforms import PlatformEnum, current_platform
    from vllm.platforms.interface import DeviceCapability

    model_dir = Path(os.environ["MODEL_DIR"])
    checkpoint = json.loads((model_dir / "config.json").read_text())
    text = SimpleNamespace(**checkpoint["text_config"])
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=checkpoint["architectures"],
            hf_text_config=text,
            hf_config=SimpleNamespace(text_config=text),
            dtype=torch.bfloat16,
            quantization_config=None,
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE, custom_ops=["all"]
        ),
        kernel_config=KernelConfig(linear_backend="auto"),
        quant_config=ModelOptMixedPrecisionConfig.from_config(checkpoint["quantization_config"]),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        lora_config=None,
    )
    config._uses_breakable_cudagraph_by_default = (
        lambda: VllmConfig._uses_breakable_cudagraph_by_default(config)
    )
    os.environ.pop("VLLM_USE_BREAKABLE_CUDAGRAPH", None)
    current_platform._enum = PlatformEnum.CUDA
    with patch.object(
        type(current_platform), "get_device_capability", return_value=DeviceCapability(12, 0)
    ):
        _check_sm120_decoder(config, text)


def _check_sm120_decoder(config, text):
    import torch

    # Import the model after setting the platform so vLLM registers its CUDA producer.
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
    from vllm.model_executor.model_loader.utils import configure_quant_config
    from vllm.models.muse_glimmer.common import model

    assert VllmConfig._maybe_enable_breakable_cudagraph(config)
    assert config.compilation_config.use_breakable_cudagraph
    assert config.compilation_config.mode == CompilationMode.NONE
    assert model._muse_sm120_fusions._load_lib() is not None
    assert torch._C._dispatch_has_kernel_for_dispatch_key(
        "_C::silu_and_mul_nvfp4_quant", "CUDA"
    )
    configure_quant_config(config.quant_config, model.MuseGlimmerForCausalLM)
    assert model._can_pack_output_gate(config, "model")

    # Run the real decoder/MLP dispatch with meta weights and CPU tensors.
    # Stub only the kernel executions, retaining the actual checkpoint formats,
    # backend selection and prequantized-activation contract.
    rows = 16
    hidden = torch.zeros((rows, text.hidden_size), dtype=torch.bfloat16)
    projected = torch.zeros((rows, 2 * text.intermediate_size), dtype=torch.bfloat16)
    positions = torch.arange(rows)
    scale = torch.ones((), dtype=torch.float32)
    ops = torch.ops.vllm
    with (
        set_current_vllm_config(config),
        patch.object(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)),
        patch.object(model._muse_sm120_fusions, "sm120_fusions_available", return_value=True),
        patch.object(model, "MuseGlimmerAttention", return_value=torch.nn.Identity()),
        patch.object(torch.ops._C, "silu_and_mul_nvfp4_quant") as silu_quant,
        patch.object(
            ops, "muse_sandwich_gemma_rmsnorm_fp4",
            wraps=model._muse_sm120_fusions.muse_sandwich_gemma_rmsnorm_fp4_fake,
        ) as sandwich_quant,
        patch.object(ops, "muse_sandwich_gemma_rmsnorm", return_value=(hidden, hidden)),
    ):
        torch.set_default_dtype(torch.bfloat16)
        for idx in range(text.num_hidden_layers):
            with torch.device("meta"):
                layer = model.MuseGlimmerDecoderLayer(
                    text, quant_config=config.quant_config, prefix=f"model.layers.{idx}"
                )
            layer.mlp.gate_up_proj.input_global_scale_inv = scale
            layer.mlp.down_proj.input_global_scale_inv = scale
            with (
                patch.object(layer.self_attn, "forward", return_value=hidden),
                patch.object(layer.post_feedforward_layernorm, "forward", return_value=hidden),
                patch.object(layer.mlp.gate_up_proj, "forward", return_value=(projected, None)) as gate,
                patch.object(layer.mlp.down_proj, "forward", return_value=(hidden, None)) as down,
            ):
                layer(
                    positions,
                    hidden,
                    None,
                    normalized_input=hidden,
                    next_input_norm=(
                        layer.input_layernorm if idx + 1 < text.num_hidden_layers else None
                    ),
                )
            for projection in (gate, down):
                (activation,) = projection.call_args.args
                assert isinstance(activation, QuantizedActivation)
                assert activation.quant_key == kNvfp4Dynamic
        assert sandwich_quant.call_count == silu_quant.call_count == text.num_hidden_layers == 52


@pytest.mark.parametrize("fused_swa", [False, True])
def test_attention_releases_packed_qkv_before_output_projection(monkeypatch, fused_swa):
    import torch

    from vllm.models.muse_glimmer.common import model

    positions = torch.arange(16)
    q = torch.zeros((16, 128), dtype=torch.bfloat16)
    packed_ref = None

    def project_qkv(_):
        nonlocal packed_ref
        packed = torch.zeros((16, 4 * 128), dtype=torch.bfloat16)
        packed_ref = weakref.ref(packed)
        return packed, None

    def insert(packed, pos, *_):
        assert packed is packed_ref()
        assert pos is positions
        return q

    def attend(query, key, value):
        assert query is q
        if fused_swa:
            assert key is value is None
        else:
            assert key.shape == value.shape == q.shape
        return q

    def apply_gate(x, gate):
        assert gate.data_ptr() == packed_ref()[:, 3 * 128 :].data_ptr()
        return x

    def project_output(x):
        assert packed_ref() is None
        return x, None

    attend.layer_name = "layer"
    attn = SimpleNamespace(
        qkv_proj=project_qkv,
        output_gate_proj=None,
        q_size=128,
        kv_size=128,
        num_heads=1,
        num_kv_heads=1,
        _fuse_swa_qknorm_rope_kv=fused_swa,
        _use_sm120_qk=False,
        use_fused_qk=True,
        qk_norm=SimpleNamespace(variance_epsilon=1e-5),
        rotary_emb=SimpleNamespace(cos_sin_cache=q),
        attn=attend,
        o_proj=project_output,
        scale_query_by=1.0,
    )
    monkeypatch.setattr(torch.ops.vllm, "muse_qknorm_rope_kv_insert", insert)
    monkeypatch.setattr(model, "fused_weightless_qk_norm_rope", lambda *_: (q, q))
    monkeypatch.setattr(model, "apply_packed_gate", apply_gate)
    assert model.MuseGlimmerAttention.forward(attn, positions, q) is q


def test_mlp_releases_gate_up_before_down_projection(monkeypatch):
    import torch

    from vllm.models.muse_glimmer.common import model

    hidden = torch.zeros((4, 8))
    gate_ref = None

    def project_up(x):
        nonlocal gate_ref
        gate_up = torch.cat((x, x), dim=-1)
        gate_ref = weakref.ref(gate_up)
        return gate_up, None

    def quantize(_, gate_up, __):
        assert gate_up is gate_ref()
        return hidden

    def project_down(quant):
        assert gate_ref() is None
        return quant, None

    mlp = SimpleNamespace(gate_up_proj=project_up, down_proj=project_down, act_fn=None)
    monkeypatch.setattr(model, "maybe_fused_act_quant", quantize)
    assert model.MuseGlimmerMLP.forward(mlp, hidden) is hidden


def test_decoder_releases_locally_normalized_input_after_attention():
    import torch

    from vllm.models.muse_glimmer.common import model

    hidden = torch.zeros((4, 8))
    norm_ref = None

    def normalize(x):
        nonlocal norm_ref
        normalized = x.clone()
        norm_ref = weakref.ref(normalized)
        return normalized

    def attend(*, hidden_states, positions):
        assert hidden_states is norm_ref()
        return hidden

    def mlp(x):
        assert norm_ref() is None
        return x

    mlp.gate_up_proj = None
    decoder = SimpleNamespace(
        input_layernorm=normalize,
        self_attn=attend,
        post_attention_layernorm=torch.nn.Identity(),
        pre_feedforward_layernorm=torch.nn.Identity(),
        post_feedforward_layernorm=torch.nn.Identity(),
        mlp=mlp,
        _use_sm120_sandwich=False,
    )
    out, _ = model.MuseGlimmerDecoderLayer.forward(decoder, torch.arange(4), hidden, None)
    torch.testing.assert_close(out, hidden)


def test_sm120_fallback_kernels_disable_pdl(monkeypatch):
    import torch
    import triton

    from vllm.models.muse_glimmer.common import kernels

    monkeypatch.setattr(kernels, "triton", triton)
    monkeypatch.setattr(kernels.current_platform, "is_device_capability_family", lambda c: c == 120)
    monkeypatch.setattr(kernels.current_platform, "is_arch_support_pdl", lambda: True)
    qk_launch, sandwich_launch = Mock(), Mock()
    monkeypatch.setattr(kernels, "_weightless_qk_norm_rope_kernel", {(1, 2): qk_launch})
    monkeypatch.setattr(kernels, "_sandwich_norm_kernel", {(1,): sandwich_launch})
    x = torch.zeros((1, 128), dtype=torch.bfloat16)
    kernels.fused_weightless_qk_norm_rope(x, torch.zeros(1, dtype=torch.int64), None, 1, 1, 1e-5, 1.0)
    kernels.fused_sandwich_norm(x, x, x[0], x[0], 1e-5, 1e-5)
    assert qk_launch.call_args.kwargs["launch_pdl"] is False
    assert sandwich_launch.call_args.kwargs["launch_pdl"] is False


def test_packed_gate_and_softcap_kernels_mutate_in_place():
    run_isolated(_check_inplace_decode_kernels, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1")


def _check_inplace_decode_kernels():
    import numpy as np
    import torch
    import triton.language as tl
    from triton.runtime import interpreter

    from vllm.models.muse_glimmer.common import kernels

    # Triton's CPU interpreter does not execute CUDA libdevice externs.
    def host_math(op):
        def apply(value):
            data = op(value.handle.data)
            return tl.tensor(interpreter.TensorHandle(data, value.handle.dtype), value.type)
        return apply

    original_convert = interpreter._convert_float

    def convert(data, source, dest, rounding_mode):
        # The interpreter's generic BF16 conversion loses mantissa carries.
        if (source, dest) == (tl.float32, tl.bfloat16):
            return torch.from_numpy(data.copy()).to(torch.bfloat16).view(torch.uint16).numpy()
        if (source, dest) == (tl.bfloat16, tl.float32):
            return torch.from_numpy(data.view(np.uint16).copy()).view(torch.bfloat16).float().numpy()
        return original_convert(data, source, dest, rounding_mode)

    class InterpretedTensor(torch.Tensor):
        # Select the Triton wrappers while the interpreter runs on CPU storage.
        @property
        def is_cuda(self):
            return True

    # Cover all finite BF16 gate inputs and the masked tail of a tile.
    values = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    values = values[torch.isfinite(values)]
    width = 1031
    rows = (values.numel() + width - 1) // width
    packed = torch.zeros((rows, 3 * width), dtype=torch.bfloat16)
    gate = packed[:, 2 * width :]
    gate.copy_(torch.nn.functional.pad(values, (0, rows * width - values.numel())).view_as(gate))
    out = torch.randn(gate.shape, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7))
    expected = torch.sigmoid(gate) * out
    interpreted_out = out.as_subclass(InterpretedTensor)
    with (
        patch.object(kernels.tldevice, "exp", host_math(np.exp)),
        patch.object(interpreter, "_convert_float", convert),
        np.errstate(over="ignore"),
    ):
        assert kernels.apply_packed_gate(interpreted_out, gate) is interpreted_out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    raw = torch.arange(2110, dtype=torch.float32).view(2, 1055).div_(128).sub_(8).to(torch.bfloat16)
    logits = raw[:, :1027]
    padding = raw[:, 1027:].clone()
    scale, cap = 2.77, 30.0
    expected = ((logits.float() * (scale / cap)).tanh() * cap).to(logits.dtype)
    interpreted_logits = logits.as_subclass(InterpretedTensor)
    with (
        patch.object(kernels.tldevice, "tanh", host_math(np.tanh)),
        patch.object(interpreter, "_convert_float", convert),
    ):
        assert kernels.scale_and_soft_cap(interpreted_logits, scale, cap) is interpreted_logits
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    assert torch.equal(raw[:, 1027:], padding)

    expected = logits * scale
    assert kernels.scale_and_soft_cap(logits, scale, None) is logits
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
