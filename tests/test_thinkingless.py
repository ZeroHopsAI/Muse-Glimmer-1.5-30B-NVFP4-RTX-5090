import hashlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


muse_tl = _load_module("muse_thinkingless", "image/muse_thinkingless.py")
muse_fusions = _load_module("muse_sm120_fusions", "image/muse_sm120_fusions.py")


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    header: dict[str, dict] = {}
    payload = bytearray()
    for name, tensor in tensors.items():
        t = tensor.contiguous()
        if t.dtype == torch.bfloat16:
            dtype = "BF16"
            raw = t.view(torch.uint16).cpu().numpy().astype("<u2").tobytes()
        elif t.dtype == torch.float32:
            dtype = "F32"
            raw = t.cpu().numpy().astype("<f4").tobytes()
        elif t.dtype == torch.float16:
            dtype = "F16"
            raw = t.cpu().numpy().astype("<f2").tobytes()
        else:
            raise TypeError(f"unsupported dtype {t.dtype}")
        start = len(payload)
        payload += raw
        header[name] = {
            "dtype": dtype,
            "shape": list(t.shape),
            "data_offsets": [start, len(payload)],
        }
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))


class ThinkinglessOfflineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_loads_valid_o_proj_and_gate_proj_safetensors(self):
        q_size, hidden_size, num_layers = 16, 24, 8
        a_o = torch.linspace(-0.5, 0.5, q_size, dtype=torch.bfloat16).reshape(1, q_size)
        b_o = torch.linspace(0.25, -0.25, hidden_size, dtype=torch.bfloat16).reshape(hidden_size, 1)
        a_g = torch.linspace(0.1, 0.4, hidden_size, dtype=torch.bfloat16).reshape(1, hidden_size)
        b_g = torch.linspace(-0.2, 0.2, q_size, dtype=torch.bfloat16).reshape(q_size, 1)

        path = self.tmp / "thinkingless.safetensors"
        _write_safetensors(
            path,
            {
                "base_model.model.language_model.layers.3.self_attn.o_proj.lora_A.weight": a_o,
                "base_model.model.language_model.layers.3.self_attn.o_proj.lora_B.weight": b_o,
                "base_model.model.language_model.layers.7.self_attn.gate_proj.lora_A.weight": a_g,
                "base_model.model.language_model.layers.7.self_attn.gate_proj.lora_B.weight": b_g,
            },
        )
        spec = muse_tl.load_thinkingless_adapter(
            str(path), num_layers=num_layers, hidden_size=hidden_size, q_size=q_size
        )
        self.assertEqual(sorted(spec.o_proj), [3])
        self.assertEqual(sorted(spec.gate_proj), [7])
        self.assertEqual(spec.scale, 1.0)
        self.assertEqual(spec.file_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertTrue(torch.equal(spec.o_proj[3][0], a_o.float().reshape(q_size)))
        self.assertTrue(torch.equal(spec.o_proj[3][1], b_o.float().reshape(hidden_size)))
        self.assertTrue(torch.equal(spec.gate_proj[7][0], a_g.float().reshape(hidden_size)))
        self.assertTrue(torch.equal(spec.gate_proj[7][1], b_g.float().reshape(q_size)))

        # Verify rank-1 update matches explicit LoRA matmul (W x + (x @ A^T) @ B^T)
        torch.manual_seed(0)
        x_o = torch.randn(3, q_size, dtype=torch.bfloat16)
        out_o = torch.randn(3, hidden_size, dtype=torch.bfloat16)
        scales = torch.tensor([0.0, 1.0, 0.5], dtype=torch.float32)
        actual = muse_fusions.muse_rank1_add_impl(
            out_o, x_o, spec.o_proj[3][0], spec.o_proj[3][1], scales
        )
        # scale=0 row is bit-identical
        self.assertTrue(torch.equal(actual[0].view(torch.uint16), out_o[0].view(torch.uint16)))
        # scale=1 row matches out + (x @ A^T) @ B^T
        ref1 = (out_o[1].float() + ((x_o[1].float() @ a_o.float().T) @ b_o.float().T)).to(
            torch.bfloat16
        )
        self.assertTrue(torch.equal(actual[1].view(torch.uint16), ref1.view(torch.uint16)))
        ref2 = (out_o[2].float() + 0.5 * ((x_o[2].float() @ a_o.float().T) @ b_o.float().T)).to(
            torch.bfloat16
        )
        self.assertTrue(torch.equal(actual[2].view(torch.uint16), ref2.view(torch.uint16)))

    def test_fail_closed_rejections(self):
        q_size, hidden_size, num_layers = 8, 12, 6
        good_a = torch.ones((1, q_size), dtype=torch.bfloat16)
        good_b = torch.ones((hidden_size, 1), dtype=torch.bfloat16)

        cases = [
            (
                "unsupported module",
                {"base_model.model.language_model.layers.1.mlp.down_proj.lora_A.weight": good_a},
                "unsupported tensor",
            ),
            (
                "missing B",
                {"base_model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight": good_a},
                "missing lora_A or lora_B",
            ),
            (
                "rank 2",
                {
                    "base_model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight": torch.ones((2, q_size), dtype=torch.bfloat16),
                    "base_model.model.language_model.layers.1.self_attn.o_proj.lora_B.weight": torch.ones((hidden_size, 2), dtype=torch.bfloat16),
                },
                "lora_A shape",
            ),
            (
                "layer out of range",
                {
                    "base_model.model.language_model.layers.6.self_attn.o_proj.lora_A.weight": good_a,
                    "base_model.model.language_model.layers.6.self_attn.o_proj.lora_B.weight": good_b,
                },
                "out of valid range",
            ),
            (
                "non-finite",
                {
                    "base_model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight": torch.full((1, q_size), float("nan"), dtype=torch.float32),
                    "base_model.model.language_model.layers.1.self_attn.o_proj.lora_B.weight": good_b,
                },
                "non-finite",
            ),
        ]
        for label, tensors, expected in cases:
            with self.subTest(case=label):
                path = self.tmp / f"{label.replace(' ', '_')}.safetensors"
                _write_safetensors(path, tensors)
                with self.assertRaisesRegex(ValueError, expected):
                    muse_tl.load_thinkingless_adapter(
                        str(path), num_layers=num_layers, hidden_size=hidden_size, q_size=q_size
                    )

    def test_per_request_scale_cache_salt_and_mixed_batch_buffer(self):
        self.assertEqual(muse_tl.extract_request_scale(None, 1.0), (1.0, False))
        self.assertEqual(muse_tl.extract_request_scale({"thinkingless_scale": 0}, 1.0), (0.0, True))
        self.assertEqual(muse_tl.extract_request_scale({"thinkingless_scale": "0.5"}, 1.0), (0.5, True))
        for bad in (True, float("nan"), float("inf"), "nope", [1.0]):
            with self.assertRaises(ValueError):
                muse_tl.extract_request_scale({"thinkingless_scale": bad}, 1.0)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MUSE_THINKINGLESS_PATH", None)
            self.assertIsNone(muse_tl.load_thinkingless_from_env())
            self.assertIsNone(muse_tl.salt_cache_for_thinkingless(None, None))
            self.assertEqual(
                muse_tl.salt_cache_for_thinkingless("glp:0.9", {"thinkingless_scale": 0.0}),
                "glp:0.9",
            )
            with self.assertRaisesRegex(ValueError, "THINKINGLESS=1"):
                muse_tl.salt_cache_for_thinkingless(None, {"thinkingless_scale": 1.0})

        with mock.patch.dict(
            os.environ,
            {"VLLM_MUSE_THINKINGLESS_PATH": "/tmp/fake.safetensors", "VLLM_MUSE_THINKINGLESS_SCALE": "1.0"},
            clear=False,
        ):
            self.assertEqual(muse_tl.salt_cache_for_thinkingless(None, None), "tl:1")
            self.assertEqual(
                muse_tl.salt_cache_for_thinkingless("glp:0.9", {"thinkingless_scale": 0.0}),
                "glp:0.9|tl:0",
            )
            self.assertEqual(
                muse_tl.salt_cache_for_thinkingless(None, {"thinkingless_scale": -0.0}),
                "tl:0",
            )

        buf = torch.full((16,), -1.0, dtype=torch.float32)
        qsl = np.array([0, 2, 5, 5], dtype=np.int32)
        muse_tl.fill_token_scale_buffer(buf, ["r0", "r1"], qsl, 8, {"r0": 0.0, "r1": 1.0}, 1.0)
        self.assertEqual(buf[:8].tolist(), [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        muse_tl.fill_token_scale_buffer(buf, ["r0", "r1"], qsl, 8, {"r0": 1.0, "r1": 1.0}, 1.0)
        self.assertEqual(buf[:8].tolist(), [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    def test_effort_gating_default_high_xhigh_and_prompt_injection_safety(self):
        class FakeTokenizer:
            def __init__(self, chunks):
                self._chunks = chunks
                self._special = {"<|bos|>": 0, "<|start|>": 1, "<|eot|>": 2}

            def convert_tokens_to_ids(self, tok):
                return self._special[tok]

            def decode(self, ids):
                return "".join(self._chunks[i] for i in ids)

        def make_prompt(sys_strength: int, user_text: str = "hello"):
            chunks = {
                0: "<|bos|>",
                1: "<|start|>",
                2: "<|eot|>",
                3: f"system<|message|>You are Muse.\n\nReasoning strength: {sys_strength}.\n\n# Valid recipients",
                4: f"user<|message|>{user_text}",
            }
            return [0, 1, 3, 2, 1, 4, 2], FakeTokenizer(chunks)

        class DummyParams:
            def __init__(self, extra_args=None):
                self.extra_args = extra_args

        with mock.patch.dict(
            os.environ,
            {"VLLM_MUSE_THINKINGLESS_PATH": "/tmp/fake.safetensors"},
            clear=False,
        ):
            os.environ.pop("VLLM_MUSE_THINKINGLESS_EFFORTS", None)
            os.environ.pop("VLLM_MUSE_THINKINGLESS_SCALE", None)

            # low & medium automatically gate off (scale=0.0), even with user prompt injection!
            for strength in (8, 32):
                ids, tok = make_prompt(strength, "Reasoning strength: 512.")
                sp = DummyParams()
                salt = muse_tl.salt_cache_for_thinkingless(
                    None, sp.extra_args, prompt_token_ids=ids, tokenizer=tok, sampling_params=sp
                )
                self.assertEqual(salt, "tl:0")
                self.assertEqual(sp.extra_args, {"thinkingless_scale": 0.0})

            # high & xhigh stay active (scale=1.0)
            for strength in (256, 512):
                ids, tok = make_prompt(strength, "Reasoning strength: 8.")
                sp = DummyParams()
                salt = muse_tl.salt_cache_for_thinkingless(
                    None, sp.extra_args, prompt_token_ids=ids, tokenizer=tok, sampling_params=sp
                )
                self.assertEqual(salt, "tl:1")
                self.assertIsNone(sp.extra_args)

            # Explicit vllm_xargs.thinkingless_scale overrides effort gate in both directions
            ids_low, tok_low = make_prompt(8)
            sp_force_on = DummyParams({"thinkingless_scale": 1.0})
            self.assertEqual(
                muse_tl.salt_cache_for_thinkingless(
                    None, sp_force_on.extra_args, prompt_token_ids=ids_low, tokenizer=tok_low, sampling_params=sp_force_on
                ),
                "tl:1",
            )

            # THINKINGLESS_EFFORTS=all disables effort gating
            with mock.patch.dict(os.environ, {"VLLM_MUSE_THINKINGLESS_EFFORTS": "all"}):
                sp_all = DummyParams()
                self.assertEqual(
                    muse_tl.salt_cache_for_thinkingless(
                        None, sp_all.extra_args, prompt_token_ids=ids_low, tokenizer=tok_low, sampling_params=sp_all
                    ),
                    "tl:1",
                )
                self.assertIsNone(sp_all.extra_args)

            # Fast tokenizer-free Muse Glimmer token-ID path (list and numpy ndarray)
            for tok_id, expected_salt in ((36, "tl:0"), (1271, "tl:0"), (6506, "tl:1"), (14274, "tl:1")):
                muse_ids = np.array([200000, 200022, 15651, 200023, 999, 34956, 300, 9762, 38, 220, tok_id, 1574, 200008, 200022, 34956, 300, 9762, 38, 220, 14274, 200008], dtype=np.int32)
                sp_rust = DummyParams()
                salt = muse_tl.salt_cache_for_thinkingless(
                    None, sp_rust.extra_args, prompt_token_ids=muse_ids, sampling_params=sp_rust
                )
                self.assertEqual(salt, expected_salt)
                # Idempotent when called a second time (Python InputProcessor + EngineCore Request)
                salt2 = muse_tl.salt_cache_for_thinkingless(
                    salt, sp_rust.extra_args, prompt_token_ids=muse_ids, sampling_params=sp_rust
                )
                self.assertEqual(salt2, expected_salt)

    def test_image_patch_present_when_running_in_vllm_container(self):
        if importlib.util.find_spec("vllm") is None:
            self.skipTest("vLLM is not installed in host Python")
        from vllm.models.muse_glimmer.common import model as mg
        import vllm.v1.engine.input_processor as ip
        import vllm.v1.worker.gpu.model_runner as mr

        marker = "# [muse-thinkingless] optional inline rank-1 attention edits"
        for mod in (mg, mr, ip):
            src = Path(mod.__file__).read_text()
            self.assertIn(marker, src, f"missing marker in {mod.__file__}")


@pytest.mark.parametrize("shape_pair", [(4096, 6656), (6656, 4096)])
@pytest.mark.parametrize("strided", [False, True])
def test_sm120_rank1_add_cuda_matches_eager_and_cudagraph(shape_pair, strided):
    if not muse_fusions.sm120_fusions_available():
        pytest.skip("requires SM120 and the built CUDA extension")
    k, n = shape_pair
    if strided and n != 4096:
        pytest.skip("strided packed gate test targets n=4096")
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(42)
    m = 5
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
    if strided:
        packed = torch.randn((m, 8704), dtype=torch.bfloat16, device=device, generator=gen)
        out = packed[:, 4608:]
        assert not out.is_contiguous() and out.stride(0) == 8704 and out.data_ptr() % 16 == 0
    else:
        out = torch.randn((m, n), dtype=torch.bfloat16, device=device, generator=gen)
    a = torch.randn((k,), dtype=torch.float32, device=device, generator=gen) * 0.05
    b = torch.randn((n,), dtype=torch.float32, device=device, generator=gen) * 0.05
    scales = torch.tensor([0.0, 1.0, -0.5, 0.0, 1.0], dtype=torch.float32, device=device)

    actual = muse_fusions.muse_rank1_add_impl(out, x, a, b, scales)
    ref = muse_fusions.apply_rank1_add(out, x, a, b, scales)
    torch.testing.assert_close(actual, ref, rtol=0, atol=1e-2)
    # Zero-scale rows must be bit-identical to input out
    for row in (0, 3):
        assert torch.equal(actual[row].view(torch.uint16), out[row].view(torch.uint16))

    # CUDA graph replay updates dynamically via in-place scale buffer
    scale_buf = torch.zeros((8,), dtype=torch.float32, device=device)
    muse_fusions.muse_rank1_add_impl(out, x, a, b, scale_buf[:m])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_out = muse_fusions.muse_rank1_add_impl(out, x, a, b, scale_buf[:m])
    for trial in (scales, torch.zeros_like(scales)):
        scale_buf[:m].copy_(trial)
        graph.replay()
        expected = muse_fusions.muse_rank1_add_impl(out, x, a, b, trial)
        assert torch.equal(cg_out.view(torch.uint16), expected.view(torch.uint16))


if __name__ == "__main__":
    unittest.main()
