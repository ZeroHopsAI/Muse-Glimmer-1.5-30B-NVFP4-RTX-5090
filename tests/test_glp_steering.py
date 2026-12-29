import hashlib
import importlib.util
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_muse_glp():
    spec = importlib.util.spec_from_file_location("muse_glp", ROOT / "image/muse_glp.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


muse_glp = _load_muse_glp()


def _pack_gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _write_gguf(path: Path, meta: dict, tensors: list[tuple[str, np.ndarray]]) -> None:
    """Write a minimal GGUF v3 file with F32 tensors."""
    align = int(meta.get("general.alignment", 32))
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(meta))

    for key, val in meta.items():
        out += _pack_gguf_string(key)
        if isinstance(val, bool):
            out += struct.pack("<IB", 7, int(val))
        elif isinstance(val, int):
            out += struct.pack("<II", 4, val)
        elif isinstance(val, float):
            out += struct.pack("<If", 6, val)
        elif isinstance(val, str):
            out += struct.pack("<I", 8) + _pack_gguf_string(val)
        else:
            raise TypeError(f"unsupported test metadata type: {type(val)}")

    payload = bytearray()
    offsets = []
    for _, arr in tensors:
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        pad = (-len(payload)) % align
        if pad:
            payload += b"\x00" * pad
        offsets.append(len(payload))
        payload += arr_f32.tobytes()

    for (name, arr), offset in zip(tensors, offsets, strict=True):
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        out += _pack_gguf_string(name)
        out += struct.pack("<I", arr_f32.ndim)
        for dim in arr_f32.shape:
            out += struct.pack("<Q", dim)
        out += struct.pack("<IQ", 0, offset)

    pad = (-len(out)) % align
    if pad:
        out += b"\x00" * pad
    out += payload
    path.write_bytes(bytes(out))


def _base_meta(layers: list[int], tensors: list[tuple[str, np.ndarray]], **overrides) -> dict:
    digest = hashlib.sha256()
    for _, arr in tensors:
        digest.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    meta = {
        "general.architecture": "controlvector",
        "glp.spec_version": 3,
        "glp.mode": "project",
        "glp.alpha_default": 0.9,
        "glp.rank": 1,
        "glp.orthonormal": True,
        "glp.hook_point": muse_glp.EXPECTED_HOOK,
        "glp.derived_at": muse_glp.EXPECTED_HOOK,
        "glp.base_model": muse_glp.EXPECTED_BASE_MODEL,
        "glp.base_revision": muse_glp.EXPECTED_BASE_REVISION,
        "glp.layer_ids_zero_based": ",".join(str(layer) for layer in layers),
        "glp.content_sha256": digest.hexdigest(),
    }
    meta.update(overrides)
    return meta


def _apply_projection(h: torch.Tensor, spec, layer_idx: int, token_alpha=None) -> torch.Tensor:
    dirs = spec.stack[layer_idx]
    h_fp32 = h.float()
    coeff = torch.matmul(h_fp32, dirs.transpose(0, 1))
    if token_alpha is None:
        alpha_col = torch.full((h.shape[0], 1), spec.alpha, dtype=torch.float32)
    else:
        alpha_col = torch.as_tensor(token_alpha, dtype=torch.float32).unsqueeze(-1)
    proj = torch.matmul((coeff * spec.dir_scales) * alpha_col, dirs)
    return (h_fp32 - proj).to(h.dtype)


class GLPSteeringTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _unit(self, width: int, idx: int) -> np.ndarray:
        vec = np.zeros(width, dtype=np.float32)
        vec[idx] = 1.0
        return vec

    def test_loads_valid_rank1_and_projects_accurately(self):
        width, num_layers = 16, 8
        d2 = np.arange(1, width + 1, dtype=np.float32)
        d2 /= np.linalg.norm(d2)
        d5 = self._unit(width, 3)
        tensors = [("direction.2", d2), ("direction.5", d5)]
        gguf = self.tmp / "valid.gguf"
        _write_gguf(gguf, _base_meta([2, 5], tensors), tensors)

        spec = muse_glp.load_glp_vector(str(gguf), num_layers=num_layers, hidden_size=width)
        self.assertEqual(spec.matched_layers, (2, 5))
        self.assertEqual(spec.rank, 1)
        self.assertAlmostEqual(spec.alpha, 0.9, places=5)
        self.assertEqual(tuple(spec.stack.shape), (num_layers, muse_glp.MAX_RANK, width))

        # Unsteered layer is an exact no-op
        h = torch.randn(4, width, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(_apply_projection(h, spec, 0), h))

        # alpha=1.0 on layer 5 removes component along basis vector 3 completely
        spec_a1 = muse_glp.load_glp_vector(
            str(gguf), num_layers=num_layers, hidden_size=width, alpha_override="1.0"
        )
        out = _apply_projection(h, spec_a1, 5)
        self.assertLess(out[:, 3].abs().max().item(), 1e-4)
        self.assertTrue(torch.equal(out[:, :3], h[:, :3]))

        # alpha=0.0 is bit-identical on BF16
        spec_a0 = muse_glp.load_glp_vector(
            str(gguf), num_layers=num_layers, hidden_size=width, alpha_override="0"
        )
        self.assertTrue(torch.equal(_apply_projection(h, spec_a0, 2), h))
        self.assertTrue(torch.equal(_apply_projection(h, spec_a0, 5), h))

    def test_loads_rank2_with_dir_scales_and_layer_filter(self):
        width, num_layers = 8, 6
        tensors = [
            ("direction.2", self._unit(width, 0)),
            ("direction.2.1", self._unit(width, 1)),
            ("direction.4", self._unit(width, 2)),
            ("direction.4.1", self._unit(width, 3)),
        ]
        meta = _base_meta([2, 4], tensors, **{"glp.rank": 2, "glp.dir_scales": "1.0,0.5"})
        gguf = self.tmp / "rank2.gguf"
        _write_gguf(gguf, meta, tensors)

        spec = muse_glp.load_glp_vector(
            str(gguf),
            num_layers=num_layers,
            hidden_size=width,
            alpha_override=1.0,
            layers_override="2-3",
        )
        self.assertEqual(spec.matched_layers, (2,))
        h = torch.ones(2, width, dtype=torch.bfloat16)
        out = _apply_projection(h, spec, 2)
        self.assertAlmostEqual(out[0, 0].item(), 0.0, places=3)
        self.assertAlmostEqual(out[0, 1].item(), 0.5, places=3)
        self.assertAlmostEqual(out[0, 2].item(), 1.0, places=3)
        # Layer 4 was filtered out
        self.assertTrue(torch.equal(_apply_projection(h, spec, 4), h))

    def test_fail_closed_rejections(self):
        width, num_layers = 8, 6
        tensors = [("direction.2", self._unit(width, 0))]

        cases = [
            ("additive mode", _base_meta([2], tensors, **{"glp.mode": "add"}), tensors, "glp.mode"),
            ("wrong hook", _base_meta([2], tensors, **{"glp.hook_point": "ffn_out_pre_residual"}), tensors, "glp.hook_point"),
            ("wrong base model", _base_meta([2], tensors, **{"glp.base_model": "other/model"}), tensors, "glp.base_model"),
            ("wrong revision", _base_meta([2], tensors, **{"glp.base_revision": "deadbeef"}), tensors, "glp.base_revision"),
            ("relu clamp", _base_meta([2], tensors, **{"glp.clamp": "relu"}), tensors, "glp.clamp"),
            ("v3 stream_convention", _base_meta([2], tensors, **{"glp.stream_convention": "single"}), tensors, "stream_convention"),
            ("layer_scales", _base_meta([2], tensors, **{"glp.layer_scales": "2:1.0"}), tensors, "layer_scales"),
            ("content_sha256 mismatch", _base_meta([2], tensors, **{"glp.content_sha256": "0" * 64}), tensors, "content_sha256"),
            ("layer list mismatch", _base_meta([2], tensors, **{"glp.layer_ids_zero_based": "2,3"}), tensors, "layer_ids_zero_based"),
            ("direction.0", _base_meta([0], [("direction.0", self._unit(width, 0))]), [("direction.0", self._unit(width, 0))], "out of valid range"),
            ("layer out of range", _base_meta([6], [("direction.6", self._unit(width, 0))]), [("direction.6", self._unit(width, 0))], "out of valid range"),
            ("wrong width", _base_meta([2], [("direction.2", self._unit(width + 2, 0))]), [("direction.2", self._unit(width + 2, 0))], "width"),
            ("non-finite", _base_meta([2], [("direction.2", np.full(width, np.nan, dtype=np.float32))]), [("direction.2", np.full(width, np.nan, dtype=np.float32))], "finite"),
        ]
        for label, meta, case_tensors, expected_msg in cases:
            with self.subTest(case=label):
                gguf = self.tmp / f"{label.replace(' ', '_')}.gguf"
                _write_gguf(gguf, meta, case_tensors)
                with self.assertRaisesRegex(ValueError, expected_msg):
                    muse_glp.load_glp_vector(str(gguf), num_layers=num_layers, hidden_size=width)

    def test_rejects_non_orthogonal_rank2(self):
        width, num_layers = 8, 6
        v = self._unit(width, 0)
        tensors = [("direction.2", v), ("direction.2.1", v)]
        gguf = self.tmp / "non_ortho.gguf"
        _write_gguf(gguf, _base_meta([2], tensors, **{"glp.rank": 2}), tensors)
        with self.assertRaisesRegex(ValueError, "not orthogonal"):
            muse_glp.load_glp_vector(str(gguf), num_layers=num_layers, hidden_size=width)

    def test_load_from_env_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MUSE_GLP_PATH", None)
            self.assertIsNone(muse_glp.load_glp_from_env())

    def test_per_request_alpha_cache_salt_and_mixed_batch_buffer(self):
        # extract_request_alpha checks
        self.assertEqual(muse_glp.extract_request_alpha(None, 0.9), (0.9, False))
        self.assertEqual(muse_glp.extract_request_alpha({"glp_alpha": 0}, 0.9), (0.0, True))
        self.assertEqual(muse_glp.extract_request_alpha({"steering_scale": "0.5"}, 0.0), (0.5, True))
        self.assertEqual(
            muse_glp.extract_request_alpha({"glp_alpha": 0.5, "steering_scale": 0.5}, 0.0),
            (0.5, True),
        )
        with self.assertRaises(ValueError):
            muse_glp.extract_request_alpha({"glp_alpha": 0.5, "steering_scale": 0.9}, 0.0)
        for bad in (True, float("nan"), float("inf"), "nope", [0.9]):
            with self.assertRaises(ValueError):
                muse_glp.extract_request_alpha({"glp_alpha": bad}, 0.0)

        # salt_cache_for_glp when server has GLP OFF
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VLLM_MUSE_GLP_PATH", None)
            self.assertIsNone(muse_glp.salt_cache_for_glp(None, None))
            self.assertEqual(muse_glp.salt_cache_for_glp("usr", {"glp_alpha": 0.0}), "usr")
            with self.assertRaisesRegex(ValueError, "GLP_STEERING=1"):
                muse_glp.salt_cache_for_glp(None, {"glp_alpha": 0.9})

        # salt_cache_for_glp when server has GLP ON
        with mock.patch.dict(
            os.environ,
            {"VLLM_MUSE_GLP_PATH": "/tmp/fake.gguf", "VLLM_MUSE_GLP_ALPHA": "0.0"},
            clear=False,
        ):
            self.assertEqual(muse_glp.salt_cache_for_glp(None, None), "glp:0")
            self.assertEqual(
                muse_glp.salt_cache_for_glp(None, {"glp_alpha": 0.9}), "glp:0.9"
            )
            self.assertEqual(
                muse_glp.salt_cache_for_glp("sess1", {"steering_scale": 0.9}),
                "sess1|glp:0.9",
            )
            self.assertEqual(
                muse_glp.salt_cache_for_glp(None, {"glp_alpha": -0.0}), "glp:0"
            )

        # fill_token_alpha_buffer on uniform and mixed concurrent batches
        buf = torch.full((16,), -1.0, dtype=torch.float32)
        qsl = np.array([0, 3, 5, 5], dtype=np.int32)
        muse_glp.fill_token_alpha_buffer(
            buf, ["r0", "r1"], qsl, 8, {"r0": 0.0, "r1": 0.9}, 0.0
        )
        expected = [0.0, 0.0, 0.0, 0.9, 0.9, 0.0, 0.0, 0.0]
        self.assertEqual([round(x, 3) for x in buf[:8].tolist()], expected)

        # Uniform fast path zeros padding tail
        muse_glp.fill_token_alpha_buffer(
            buf, ["r0", "r1"], qsl, 8, {"r0": 0.9, "r1": 0.9}, 0.0
        )
        self.assertEqual(
            [round(x, 3) for x in buf[:8].tolist()],
            [0.9, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0],
        )

        # Mixed-batch projection steers only the requested rows
        width, num_layers = 8, 6
        tensors = [("direction.2", self._unit(width, 1))]
        gguf = self.tmp / "mixed.gguf"
        _write_gguf(gguf, _base_meta([2], tensors), tensors)
        spec = muse_glp.load_glp_vector(str(gguf), num_layers=num_layers, hidden_size=width)
        h = torch.ones(4, width, dtype=torch.bfloat16) * 2.0
        out = _apply_projection(h, spec, 2, token_alpha=[0.0, 1.0, 0.5, 0.0])
        self.assertTrue(torch.equal(out[0], h[0]))
        self.assertAlmostEqual(out[1, 1].item(), 0.0, places=3)
        self.assertAlmostEqual(out[2, 1].item(), 1.0, places=3)
        self.assertTrue(torch.equal(out[3], h[3]))

    def test_image_patch_present_when_running_in_vllm_container(self):
        if importlib.util.find_spec("vllm") is None:
            self.skipTest("vLLM is not installed in host Python")
        from vllm.models.muse_glimmer.common import model as mg
        import vllm.v1.engine.input_processor as ip
        import vllm.v1.worker.gpu.model_runner as mr

        marker = "# [muse-glp] optional post-layer residual projection"
        for mod in (mg, mr, ip):
            src = Path(mod.__file__).read_text()
            self.assertIn(marker, src, f"missing marker in {mod.__file__}")
        self.assertIn("if self._glp_active:", Path(mg.__file__).read_text())
