import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


def _load_sm120_fusions():
    spec = importlib.util.spec_from_file_location(
        "muse_sm120_fusions", ROOT / "image/muse_sm120_fusions.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


muse_sm120_fusions = _load_sm120_fusions() if torch is not None else None


class SM120FusionsOfflineTests(unittest.TestCase):
    def test_patch_scripts_compile_cleanly(self):
        for rel in (
            "image/patch_muse_fusions.py",
            "image/patch_sm120_fusions.py",
            "image/muse_sm120_fusions.py",
        ):
            compile((ROOT / rel).read_text(), rel, "exec")

    def test_dockerfile_orders_glp_before_sm120_fusions(self):
        dockerfile = (ROOT / "image/Dockerfile").read_text()
        self.assertLess(
            dockerfile.index("patch_muse_fusions.py"),
            dockerfile.index("patch_muse_glp.py"),
        )
        self.assertLess(
            dockerfile.index("patch_muse_glp.py"),
            dockerfile.index("patch_sm120_fusions.py"),
        )
        self.assertNotIn(
            "--use_fast_math \\\n      /tmp/muse_sm120_fusions.cu", dockerfile
        )

    @unittest.skipIf(torch is None, "requires torch")
    def test_sandwich_rmsnorm_cpu_fallback_matches_reference(self):
        assert muse_sm120_fusions is not None
        torch.manual_seed(0)
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        res = torch.randn(4, 64, dtype=torch.bfloat16)
        w1 = torch.randn(64, dtype=torch.bfloat16)
        w2 = torch.randn(64, dtype=torch.bfloat16)
        eps1, eps2 = 1e-8, 1e-5

        out, res_out = muse_sm120_fusions.muse_sandwich_gemma_rmsnorm_impl(
            x, res, w1, w2, eps1, eps2
        )

        ref_h1 = (
            x.float()
            * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps1)
            * (w1.float() + 1.0)
        ).to(torch.bfloat16)
        ref_res = res + ref_h1
        ref_out = (
            ref_res.float()
            * torch.rsqrt(ref_res.float().pow(2).mean(dim=-1, keepdim=True) + eps2)
            * (w2.float() + 1.0)
        ).to(torch.bfloat16)

        self.assertTrue(torch.equal(res_out, ref_res))
        self.assertTrue(torch.equal(out, ref_out))

    @unittest.skipIf(torch is None, "requires torch")
    def test_fake_shapes_match_swizzled_fp4_contract(self):
        assert muse_sm120_fusions is not None
        x = torch.empty((17, 6656), dtype=torch.bfloat16)
        res = torch.empty_like(x)
        w = torch.empty((6656,), dtype=torch.bfloat16)
        s = torch.ones((1,), dtype=torch.float32)

        fp4, sf, res_out = muse_sm120_fusions.muse_sandwich_gemma_rmsnorm_fp4_fake(
            x, res, w, w, s, 1e-8, 1e-5
        )
        self.assertEqual(tuple(fp4.shape), (17, 3328))
        self.assertEqual(fp4.dtype, torch.uint8)
        self.assertEqual(tuple(sf.shape), (128, 416))
        self.assertEqual(sf.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(res_out.shape), (17, 6656))

        q = muse_sm120_fusions.muse_qknorm_rope_kv_insert_fake(
            torch.empty((17, 8704), dtype=torch.bfloat16),
            torch.empty((17,), dtype=torch.int64),
            torch.empty((64, 128), dtype=torch.bfloat16),
            1e-5,
            32,
            2,
            "layer0",
        )
        self.assertEqual(tuple(q.shape), (17, 4096))

        q2, k2 = muse_sm120_fusions.muse_qknorm_nope_fake(
            torch.empty((17, 8704), dtype=torch.bfloat16), 1e-5, 32, 2
        )
        self.assertEqual(tuple(q2.shape), (17, 4096))
        self.assertEqual(tuple(k2.shape), (17, 256))

    @unittest.skipIf(torch is None, "requires torch")
    def test_env_disable_turns_off_sm120_fusions(self):
        assert muse_sm120_fusions is not None
        with mock.patch.dict(os.environ, {"VLLM_MUSE_SM120_FUSIONS": "0"}):
            self.assertFalse(muse_sm120_fusions.sm120_fusions_available())

    @unittest.skipIf(torch is None, "requires torch")
    def test_exact_scale_ratios_avoid_fp8_scale_rounding(self):
        # Simulate Muse DFlash-2's 1.98x per-layer weight_scale_2 spread.
        ws2 = torch.tensor([0.000159, 0.000210, 0.000265, 0.000290, 0.000315])
        ws2_max = ws2.max()
        ratios = ws2 / ws2_max
        torch.manual_seed(7)
        fp8_scale = (torch.rand(5, 64) * 20.0 + 1.0).to(torch.float8_e4m3fn)
        w_int = torch.randint(-6, 7, (5, 64), dtype=torch.float32)

        ref = w_int * fp8_scale.float() * ws2[:, None]
        exact = (w_int * fp8_scale.float() * ws2_max) * ratios[:, None]
        folded_fp8 = (fp8_scale.float() * ratios[:, None]).to(torch.float8_e4m3fn)
        folded = w_int * folded_fp8.float() * ws2_max

        exact_rel_err = (exact - ref).norm() / ref.norm()
        folded_rel_err = (folded - ref).norm() / ref.norm()
        self.assertLess(exact_rel_err.item(), 1e-6)
        self.assertGreater(folded_rel_err.item(), 0.015)


if __name__ == "__main__":
    unittest.main()
