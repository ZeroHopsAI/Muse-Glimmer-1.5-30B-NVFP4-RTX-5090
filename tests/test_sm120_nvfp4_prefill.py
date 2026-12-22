"""Tests for the SM120 native NVFP4 paged causal prefill planner and kernel."""

import os
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "image"))
import muse_sm120_nvfp4_prefill as mod


def test_configured_q_passes():
    for raw, expected in [("", 0), ("0", 0), ("off", 0), ("1", 1), ("2", 2)]:
        with mock.patch.dict(os.environ, {mod.ENV_MODE: raw}, clear=False):
            assert mod.configured_q_passes() == expected
    with mock.patch.dict(os.environ, {mod.ENV_MODE: "3"}), pytest.raises(ValueError):
        mod.configured_q_passes()


def test_build_tile_lists():
    t_req, t_qoff = mod.build_tile_lists([0, 1, 10, 10, 26])
    # req 0: len 1 -> [0]
    # req 1: len 9 -> [0, 8]
    # req 2: len 0 -> []
    # req 3: len 16 -> [0, 8]
    assert t_req == [0, 1, 1, 3, 3]
    assert t_qoff == [0, 0, 8, 0, 8]


def test_choose_num_splits():
    # Large cold chunk (Q=4032 -> 504 tiles * 2 kv_heads = 1008 CTAs >= 170 SMs): no split
    assert mod.choose_num_splits(504, 2, 262144, sm_count=170) == 1
    # Short follow-up tail (Q=36 -> 5 tiles * 2 kv_heads = 10 CTAs) on 262K: splits cleanly
    splits = mod.choose_num_splits(5, 2, 262144, sm_count=170)
    assert splits == 34
    # Very short context (<1024): never split
    assert mod.choose_num_splits(1, 2, 512, sm_count=170) == 1
    # Respects minimum 512 tokens per split
    assert mod.choose_num_splits(1, 2, 2048, sm_count=170) == 4


def test_deferred_flashinfer_plan_records_copy_once():
    calls = mock.Mock()
    fallback = mod.DeferredFlashInferPlan(calls.plan, calls.event)

    assert calls.mock_calls == []
    fallback.prepare()
    fallback.prepare()

    assert calls.mock_calls == [mock.call.plan(), mock.call.event.record()]


def test_deferred_flashinfer_plan_retries_after_planner_failure():
    calls = mock.Mock()
    calls.plan.side_effect = [RuntimeError("plan failed"), None]
    fallback = mod.DeferredFlashInferPlan(calls.plan, calls.event)

    with pytest.raises(RuntimeError, match="plan failed"):
        fallback.prepare()
    calls.event.record.assert_not_called()
    fallback.prepare()

    assert calls.mock_calls == [mock.call.plan(), mock.call.plan(), mock.call.event.record()]


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 12
    or not Path(os.environ.get(mod.ENV_SO_PATH, mod.DEFAULT_SO_PATH)).is_file(),
    reason="Requires SM120 GPU and compiled libmuse_sm120_nvfp4_prefill.so",
)
def test_gpu_mixed_batch_nonzero_kv_indptr_and_noncontiguous_q():
    """Verify non-zero kv_indptr[0] (mixed decode+prefill) and non-contiguous Q/O strides."""
    device = torch.device("cuda")
    torch.manual_seed(7)
    h_q, h_kv, head_dim, page_size = 32, 2, 128, 64
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)

    # Simulate 2 decode pages occupying indices [0, 1, 2], prefill pages start at offset 3!
    num_pool = 24
    k_raw = torch.randn(num_pool, page_size, h_kv, head_dim, device=device).bfloat16()
    v_raw = torch.randn(num_pool, page_size, h_kv, head_dim, device=device).bfloat16()

    def pack(x):
        orig = x.shape
        xf = x.float().reshape(-1, 16)
        sf = (xf.abs().amax(dim=-1, keepdim=True) / 6.0).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        sff = sf.float()
        inv = torch.where(sff > 0, 1.0 / sff, torch.zeros_like(sff))
        n = xf * inv
        sb = (n < 0).to(torch.uint8) << 3
        c = (n.abs().unsqueeze(-1) - e2m1).abs().argmin(dim=-1).to(torch.uint8)
        nib = torch.where(c == 0, torch.zeros_like(c), sb | c).reshape(-1, 8, 2)
        packed = (nib[..., 0] | (nib[..., 1] << 4)).reshape(*orig[:-1], orig[-1] // 2)
        deq = (torch.where(sb != 0, -1.0, 1.0) * e2m1[c.long()] * sff).reshape(orig)
        return packed.contiguous(), sf.reshape(*orig[:-1], orig[-1] // 16).contiguous(), deq

    k_data, k_sf, k_deq = pack(k_raw)
    v_data, v_sf, v_deq = pack(v_raw)

    # Two prefill requests: (q=13, kv=150) and (q=25, kv=260), kv_indptr starts at 3!
    qo_indptr_cpu = torch.tensor([0, 13, 38], dtype=torch.int32)
    kv_indptr_cpu = torch.tensor([3, 6, 11], dtype=torch.int32)
    kv_indices = torch.tensor([0, 1, 2, 10, 4, 15, 7, 19, 2, 11, 22], dtype=torch.int32, device=device)
    kv_last_cpu = torch.tensor([22, 4], dtype=torch.int32)
    kv_lens_cpu = torch.tensor([150, 260], dtype=torch.int32)

    # Non-contiguous Q and O (sliced from a wider fused buffer!)
    q_wide = torch.randn(38, h_q + 4, head_dim, dtype=torch.bfloat16, device=device)
    q = q_wide[:, :h_q, :]
    o_wide = torch.empty(38, h_q + 4, head_dim, dtype=torch.bfloat16, device=device)
    out = o_wide[:, :h_q, :]

    runner = mod.Sm120Nvfp4PrefillRunner(device)
    for q_passes, min_cos in [(2, 0.999), (1, 0.975)]:
        out.zero_()
        plan = runner.plan(
            qo_indptr_cpu, kv_indptr_cpu, kv_indices, kv_last_cpu, kv_lens_cpu,
            num_kv_heads=h_kv, page_size=page_size, q_passes=q_passes, is_hnd=False,
        )
        runner.run(plan, q, k_data, v_data, k_sf, v_sf, out, sm_scale=0.342)

        for r, (qs, qe, ps, pe, kvl) in enumerate([(0, 13, 3, 6, 150), (13, 38, 6, 11, 260)]):
            pages = kv_indices[ps:pe].tolist()
            ks = torch.cat([k_deq[p] for p in pages], dim=0)[:kvl].repeat_interleave(16, dim=1).transpose(0, 1)
            vs = torch.cat([v_deq[p] for p in pages], dim=0)[:kvl].repeat_interleave(16, dim=1).transpose(0, 1)
            qr = q[qs:qe].float().transpose(0, 1)
            ql = qe - qs
            sc = torch.bmm(qr, ks.transpose(1, 2)) * 0.342
            qi = torch.arange(ql, device=device).unsqueeze(1) + (kvl - ql)
            ki = torch.arange(kvl, device=device).unsqueeze(0)
            sc.masked_fill_(ki > qi, float("-inf"))
            ref = torch.bmm(torch.softmax(sc, dim=-1), vs).transpose(0, 1)
            cos = torch.nn.functional.cosine_similarity(out[qs:qe].float().flatten(), ref.flatten(), dim=0).item()
            assert cos > min_cos, f"q_passes={q_passes} req {r}: CosSim={cos}"

    # Verify split-KV path (num_splits > 1) and HND layout on a 2,048-token follow-up tail
    n_pages = 32
    k_long = torch.randn(n_pages, page_size, h_kv, head_dim, device=device).bfloat16()
    v_long = torch.randn(n_pages, page_size, h_kv, head_dim, device=device).bfloat16()
    kl_d, kl_sf, kl_deq = pack(k_long)
    vl_d, vl_sf, vl_deq = pack(v_long)
    # Transpose to HND: [pages, h_kv, page_size, ...]
    kl_hnd = kl_d.permute(0, 2, 1, 3).contiguous()
    ksf_hnd = kl_sf.permute(0, 2, 1, 3).contiguous()
    vl_hnd = vl_d.permute(0, 2, 1, 3).contiguous()
    vsf_hnd = vl_sf.permute(0, 2, 1, 3).contiguous()

    q_tail = torch.randn(5, h_q, head_dim, dtype=torch.bfloat16, device=device)
    o_tail = torch.empty_like(q_tail)
    plan_split = runner.plan(
        torch.tensor([0, 5], dtype=torch.int32),
        torch.tensor([0, n_pages], dtype=torch.int32),
        torch.arange(n_pages, dtype=torch.int32, device=device),
        torch.tensor([page_size], dtype=torch.int32),
        torch.tensor([n_pages * page_size], dtype=torch.int32),
        num_kv_heads=h_kv, page_size=page_size, q_passes=2, is_hnd=True,
    )
    assert plan_split.num_splits > 1
    runner.run(plan_split, q_tail, kl_hnd, vl_hnd, ksf_hnd, vsf_hnd, o_tail, sm_scale=0.342)
    ks = kl_deq.reshape(-1, h_kv, head_dim).repeat_interleave(16, dim=1).transpose(0, 1)
    vs = vl_deq.reshape(-1, h_kv, head_dim).repeat_interleave(16, dim=1).transpose(0, 1)
    sc = torch.bmm(q_tail.float().transpose(0, 1), ks.transpose(1, 2)) * 0.342
    qi = torch.arange(5, device=device).unsqueeze(1) + (n_pages * page_size - 5)
    ki = torch.arange(n_pages * page_size, device=device).unsqueeze(0)
    sc.masked_fill_(ki > qi, float("-inf"))
    ref_tail = torch.bmm(torch.softmax(sc, dim=-1), vs).transpose(0, 1)
    cos_tail = torch.nn.functional.cosine_similarity(o_tail.float().flatten(), ref_tail.flatten(), dim=0).item()
    assert cos_tail > 0.999, f"split-KV HND CosSim={cos_tail}"
