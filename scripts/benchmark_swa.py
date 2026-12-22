"""Compare SM120 SWA Split-KV with the recipe's stock FlashAttention-2."""
from dataclasses import dataclass
from math import ceil, sqrt
from statistics import median

import torch
from vllm.v1.attention.ops.sm120_swa_splitkv import sm120_swa_gqa_splitkv_attention


@dataclass(frozen=True)
class Case:
    label: str
    kv_heads: int
    causal: bool
    query_lengths: tuple[int, ...]
    sequence_lengths: tuple[int, ...]


def sequence_offsets(lengths):
    return [0, *torch.tensor(lengths).cumsum(0).tolist()]


def capture(call, launches=32):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(launches):
            call()
    return graph


def graph_us(graph, launches=32):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / launches


def reference(q, k_cache, v_cache, blocks, case, offsets, window_left, scale):
    reference_out = []
    page_size = k_cache.size(1)
    group = q.size(1) // case.kv_heads
    for request, (query_len, seq_len) in enumerate(
        zip(case.query_lengths, case.sequence_lengths, strict=True)
    ):
        pos_q = torch.arange(seq_len - query_len, seq_len)
        pos_k = torch.arange(max(0, seq_len - query_len - window_left), seq_len)
        page = blocks[request, (pos_k // page_size).to(blocks.device)].long()
        slot = (pos_k % page_size).to(blocks.device)
        key = k_cache[page, slot].cpu().float().repeat_interleave(group, dim=1)
        value = v_cache[page, slot].cpu().float().repeat_interleave(group, dim=1)
        query = q[offsets[request] : offsets[request + 1]].cpu().float()
        logits = torch.einsum("qhd,khd->qhk", query, key) * scale
        dist = pos_q[:, None] - pos_k[None, :]
        allowed = (dist <= window_left) & (dist >= (0 if case.causal else -window_left))
        logits.masked_fill_(~allowed[:, None, :], -torch.inf)
        reference_out.append(torch.einsum("qhk,khd->qhd", logits.softmax(-1), value))
    return torch.cat(reference_out)


@torch.inference_mode()
def run(case, page_size):
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    head_dim = 128
    query_heads = 32
    window_left = 2047
    scale = (3.87 if case.causal else 1.0) / sqrt(head_dim)
    page_counts = [ceil(length / page_size) for length in case.sequence_lengths]
    page_count = sum(page_counts)
    offsets = sequence_offsets(case.query_lengths)
    page_offsets = sequence_offsets(page_counts)
    table = torch.zeros((len(page_counts), max(page_counts)), device="cuda", dtype=torch.int32)
    shuffled = torch.randperm(page_count, device="cuda", dtype=torch.int32)
    for i, count in enumerate(page_counts):
        table[i, :count] = shuffled[page_offsets[i] : page_offsets[i + 1]]

    # BLNHC-style K/V interleaving, as viewed by FlashAttentionImpl.forward.
    cache = torch.randn(
        page_count, case.kv_heads, page_size, head_dim * 2,
        device="cuda", dtype=torch.bfloat16,
    )
    k_cache, v_cache = cache.transpose(1, 2).split(head_dim, dim=-1)
    q = torch.randn(offsets[-1], query_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    q_offsets = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    kv_lengths = torch.tensor(case.sequence_lengths, device="cuda", dtype=torch.int32)
    out_fa2 = torch.empty_like(q)
    out_split = torch.empty_like(q)

    def stock():
        flash_attn_varlen_func(
            q=q, k=k_cache, v=v_cache, out=out_fa2, cu_seqlens_q=q_offsets,
            seqused_k=kv_lengths, max_seqlen_q=max(case.query_lengths),
            max_seqlen_k=max(case.sequence_lengths), softmax_scale=scale,
            causal=case.causal, block_table=table, fa_version=2,
            window_size=(window_left, 0 if case.causal else window_left),
        )

    def experimental():
        sm120_swa_gqa_splitkv_attention(
            q, k_cache, v_cache, out_split, q_offsets, kv_lengths, table,
            max_seqlen_q=max(case.query_lengths), softmax_scale=scale,
            window_left=window_left, causal=case.causal,
        )

    stock_graph, split_graph = capture(stock), capture(experimental)
    max_error = 0.0
    for _ in range(2):
        q.normal_()
        expected = reference(q, k_cache, v_cache, table, case, offsets, window_left, scale)
        stock_graph.replay()
        split_graph.replay()
        baseline = out_fa2.cpu()
        candidate = out_split.cpu()
        torch.testing.assert_close(baseline.float(), expected, rtol=0.025, atol=0.004)
        torch.testing.assert_close(candidate.float(), expected, rtol=0.025, atol=0.004)
        max_error = max(max_error, (candidate.float() - baseline.float()).abs().max().item())
        split_graph.replay()
        torch.testing.assert_close(out_split.cpu(), candidate, rtol=0, atol=0)

    times = ([], [])
    for _ in range(5):
        for i in (0, 1, 1, 0):
            times[i].append(graph_us((stock_graph, split_graph)[i]))
    base_us, split_us = map(median, times)
    print(
        f"{case.label:<22} {page_size:>4} {base_us:>8.2f} {split_us:>8.2f} "
        f"{base_us / split_us:>7.2f} {max_error:>12.6f}",
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(20261222)
    print(f"{torch.cuda.get_device_name()}")
    print("case                   page   FA2 us split us speedup   max |diff|")
    cases = (
        Case("target-serial-short", 2, True, (16,), (233,)),
        Case("target-serial-window", 2, True, (16,), (8193,)),
        Case("target-four-window", 2, True, (16,) * 4, (4099, 4049, 4097, 4087)),
        Case("target-four-ragged", 2, True, (1, 16, 8, 15), (233, 4099, 2031, 4095)),
        Case("draft-serial-short", 8, False, (16,), (233,)),
        Case("draft-serial-window", 8, False, (16,), (4102,)),
        Case("draft-four-window", 8, False, (16,) * 4, (4099, 4049, 4097, 4087)),
    )
    for size in (64, 256):
        for case in cases:
            run(case, size)
