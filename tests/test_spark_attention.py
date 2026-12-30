"""Numerical check inside the Spark image. Run on one idle GB10."""

import os
import unittest
from dataclasses import replace
from itertools import pairwise
from math import sqrt
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("MUSE_TEST_GB10") == "1", "requires the Spark image and an idle GB10")
class SparkAttentionTests(unittest.TestCase):
    def test_paged_global_verify_and_graph_replay(self):
        self._check_paged_global_verify("1")

    def test_auto_routes_single_sequence_to_split_kv(self):
        self._check_paged_global_verify("auto")

    def _check_paged_global_verify(self, mode):
        import torch
        from vllm.v1.attention.backends import flash_attn

        self.assertEqual(torch.cuda.get_device_capability(), (12, 1))
        torch.manual_seed(4020)
        scale = 3.87 / sqrt(128)
        # One KV head per rank, with K and V adjacent for each token.
        options = {"device": "cuda", "dtype": torch.bfloat16}
        cache = torch.randn(260, 1, 128, 256, **options)
        key, value = cache.transpose(1, 2).split(128, -1)
        table = torch.randperm(260, device="cuda", dtype=torch.int32)
        blocks = torch.zeros(4, 256, device="cuda", dtype=torch.int32)
        blocks[0] = table[:256]
        blocks[1, :2] = table[256:258]
        blocks[2:, 0] = table[258:]
        lengths = torch.tensor([32768, 129, 128, 0], device="cuda", dtype=torch.int32)
        offsets = torch.tensor([0, 8, 24, 26, 26], device="cuda", dtype=torch.int32)
        queries = torch.randn(32, 10, 128, **options)[:, :8]
        output = torch.full_like(queries, 77)
        config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=4, decode_context_parallel_size=1))
        with (
            patch.dict(os.environ, SPARK_SPLIT_KV=mode),
            patch.object(flash_attn, "get_current_vllm_config_or_none", return_value=config),
        ):
            attention = flash_attn.FlashAttentionImpl(8, 128, scale, 1, None, None, "auto")
        layer = SimpleNamespace(
            _q_scale=torch.ones(1, device="cuda"), _k_scale=torch.ones(1, device="cuda"),
            _v_scale=torch.ones(1, device="cuda"), _q_scale_float=1.0, _k_scale_float=1.0, _v_scale_float=1.0,
        )
        metadata = flash_attn.FlashAttentionMetadata(
            num_actual_tokens=26, max_query_len=16, query_start_loc=offsets, max_seq_len=32768,
            seq_lens=lengths, block_table=blocks, slot_mapping=torch.arange(26, device="cuda"),
        )

        def run(batch=metadata):
            attention.forward(layer, queries, None, None, cache, batch, output)

        def verify(batch=metadata):
            for i, (start, end) in enumerate(pairwise(batch.query_start_loc.tolist())):
                if start == end:
                    continue
                length = batch.seq_lens[i].item()
                pages = batch.block_table[i, :(length + 127) // 128].long()
                k = key[pages].reshape(-1, 128)[:length].float()
                v = value[pages].reshape(-1, 128)[:length].float()
                logits = queries[start:end].float() @ k.T * scale
                pos = torch.arange(length - (end - start), length, device="cuda")
                mask = torch.arange(length, device="cuda") > pos[:, None, None]
                expected = logits.masked_fill(mask, -torch.inf).softmax(-1) @ v
                torch.testing.assert_close(output[start:end].float(), expected, atol=0.004, rtol=0.025)
            self.assertTrue((output[batch.num_actual_tokens:] == 77).all())

        if mode == "auto":
            # Seven drafts verify eight tokens per sequence in both cases.
            four = replace(
                metadata,
                num_actual_tokens=32,
                max_query_len=8,
                query_start_loc=torch.arange(0, 33, 8, device="cuda", dtype=torch.int32),
                seq_lens=torch.tensor([32768, 129, 128, 127], device="cuda", dtype=torch.int32),
                slot_mapping=torch.arange(32, device="cuda"),
            )
            single = replace(
                four,
                num_actual_tokens=8,
                query_start_loc=four.query_start_loc[:2],
                seq_lens=four.seq_lens[:1],
                block_table=blocks[:1],
                slot_mapping=four.slot_mapping[:8],
            )
            with patch.object(
                flash_attn, "_FA4_DENSE_ATTENTION_KERNEL", wraps=flash_attn._FA4_DENSE_ATTENTION_KERNEL
            ) as stock:
                run(single)
                stock.assert_not_called()
                verify(single)
                run(four)
                stock.assert_called_once()
                verify(four)
            return

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), patch.object(flash_attn, "_FA4_DENSE_ATTENTION_KERNEL") as stock:
            metadata.causal = False
            run()
            stock.assert_called_once()
            stock.reset_mock()
            metadata.causal = True
            run()
            stock.assert_not_called()
        torch.cuda.current_stream().wait_stream(stream)
        verify()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        queries.normal_()
        blocks[0] = blocks[0].flip(0)
        lengths[0] -= 129
        offsets[1] = 12
        graph.replay()
        verify()
        previous = output.clone()
        graph.replay()
        torch.testing.assert_close(output, previous, rtol=0, atol=0)
