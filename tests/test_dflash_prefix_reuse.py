"""Exercise the recipe's mixed-size DFlash prefix cache without a GPU."""

from functools import partial
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import SkipTest

if find_spec("vllm") is None:
    raise SkipTest("requires the Muse Glimmer vLLM image")

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    ManagerConfig,
)
from vllm.v1.request import Request
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    DFlashSpeculator,
    _compute_needed_ctx_slices,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

TARGET_BLOCK_SIZE = 256
DRAFT_BLOCK_SIZE = 64
SLIDING_WINDOW = 2048
CACHED_PROMPT_TOKENS = 8133
ALIGNED_HIT_TOKENS = 7936


@pytest.fixture(scope="module")
def make_request():
    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)
    hasher = get_request_block_hasher(DRAFT_BLOCK_SIZE, hash_fn)

    def request(name, length, *, edit_at=None):
        tokens = list(range(length))
        if edit_at is not None:
            tokens[edit_at] = length
        return Request(name, tokens, SamplingParams(), None, block_hasher=hasher)

    return request


def make_cache(retention_interval):
    layout = dict(num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    target = AttentionSpec(TARGET_BLOCK_SIZE, **layout)
    draft = AttentionSpec(DRAFT_BLOCK_SIZE, **layout)
    target_manager = ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
    window_manager = ManagerConfig(
        SlidingWindowManager, SlidingWindowManager.Params(sliding_window=SLIDING_WINDOW)
    )
    groups = [
        KVCacheGroup({"target": target}, target_manager, TARGET_BLOCK_SIZE),
        KVCacheGroup({"target_swa": target}, window_manager, TARGET_BLOCK_SIZE),
        KVCacheGroup(
            {"draft": draft},
            ManagerConfig(
                DFlashSlidingWindowManager,
                DFlashSlidingWindowManager.Params(
                    sliding_window=SLIDING_WINDOW, num_speculative_tokens=15
                ),
            ),
            DRAFT_BLOCK_SIZE,
        ),
    ]
    config = KVCacheConfig(
        512,
        [],
        groups,
        prefix_cache_retention_interval=retention_interval,
        cache_hit_alignment_tokens=TARGET_BLOCK_SIZE,
    )
    cache = KVCacheManager(
        config,
        max_model_len=32768,
        scheduler_block_size=TARGET_BLOCK_SIZE,
        hash_block_size=DRAFT_BLOCK_SIZE,
    )
    return cache, config


@pytest.fixture(params=[0, 4096], ids=["semantic-boundaries", "positive-interval"])
def warm_cache(request, make_request):
    cache, _ = make_cache(request.param)
    prompt = make_request("cached", CACHED_PROMPT_TOKENS)
    while prompt.num_computed_tokens < prompt.num_tokens:
        chunk = min(SLIDING_WINDOW, prompt.num_tokens - prompt.num_computed_tokens)
        assert cache.allocate_slots(prompt, chunk) is not None
        prompt.num_computed_tokens += chunk
    cache.free(prompt)
    return cache


@pytest.mark.parametrize(
    "follow_up_tokens",
    [ALIGNED_HIT_TOKENS + 1, 8025, CACHED_PROMPT_TOKENS + 108],
    ids=["shortest-aligned-hit", "reported-regression", "longer-follow-up"],
)
def test_dflash_follow_up_reuses_aligned_prefix(warm_cache, make_request, follow_up_tokens):
    follow_up = make_request("follow-up", follow_up_tokens)
    _, cached_tokens, _ = warm_cache.get_computed_blocks(follow_up)
    assert cached_tokens == ALIGNED_HIT_TOKENS


def test_dflash_earliest_retained_draft_block_is_evictable(warm_cache, make_request):
    follow_up = make_request("follow-up", ALIGNED_HIT_TOKENS + 1)
    blocks, cached_tokens, _ = warm_cache.get_computed_blocks(follow_up)
    assert cached_tokens == ALIGNED_HIT_TOKENS
    first_read = follow_up.num_tokens - SLIDING_WINDOW + 1
    draft_block = blocks.blocks[-1][first_read // DRAFT_BLOCK_SIZE]
    assert draft_block.block_hash is not None
    assert draft_block.ref_cnt == 0

    pool = warm_cache.block_pool
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert draft_block.block_hash is None
    assert draft_block.ref_cnt == 1


def ctx_slices(computed, size, retention_interval=0):
    return _compute_needed_ctx_slices(
        query_start_loc=np.array([0, size]),
        num_computed_tokens=np.array([computed]),
        prefill_len=np.array([7000]),
        is_prefilling=np.array([True]),
        num_reqs=1,
        eager_start=0,
        eager_end=size,
        window=SLIDING_WINDOW + DRAFT_BLOCK_SIZE,
        retention_interval=retention_interval,
    )


def test_oow_ctx_skip_prefix_off_chunked_prefill():
    assert ctx_slices(0, 1280) == []
    assert ctx_slices(3840, 1280) == [(1048, 1280)]
    assert ctx_slices(5120, 1880) is None


def test_oow_ctx_skip_retention_interval_and_window_guards():
    assert ctx_slices(0, 1280, retention_interval=4096) == []
    assert ctx_slices(1280, 1280, retention_interval=4096) == [(704, 1280)]
    assert ctx_slices(0, 1280, retention_interval=2048) is None


def test_oow_ctx_skip_mixed_batch_and_graph_overflow_offset():
    batch = dict(
        query_start_loc=np.array([0, 8, 1288, 1296]),
        num_computed_tokens=np.array([500, 0, 900]),
        prefill_len=np.array([500, 7000, 900]),
        is_prefilling=np.array([False, True, False]),
        num_reqs=3,
        eager_end=1296,
        window=SLIDING_WINDOW + DRAFT_BLOCK_SIZE,
        retention_interval=0,
    )
    assert _compute_needed_ctx_slices(eager_start=0, **batch) == [(0, 8), (1288, 1296)]
    assert _compute_needed_ctx_slices(eager_start=24, **batch) == [(1288, 1296)]


def test_run_eager_context_slices_gathers_disjoint_slices_identically():
    spec = object.__new__(DFlashSpeculator)
    spec.device = torch.device("cpu")
    spec.dtype = torch.bfloat16
    spec._layer_group_idx = [0, 0]
    spec.context_positions = torch.arange(100, 112, dtype=torch.int64)
    spec._context_slot_mappings = torch.arange(200, 212, dtype=torch.int64).unsqueeze(0)
    last_hs = torch.arange(48, dtype=spec.dtype).reshape(12, 4)
    aux_a, aux_b = last_hs * 2, last_hs + 1
    ratios = torch.tensor([[0.5, 0.75], [0.625, 1.0]], dtype=torch.float32)
    calls = []

    def project(hs, rows, layers, heads, dim):
        assert (rows, layers, heads, dim) == (5, 2, 1, 1)
        return hs.view(rows, layers, 2, heads, dim)

    model = SimpleNamespace(
        combine_hidden_states=lambda x: x[:, :4] + x[:, 4:],
        _project_context_kv_token_major=project,
        _num_attn_layers=2,
        _head_dim=1,
        _num_kv_heads=1,
        _fused_context_kv_writer=lambda *args, **kwargs: calls.append((args, kwargs)),
        _attn_layers=[0, 1],
        _k_norm_weights=torch.ones(2),
        _rope_cos_sin_cache=torch.ones(1),
        _rms_norm_eps=1e-6,
        _context_kv_scale_ratios=ratios,
    )
    model.precompute_and_store_context_kv = partial(
        DFlashQwen3Model.precompute_and_store_context_kv, model
    )
    spec.model = model

    spec._run_eager_context_slices([(1, 3), (7, 10)], last_hs, [aux_a, aux_b])

    [(args, kwargs)] = calls
    _, kv, _, positions, _, slots, _ = args
    selected = torch.tensor([1, 2, 7, 8, 9])
    torch.testing.assert_close(kv.flatten(1), (aux_a + aux_b)[selected])
    torch.testing.assert_close(positions, spec.context_positions[selected])
    torch.testing.assert_close(slots, spec._context_slot_mappings[0, selected])
    assert kwargs["kv_scales"] is ratios


@pytest.fixture
def make_speculator(monkeypatch):
    monkeypatch.setattr(DraftModelSpeculator, "set_attn", lambda *args: None)

    def make(config):
        spec = object.__new__(DFlashSpeculator)
        spec.device = torch.device("cpu")
        spec.dtype = torch.float32
        spec.max_num_tokens = SLIDING_WINDOW
        spec.hidden_states = torch.empty((spec.max_num_tokens, 1))
        spec.attn_groups = [[], [], [object()]]
        spec.requires_non_causal = False
        spec._ctx_sliding_window = SLIDING_WINDOW
        spec.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            num_hash_lookahead_tokens=0,
        )
        spec.model = SimpleNamespace()
        spec.set_attn(None, config, None, None, [], [])
        return spec

    return make


def prefill_batch(computed, size, prompt_len):
    return SimpleNamespace(
        req_ids=["cached"],
        num_reqs=1,
        has_prefill=True,
        query_start_loc_np=np.array([0, size]),
        num_computed_tokens_np=np.array([computed]),
        prefill_len_np=np.array([prompt_len]),
        is_prefilling_np=np.array([True]),
        dflash_retain_context_req_ids=None,
    )


def project_prompt(cache, spec, prompt):
    cache_positions = {}
    written_positions = set()

    def store(states, positions, slots):
        torch.testing.assert_close(states[:, 0], positions.to(states.dtype))
        for pos, slot in zip(positions.tolist(), slots.tolist()):
            if slot >= 0:
                cache_positions[slot] = pos
                written_positions.add(pos)

    spec.model.precompute_and_store_context_kv = store
    for start in range(0, prompt.num_tokens, SLIDING_WINDOW):
        end = min(start + SLIDING_WINDOW, prompt.num_tokens)
        assert cache.allocate_slots(prompt, end - start) is not None
        blocks = cache.get_blocks(prompt.request_id).blocks[-1]
        spec.context_positions = torch.arange(start, end)
        slots = []
        for pos in range(start, end):
            block_idx, offset = divmod(pos, DRAFT_BLOCK_SIZE)
            block = blocks[block_idx]
            slots.append(-1 if block.is_null else block.block_id * DRAFT_BLOCK_SIZE + offset)
        spec._context_slot_mappings[0, : end - start] = torch.tensor(slots)
        batch = prefill_batch(start, end - start, prompt.num_tokens)
        spec._store_and_precompute_eager_context(
            batch, end - start, spec.context_positions.float().unsqueeze(1), None, False
        )
        prompt.num_computed_tokens = end
    cache.free(prompt)
    return cache_positions, written_positions


def test_oow_ctx_skip_preserves_8192_edit_reuse_checkpoints(make_request, make_speculator):
    interval = 8192
    cache, config = make_cache(interval)
    prompt = make_request("cached", 20000)
    _, written = project_prompt(cache, make_speculator(config), prompt)

    tail_width = SLIDING_WINDOW + TARGET_BLOCK_SIZE
    for boundary in (interval, 2 * interval, prompt.num_tokens):
        assert set(range(boundary - tail_width, boundary)) <= written
    assert 0 not in written

    follow_up = make_request("edit", prompt.num_tokens, edit_at=12000)
    _, hit_tokens, _ = cache.get_computed_blocks(follow_up)
    assert hit_tokens == interval


@pytest.mark.parametrize("retention_interval", [0, 8192])
def test_oow_ctx_skip_writes_every_draft_kv_for_shortest_aligned_hit(
    make_request, make_speculator, retention_interval
):
    cache, config = make_cache(retention_interval)
    prompt = make_request("cached", ALIGNED_HIT_TOKENS + TARGET_BLOCK_SIZE)
    written, _ = project_prompt(cache, make_speculator(config), prompt)
    follow_up = make_request("shortest", ALIGNED_HIT_TOKENS + 1)
    blocks, hit_tokens, _ = cache.get_computed_blocks(follow_up)
    assert hit_tokens == ALIGNED_HIT_TOKENS

    draft = config.kv_cache_groups[-1]
    first_read = hit_tokens + 1 - draft.sliding_window_reach
    for pos in range(first_read // DRAFT_BLOCK_SIZE * DRAFT_BLOCK_SIZE, hit_tokens):
        block_idx, offset = divmod(pos, DRAFT_BLOCK_SIZE)
        block = blocks.blocks[-1][block_idx]
        assert written[block.block_id * DRAFT_BLOCK_SIZE + offset] == pos


def test_oow_ctx_skip_preserves_extra_cache_boundaries(make_speculator):
    _, config = make_cache(8192)
    spec = make_speculator(config)
    batch = prefill_batch(0, 1280, 20000)
    assert spec._needed_eager_ctx_slices(batch, 0, 1280) == []
    batch.dflash_retain_context_req_ids = {"cached"}
    assert spec._needed_eager_ctx_slices(batch, 0, 1280) is None
