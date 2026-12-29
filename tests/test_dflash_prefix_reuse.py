"""Exercise the recipe's mixed-size DFlash prefix cache without a GPU."""

from importlib.util import find_spec
from unittest import SkipTest

if find_spec("vllm") is None:
    raise SkipTest("requires the Muse Glimmer vLLM image")

import pytest
import torch
from vllm import SamplingParams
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

    def request(name, length):
        return Request(
            name, list(range(length)), SamplingParams(), None, block_hasher=hasher
        )

    return request


@pytest.fixture(params=[0, 4096], ids=["semantic-boundaries", "positive-interval"])
def warm_cache(request, make_request):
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
    cache = KVCacheManager(
        KVCacheConfig(256, [], groups, prefix_cache_retention_interval=request.param),
        max_model_len=16384,
        scheduler_block_size=TARGET_BLOCK_SIZE,
        hash_block_size=DRAFT_BLOCK_SIZE,
    )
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
