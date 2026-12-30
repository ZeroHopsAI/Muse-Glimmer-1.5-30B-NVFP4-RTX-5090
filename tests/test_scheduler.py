"""Exercise Muse's scheduling policy against the pinned vLLM scheduler."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import SkipTest
from unittest.mock import patch

if find_spec("vllm") is None:
    raise SkipTest("requires the Muse Glimmer vLLM image")

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    AuxOutputConfig,
    CacheConfig,
    EncoderCacheManagerConfig,
    ObservabilityConfig,
    ParallelConfig,
    ProfilerConfig,
    SchedulerConfig,
)
from vllm.sampling_params import StructuredOutputsParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.muse_scheduler import MuseScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    SchedulingPolicy,
    TalliedRequestQueue,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    ManagerConfig,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

BLOCK_SIZE = 16
PREFILL_BUDGET = 64


def make_scheduler(
    usable_blocks=1023,
    *,
    prefix_caching=False,
    prefill_budget=PREFILL_BUDGET,
    long_prefill_token_threshold=0,
    sliding_window=None,
    iteration_details=False,
):
    # The allocator reserves one block as a null sentinel.
    pool_blocks = usable_blocks + 1
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            uses_mrope=False,
            is_encoder_decoder=False,
            max_model_len=4096,
            return_sampling_mask=False,
            runner_type="generate",
            is_diffusion=False,
            supports_multimodal_inputs=False,
        ),
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_model_len=4096,
            max_num_batched_tokens=prefill_budget,
            max_num_seqs=4,
            async_scheduling=True,
            enable_chunked_prefill=True,
            long_prefill_token_threshold=long_prefill_token_threshold,
            policy="fcfs",
            scheduler_reserve_full_isl=True,
        ),
        cache_config=CacheConfig(
            block_size=BLOCK_SIZE, enable_prefix_caching=prefix_caching
        ),
        parallel_config=ParallelConfig(),
        observability_config=ObservabilityConfig(
            enable_logging_iteration_details=iteration_details
        ),
        profiler_config=ProfilerConfig(),
        aux_output_config=AuxOutputConfig(),
        ec_manager_config=EncoderCacheManagerConfig(),
        is_mm_encoder_only=False,
        max_concurrent_batches=2,
        max_in_flight_tokens=2 * prefill_budget,
        num_hash_lookahead_tokens=0,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=1,
        num_scheduled_spec_tokens=0,
        kv_events_config=None,
        ec_events_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        watermark_config=None,
        lora_config=None,
        speculative_config=None,
    )
    config.cache_config.num_gpu_blocks = pool_blocks
    config.cache_config.kv_cache_size_tokens = usable_blocks * BLOCK_SIZE
    spec = AttentionSpec(BLOCK_SIZE, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    manager = ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
    groups = [KVCacheGroup({"layer": spec}, manager, BLOCK_SIZE)]
    retention_interval = None
    if sliding_window is not None:
        params = SlidingWindowManager.Params(sliding_window=sliding_window)
        manager = ManagerConfig(SlidingWindowManager, params)
        groups.append(KVCacheGroup({"swa": spec}, manager, BLOCK_SIZE))
        retention_interval = 0
    cache = KVCacheConfig(
        pool_blocks, [], groups, prefix_cache_retention_interval=retention_interval
    )
    grammar = SimpleNamespace(accept_tokens=lambda *args: True)
    return MuseScheduler(
        config, cache, grammar, BLOCK_SIZE, collect_stats=iteration_details
    )


def add_request(
    scheduler, name, prompt, *, max_tokens=64, structured_outputs=None, **cache_kwargs
):
    sampling = SamplingParams(
        max_tokens=max_tokens,
        temperature=0,
        ignore_eos=True,
        structured_outputs=structured_outputs,
    )
    if isinstance(prompt, int):
        prompt = [3] * prompt
    request = Request(name, prompt, sampling, None, **cache_kwargs)
    scheduler.add_request(request)
    return request


def make_block_hasher(scheduler):
    hash_fn = get_hash_fn_by_name(scheduler.cache_config.prefix_caching_hash_algo)
    init_none_hash(hash_fn)
    return get_request_block_hasher(BLOCK_SIZE, hash_fn)


def dispatch(scheduler):
    assert scheduler.should_schedule()
    batch = scheduler.schedule()
    assert not batch.preempted_req_ids
    ids = list(batch.num_scheduled_tokens)
    # Only a final prefill chunk or a decode step produces an output token.
    tokens = [[] if scheduler.requests[name].is_prefill_chunk else [5] for name in ids]
    return batch, ModelRunnerOutput(ids, tokens)


def step(scheduler):
    batch, output = dispatch(scheduler)
    scheduler.update_from_output(batch, output)
    return batch.num_scheduled_tokens


def drain(scheduler):
    for _ in range(40):
        if not scheduler.has_unfinished_requests():
            return
        assert step(scheduler)
    assert not scheduler.has_unfinished_requests()


def test_prefill_yields_at_capacity_then_gets_repeated_full_steps():
    scheduler = make_scheduler()
    add_request(scheduler, "long", 3584)
    assert step(scheduler) == {"long": PREFILL_BUDGET}
    for i in range(6):
        add_request(scheduler, str(i), 4)

    assert step(scheduler) == {"0": 4, "1": 4, "2": 4}
    for _ in range(2):
        for _ in range(24):
            assert scheduler.prefill_capacity_bound
            assert step(scheduler) == {"0": 1, "1": 1, "2": 1}
        assert scheduler.prefill_capacity_bound
        assert step(scheduler) == {"long": PREFILL_BUDGET}


def test_long_prefill_joins_active_decoder():
    scheduler = make_scheduler()
    add_request(scheduler, "short", 16, max_tokens=74)
    assert step(scheduler) == {"short": 16}
    add_request(scheduler, "long", 3584)

    for _ in range(3):
        assert step(scheduler) == {"long": PREFILL_BUDGET}
        for _ in range(24):
            assert step(scheduler) == {"short": 1}

    assert step(scheduler) == {"long": PREFILL_BUDGET}
    assert step(scheduler) == {"short": 1}
    assert "short" not in scheduler.requests
    assert step(scheduler) == {"long": PREFILL_BUDGET}


@pytest.mark.parametrize(
    ("usable_blocks", "granted", "waiting"),
    [
        pytest.param(88, "next", ["short"], id="fits"),
        pytest.param(84, "short", ["next"], id="output-headroom"),
        pytest.param(48, "active", ["next", "short"], id="insufficient-capacity"),
    ],
)
def test_long_fifo_head_gets_one_turn_if_projected_kv_fits(
    usable_blocks, granted, waiting
):
    scheduler = make_scheduler(usable_blocks)
    add_request(scheduler, "active", 640)
    assert step(scheduler) == {"active": PREFILL_BUDGET}
    add_request(scheduler, "next", 640)
    add_request(scheduler, "short", 4)

    tokens = 4 if granted == "short" else PREFILL_BUDGET
    assert step(scheduler) == {granted: tokens}
    assert [request.request_id for request in scheduler.waiting] == waiting
    if granted != "short":
        assert step(scheduler) == {"active": PREFILL_BUDGET}


@pytest.mark.parametrize(
    ("active", "waiting", "granted"),
    [(625, 124, "waiting"), (625, 129, "active"), (641, 127, "active")],
)
def test_each_prompt_requires_its_own_final_block(active, waiting, granted):
    scheduler = make_scheduler(48)
    add_request(scheduler, "active", active, max_tokens=4)
    assert step(scheduler) == {"active": PREFILL_BUDGET}
    add_request(scheduler, "waiting", waiting, max_tokens=4)
    assert active + waiting <= 48 * BLOCK_SIZE
    assert step(scheduler) == {granted: PREFILL_BUDGET}
    drain(scheduler)


@pytest.mark.parametrize("when", ["admission", "decode"])
def test_large_waiter_cannot_follow_a_short_request_past_the_capacity_guard(when):
    scheduler = make_scheduler(48)
    add_request(scheduler, "active", 640, max_tokens=4)
    assert step(scheduler) == {"active": PREFILL_BUDGET}
    add_request(scheduler, "short", 4, max_tokens=4)
    if when == "admission":
        add_request(scheduler, "next", 640, max_tokens=4)
    assert step(scheduler) == {"short": 4}
    if when == "decode":
        add_request(scheduler, "next", 640, max_tokens=4)
    for _ in range(3):
        assert step(scheduler) == {"short": 1}
        assert scheduler.max_num_active_reqs == 4
    drain(scheduler)


@pytest.mark.parametrize("decoding", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_oversized_grammar_waiter_does_not_block_a_ready_short(decoding, failed):
    scheduler = make_scheduler(48, prefix_caching=True)
    options = {"block_hasher": make_block_hasher(scheduler)}
    leader = add_request(scheduler, "leader", 640, max_tokens=8, **options)
    assert step(scheduler) == {"leader": PREFILL_BUDGET}
    if decoding:
        for _ in range(9):
            step(scheduler)
        assert leader.num_output_tokens == 1
    waiter = add_request(
        scheduler,
        "grammar",
        640,
        max_tokens=4,
        cache_salt="separate" if decoding else None,
        structured_outputs=StructuredOutputsParams(regex=".*"),
        **options,
    )
    if failed:
        waiter.structured_output_request.grammar = ValueError("invalid grammar")
    add_request(scheduler, "short", 4, max_tokens=4, cache_salt="short", **options)
    assert step(scheduler)["short"] == 4
    assert leader.shared_prefix_boundary == 0
    if failed:
        assert waiter.status == RequestStatus.FINISHED_ERROR
    else:
        assert waiter.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        scheduler.finish_requests("grammar", RequestStatus.FINISHED_ABORTED)
    drain(scheduler)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 48


def test_grammar_ready_during_admission_still_needs_capacity():
    scheduler = make_scheduler(48)
    leader = add_request(scheduler, "leader", 640, max_tokens=8)
    for _ in range(10):
        step(scheduler)
    assert leader.num_output_tokens == 1
    waiter = add_request(
        scheduler,
        "grammar",
        640,
        max_tokens=4,
        structured_outputs=StructuredOutputsParams(regex=".*"),
    )
    add_request(scheduler, "short", 4, max_tokens=4)
    promote = AsyncScheduler._handle_blocked_waiting_request

    def finish_grammar(self, request):
        if request is waiter:
            request.structured_output_request.grammar = object()
        return promote(self, request)

    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", finish_grammar
    ):
        assert step(scheduler) == {"leader": 1, "short": 4}
    assert waiter.status == RequestStatus.WAITING
    drain(scheduler)
    assert waiter.status == RequestStatus.FINISHED_LENGTH_CAPPED


@pytest.mark.parametrize("decoding", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_skipped_grammar_cannot_admit_an_oversized_waiter(decoding, cancel):
    scheduler = make_scheduler(48)
    add_request(scheduler, "active", 640, max_tokens=4)
    assert step(scheduler) == {"active": PREFILL_BUDGET}
    if decoding:
        add_request(scheduler, "short", 4, max_tokens=4)
        assert step(scheduler) == {"short": 4}
    blocked = add_request(
        scheduler,
        "blocked",
        4,
        max_tokens=4,
        structured_outputs=StructuredOutputsParams(regex=".*"),
    )
    add_request(scheduler, "next", 640, max_tokens=4)

    assert step(scheduler) == ({"short": 1} if decoding else {"active": PREFILL_BUDGET})
    if cancel:
        scheduler.finish_requests("blocked", RequestStatus.FINISHED_ABORTED)
    else:
        blocked.structured_output_request.grammar = object()
    drain(scheduler)
    assert blocked.status == (
        RequestStatus.FINISHED_ABORTED
        if cancel
        else RequestStatus.FINISHED_LENGTH_CAPPED
    )


@pytest.mark.parametrize("iteration_details", [False, True], ids=["plain", "tallied"])
def test_short_arrival_during_prefill_with_blocked_head(iteration_details):
    scheduler = make_scheduler(48, iteration_details=iteration_details)
    queue_type = TalliedRequestQueue if iteration_details else FCFSRequestQueue
    assert isinstance(scheduler.waiting, queue_type)
    add_request(scheduler, "active", 640, max_tokens=4)
    assert step(scheduler) == {"active": PREFILL_BUDGET}
    add_request(scheduler, "next", 640, max_tokens=4)
    outstanding = dispatch(scheduler)
    assert outstanding[0].num_scheduled_tokens == {"active": PREFILL_BUDGET}
    # A blocked waiter should not make the engine queue an extra chunk.
    assert not scheduler.should_schedule()
    add_request(scheduler, "short", 4, max_tokens=4)
    scheduler.update_from_output(*outstanding)
    assert step(scheduler) == {"short": 4}
    drain(scheduler)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 48


@pytest.mark.parametrize("cancel_short", [False, True])
def test_one_short_group_can_pass_an_unfit_long_head(cancel_short):
    scheduler = make_scheduler(48)
    active = add_request(scheduler, "active", 640, max_tokens=4)
    assert step(scheduler) == {"active": PREFILL_BUDGET}
    add_request(scheduler, "next", 640, max_tokens=4)
    short = add_request(scheduler, "short", 4, max_tokens=4)
    first = dispatch(scheduler)
    second = dispatch(scheduler)
    assert first[0].num_scheduled_tokens == {"short": 4}
    assert second[0].num_scheduled_tokens == {"short": 1}
    assert short.num_output_tokens == 0
    later = add_request(scheduler, "later", 4, max_tokens=4)
    if cancel_short:
        scheduler.finish_requests("short", RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(*first)
    scheduler.update_from_output(*second)
    if cancel_short:
        assert short.status == RequestStatus.FINISHED_ABORTED
        assert short.num_output_tokens == 0
    else:
        for _ in range(2):
            assert step(scheduler) == {"short": 1}
        assert short.status == RequestStatus.FINISHED_LENGTH_CAPPED

    for _ in range(16):
        if active.is_finished():
            break
        assert set(step(scheduler)) == {"active"}
    assert active.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert step(scheduler) == {"next": PREFILL_BUDGET}
    drain(scheduler)
    assert later.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 48


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "fresh-salts"])
def test_prefix_cache_admission_above_logical_capacity(shared):
    scheduler = make_scheduler(10, prefix_caching=True)
    manager = scheduler.kv_cache_manager
    hasher = make_block_hasher(scheduler)
    add_request(
        scheduler, "prime", 128, max_tokens=1, cache_salt="warm", block_hasher=hasher
    )
    drain(scheduler)

    # Two 132-token prompts exceed 160 logical KV slots. Eight shared
    # prefix blocks and one private tail block per request fit exactly.
    first = add_request(
        scheduler,
        "first",
        132,
        max_tokens=8,
        cache_salt="warm" if shared else "fresh-first",
        block_hasher=hasher,
    )
    assert manager.get_num_cached_tokens(first) == (128 if shared else 0)
    assert step(scheduler) == {"first": 4 if shared else PREFILL_BUDGET}
    second = add_request(
        scheduler,
        "second",
        132,
        max_tokens=8,
        cache_salt="warm" if shared else "fresh-second",
        block_hasher=hasher,
    )
    assert manager.get_num_cached_tokens(second) == (128 if shared else 0)

    if shared:
        admission = dispatch(scheduler)
        assert admission[0].num_scheduled_tokens["second"] == 4
        decode = dispatch(scheduler)
        assert decode[0].num_scheduled_tokens
        assert second.num_output_tokens == 0
        (first_ids,) = manager.get_block_ids("first")
        (second_ids,) = manager.get_block_ids("second")
        assert first_ids[:8] == second_ids[:8]
        assert first_ids[8] != second_ids[8]
        scheduler.update_from_output(*admission)
        scheduler.update_from_output(*decode)
    else:
        for _ in range(12):
            if first.is_finished():
                break
            assert set(step(scheduler)) == {"first"}
        assert first.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert step(scheduler) == {"second": PREFILL_BUDGET}
    drain(scheduler)
    assert all(r.num_output_tokens == 8 for r in (first, second))
    assert manager.block_pool.get_num_free_blocks() == 10


def assert_cold_requests_finish(scheduler, usable_blocks, *requests):
    drain(scheduler)
    assert all(r.status == RequestStatus.FINISHED_LENGTH_CAPPED for r in requests)
    assert all(r.num_output_tokens == r.max_tokens for r in requests)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == usable_blocks


def test_replacement_waiter_can_reuse_a_shorter_shared_prefix():
    scheduler = make_scheduler(76, prefix_caching=True, sliding_window=32)
    options = {"max_tokens": 4, "block_hasher": make_block_hasher(scheduler)}
    leader = add_request(scheduler, "leader", 640, **options)
    assert step(scheduler) == {"leader": PREFILL_BUDGET}
    add_request(scheduler, "cancelled", 640, **options)
    assert step(scheduler) == {"leader": PREFILL_BUDGET}
    scheduler.finish_requests("cancelled", RequestStatus.FINISHED_ABORTED)
    replacement = add_request(scheduler, "new", [3] * 384 + [4] * 256, **options)
    while replacement.num_computed_tokens == 0:
        grants = step(scheduler)
        assert grants and not leader.is_finished()
    assert replacement.num_computed_tokens - grants["new"] == 384
    assert_cold_requests_finish(scheduler, 76, leader, replacement)


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "distinct-salts"])
def test_cold_hybrid_prefills_reuse_final_shared_block(shared):
    usable_blocks = 64
    scheduler = make_scheduler(
        usable_blocks, prefix_caching=True, sliding_window=2 * BLOCK_SIZE
    )
    cache = scheduler.kv_cache_manager
    options = {"max_tokens": 4, "block_hasher": make_block_hasher(scheduler)}
    prefix = [3] * (2 * PREFILL_BUDGET + BLOCK_SIZE)
    # Leave the shared block outside the prompt-end SWA resume window.
    tail_length = 2 * PREFILL_BUDGET
    a = add_request(
        scheduler, "A", prefix + [4] * tail_length, cache_salt="A", **options
    )
    b = add_request(
        scheduler,
        "B",
        prefix + [5] * tail_length,
        cache_salt="A" if shared else "B",
        **options,
    )
    assert cache.get_num_cached_tokens(a) == cache.get_num_cached_tokens(b) == 0
    assert step(scheduler) == {"A": PREFILL_BUDGET}

    for _ in range(40):
        batch, output = dispatch(scheduler)
        if "B" in batch.num_scheduled_tokens:
            break
        scheduler.update_from_output(batch, output)
    else:
        pytest.fail("B was never admitted")

    (admission,) = batch.scheduled_new_reqs
    assert admission.req_id == "B"
    assert admission.num_computed_tokens == (len(prefix) if shared else 0)
    assert b.is_prefill_chunk
    null_id = cache.block_pool.null_block.block_id
    junction = len(prefix) // BLOCK_SIZE - 1
    a_blocks = cache.get_block_ids("A")
    b_blocks = cache.get_block_ids("B")
    for a_ids, b_ids in zip(a_blocks, b_blocks, strict=True):
        if shared:
            assert a_ids[junction] == b_ids[junction] != null_id
            assert a_ids[junction + 1] != b_ids[junction + 1]
        else:
            assert set(a_ids).intersection(b_ids) <= {null_id}

    scheduler.update_from_output(batch, output)
    assert_cold_requests_finish(scheduler, usable_blocks, a, b)


@pytest.mark.parametrize(
    ("usable_blocks", "salt"),
    [
        pytest.param(43, "shared", id="tight"),
        pytest.param(84, "shared", id="ample"),
        pytest.param(84, "independent", id="distinct-salts"),
    ],
)
def test_cold_prefix_arrives_during_inflight_prefill(usable_blocks, salt):
    scheduler = make_scheduler(usable_blocks, prefix_caching=True)
    manager = scheduler.kv_cache_manager
    options = {"max_tokens": 4, "block_hasher": make_block_hasher(scheduler)}
    a = add_request(scheduler, "A", 640, cache_salt="shared", **options)
    assert manager.block_pool.get_num_free_blocks() == usable_blocks
    first = dispatch(scheduler)
    assert first[0].num_scheduled_tokens == {"A": PREFILL_BUDGET}
    b = add_request(scheduler, "B", 640, cache_salt=salt, **options)
    assert a.num_in_flight_tokens == PREFILL_BUDGET
    assert manager.get_num_cached_tokens(b) <= a.num_in_flight_tokens
    assert not scheduler.should_schedule()
    scheduler.update_from_output(*first)

    if salt == "shared":
        for _ in range(640 // PREFILL_BUDGET - 1):
            assert step(scheduler) == {"A": PREFILL_BUDGET}
        assert not a.is_finished()
        grants = step(scheduler)
        assert grants["B"] == BLOCK_SIZE
        prefix_blocks = 640 // BLOCK_SIZE - 1
        (a_blocks,) = manager.get_block_ids("A")
        (b_blocks,) = manager.get_block_ids("B")
        assert a_blocks[:prefix_blocks] == b_blocks[:prefix_blocks]
        assert a_blocks[prefix_blocks] != b_blocks[prefix_blocks]
    else:
        assert manager.get_num_cached_tokens(b) == 0
        assert step(scheduler) == {"B": PREFILL_BUDGET}
        assert a.is_prefill_chunk and b.is_prefill_chunk
        (a_blocks,) = manager.get_block_ids("A")
        (b_blocks,) = manager.get_block_ids("B")
        assert not set(a_blocks).intersection(b_blocks)
    assert_cold_requests_finish(scheduler, usable_blocks, a, b)


def test_cold_short_bypass_preserves_head_ahead_of_multichunk_waiter():
    scheduler = make_scheduler(57, prefix_caching=True, prefill_budget=96)
    options = {"max_tokens": 4, "block_hasher": make_block_hasher(scheduler)}
    a = add_request(scheduler, "A", 640, **options)
    first = dispatch(scheduler)
    b = add_request(scheduler, "B", [3] * 192 + [4] * 448, **options)
    c = add_request(scheduler, "C", 16, cache_salt="C", **options)
    d = add_request(scheduler, "D", 208, cache_salt="D", **options)
    assert a.num_in_flight_tokens == 96
    scheduler.update_from_output(*first)

    # A, C and D fit in 57 blocks, but A and B cannot fit with only 96 shared tokens.
    assert step(scheduler) == {"C": 16}
    assert list(scheduler.waiting) == [b, d]
    for _ in range(20):
        if "B" in step(scheduler):
            break
        assert d.status == RequestStatus.WAITING
    assert b.status == RequestStatus.RUNNING
    assert_cold_requests_finish(scheduler, 57, a, b, c, d)


def test_cold_same_iteration_join_waits_for_matching_prefill():
    scheduler = make_scheduler(24, prefix_caching=True, long_prefill_token_threshold=32)
    options = {"max_tokens": 4, "block_hasher": make_block_hasher(scheduler)}
    a = add_request(scheduler, "A", 128, **options)
    b = add_request(scheduler, "B", 128, **options)
    manager = scheduler.kv_cache_manager
    assert a.block_hashes == b.block_hashes
    assert manager.get_num_cached_tokens(b) == 0

    # A's 32-token chunk leaves enough batch budget and KV capacity for B.
    first = step(scheduler)
    b_start = b.num_computed_tokens - first.get("B", 0)
    second = step(scheduler)
    a_start = a.num_computed_tokens - second.get("A", 0)
    assert_cold_requests_finish(scheduler, 24, a, b)
    assert first == {"A": 32}, f"{b_start=}, {a_start=}, {second=}"


@pytest.fixture
def scheduler():
    state = MuseScheduler.__new__(MuseScheduler)
    state.running = [
        SimpleNamespace(
            is_prefill_chunk=True,
            next_decode_eligible_step=0,
            num_tokens=640,
            num_prompt_tokens=640,
            max_tokens=4,
        )
    ]
    state.waiting = FCFSRequestQueue(
        [Request("queued", [3] * 4, SamplingParams(max_tokens=4), None)]
    )
    state.policy = SchedulingPolicy.FCFS
    state.max_num_active_reqs = 4
    state.max_num_scheduled_tokens = PREFILL_BUDGET
    state.max_model_len = 4096
    state.cache_config = SimpleNamespace(
        block_size=BLOCK_SIZE, kv_cache_size_tokens=768
    )
    state.current_step = 21
    state.kv_cache_manager = SimpleNamespace(
        prefix_cache_lookup_enabled=lambda _: False
    )

    def parent_schedule(self, throttle_prefills=False):
        self.current_step += 1
        self.throttled = throttle_prefills
        return SchedulerOutput.make_empty()

    with patch.object(AsyncScheduler, "schedule", parent_schedule):
        yield state


@pytest.mark.parametrize("reason", ["waiter_removed", "prefill_removed", "blocked"])
def test_resume_on_next_pass_if_no_mixed_batch(scheduler, reason):
    scheduler.schedule()
    assert not scheduler.throttled
    running = scheduler.running[0]
    assert running.next_decode_eligible_step > scheduler.current_step
    if reason == "waiter_removed":
        scheduler.waiting.clear()
    elif reason == "prefill_removed":
        scheduler.running.clear()

    scheduler.schedule()
    assert not scheduler.throttled
    assert running.next_decode_eligible_step <= scheduler.current_step


@pytest.mark.parametrize(
    "reason", ["lone_long", "full", "empty", "decode", "throttled"]
)
def test_respects_existing_scheduling(scheduler, reason):
    running = scheduler.running[0]
    if reason == "lone_long":
        scheduler.waiting.clear()
        scheduler.waiting.add_request(
            Request("long", [3] * 640, SamplingParams(max_tokens=4), None)
        )
    elif reason == "full":
        scheduler.max_num_active_reqs = 1
    elif reason == "empty":
        scheduler.waiting.clear()
    elif reason == "decode":
        running.is_prefill_chunk = False

    scheduler.schedule(throttle_prefills=reason == "throttled")
    assert scheduler.throttled == (reason == "throttled")
    assert running.next_decode_eligible_step == 0


@pytest.mark.parametrize("kind", ["prefill", "empty", "decode", "mixed", "single_slot"])
def test_only_wait_for_outstanding_solo_prefill(scheduler, kind):
    scheduler.waiting.clear()
    if kind == "single_slot":
        scheduler.max_num_active_reqs = 1
    elif kind == "decode":
        scheduler.running[0].is_prefill_chunk = False
    elif kind == "mixed":
        scheduler.running.append(
            SimpleNamespace(is_prefill_chunk=False, next_decode_eligible_step=0)
        )
    output = SchedulerOutput.make_empty()
    output.total_num_scheduled_tokens = 0 if kind == "empty" else PREFILL_BUDGET
    with (
        patch.object(AsyncScheduler, "schedule", return_value=output),
        patch.object(AsyncScheduler, "should_schedule", return_value=True),
        patch.object(AsyncScheduler, "update_from_output", return_value={}) as update,
    ):
        scheduler.schedule()
        assert scheduler.should_schedule() == (kind != "prefill")
        # A previous step can complete first. A cancellation can empty the queue.
        scheduler.update_from_output(SchedulerOutput.make_empty(), None)
        assert scheduler.should_schedule() == (kind != "prefill")
        scheduler.running.clear()
        scheduler.update_from_output(output, None)
        update.assert_called_with(output, None)
        assert scheduler.should_schedule()
