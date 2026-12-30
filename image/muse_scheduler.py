"""Let interactive requests progress during chunked prefill."""

from weakref import ReferenceType, ref

from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request


class MuseScheduler(AsyncScheduler):
    _prefill_in_flight: SchedulerOutput | None = None
    _decode_steps = 24
    _remaining = 0
    _blocked: Request | None = None
    _unready: Request | None = None
    _bypassed_head: ReferenceType[Request] | None = None

    def should_schedule(self) -> bool:
        return self._prefill_in_flight is None and super().should_schedule()

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        if self._prefill_in_flight is scheduler_output:
            self._prefill_in_flight = None
        return super().update_from_output(scheduler_output, model_runner_output)

    def _reservation(self, r: Request) -> int:
        # Keep a rolling allowance for requested output in addition to the prompt.
        return min(
            self.max_model_len,
            r.num_prompt_tokens + r.max_tokens,
            r.num_tokens + 2 * self.max_num_scheduled_tokens,
        )

    def _wait_for_prefix(self, incoming: Request) -> bool:
        """Retain a shared junction before sparse sliding-window blocks expire."""
        if (
            incoming.num_tokens <= self.max_num_scheduled_tokens
            or not self.kv_cache_manager.prefix_cache_lookup_enabled(incoming)
            or incoming.resumable
        ):
            return False

        size = self.hash_block_size
        hashes = incoming.block_hashes
        limit = min(incoming.get_max_cache_hit_length() // size, len(hashes))
        for leader in self.running:
            # Newly admitted partial prompts get is_prefill_chunk only after
            # this scheduling pass. Check their computed length as well.
            if (
                leader.num_computed_tokens >= leader.num_prompt_tokens
                and not leader.is_prefill_chunk
            ):
                continue
            start = leader.num_computed_tokens // size
            end = min(limit, len(leader.block_hashes))
            if start >= end or leader.block_hashes[start] != hashes[start]:
                continue

            # A previous waiter may have been cancelled. Find this waiter's
            # first differing block in the chained hashes, including salt and
            # multimodal keys, before the next chunk drops the SWA state.
            start += 1
            while start < end:
                mid = (start + end) // 2
                if leader.block_hashes[mid] == hashes[mid]:
                    start = mid + 1
                else:
                    end = mid
            leader.shared_prefix_boundary = start * size
            return True
        return False

    def _can_admit(self, incoming: Request) -> bool:
        if self._wait_for_prefix(incoming):
            return False

        size = self.cache_config.block_size
        blocks = sum(
            cdiv(self._reservation(r), size) for r in (*self.running, incoming)
        )
        if blocks * size <= (self.cache_config.kv_cache_size_tokens or 0):
            return True

        # Logical sizes can overstate physical demand for shared prefixes. Ask
        # the same allocator as vLLM without touching blocks or emitting events.
        cache = self.kv_cache_manager
        if (
            not cache.prefix_cache_lookup_enabled(incoming)
            or incoming.num_computed_tokens
            or incoming.resumable
        ):
            return False
        free = cache.get_num_free_blocks() - sum(
            cache.get_request_remaining_blocks(r, self._reservation(r) - r.num_tokens)
            for r in self.running
        )
        if free <= 0:
            return False
        limit = incoming.get_max_cache_hit_length()
        if self.prefill_chunk_alignment > 1:
            limit = max(0, limit - 1)
        hits, count, _ = cache.coordinator.find_longest_cache_hit(
            incoming.block_hashes, limit, incoming.num_tokens
        )
        needed = cache.coordinator.get_num_blocks_to_allocate(
            request_id=incoming.request_id,
            num_tokens=self._reservation(incoming),
            new_computed_blocks=hits,
            num_encoder_tokens=0,
            total_computed_tokens=count,
            num_local_computed_tokens=count,
            num_tokens_main_model=incoming.num_tokens,
            apply_admission_cap=True,
            prefill_end=incoming.num_prompt_tokens,
            num_prompt_tokens=incoming.num_prompt_tokens,
        )
        return needed <= free

    def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
        self._unready = None
        queue = super()._next_waiting_queue(take_async_kv)
        # Recheck the actual head after every admission or skipped waiter
        # (e.g. a request whose structured output grammar is still compiling).
        if not self.running or not queue:
            return queue
        head = queue.peek_request()
        if not self._can_start_waiting(head):
            # Let vLLM report failed grammars and skip pending requests.
            self._unready = head
            return queue
        if self._blocked is not None:
            if head is self._blocked:
                return queue
            if head.num_tokens > self.max_num_scheduled_tokens:
                return FCFSRequestQueue()
        return queue if self._can_admit(head) else FCFSRequestQueue()

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        # The base scheduler restores skipped requests at the front of the queue.
        if request is self._blocked:
            return False
        # A grammar can finish between checking readiness and promotion.
        # Defer that request until it has passed the capacity check.
        return (
            super()._handle_blocked_waiting_request(request)
            and request is not self._unready
        )

    def _can_yield(self, has_prefill: bool) -> bool:
        if (
            not self.running
            or not self.waiting
            or len(self.running) >= self.max_num_active_reqs
        ):
            return False
        ready = (r for r in self.waiting if self._can_start_waiting(r))
        head = next(ready, None)
        if head is None or not (
            has_prefill or head.num_tokens > self.max_num_scheduled_tokens
        ):
            return False
        if self._can_admit(head):
            return True
        if (
            has_prefill
            and head.num_tokens > self.max_num_scheduled_tokens
            and self.policy == SchedulingPolicy.FCFS
            and (self._bypassed_head is None or self._bypassed_head() is not head)
        ):
            # One short group may pass a long prompt blocked on cache or capacity.
            second = next(ready, None)
            if (
                second is not None
                and second.num_tokens <= self.max_num_scheduled_tokens
                and self._can_admit(second)
            ):
                self._blocked = head
                return True
        return False

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if throttle_prefills:
            return super().schedule(throttle_prefills=True)

        prefills = [r for r in self.running if r.is_prefill_chunk]
        mixed = 0 < len(prefills) < len(self.running)
        if self._remaining:
            # Return to normal scheduling on a failed admission or cancellation.
            self._remaining = self._remaining - 1 if mixed else 0
        elif mixed:
            self._remaining = self._decode_steps
        elif self._can_yield(bool(prefills)):
            # Let vLLM check cache hits and admit the next FIFO request once.
            self._remaining = self._decode_steps + 1

        # Alternate a full prefill step with a bounded number of decode steps.
        # The base scheduler can ignore throttle_prefills at capacity.
        if self._remaining:
            deferred = prefills or self.running
        elif mixed:
            deferred = [r for r in self.running if not r.is_prefill_chunk]
        else:
            deferred = ()
        # The parent increments current_step before testing eligibility.
        for request in deferred:
            request.next_decode_eligible_step = max(
                request.next_decode_eligible_step, self.current_step + 2
            )
        try:
            output = super().schedule()
            if self._blocked is not None and output.total_num_scheduled_tokens:
                self._bypassed_head = ref(self._blocked)
        finally:
            self._blocked = None
            self._unready = None
        if (
            self.max_num_active_reqs > 1
            and len(self.running) == 1
            and self.running[0].is_prefill_chunk
            and output.total_num_scheduled_tokens
        ):
            # Recheck arrivals after this chunk even if a long waiter is blocked.
            # Decode and mixed batches keep the normal asynchronous pipeline.
            self._prefill_in_flight = output
        return output
