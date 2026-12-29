import ctypes
import mmap
import os
from threading import Event
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.config.vllm import VllmConfig
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import dynamic_ram
from vllm.v1.kv_offload.cpu import manager as cpu_manager

PAGE_BYTES = mmap.PAGESIZE


def resident_pages(pool):
    pages = len(pool.mapping) // PAGE_BYTES
    status = (ctypes.c_ubyte * pages)()
    libc = ctypes.CDLL(None, use_errno=True)
    address = ctypes.c_void_p(pool.rows(0, 1).base)
    length = ctypes.c_size_t(pages * PAGE_BYTES)
    assert libc.mincore(address, length, status) == 0
    return sum(value & 1 for value in status)


def test_expandable_segments_with_native_offload(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            enable_sleep_mode=False, enable_cumem_allocator=False
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both"
        ),
    )
    assert config.kv_transfer_config.kv_cache_access() == KVCacheAccess.IN_PROCESS
    VllmConfig._verify_kv_transfer_compat(config)

    config.kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector", kv_role="kv_both"
    )
    assert config.kv_transfer_config.kv_cache_access() != KVCacheAccess.IN_PROCESS
    with pytest.raises(ValueError, match="incompatible.*expandable_segments"):
        VllmConfig._verify_kv_transfer_compat(config)
    config.model_config.enable_cumem_allocator = True
    VllmConfig._verify_kv_transfer_compat(config)


@pytest.mark.parametrize(
    ("connector", "role", "expected"),
    [
        ("OffloadingConnector", "kv_both", False),
        ("SimpleCPUOffloadConnector", "kv_both", False),
        ("NixlConnector", "kv_consumer", True),
        ("NixlConnector", "kv_both", True),
        ("NixlConnector", "kv_producer", False),
    ],
)
def test_multimodal_embedding_inputs_follow_disaggregated_consumers(
    connector, role, expected
):
    transfer = KVTransferConfig(kv_connector=connector, kv_role=role)
    multimodal = SimpleNamespace(
        language_model_only=False,
        enable_mm_embeds=False,
        allow_missing_mm_embeddings=False,
    )
    config = SimpleNamespace(
        ec_transfer_config=None,
        kv_transfer_config=transfer,
        model_config=SimpleNamespace(multimodal_config=multimodal),
    )
    VllmConfig._resolve_mm_embedding_inputs(config)
    assert transfer.is_disaggregated_kv_consumer is expected
    assert multimodal.allow_missing_mm_embeddings is expected
    assert multimodal.enable_mm_embeds is expected


@pytest.mark.parametrize("size", [None, 8.5])
def test_native_offload_configuration_is_opt_in(monkeypatch, size):
    monkeypatch.setenv("VLLM_MUSE_KV_OFFLOAD_DYNAMIC", "1")
    monkeypatch.setenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "0")
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_offloading_size=size, kv_offloading_backend="native"
        ),
        parallel_config=SimpleNamespace(distributed_executor_backend="uni"),
        kv_transfer_config=None,
    )
    VllmConfig._post_init_kv_transfer_config(config)
    if size is None:
        assert config.kv_transfer_config is None
    else:
        assert config.kv_transfer_config.kv_connector == "OffloadingConnector"
        assert config.kv_transfer_config.kv_connector_extra_config == {
            "cpu_bytes_to_use": size * (1 << 30),
            "dynamic_ram": True,
        }


def test_prompt_logprob_chunk_size():
    from vllm.v1.worker.gpu.sample.prompt_logprob import CHUNK_SIZE

    assert CHUNK_SIZE == 128


class FakeRegistrar:
    def __init__(self):
        self.pinned = {}
        self.unregistered = Event()
        self.fail_register = False
        self.fail_unregister = False

    def register_host(self, address, length):
        assert address not in self.pinned
        if self.fail_register:
            return False
        self.pinned[address] = length
        return True

    def unregister_host(self, address):
        if self.fail_unregister:
            return False
        del self.pinned[address]
        self.unregistered.set()
        return True


@pytest.fixture
def elastic_pool(monkeypatch):
    available = SimpleNamespace(bytes=100 * PAGE_BYTES)
    monkeypatch.setattr(dynamic_ram, "mem_available_bytes", lambda: available.bytes)
    monkeypatch.setattr(dynamic_ram, "POLL_INTERVAL_S", 0.01)
    registrar = FakeRegistrar()
    pool = dynamic_ram.DynamicSlabPool(
        4, PAGE_BYTES, 2 * PAGE_BYTES, registrar, slab_bytes=2 * PAGE_BYTES
    )
    manager = cpu_manager.CPUOffloadingManager(4, dynamic_pool=pool)
    try:
        yield pool, manager, registrar, available
    finally:
        manager.shutdown()
        pool.close()
        assert pool.pinned_bytes == 0
        assert pool.mapping.closed
        assert not registrar.pinned


def test_elastic_growth_eviction_and_idle_pressure_shrink(elastic_pool):
    pool, manager, registrar, available = elastic_pool
    ctx = ReqContext("request")
    keys = [make_offload_key(bytes([i]), 0) for i in range(5)]

    def store(offered):
        positions = [32 * (i + 1) for i in range(len(offered))]
        writer = ReqContext(offered[0].hex())
        transfer = manager.prepare_store(
            offered, positions, writer, trigger=StoreTrigger.ON_COMPUTE
        )
        assert transfer is not None
        assert transfer.keys_to_store == offered
        manager.complete_store(
            offered, positions, writer, trigger=StoreTrigger.ON_COMPUTE
        )
        return transfer

    with manager.lock:
        assert pool.pinned_bytes == 0
        assert resident_pages(pool) == 0
        assert not registrar.pinned
        store(keys[:2])
        assert pool.pinned_bytes == 2 * PAGE_BYTES
        store(keys[2:4])
        assert pool.pinned_bytes == 4 * PAGE_BYTES
        assert resident_pages(pool) == 4
        assert store(keys[4:]).evicted_keys == keys[1:2]
        assert list(manager.lookup(keys, ctx)) == [
            LookupResult.HIT,
            LookupResult.MISS,
            LookupResult.HIT,
            LookupResult.HIT,
            LookupResult.HIT,
        ]
        manager.prepare_load(keys[:1], [32], ctx)
        available.bytes = PAGE_BYTES

    assert registrar.unregistered.wait(timeout=3)
    with manager.lock:
        assert pool.pinned_bytes == 2 * PAGE_BYTES
        assert resident_pages(pool) == 2
        assert list(manager.lookup(keys[:4], ctx)) == [
            LookupResult.HIT,
            LookupResult.MISS,
            LookupResult.MISS,
            LookupResult.MISS,
        ]
        available.bytes = 100 * PAGE_BYTES
        manager.complete_load(keys[:1], ctx)

    with manager.lock:
        store(keys[2:4])
        assert pool.pinned_bytes == 4 * PAGE_BYTES


def test_elastic_resize_respects_failed_registrations_and_reset_fence(elastic_pool):
    pool, manager, registrar, available = elastic_pool
    pool.stop_governor()
    ctx = ReqContext("reset")
    key = make_offload_key(b"key", 0)
    with manager.lock:
        registrar.fail_register = True
        denied = manager.prepare_store(
            [key], [32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert denied.keys_to_retry == [key]
        assert pool.pinned_bytes == 0
        registrar.fail_register = False
        pending = manager.prepare_store(
            [key], [32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert pending.keys_to_store == [key]
        manager.reset_cache()

    available.bytes = 0
    manager._reclaim_slabs()
    assert pool.pinned_bytes == 2 * PAGE_BYTES
    with manager.lock:
        manager.on_reset_flushed()
    registrar.fail_unregister = True
    manager._reclaim_slabs()
    assert pool.pinned_bytes == 2 * PAGE_BYTES
    registrar.fail_unregister = False
    manager._reclaim_slabs()
    assert pool.pinned_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_elastic_cuda_packed_blnhc_roundtrip(monkeypatch):
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
        GPULoadStoreSpec,
    )
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    available = SimpleNamespace(bytes=1 << 40)
    monkeypatch.setattr(dynamic_ram, "mem_available_bytes", lambda: available.bytes)
    monkeypatch.setattr(dynamic_ram, "POLL_INTERVAL_S", 0.01)
    blocks = 20
    expected = torch.randint(0, 256, (blocks, 2, 16, 2, 64), dtype=torch.uint8)
    packed = expected.to("cuda")
    page_bytes = packed[0].numel()
    row_bytes = ((page_bytes + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
    config = OffloadingConfig(
        groups=(OffloadingGroupConfig(32, ("packed",), 0),),
        worker_kv_bytes_per_block=page_bytes,
        enable_kv_cache_events=False,
        extra_config={"cpu_bytes_to_use": blocks * row_bytes, "dynamic_ram": True},
        engine_id="elastic-cuda-test",
        model=OffloadingModelConfig("test", "nvfp4"),
        cache=OffloadingCacheConfig(32, 1),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=1,
            local_world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
        kv_cache_layout="BLNHC",
    )
    canonical = CanonicalKVCaches(
        [CanonicalKVCacheTensor(packed.view(torch.int8).flatten(1), page_bytes)],
        [[CanonicalKVCacheRef(0, page_bytes)]],
    )
    worker = CPUOffloadingSpec(config).get_worker(canonical)
    pool = dynamic_ram.worker_pools[config.engine_id]
    manager = CPUOffloadingSpec(config).get_manager(None)
    unregistered = Event()
    unregister = pool.registrar.unregister_host

    def observe_unregister(address):
        success = unregister(address)
        if success:
            unregistered.set()
        return success

    monkeypatch.setattr(pool.registrar, "unregister_host", observe_unregister)
    try:
        assert pool.pinned_bytes == 0
        ctx = ReqContext("cuda-copy")
        ids = list(range(blocks))
        keys = [make_offload_key(bytes([i]), 0) for i in ids]
        positions = [32 * (i + 1) for i in ids]
        device = resolve_device_pointers(
            GPULoadStoreSpec(ids, (blocks,), (0,)), canonical
        )

        with manager.lock:
            store = manager.prepare_store(
                keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE
            )
        assert store.keys_to_store == keys
        assert pool.pinned_bytes == blocks * row_bytes
        assert worker.submit_store(1, device, store.store_spec)
        worker.wait({1})
        assert [
            (result.job_id, result.success) for result in worker.get_finished()
        ] == [(1, True)]

        packed.zero_()
        with manager.lock:
            manager.complete_store(
                keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            load = manager.prepare_load(keys, positions, ctx)
        assert worker.submit_load(2, load, device)
        worker.wait({2})
        assert [
            (result.job_id, result.success) for result in worker.get_finished()
        ] == [(2, True)]
        with manager.lock:
            manager.complete_load(keys, ctx)
        assert torch.equal(packed.cpu(), expected)

        available.bytes = 0
        assert unregistered.wait(timeout=3)
        with manager.lock:
            assert pool.pinned_bytes == 0
            assert resident_pages(pool) == 0
            available.bytes = 1 << 40
            regrown = manager.prepare_store(
                keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE
            )
        assert regrown.keys_to_store == keys
        assert pool.pinned_bytes == blocks * row_bytes
    finally:
        worker.shutdown()
        manager.shutdown()
    assert pool.pinned_bytes == 0
    assert pool.mapping.closed
