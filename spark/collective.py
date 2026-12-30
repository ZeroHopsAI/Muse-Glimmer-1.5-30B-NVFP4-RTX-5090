"""Exercise the Spark TP4 NCCL runtime without loading model weights."""

import ctypes
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

NCCL = Path("/opt/switchless/libnccl.so.2")
PAYLOAD_BYTES = (13 * 1024, 104 * 1024, 208 * 1024, 52 * 1024**2)


class DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


def check_nccl():
    if os.environ.get("VLLM_NCCL_SO_PATH") != str(NCCL):
        raise RuntimeError(f"VLLM_NCCL_SO_PATH must be {NCCL}")
    expected = NCCL.resolve(strict=True)
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/") and "libnccl.so" in fields[5]:
            mapped.add(Path(fields[5]).resolve())
    if expected not in mapped:
        raise RuntimeError(f"{expected} is not mapped. NCCL mappings: {sorted(map(str, mapped))}")

    # Check symbol interposition even when the PyTorch wheel also maps stock NCCL.
    process = ctypes.CDLL(None)
    dladdr = ctypes.CDLL("libdl.so.2").dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    for name in ("ncclAllReduce", "ncclAllGather"):
        symbol = ctypes.cast(getattr(process, name), ctypes.c_void_p)
        info = DlInfo()
        if not dladdr(symbol, ctypes.byref(info)) or not info.dli_fname:
            raise RuntimeError(f"could not resolve {name}")
        resolved = Path(os.fsdecode(info.dli_fname)).resolve()
        if resolved != expected:
            raise RuntimeError(f"{name} resolves to {resolved}, expected {expected}")
    return expected


def check_payload(rank, world, size):
    reduction = torch.empty(size // 2, dtype=torch.bfloat16, device="cuda")
    source = torch.empty_like(reduction)
    gathered = torch.empty((world, source.numel()), dtype=source.dtype, device=source.device)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def collect():
        dist.all_reduce(reduction)
        dist.all_gather_into_tensor(gathered.view(-1), source)

    def check(mode, operation, scale):
        value = scale * (1 << rank)
        reduction.fill_(value)
        source.fill_(value)
        gathered.fill_(-1)
        begin.record()
        operation()
        end.record()
        end.synchronize()

        expected = scale * ((1 << world) - 1)
        if not reduction.eq(expected).all().item():
            raise RuntimeError(f"rank {rank}: {mode} all-reduce of {size} bytes expected {expected}")
        for peer, row in enumerate(gathered):
            expected = scale * (1 << peer)
            if not row.eq(expected).all().item():
                raise RuntimeError(f"rank {rank}: {mode} all-gather of {size} bytes from rank {peer} expected {expected}")
        return begin.elapsed_time(end)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        check("eager warmup", collect, 1)
        eager_ms = check("eager", collect, 2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        collect()
    torch.cuda.current_stream().wait_stream(stream)
    check("graph replay", graph.replay, 3)
    graph_ms = check("graph replay", graph.replay, 4)
    print(f"rank={rank} payload_bytes={size} eager_pair_ms={eager_ms:.3f} graph_pair_ms={graph_ms:.3f}", flush=True)


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 4 or rank not in range(world):
        raise RuntimeError(f"expected four ranks numbered 0 to 3, found rank={rank} world={world}")
    nccl = check_nccl()
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(seconds=60))
    try:
        for size in PAYLOAD_BYTES:
            check_payload(rank, world, size)
        dist.barrier(device_ids=[0])
    finally:
        dist.destroy_process_group()
    print(f"PASS rank={rank} world={world} nccl={nccl} eager_and_graph=all_reduce,all_gather", flush=True)


if __name__ == "__main__":
    main()
