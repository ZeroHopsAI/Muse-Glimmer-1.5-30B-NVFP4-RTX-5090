#!/usr/bin/env python3
"""Launch Muse Glimmer on four switchless GB10 nodes from spark1."""

import argparse
import csv
import fcntl
import io
import ipaddress
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
RANKS = range(4)
NAME = "muse-glimmer-tp4"
OWNER = "io.muse-glimmer.switchless=tp4"
RUN_LABEL = "io.muse-glimmer.run"
NCCL = "/opt/switchless/libnccl.so.2"
CACHE = "/root/.cache"
NCCL_ENV = {
    "LD_PRELOAD": NCCL,
    "VLLM_NCCL_SO_PATH": NCCL,
    "TORCH_USE_RTLD_GLOBAL": "1",
    "NCCL_SWITCHLESS_RING_ONLY": "1",
    "NCCL_ALGO": "Ring",
    "NCCL_NET": "IB",
    "NCCL_IB_DISABLE": "0",
    "NCCL_IB_HCA": "=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1",
    "NCCL_IB_ADDR_FAMILY": "AF_INET",
    "NCCL_IB_ADDR_RANGE": "10.100.0.0/15",
    "NCCL_IB_ROCE_VERSION_NUM": "2",
    "NCCL_IB_SUBNET_AWARE_ROUTING": "1",
    "NCCL_IB_SUBNET_PREFIX_LEN": "24",
    "NCCL_IB_MERGE_NICS": "0",
    "NCCL_CROSS_NIC": "1",
    "NCCL_IB_EXTENDED_IPV4_GIDS": "1",
    "NCCL_IB_PRESERVE_PCI_DOMAIN": "1",
    "NCCL_IB_ROUTE_DIAGNOSTICS": "1",
    "NCCL_CUMEM_ENABLE": "0",
    "NCCL_IGNORE_CPU_AFFINITY": "1",
    "NCCL_MAX_CTAS": "4",
    "NCCL_NVLS_ENABLE": "0",
    "NCCL_SOCKET_FAMILY": "AF_INET",
    "NCCL_DEBUG": "INFO",
    "NCCL_DEBUG_SUBSYS": "INIT,NET,GRAPH",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
}


def name_for(mode):
    return f"{NAME}-smoke" if mode == "smoke" else NAME


def check_collective(rank, output):
    channels = [line for line in output.splitlines() if "via NET/" in line]
    if not channels or any("via NET/IB/" not in line for line in channels):
        raise RuntimeError(f"spark{rank + 1}: expected NCCL data channels using IB")
    if f"PASS rank={rank} world=4 nccl={NCCL} eager_and_graph=all_reduce,all_gather" not in output:
        raise RuntimeError(f"spark{rank + 1}: missing successful collective check for rank {rank}")


def port_number(env, name, default):
    port = int(env.get(name, default))
    if not 1 <= port <= 65535:
        raise ValueError(f"{name} must be between 1 and 65535")
    return str(port)


@cache
def recipe_settings():
    script = (
        'source "$1" && printf "%s\\n" "$RECIPE_VERSION" "$MODEL_ID" '
        '"$MODEL_REPO" "$MODEL_REVISION" "$DRAFT_REPO" "$DRAFT_REVISION"'
    )
    return subprocess.check_output(
        ["bash", "-c", script, "cluster-config", str(ROOT / "config.sh")], text=True, timeout=10,
    ).splitlines()


def model_settings(env):
    _, model_id, target_repo, target_revision, draft_repo, draft_revision = recipe_settings()
    tokens = int(env.get("DFLASH_TOKENS", "7"))
    if tokens not in (0, 7, 15):
        raise ValueError("DFLASH_TOKENS must be 0, 7, or 15")
    weights = [(target_repo, target_revision)]
    if tokens:
        weights.append((draft_repo, draft_revision))
    return model_id, weights, tokens


def across_nodes(action):
    with ThreadPoolExecutor(max_workers=len(RANKS)) as executor:
        futures = [executor.submit(action, rank) for rank in RANKS]
        results, errors = [], []
        for rank, future in enumerate(futures):
            try:
                results.append(future.result())
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                errors.append(f"spark{rank + 1}: {error}")
    if errors:
        raise RuntimeError("\n".join(errors))
    return results


@contextmanager
def interrupt_on_disconnect():
    previous = {sig: signal.signal(sig, signal.default_int_handler) for sig in (signal.SIGHUP, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def launch_lock():
    cache = Path.home() / ".cache"
    cache.mkdir(exist_ok=True)
    with (cache / f"{NAME}.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another Muse launch or stop is active") from error
        yield


def weight_mount(source, destination):
    fields = ("type=bind", f"source={source}", f"target={destination}", "readonly")
    output = io.StringIO()
    csv.writer(output, lineterminator="\n").writerow(fields)
    return output.getvalue().removesuffix("\n")


def extra_arguments(value, *, prefill_yield=False):
    protected = (
        "--config", "--model", "--served-model-name", "--host", "--port", "--headless", "--api-server-count", "--api-key",
        "--nnodes", "--node-rank", "--master-addr", "--master-port", "--distributed-executor-backend",
        "--tensor-parallel-size", "--pipeline-parallel-size", "--prefill-context-parallel-size",
        "--decode-context-parallel-size", "--disable-custom-all-reduce", "--speculative-config", "--kernel-config",
    )
    args = shlex.split(value)
    for arg in args:
        flag = arg.split("=", 1)[0].replace("_", "-")
        if prefill_yield and flag.startswith("--") and "--scheduler-cls".startswith(flag):
            raise ValueError("--scheduler-cls in SPARK_EXTRA_ARGS conflicts with PREFILL_YIELD=short")
        long_option = flag.startswith("--") and any(option.startswith(flag) for option in protected)
        parallel_option = flag.startswith(("--data-parallel-", "-n", "-r", "-pp", "-tp", "-dp", "-dcp", "-pcp"))
        if long_option or parallel_option:
            raise ValueError(f"{flag} is managed by the cluster launcher")
    return args


class Cluster:
    def __init__(self, env):
        self.env = env
        hosts = env.get("SPARK_HOSTS", "").split()
        try:
            addresses = [ipaddress.IPv4Address(host) for host in hosts]
        except ipaddress.AddressValueError:
            addresses = []
        if len(set(addresses)) != 4 or len(hosts) != 4 or any(
            address.is_loopback or address.is_multicast or address.is_unspecified
            for address in addresses
        ):
            raise ValueError("Set SPARK_HOSTS to four distinct Ethernet IPv4 addresses in spark1 to spark4 order")
        self.hosts = hosts
        self.user = env.get("SPARK_USER", "spark")
        self.iface = env.get("SPARK_IFACE", "enP7s7")
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", self.user):
            raise ValueError("Invalid SPARK_USER")
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,15}", self.iface):
            raise ValueError("Invalid SPARK_IFACE")
        self.image = env.get("SPARK_IMAGE") or f"muse-glimmer-spark:tp4-v{recipe_settings()[0]}"
        self.model_root = env.get("MODEL_ROOT") or str(Path.home() / "models")
        if not Path(self.model_root).is_absolute():
            raise ValueError("MODEL_ROOT must be absolute")
        self.port = port_number(env, "PORT", 8895)
        self.master_port = port_number(env, "MASTER_PORT", 25164)
        self.smoke_port = port_number(env, "SMOKE_PORT", 25165)
        if self.port == self.master_port:
            raise ValueError("PORT and MASTER_PORT must differ")
        self.weights = []
        self.model_id = ""
        self.dflash_tokens = 0

    def require_local_head(self):
        rows = json.loads(self.run(0, "ip", "-j", "-4", "address", "show", "dev", self.iface))
        if not any(addr["local"] == self.hosts[0] for row in rows for addr in row["addr_info"]):
            raise RuntimeError(f"Run from spark1 with {self.hosts[0]} on {self.iface}")

    def command(self, rank, args):
        if rank == 0:
            return list(args)
        return [
            "ssh", "-4", "-T", "-b", self.hosts[0],
            "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
            f"{self.user}@{self.hosts[rank]}", shlex.join(args),
        ]

    def run(self, rank, *args, script=None, merge_errors=False, timeout=60):
        source = {"stdin": subprocess.DEVNULL} if script is None else {"input": script}
        try:
            process = subprocess.run(
                self.command(rank, args), text=True, errors="replace", stdout=subprocess.PIPE, timeout=timeout, check=False,
                stderr=subprocess.STDOUT if merge_errors else subprocess.PIPE, **source,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"{args[0]} timed out") from error
        if process.returncode:
            detail = (process.stderr or process.stdout).strip()
            raise RuntimeError(detail or f"{args[0]} exited with code {process.returncode}")
        return process.stdout.strip()

    def preflight(self, mode):
        script = (ROOT / "spark" / "fabric.py").read_text()

        def check(rank):
            ports = [self.smoke_port] if mode == "smoke" else [self.port, self.master_port]
            config = {
                "host": self.hosts[rank], "iface": self.iface, "ports": ports if rank == 0 else [],
                "name": name_for(mode), "image": self.image,
                "model_root": self.model_root, "weights": self.weights,
            }
            return json.loads(self.run(
                rank, "python3", "-", "--rank", str(rank), "--config", json.dumps(config), script=script,
            ))

        results = across_nodes(check)
        if len({node["image"] for node in results}) != 1:
            details = ", ".join(f"spark{rank + 1}={node['image']}" for rank, node in enumerate(results))
            raise RuntimeError(f"Image IDs differ across nodes: {details}")
        print(f"Preflight passed on spark1 through spark4 with image {results[0]['image']}", flush=True)
        return results

    def serve_args(self, rank):
        utilization = self.env.get("GPU_UTIL", "0.5")
        if not 0 < float(utilization) <= 1:
            raise ValueError("GPU_UTIL must be greater than 0 and at most 1")
        text_only = self.env.get("TEXT_ONLY", "1")
        if text_only not in ("0", "1"):
            raise ValueError("TEXT_ONLY must be 0 or 1")
        command = [
            "serve", "/models/target",
            "--served-model-name", self.model_id,
            "--distributed-executor-backend", "mp", "--data-parallel-backend", "mp",
            "--nnodes", "4", "--node-rank", str(rank), "--tensor-parallel-size", "4",
            "--master-addr", self.hosts[0], "--master-port", self.master_port,
            "--disable-custom-all-reduce",
            "--max-model-len", self.env.get("MAX_MODEL_LEN", "1048576"),
            "--max-num-seqs", self.env.get("MAX_NUM_SEQS", "4"),
            "--max-num-batched-tokens", self.env.get("MAX_NUM_BATCHED_TOKENS", "4096"),
            "--gpu-memory-utilization", utilization,
            "--kv-cache-dtype", self.env.get("KV_CACHE_DTYPE", "auto"),
            "--reasoning-parser", "muse_glimmer", "--tool-call-parser", "muse_glimmer",
            "--enable-auto-tool-choice", "--enable-per-request-metrics", "--enable-prompt-tokens-details",
            "--sse-keep-alive-interval", "15",
        ]
        if rank == 0:
            command += ["--host", "0.0.0.0", "--port", self.port]
        else:
            command += ["--headless"]
        if text_only == "1":
            command += ["--language-model-only"]
        else:
            command += ["--limit-mm-per-prompt", '{"video":0}', "--skip-mm-profiling"]
        # Marlin kept cold greedy responses repeatable in both decode modes.
        backends = {
            "nvfp4_w4a16": self.env.get("NVFP4_W4A16_BACKEND", "marlin"),
            "nvfp4_w4a4": self.env.get("NVFP4_MLP_BACKEND", "auto"),
        }
        selected = {key: value for key, value in backends.items() if value != "auto"}
        if selected:
            command += ["--kernel-config", json.dumps({"linear_backend_per_quant": selected})]
        if self.dflash_tokens:
            speculative = {
                "method": "dflash", "model": "/models/draft",
                "num_speculative_tokens": self.dflash_tokens,
                "draft_sample_method": "probabilistic", "draft_temperature_scale": 1.0,
                "rejection_sample_method": "block",
            }
            command += ["--speculative-config", json.dumps(speculative), "--per-request-spec-decode-metrics", "summary"]
        prefill_yield = self.env.get("PREFILL_YIELD") or "off"
        if prefill_yield == "short":
            command += ["--scheduler-cls", "vllm.v1.core.sched.muse_scheduler.MuseScheduler"]
        elif prefill_yield != "off":
            raise ValueError("PREFILL_YIELD must be off or short")
        return command + extra_arguments(
            self.env.get("SPARK_EXTRA_ARGS", ""), prefill_yield=prefill_yield == "short",
        )

    def docker_run(self, rank, mode, run_id, node, timeout):
        smoke = mode == "smoke"
        environment = NCCL_ENV | {
            "NCCL_SOCKET_IFNAME": f"={self.iface}", "GLOO_SOCKET_IFNAME": self.iface,
            "VLLM_HOST_IP": self.hosts[rank], "MASTER_ADDR": self.hosts[0],
            "MASTER_PORT": self.smoke_port if smoke else self.master_port,
        }
        args = [
            "docker", "run", "--detach", "--pull=never", "--init",
            "--name", name_for(mode), "--label", OWNER, "--label", f"{RUN_LABEL}={run_id}",
            "--network=host", "--ipc=host", "--gpus=all", "--device", "/dev/infiniband",
            "--cap-add=IPC_LOCK", "--ulimit", "memlock=-1:-1",
        ]
        if smoke:
            environment |= {"RANK": str(rank), "WORLD_SIZE": "4"}
            entrypoint, command = "python3", ["/opt/muse/collective.py"]
        else:
            args += ["--volume", f"muse-glimmer-spark-cache:{CACHE}"]
            for source, destination in zip(node["paths"], ("/models/target", "/models/draft")):
                args += ["--mount", weight_mount(source, destination)]
            split_kv = self.env.get("SPARK_SPLIT_KV", "auto") if self.dflash_tokens else "0"
            if split_kv not in ("auto", "0", "1"):
                raise ValueError("SPARK_SPLIT_KV must be auto, 0 or 1")
            fused_prefill = self.env.get("SPARK_FUSED_PREFILL", "0")
            if fused_prefill not in ("0", "1"):
                raise ValueError("SPARK_FUSED_PREFILL must be 0 or 1")
            variant = f"{node['image'].removeprefix('sha256:')[:12]}-k{self.dflash_tokens}-kv{split_kv}"
            if fused_prefill == "1":
                variant += "-fused-prefill"
            environment |= {
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
                "VLLM_USE_RUST_FRONTEND": "0", "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "0",
                "TRITON_CACHE_DIR": f"{CACHE}/triton", "CUDA_CACHE_PATH": f"{CACHE}/nv-compute",
                "VLLM_CACHE_ROOT": f"{CACHE}/vllm/{variant}", "SPARK_SPLIT_KV": split_kv,
                "SPARK_FUSED_PREFILL": fused_prefill,
                "VLLM_ENGINE_READY_TIMEOUT_S": str(timeout),
            }
            entrypoint, command = "vllm", self.serve_args(rank)
        for key, value in environment.items():
            args += ["--env", f"{key}={value}"]
        return args + ["--entrypoint", entrypoint, node["image"], *command]

    def container_id(self, rank, mode, run_id=None, *, owned=True, timeout=60):
        filters = ["--filter", f"name=^/{name_for(mode)}$"]
        if owned:
            filters += ["--filter", f"label={OWNER}"]
        if run_id is not None:
            filters += ["--filter", f"label={RUN_LABEL}={run_id}"]
        return self.run(rank, "docker", "ps", "-aq", "--no-trunc", *filters, timeout=timeout)

    def container_state(self, rank, mode, run_id, deadline):
        container = self.container_id(rank, mode, run_id, timeout=min(20, max(0.1, deadline - time.monotonic())))
        if not container:
            return "absent", None
        state = self.run(
            rank, "docker", "container", "inspect", "--format", "{{.State.Status}} {{.State.ExitCode}}", container,
            timeout=min(20, max(0.1, deadline - time.monotonic())),
        )
        status, code = state.split()
        return status, int(code)

    def show_status(self, rank, mode):
        container = self.container_id(rank, mode, owned=False)
        if not container:
            return "absent"
        labels, state, exit_code = self.run(
            rank, "docker", "container", "inspect", "--format",
            '{{json .Config.Labels}} {{.State.Status}} {{.State.ExitCode}}', container,
        ).rsplit(maxsplit=2)
        metadata = json.loads(labels) or {}
        owner_key, owner_value = OWNER.split("=", 1)
        if metadata.get(owner_key) != owner_value:
            return f"name conflict with container {container[:12]}"
        return f"{state} (exit {exit_code})" if state != "running" else state

    def logs(self, rank, mode, tail, run_id=None):
        container = self.container_id(rank, mode, run_id)
        if container:
            return self.run(rank, "docker", "logs", "--tail", str(tail), container, merge_errors=True)
        return "No matching container"

    def remove(self, rank, mode, run_id=None):
        container = self.container_id(rank, mode, run_id)
        if not container:
            return "No matching container"
        if run_id is None:
            self.run(rank, "docker", "stop", "--time", "15", container)
        self.run(rank, "docker", "rm", "--force", container)
        return "Stopped"

    def wait(self, mode, run_id, timeout):
        deadline = time.monotonic() + timeout
        smoke = mode == "smoke"
        opener = build_opener(ProxyHandler({}))
        url = f"http://{self.hosts[0]}:{self.port}"
        while True:
            states = across_nodes(lambda rank: self.container_state(rank, mode, run_id, deadline))
            for rank, (state, code) in enumerate(states):
                if state != "running" and not (smoke and state == "exited" and code == 0):
                    raise RuntimeError(f"spark{rank + 1}: {name_for(mode)} is {state} (exit {code})")
            if smoke:
                if all(state == "exited" for state, _ in states):
                    return
            else:
                try:
                    remaining = max(0.1, deadline - time.monotonic())
                    with opener.open(url + "/health", timeout=min(remaining, 3)):
                        pass
                    remaining = max(0.1, deadline - time.monotonic())
                    with opener.open(url + "/v1/models", timeout=min(remaining, 3)) as response:
                        if any(model["id"] == self.model_id for model in json.load(response)["data"]):
                            return
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"{mode} timed out after {timeout} seconds")
            time.sleep(min(2, remaining))

    def launch(self, mode, timeout):
        run_id = uuid4().hex
        launching = False
        try:
            with launch_lock():
                nodes = self.preflight(mode)
                commands = [self.docker_run(rank, mode, run_id, nodes[rank], timeout) for rank in RANKS]
                launching = True
                across_nodes(lambda rank: self.run(rank, *commands[rank]))
            self.wait(mode, run_id, timeout)
            if mode == "smoke":
                logs = across_nodes(lambda rank: self.logs(rank, mode, "all", run_id))
                for rank, output in enumerate(logs):
                    check_collective(rank, output)
                print_results(logs)
                across_nodes(lambda rank: self.remove(rank, mode, run_id))
                print("All four ranks passed the switchless NCCL smoke test")
            else:
                print(f"{self.model_id} is ready at http://{self.hosts[0]}:{self.port}")
        except BaseException:
            if launching:
                self.failed_launch(mode, run_id)
            raise

    def failed_launch(self, mode, run_id):
        def get_logs(rank):
            try:
                return self.logs(rank, mode, 100, run_id)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                return f"Failed to read logs: {error}"

        try:
            print_results(across_nodes(get_logs), file=sys.stderr)
        finally:
            try:
                across_nodes(lambda rank: self.remove(rank, mode, run_id))
            except RuntimeError as error:
                print(f"Cleanup failed:\n{error}", file=sys.stderr)


def print_results(results, *, file=None):
    for rank, result in enumerate(results):
        print(f"[spark{rank + 1}] {result}", file=file, flush=True)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("preflight").add_argument("--weights", action="store_true")
    for action, timeout in (("start", 900), ("smoke", 120)):
        subparser = actions.add_parser(action)
        subparser.add_argument("--dry-run", action="store_true")
        subparser.add_argument("--timeout", type=positive_int, default=timeout)
    for action in ("status", "logs", "stop"):
        subparser = actions.add_parser(action)
        subparser.add_argument("--smoke", action="store_true")
        if action == "logs":
            subparser.add_argument("--tail", type=positive_int, default=100)
    options = parser.parse_args(argv)
    try:
        cluster = Cluster(os.environ)
        action = options.action
        if not getattr(options, "dry_run", False):
            cluster.require_local_head()
        if action == "start" or (action == "preflight" and options.weights):
            cluster.model_id, cluster.weights, cluster.dflash_tokens = model_settings(os.environ)
        if action == "preflight":
            cluster.preflight("start")
        elif action in ("start", "smoke"):
            if options.dry_run:
                paths = [str(Path(cluster.model_root) / repo) for repo, _ in cluster.weights]
                node = {"image": cluster.image, "paths": paths}
                for rank in RANKS:
                    args = cluster.docker_run(rank, action, "RUN_ID", node, options.timeout)
                    print(shlex.join(cluster.command(rank, args)))
            else:
                with interrupt_on_disconnect():
                    cluster.launch(action, options.timeout)
        else:
            mode = "smoke" if options.smoke else "start"
            if action == "status":
                results = across_nodes(lambda rank: cluster.show_status(rank, mode))
            elif action == "logs":
                results = across_nodes(lambda rank: cluster.logs(rank, mode, options.tail))
            else:
                with launch_lock():
                    results = across_nodes(lambda rank: cluster.remove(rank, mode))
            print_results(results)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
