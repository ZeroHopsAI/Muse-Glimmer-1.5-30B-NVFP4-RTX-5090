import contextlib
import io
import json
import os
import shlex
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from spark import cluster, fabric

HOSTS = "192.0.2.1 192.0.2.2 192.0.2.3 192.0.2.4"


class SparkClusterTests(unittest.TestCase):
    def setUp(self):
        self.launcher = cluster.Cluster({"SPARK_HOSTS": HOSTS})
        self.launcher.model_id = "muse-glimmer-1.5-30b-nvfp4"
        self.node = {"image": "sha256:image", "paths": ["/home/spark/Model files/target"]}

    def test_all_ranks_use_the_installers_absolute_model_root(self):
        self.assertEqual(self.launcher.model_root, str(Path.home() / "models"))
        with self.assertRaisesRegex(ValueError, "MODEL_ROOT must be absolute"):
            cluster.Cluster({"SPARK_HOSTS": HOSTS, "MODEL_ROOT": "models"})

    def test_tp4_commands(self):
        for rank, host in enumerate(HOSTS.split()):
            with self.subTest(rank=rank):
                args = self.launcher.docker_run(rank, "start", "run-id", self.node, 90)
                command = self.launcher.command(rank, args)
                if rank == 0:
                    self.assertEqual(command[0], "docker")
                    self.assertEqual(args[args.index("--host") + 1], "0.0.0.0")
                    self.assertEqual(args[args.index("--port") + 1], "8895")
                    self.assertNotIn("--headless", args)
                else:
                    self.assertEqual(command[0], "ssh")
                    self.assertEqual(command[-2], f"spark@{host}")
                    self.assertIn("BatchMode=yes", command)
                    self.assertIn("StrictHostKeyChecking=yes", command)
                    self.assertEqual(shlex.split(command[-1]), args)
                    self.assertIn("--headless", args)
                    self.assertNotIn("--port", args)
                for flag, value in {
                    "--node-rank": str(rank), "--nnodes": "4", "--tensor-parallel-size": "4",
                    "--master-addr": "192.0.2.1", "--master-port": "25164",
                    "--distributed-executor-backend": "mp",
                    "--kv-cache-dtype": "auto", "--max-model-len": "1048576", "--gpu-memory-utilization": "0.5",
                    "--entrypoint": "vllm",
                }.items():
                    self.assertEqual(args[args.index(flag) + 1], value)
                for argument in (
                    "type=bind,source=/home/spark/Model files/target,target=/models/target,readonly",
                    "LD_PRELOAD=/opt/switchless/libnccl.so.2", "VLLM_NCCL_SO_PATH=/opt/switchless/libnccl.so.2",
                    "NCCL_IB_ADDR_RANGE=10.100.0.0/15", "NCCL_ALGO=Ring", f"VLLM_HOST_IP={host}",
                    "--disable-custom-all-reduce", "--language-model-only", "--enable-per-request-metrics",
                ):
                    self.assertIn(argument, args)
                self.assertNotIn("--speculative-config", args)
                config = json.loads(args[args.index("--kernel-config") + 1])
                self.assertEqual(config["linear_backend_per_quant"], {"nvfp4_w4a16": "marlin"})

    def test_image_and_kernel_backend_controls(self):
        self.launcher.env.update(TEXT_ONLY="0", NVFP4_MLP_BACKEND="humming", NVFP4_W4A16_BACKEND="humming")
        args = self.launcher.serve_args(0)
        self.assertNotIn("--language-model-only", args)
        self.assertEqual(json.loads(args[args.index("--limit-mm-per-prompt") + 1]), {"video": 0})
        config = json.loads(args[args.index("--kernel-config") + 1])
        self.assertEqual(config["linear_backend_per_quant"], {"nvfp4_w4a16": "humming", "nvfp4_w4a4": "humming"})
        self.launcher.env.update(NVFP4_W4A16_BACKEND="auto", NVFP4_MLP_BACKEND="auto")
        self.assertNotIn("--kernel-config", self.launcher.serve_args(0))
        self.launcher.env.update(TEXT_ONLY="false")
        with self.assertRaisesRegex(ValueError, "TEXT_ONLY"):
            self.launcher.serve_args(0)

    def test_smoke_is_weightless_and_uses_its_own_name_and_port(self):
        self.launcher.env.update(PREFILL_YIELD="short", SPARK_FUSED_PREFILL="1")
        args = self.launcher.docker_run(2, "smoke", "run-id", self.node, 90)
        self.assertIn("muse-glimmer-tp4-smoke", args)
        self.assertIn("MASTER_PORT=25165", args)
        self.assertIn("RANK=2", args)
        self.assertIn("WORLD_SIZE=4", args)
        self.assertNotIn("--mount", args)
        self.assertNotIn("--scheduler-cls", args)
        self.assertNotIn("SPARK_FUSED_PREFILL=1", args)
        self.assertEqual(args[-4:], ["--entrypoint", "python3", "sha256:image", "/opt/muse/collective.py"])

    def test_smoke_requires_correct_rank_results_and_only_ib_channels(self):
        line = "PASS rank=2 world=4 nccl=/opt/switchless/libnccl.so.2 eager_and_graph=all_reduce,all_gather"
        logs = "Channel 00/0 via NET/IB/0\n" + line
        cluster.check_collective(2, logs)
        with self.assertRaisesRegex(RuntimeError, "missing successful collective check"):
            cluster.check_collective(3, logs)
        for bad in (line, logs + "\nChannel 01/0 via NET/Socket/0"):
            with self.assertRaisesRegex(RuntimeError, "using IB"):
                cluster.check_collective(2, bad)

    def test_default_dflash_and_plain_fallback(self):
        for overrides, tokens in (({}, 7), ({"DFLASH_TOKENS": "0"}, 0)):
            output = io.StringIO()
            with (
                patch.dict(os.environ, {"SPARK_HOSTS": HOSTS, **overrides}, clear=True),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(cluster.main(["start", "--dry-run"]), 0)
            commands = output.getvalue().splitlines()
            self.assertEqual(len(commands), 4)
            for rank, command in enumerate(commands):
                args = shlex.split(command)
                if rank:
                    args = shlex.split(args[-1])
                self.assertEqual(args.count("--mount"), 2 if tokens else 1)
                self.assertEqual("--speculative-config" in args, bool(tokens))
                self.assertNotIn("--scheduler-cls", args)
                self.assertIn("SPARK_SPLIT_KV=auto" if tokens else "SPARK_SPLIT_KV=0", args)
                self.assertIn("SPARK_FUSED_PREFILL=0", args)
                if tokens:
                    spec = json.loads(args[args.index("--speculative-config") + 1])
                    self.assertEqual(spec["num_speculative_tokens"], tokens)
        with self.assertRaisesRegex(ValueError, "DFLASH_TOKENS"):
            cluster.model_settings({"DFLASH_TOKENS": "8"})

    def test_prefill_yield_selects_the_same_scheduler_on_all_ranks(self):
        self.launcher.env.update(PREFILL_YIELD="short", SPARK_EXTRA_ARGS="--seed 42")
        for tokens in (0, 7, 15):
            self.launcher.dflash_tokens = tokens
            for rank in cluster.RANKS:
                with self.subTest(tokens=tokens, rank=rank):
                    args = self.launcher.docker_run(rank, "start", "run-id", self.node, 90)
                    self.assertEqual(args.count("--scheduler-cls"), 1)
                    index = args.index("--scheduler-cls")
                    self.assertEqual(args[index + 1], "vllm.v1.core.sched.muse_scheduler.MuseScheduler")
                    self.assertEqual(args[-2:], ["--seed", "42"])

    def test_prefill_yield_validates_mode_and_scheduler_conflicts(self):
        for mode in ("", "off"):
            self.launcher.env.update(PREFILL_YIELD=mode, SPARK_EXTRA_ARGS="--scheduler-cls custom.Scheduler")
            self.assertEqual(self.launcher.serve_args(0)[-2:], ["--scheduler-cls", "custom.Scheduler"])
        self.launcher.env["PREFILL_YIELD"] = "on"
        with self.assertRaisesRegex(ValueError, "PREFILL_YIELD must be off or short"):
            self.launcher.serve_args(0)
        self.launcher.env["PREFILL_YIELD"] = "short"
        for flag in ("--scheduler-cls", "--scheduler_cls", "--scheduler-cl"):
            self.launcher.env["SPARK_EXTRA_ARGS"] = f"{flag}=custom.Scheduler"
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "conflicts with PREFILL_YIELD=short"):
                self.launcher.serve_args(0)

    def test_split_kv_only_for_speculation_and_separate_graph_cache(self):
        for tokens, switch, expected in ((7, "0", "0"), (7, "1", "1"), (15, "auto", "auto"), (0, "1", "0")):
            with self.subTest(tokens=tokens, switch=switch):
                self.launcher.dflash_tokens = tokens
                self.launcher.env["SPARK_SPLIT_KV"] = switch
                args = self.launcher.docker_run(1, "start", "run-id", self.node, 90)
                self.assertIn(f"SPARK_SPLIT_KV={expected}", args)
                self.assertIn(f"VLLM_CACHE_ROOT=/root/.cache/vllm/image-k{tokens}-kv{expected}", args)
        self.launcher.dflash_tokens = 7
        self.launcher.env["SPARK_SPLIT_KV"] = "true"
        with self.assertRaisesRegex(ValueError, "SPARK_SPLIT_KV"):
            self.launcher.docker_run(0, "start", "run-id", self.node, 90)

    def test_fused_prefill_uses_a_separate_graph_cache_on_all_ranks(self):
        self.launcher.dflash_tokens = 7
        for enabled, suffix in (("0", ""), ("1", "-fused-prefill")):
            self.launcher.env["SPARK_FUSED_PREFILL"] = enabled
            for rank in cluster.RANKS:
                with self.subTest(enabled=enabled, rank=rank):
                    args = self.launcher.docker_run(rank, "start", "run-id", self.node, 90)
                    self.assertIn(f"SPARK_FUSED_PREFILL={enabled}", args)
                    self.assertIn(f"VLLM_CACHE_ROOT=/root/.cache/vllm/image-k7-kvauto{suffix}", args)

    def test_fused_prefill_rejects_malformed_settings(self):
        for value in ("", "true", "2", " 1", "01"):
            self.launcher.env["SPARK_FUSED_PREFILL"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "SPARK_FUSED_PREFILL must be 0 or 1"):
                self.launcher.docker_run(0, "start", "run-id", self.node, 90)

    def test_dflash_and_extra_args(self):
        for tokens in (7, 15):
            env = {"DFLASH_TOKENS": str(tokens)}
            model_id, weights, dflash_tokens = cluster.model_settings(env)
            self.assertEqual(model_id, self.launcher.model_id)
            self.assertEqual(len(weights), 2)
            self.assertTrue(weights[1][0].endswith("-assistant"))
            self.launcher.dflash_tokens = dflash_tokens
            self.launcher.env["SPARK_EXTRA_ARGS"] = "--chat-template 'local file; $(false)'"
            node = self.node | {"paths": [*self.node["paths"], "/home/spark/models/draft"]}
            args = self.launcher.docker_run(1, "start", "run-id", node, 90)
            self.assertIn("type=bind,source=/home/spark/models/draft,target=/models/draft,readonly", args)
            spec = json.loads(args[args.index("--speculative-config") + 1])
            self.assertEqual(spec, {
                "method": "dflash", "model": "/models/draft", "num_speculative_tokens": tokens,
                "draft_sample_method": "probabilistic", "draft_temperature_scale": 1.0,
                "rejection_sample_method": "block",
            })
            self.assertEqual(shlex.split(self.launcher.command(1, args)[-1])[-2:],
                             ["--chat-template", "local file; $(false)"])
        for flag in ("--master-addr=127.0.0.1", "-tp 8", "--node_rank 2", "--data_parallel_size=2", "--api-key token"):
            with self.assertRaisesRegex(ValueError, "managed by the cluster launcher"):
                cluster.extra_arguments(flag)

    def test_host_preflight_checks_local_weight_revisions(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "repo"
            target.mkdir()
            (target / "config.json").write_text("{}")
            (target / ".installed-revision").write_text("expected\n")
            (target / "model.safetensors.index.json").write_text('{"weight_map":{"w":"model.safetensors"}}')
            shard = target / "model.safetensors"
            shard.write_bytes(b"fixture")
            config = {
                "host": "192.0.2.1", "iface": "enP7s7", "name": cluster.NAME,
                "image": "muse:latest", "ports": [8895], "weights": [["repo", "expected"]],
                "model_root": directory,
            }
            outputs = {
                "nvidia-smi": "", "ss": "", "findmnt": "ext4",
            }

            def command(args, text, timeout):
                if args[:3] == ("docker", "image", "inspect"):
                    return "sha256:image linux arm64 " + "a" * 64
                if args[0] == "docker":
                    return ""
                if args[0] == "nvidia-smi" and args[1] == "--query-gpu=compute_cap":
                    return "12.1"
                return outputs[args[0]]

            interfaces = {"enP7s7": {"flags": ["LOWER_UP"], "addr_info": [{"local": "192.0.2.1"}]}}
            with (
                patch.object(Path, "is_dir", return_value=True),
                patch.object(subprocess, "check_output", side_effect=command),
            ):
                self.assertEqual(fabric.check_host(config, interfaces), {"image": "sha256:image", "paths": [str(target)]})
                shard.unlink()
                with self.assertRaisesRegex(SystemExit, "missing or extra checkpoint shards"):
                    fabric.check_host(config, interfaces)
                outputs["findmnt"] = "beegfs"
                with self.assertRaisesRegex(SystemExit, "must be on local disk"):
                    fabric.check_host(config, interfaces)
                (target / ".installed-revision").write_text("incorrect\n")
                with self.assertRaisesRegex(SystemExit, "missing the checkpoint at revision expected"):
                    fabric.check_host(config, interfaces)
                outputs["nvidia-smi"] = "123, active-model"
                with self.assertRaisesRegex(SystemExit, "GPU compute processes are already running"):
                    fabric.check_host(config, interfaces)

    def test_preflight_rejects_mismatched_images(self):
        def node_command(rank, *args, script=None):
            self.assertIn("def check_host(", script)
            self.assertEqual(args[:-1], ("python3", "-", "--rank", str(rank), "--config"))
            self.assertEqual(json.loads(args[-1])["weights"], [])
            return json.dumps({"image": f"sha256:{rank}", "paths": []})

        with (
            patch.object(self.launcher, "run", side_effect=node_command),
            self.assertRaisesRegex(RuntimeError, r"Image IDs differ.*spark4=sha256:3"),
        ):
            self.launcher.preflight("smoke")

    def test_partial_launch_only_removes_containers_with_the_current_run_label(self):
        def node_command(rank, *args, **kwargs):
            if args[:2] == ("docker", "run"):
                if rank == 2:
                    raise RuntimeError("name conflict")
                return f"created-{rank}"
            if args[:2] == ("docker", "ps"):
                self.assertIn("label=" + cluster.OWNER, args)
                self.assertIn(f"label={cluster.RUN_LABEL}=current", args)
                return "" if rank == 2 else f"created-{rank}"
            if args[:2] == ("docker", "logs"):
                return "starting"
            self.assertEqual(args, ("docker", "rm", "--force", f"created-{rank}"))
            return ""

        with (
            patch.object(cluster, "launch_lock", contextlib.nullcontext),
            patch.object(cluster, "uuid4", return_value=SimpleNamespace(hex="current")),
            patch.object(self.launcher, "preflight", return_value=[self.node] * 4),
            patch.object(self.launcher, "run", side_effect=node_command) as mocked,
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "spark3: name conflict"),
        ):
            self.launcher.launch("start", 10)
        removed = {call.args[0] for call in mocked.call_args_list if call.args[1:3] == ("docker", "rm")}
        self.assertEqual(removed, {0, 1, 3})

    def test_interrupted_launch_cleans_up_if_logs_are_unreadable(self):
        for sig in (signal.SIGHUP, signal.SIGTERM):
            previous = signal.getsignal(sig)
            with (
                self.subTest(signal=sig),
                patch.object(cluster, "launch_lock", contextlib.nullcontext),
                patch.object(cluster, "uuid4", return_value=SimpleNamespace(hex="cancelled")),
                patch.object(self.launcher, "preflight", return_value=[self.node] * 4),
                patch.object(self.launcher, "run"),
                patch.object(self.launcher, "wait", side_effect=lambda *_, sig=sig: signal.raise_signal(sig)),
                patch.object(self.launcher, "logs", side_effect=UnicodeError("malformed log")),
                patch.object(self.launcher, "remove") as remove,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(KeyboardInterrupt),
                cluster.interrupt_on_disconnect(),
            ):
                self.launcher.launch("start", 10)
            self.assertEqual(signal.getsignal(sig), previous)
            self.assertEqual({call.args for call in remove.call_args_list},
                             {(rank, "start", "cancelled") for rank in range(4)})

    def test_exited_rank_fails_start(self):
        def state(rank, *_):
            return ("exited", 1) if rank == 2 else ("running", 0)

        with (
            patch.object(self.launcher, "container_state", side_effect=state),
            self.assertRaisesRegex(RuntimeError, "spark3: .* exited"),
        ):
            self.launcher.wait("start", "run-id", 1)

    def test_start_requires_both_api_health_and_model_identity(self):
        body = json.dumps({"data": [{"id": self.launcher.model_id}]}).encode()
        with (
            patch.object(self.launcher, "container_state", return_value=("running", 0)),
            patch.object(cluster, "build_opener") as opener,
        ):
            request = opener.return_value.open
            request.side_effect = [io.BytesIO(), io.BytesIO(body)]
            self.launcher.wait("start", "run-id", 1)
            self.assertEqual([call.args[0] for call in request.call_args_list], [
                "http://192.0.2.1:8895/health", "http://192.0.2.1:8895/v1/models",
            ])


if __name__ == "__main__":
    unittest.main()
