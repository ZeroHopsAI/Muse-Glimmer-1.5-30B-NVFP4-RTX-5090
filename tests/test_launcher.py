import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.env = {"PATH": f"{home}:/usr/bin:/bin", "HOME": str(home), "ROOT": str(ROOT)}
        # Stub every command that touches the host's runtime or GPU.
        for name, body in {
            "nvidia-smi": "echo 32000",
            "curl": "exit 1",
            "ps": 'echo "${TEST_CLIENT:-}"',
            "docker": """
                source "$ROOT/config.sh"
                case "$1 $2" in
                    "image inspect") if [[ "$4" == *base-image* ]]; then
                          echo "$BASE_IMAGE"
                        else
                          echo "${TEST_RECIPE:-$RECIPE_VERSION}"
                        fi ;;
                    "ps -a") echo "${TEST_CONTAINER:-}" ;;
                    "rm -f") echo "$3" >> "$HOME/removed" ;;
                    "run --rm") printf '%s\\0' "$@" ;;
                    *) exit 2 ;;
                esac
            """,
        }.items():
            script = home / name
            script.write_text("#!/bin/bash\nset -eu\n" + body)
            script.chmod(0o755)
        subprocess.run(["bash", "-ec", """
            source "$ROOT/config.sh"
            mkdir -p "$MODEL_DIR" "$DRAFT_DIR"
            echo "$MODEL_REVISION" > "$MODEL_DIR/.installed-revision"
            echo "$DRAFT_REVISION" > "$DRAFT_DIR/.installed-revision"
        """], env=self.env, check=True)

    def launch(self, fail=None, **options):
        run = subprocess.run([ROOT / "serve.sh"], env=self.env | options, capture_output=True, text=True, check=False)
        if fail:
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(fail, run.stderr)
            self.assertEqual(run.stdout, "")
        else:
            self.assertEqual(run.returncode, 0, run.stderr)
            return run.stdout.rstrip("\0").split("\0")

    def test_native_defaults_and_cache(self):
        args = self.launch()
        self.assertNotIn("--scheduler-cls", args)
        self.assertIn("CUDA_CACHE_PATH=/root/.cache/nv-compute", args)
        self.assertIn("CUDA_CACHE_MAXSIZE=4294967296", args)
        self.assertIn("VLLM_MUSE_PROMPT_TOKEN_CACHE=1", args)
        self.assertIn("VLLM_MUSE_NVFP4_SPLIT_KV_MIN_TOKENS=0", args)
        self.assertIn("VLLM_MUSE_NVFP4_NATIVE_PREFILL=2", args)
        self.assertEqual(sum(v.endswith(":ro") for v in args), 2)
        for flag, value in [("--sse-keep-alive-interval", "15"), ("--kv-cache-dtype", "nvfp4"),
                            ("--kv-cache-dtype-skip-layers", "sliding_window"),
                            ("--max-model-len", "1048576"), ("--max-num-batched-tokens", "4032")]:
            self.assertEqual(args[args.index(flag) + 1], value)
        spec = json.loads(args[args.index("--speculative-config") + 1])
        self.assertEqual(spec["num_speculative_tokens"], 15)
        self.assertEqual(spec["rejection_sample_method"], "block")
        self.assertEqual(spec["draft_sample_method"], "probabilistic")

    def test_optional_features(self):
        custom = '{"image":2,"video":0}'
        args = self.launch(LIMIT_MM_PER_PROMPT=custom, SSE_KEEP_ALIVE_INTERVAL="0", DFLASH_TOKENS="0")
        self.assertEqual(args[args.index("--limit-mm-per-prompt") + 1], custom)
        self.assertEqual(args[args.index("--sse-keep-alive-interval") + 1], "0")
        self.assertNotIn("--speculative-config", args)
        self.assertEqual(sum(v.endswith(":ro") for v in args), 1)
        args = self.launch(TEXT_ONLY="1", PREFILL_YIELD="short")
        self.assertIn("--language-model-only", args)
        self.assertNotIn("--limit-mm-per-prompt", args)
        self.assertEqual(args[args.index("--scheduler-cls") + 1], "vllm.v1.core.sched.muse_scheduler.MuseScheduler")
        self.launch(fail="PREFILL_YIELD", PREFILL_YIELD="typo")
        self.assertIn("VLLM_MUSE_PROMPT_TOKEN_CACHE=0", self.launch(PROMPT_TOKEN_CACHE="0"))
        self.launch(fail="PROMPT_TOKEN_CACHE", PROMPT_TOKEN_CACHE="yes")
        self.assertIn("VLLM_MUSE_NVFP4_SPLIT_KV_MIN_TOKENS=8192", self.launch(NVFP4_SPLIT_KV_MIN_TOKENS="8192"))
        for value in ("-1", "08", "1e4", "on"):
            self.launch(fail="NVFP4_SPLIT_KV_MIN_TOKENS", NVFP4_SPLIT_KV_MIN_TOKENS=value)
        self.assertIn("VLLM_MUSE_NVFP4_NATIVE_PREFILL=0", self.launch(NVFP4_NATIVE_PREFILL="0"))
        self.assertIn("VLLM_MUSE_NVFP4_NATIVE_PREFILL=1", self.launch(NVFP4_NATIVE_PREFILL="1"))
        for value in ("-1", "3", "on", "02"):
            self.launch(fail="NVFP4_NATIVE_PREFILL", NVFP4_NATIVE_PREFILL=value)
        for value in ("0.1", "-1", "nan"):
            self.launch(fail="SSE_KEEP_ALIVE_INTERVAL", SSE_KEEP_ALIVE_INTERVAL=value)

    def test_prefix_cache_retention_interval(self):
        flag = "--prefix-cache-retention-interval"
        model = "/models/Muse-Glimmer-1.5-30B-NVFP4"
        default = self.launch()
        default = default[default.index(model):]
        self.assertNotIn(flag, default)
        for value in ("0", "000"):
            with self.subTest(value=value):
                args = self.launch(PREFIX_CACHE_RETENTION_INTERVAL=value)
                self.assertEqual(args[args.index(model):], default)
        args = self.launch(PREFIX_CACHE_RETENTION_INTERVAL="8192")
        args = args[args.index(model):]
        i = args.index(flag)
        self.assertEqual(args[i + 1], "8192")
        self.assertEqual(args[:i] + args[i + 2:], default)

    def test_rejects_invalid_prefix_cache_retention_interval(self):
        for value in ("-1", "1.5", "None", " 32"):
            with self.subTest(value=value):
                self.launch(fail="PREFIX_CACHE_RETENTION_INTERVAL", PREFIX_CACHE_RETENTION_INTERVAL=value)

    def test_rejects_old_image_and_invalid_json_integer(self):
        self.launch(fail="outdated", TEST_RECIPE="2")
        self.launch(fail="DFLASH_TOKENS", DFLASH_TOKENS="08")

    def test_only_cleans_up_orphaned_containers(self):
        removed = Path(self.env["HOME"]) / "removed"
        self.launch(TEST_CONTAINER="muse-42 123", TEST_CLIENT="docker run --name muse-42 --rm")
        self.assertFalse(removed.exists())
        self.launch(TEST_CONTAINER="muse-42 123", TEST_CLIENT="docker run --name muse-420 --rm")
        self.assertEqual(removed.read_text(), "muse-42\n")
