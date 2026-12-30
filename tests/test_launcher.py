import hashlib
import json
import subprocess
import tempfile
import unittest
from datetime import date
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
                    "run --rm")
                        if [[ "$*" == *"/opt/fetch_model.py"* ]]; then
                            echo "$*" >> "$HOME/fetched"
                            if [[ "$*" == *"$THINKINGLESS_REPO"* ]]; then
                                mkdir -p "$THINKINGLESS_DIR/$(dirname "$THINKINGLESS_FILENAME")"
                                printf '%s' "${TEST_TL_PAYLOAD:-}" > "$THINKINGLESS_DIR/$THINKINGLESS_FILENAME"
                                printf '%s\\n' "$THINKINGLESS_REVISION" > "$THINKINGLESS_DIR/.installed-revision"
                            else
                                mkdir -p "$GLP_DIR"
                                printf '%s' "${TEST_FETCH_PAYLOAD:-}" > "$GLP_DIR/$GLP_FILENAME"
                                printf '%s\\n' "$GLP_REVISION" > "$GLP_DIR/.installed-revision"
                            fi
                        else
                            printf '%s\\0' "$@"
                        fi ;;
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

    def test_nvfp4_decode_backend(self):
        def args(**options):
            args = self.launch(**options)
            args[args.index("--name") + 1] = "test-container"
            return [
                arg for arg in args if not arg.startswith("muse-glimmer.client-pid=")
            ]

        default = args()
        self.assertIn("VLLM_MUSE_NVFP4_DECODE_BACKEND=sm120_cute", default)
        self.assertEqual(args(NVFP4_DECODE_BACKEND="sm120_cute"), default)
        xqa = default.copy()
        xqa[xqa.index("VLLM_MUSE_NVFP4_DECODE_BACKEND=sm120_cute")] = (
            "VLLM_MUSE_NVFP4_DECODE_BACKEND=xqa"
        )
        self.assertEqual(args(NVFP4_DECODE_BACKEND="xqa"), xqa)
        for value in ("auto", "SM120_CUTE", "xqa sm120_cute"):
            self.launch(fail="NVFP4_DECODE_BACKEND", NVFP4_DECODE_BACKEND=value)

    def test_native_defaults_and_cache(self):
        args = self.launch()
        self.assertNotIn("--scheduler-cls", args)
        self.assertNotIn("--kernel-config", args)
        self.assertNotIn("--enable-force-include-usage", args)
        self.assertIn("CUDA_CACHE_PATH=/root/.cache/nv-compute", args)
        self.assertIn("CUDA_CACHE_MAXSIZE=4294967296", args)
        self.assertIn("VLLM_MUSE_PROMPT_TOKEN_CACHE=1", args)
        self.assertIn("VLLM_MUSE_NVFP4_SPLIT_KV_MIN_TOKENS=0", args)
        self.assertIn("VLLM_MUSE_NVFP4_NATIVE_PREFILL=2", args)
        self.assertIn("VLLM_MUSE_SPLIT_SWA=0", args)
        self.assertIn("VLLM_MUSE_SM120_FUSIONS=1", args)
        self.assertFalse(any(a.startswith("VLLM_MUSE_GLP_") for a in args))
        self.assertFalse(any(a.startswith("VLLM_CACHE_ROOT=") for a in args))
        self.assertEqual(sum(v.endswith(":ro") for v in args), 2)
        for flag, value in [("--sse-keep-alive-interval", "15"), ("--kv-cache-dtype", "nvfp4"),
                            ("--kv-cache-dtype-skip-layers", "sliding_window"),
                            ("--limit-mm-per-prompt", '{"video":0}'),
                            ("--max-model-len", "1048576"), ("--max-num-batched-tokens", "4032")]:
            self.assertEqual(args[args.index(flag) + 1], value)
        spec = json.loads(args[args.index("--speculative-config") + 1])
        self.assertEqual(spec["num_speculative_tokens"], 15)
        self.assertEqual(
            spec["num_speculative_tokens_per_batch_size"],
            [[1, 2, 15], [3, 4, 11], [5, 8, 7]],
        )
        self.assertEqual(spec["rejection_sample_method"], "block")
        self.assertEqual(spec["draft_sample_method"], "probabilistic")
        self.assertNotIn("dflash2_selector", spec)

    def test_dflash_tree(self):
        baseline = self.launch()
        disabled = self.launch(DFLASH_TREE="0")
        original_config = baseline[baseline.index("--speculative-config") + 1]
        self.assertEqual(disabled[disabled.index("--speculative-config") + 1], original_config)

        args = self.launch(DFLASH_TREE="1")
        spec = json.loads(args[args.index("--speculative-config") + 1])
        expected = json.loads(original_config)
        expected.pop("num_speculative_tokens_per_batch_size", None)
        expected.update(dflash2_selector="tree", rejection_sample_method="standard")
        self.assertEqual(spec, expected)

        self.assertNotIn("--speculative-config", self.launch(DFLASH_TREE="1", DFLASH_TOKENS="0"))
        self.launch(fail="DFLASH_TREE must be 0 or 1", DFLASH_TREE="yes")
        self.launch(fail="DFLASH_TREE requires 1 to 15 draft tokens", DFLASH_TREE="1", DFLASH_TOKENS="16")
        self.launch(fail="DFLASH_TREE requires DFLASH_REJECTION_METHOD=standard",
                    DFLASH_TREE="1", DFLASH_REJECTION_METHOD="block")

    def test_kv_offload_disabled(self):
        for options in ({}, {"KV_OFFLOAD_GIB": "0"}, {
            "KV_OFFLOAD_GIB": "0.0", "KV_OFFLOAD_DYNAMIC": "0",
            "KV_OFFLOAD_RAM_RESERVE_GB": "8",
        }):
            args = self.launch(**options)
            self.assertFalse(any(arg.startswith("--kv-offloading-") for arg in args))
            self.assertFalse(any(arg.startswith("VLLM_MUSE_KV_OFFLOAD_") for arg in args))

    def test_kv_offload_options(self):
        args = self.launch(KV_OFFLOAD_GIB="16")
        for flag, value in (("--kv-offloading-backend", "native"), ("--kv-offloading-size", "16")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertIn(("-e", "VLLM_MUSE_KV_OFFLOAD_DYNAMIC=1"), zip(args, args[1:]))
        self.assertFalse(any(arg.startswith("VLLM_MUSE_KV_OFFLOAD_RAM_RESERVE_GB=") for arg in args))

        args = self.launch(KV_OFFLOAD_GIB="8.5", KV_OFFLOAD_DYNAMIC="0", KV_OFFLOAD_RAM_RESERVE_GB="8")
        self.assertEqual(args[args.index("--kv-offloading-size") + 1], "8.5")
        self.assertIn(("-e", "VLLM_MUSE_KV_OFFLOAD_DYNAMIC=0"), zip(args, args[1:]))
        self.assertIn(("-e", "VLLM_MUSE_KV_OFFLOAD_RAM_RESERVE_GB=8"), zip(args, args[1:]))

    def test_kv_offload_rejects_invalid_values(self):
        for name in ("KV_OFFLOAD_GIB", "KV_OFFLOAD_RAM_RESERVE_GB"):
            for value in ("-1", "nan", "inf", "1e309", "1.2.3", "8GiB"):
                with self.subTest(name=name, value=value):
                    self.launch(fail=f"{name} must be a finite non-negative size", **{name: value})
        self.launch(fail="KV_OFFLOAD_DYNAMIC must be 0 or 1", KV_OFFLOAD_DYNAMIC="yes")

    def test_dflash_two_stage_head(self):
        flag = "VLLM_MUSE_DFLASH_TWO_STAGE_HEAD"
        for options, value in (({}, "1"), ({"DFLASH_TWO_STAGE_HEAD": "0"}, "0")):
            args = self.launch(**options)
            self.assertIn(("-e", f"{flag}={value}"), zip(args, args[1:]))
        self.launch(fail="DFLASH_TWO_STAGE_HEAD must be 0 or 1", DFLASH_TWO_STAGE_HEAD="yes")

    def test_dflash_batch_schedule_disabled_preserves_speculative_config(self):
        flag = "--speculative-config"
        baseline = ('{"method":"dflash","model":"/models/Muse-Glimmer-1.5-30B-NVFP4-assistant",'
                    '"num_speculative_tokens":15,"draft_sample_method":"probabilistic",'
                    '"draft_temperature_scale":1.0,"rejection_sample_method":"block"}')
        args = self.launch(DFLASH_TOKENS_PER_BATCH_SIZE="")
        self.assertEqual(args[args.index(flag) + 1], baseline)

    def test_dflash_batch_schedule_ladder(self):
        flag = "--speculative-config"
        ladder = "[[1,2,15],[3,4,11],[5,8,7]]"
        for batch_size in ("4", "8"):
            for value in (None, ladder, "auto", "taper"):
                with self.subTest(batch_size=batch_size, value=value):
                    options = {"MAX_NUM_SEQS": batch_size}
                    if value is not None:
                        options["DFLASH_TOKENS_PER_BATCH_SIZE"] = value
                    args = self.launch(**options)
                    spec = json.loads(args[args.index(flag) + 1])
                    self.assertEqual(spec["num_speculative_tokens"], 15)
                    self.assertEqual(spec["num_speculative_tokens_per_batch_size"], json.loads(ladder))

    def test_dflash_batch_schedule_caps_auto_and_normalizes_json(self):
        flag = "--speculative-config"
        field = "num_speculative_tokens_per_batch_size"
        for value, expected in (
            ("auto", "[[1,2,9],[3,4,9],[5,8,7]]"),
            (" [ [5, 8, 0], [1, 2, 7] ] ", "[[1,2,7],[5,8,0]]"),
        ):
            with self.subTest(value=value):
                args = self.launch(DFLASH_TOKENS="9", DFLASH_TOKENS_PER_BATCH_SIZE=value)
                raw_spec = args[args.index(flag) + 1]
                self.assertIn(f'"{field}":{expected}', raw_spec)
                self.assertEqual(json.loads(raw_spec)["num_speculative_tokens"], 9)

    def test_dflash_batch_schedule_rejects_invalid_values(self):
        for value, error in (
            ("[[1,2,15]", "valid JSON schedule"),
            ("{}", "non-empty JSON array"),
            ("[]", "non-empty JSON array"),
            ("[[1,2]]", "exactly three integers"),
            ('[[1,2,"7"]]', "exactly three integers"),
            ("[[1,2,7.0]]", "exactly three integers"),
            ("[[1,2,true]]", "exactly three integers"),
            ("[[1,2,NaN]]", "exactly three integers"),
            ("[[0,2,7]]", "1 <= min_batch <= max_batch"),
            ("[[2,1,7]]", "1 <= min_batch <= max_batch"),
            ("[[2,4,7]]", "first batch-size range must start at 1"),
            ("[[1,3,7],[3,4,7]]", "must not overlap"),
            ("[[1,2,-1]]", "0 <= k <= DFLASH_TOKENS"),
            ("[[1,2,16]]", "0 <= k <= DFLASH_TOKENS"),
        ):
            with self.subTest(value=value):
                self.launch(fail=error, DFLASH_TOKENS_PER_BATCH_SIZE=value)
        self.launch(fail="0 <= k <= DFLASH_TOKENS", DFLASH_TOKENS="7",
                    DFLASH_TOKENS_PER_BATCH_SIZE="[[1,2,8]]")

    def test_dflash_batch_schedule_rejects_conflicting_options(self):
        for options, error in (
            ({"DFLASH": "0"}, "requires DFlash-2"),
            ({"DFLASH_TOKENS": "0"}, "positive DFLASH_TOKENS"),
            ({"DFLASH_TREE": "1"}, "conflicts with DFLASH_TREE=1"),
            ({"SUFFIX_CASCADE": "1"}, "conflicts with SUFFIX_CASCADE=1"),
            ({"SUFFIX_CASCADE": "skip"}, "conflicts with SUFFIX_CASCADE=skip"),
            ({"MAX_NUM_SEQS": "0"}, "positive decimal MAX_NUM_SEQS"),
        ):
            with self.subTest(**options):
                self.launch(fail=error, DFLASH_TOKENS_PER_BATCH_SIZE="auto", **options)

    def test_suffix_cascade_disabled_preserves_dflash_and_offload(self):
        opts = dict(DFLASH_TREE="1", DFLASH_TWO_STAGE_HEAD="1", KV_OFFLOAD_GIB="8")
        # Docker names and client PID labels vary between launcher processes.
        def stable(args):
            return [arg for arg in args if not arg.startswith(
                ("muse-glimmer-1.5-8032-", "muse-glimmer.client-pid=")
            )]

        self.assertEqual(stable(self.launch(**opts)), stable(self.launch(
            SUFFIX_CASCADE="0", SUFFIX_CASCADE_TOKENS="64", SUFFIX_HEAD_KEEP="0", **opts,
        )))
        args = self.launch(SUFFIX_CASCADE="0")
        spec = json.loads(args[args.index("--speculative-config") + 1])
        self.assertEqual(spec["num_speculative_tokens"], 15)
        self.assertFalse(any(key.startswith("suffix_") for key in spec))
        self.assertFalse(any("SUFFIX_" in arg for arg in args))

    def test_suffix_cascade_wide_and_skip(self):
        for mode, overrides, width, neural, head in (
            ("1", {}, 32, 15, 8192),
            ("1", dict(SUFFIX_CASCADE_TOKENS="64", SUFFIX_HEAD_KEEP="0",
                       DFLASH_TOKENS="9"), 64, 9, 0),
            ("1", dict(SUFFIX_CASCADE_TOKENS="15"), 15, 15, 8192),
            ("skip", {}, 15, 15, 8192),
            ("skip", dict(SUFFIX_CASCADE_TOKENS="15", SUFFIX_HEAD_KEEP="16384"),
             15, 15, 16384),
        ):
            with self.subTest(mode=mode, **overrides):
                args = self.launch(SUFFIX_CASCADE=mode, **overrides)
                self.assertIn("VLLM_MUSE_DFLASH_TWO_STAGE_HEAD=1", args)
                spec = json.loads(args[args.index("--speculative-config") + 1])
                self.assertEqual(spec["num_speculative_tokens"], width)
                self.assertEqual(spec["suffix_cascade_neural_tokens"], neural)
                self.assertEqual(spec["suffix_head_keep"], head)
                self.assertEqual(spec["suffix_cascade_min_match"], 6)
                self.assertEqual(spec.get("suffix_lookup_skip", False), mode == "skip")
                if mode == "skip":
                    self.assertEqual(spec["suffix_cascade_min_valid"], 15)
                    self.assertNotIn("num_speculative_tokens_per_batch_size", spec)
                else:
                    self.assertEqual(
                        spec["num_speculative_tokens_per_batch_size"],
                        [[1, 2, width], [3, 8, 15]],
                    )

    def test_suffix_cascade_rejects_invalid_values(self):
        for name, values in (
            ("SUFFIX_CASCADE", ("yes", "2")),
            ("SUFFIX_CASCADE_TOKENS", ("14", "65", "15.0", "bogus")),
            ("SUFFIX_HEAD_KEEP", ("-1", "1.5", "bogus")),
        ):
            for value in values:
                with self.subTest(name=name, value=value):
                    self.launch(fail=f"{name} must be", **{name: value})
        for mode in ("1", "skip"):
            self.launch(fail="conflicts with DFLASH_TREE=1", SUFFIX_CASCADE=mode,
                        DFLASH_TREE="1")
            for name in ("DFLASH", "DFLASH_TOKENS"):
                self.launch(fail="requires DFlash-2", SUFFIX_CASCADE=mode, **{name: "0"})
        self.launch(fail="requires 1 to 15 DFLASH_TOKENS",
                    SUFFIX_CASCADE="1", DFLASH_TOKENS="16")
        self.launch(fail="requires SUFFIX_CASCADE_TOKENS and DFLASH_TOKENS to be 15",
                    SUFFIX_CASCADE="skip", SUFFIX_CASCADE_TOKENS="32")
        self.launch(fail="requires SUFFIX_CASCADE_TOKENS and DFLASH_TOKENS to be 15",
                    SUFFIX_CASCADE="skip", DFLASH_TOKENS="14")

    def test_vit_cudagraph_opt_in(self):
        flag = "--compilation-config"
        for options in ({}, {"VIT_CUDAGRAPH": "0"}, {"VIT_CUDAGRAPH": "1", "TEXT_ONLY": "1"}):
            self.assertNotIn(flag, self.launch(**options))
        args = self.launch(VIT_CUDAGRAPH="1")
        self.assertEqual(args.count(flag), 1)
        self.assertEqual(json.loads(args[args.index(flag) + 1]), {"cudagraph_mm_encoder": True})
        args = self.launch(VIT_CUDAGRAPH="1", VIT_CUDAGRAPH_MAX_TOKENS="1024")
        self.assertEqual(json.loads(args[args.index(flag) + 1]), {
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_max_token_budget": 1024,
        })

    def test_vit_cudagraph_validation(self):
        self.launch(fail="VIT_CUDAGRAPH must be 0 or 1", VIT_CUDAGRAPH="yes")
        for value in ("63", "064", "1e3"):
            self.launch(fail="VIT_CUDAGRAPH_MAX_TOKENS must be", VIT_CUDAGRAPH_MAX_TOKENS=value)

    def test_pytorch_cuda_alloc_conf_default(self):
        args = self.launch()
        self.assertIn(("-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"), zip(args, args[1:]))

    def test_pytorch_cuda_alloc_conf_override(self):
        value = "expandable_segments:False"
        args = self.launch(PYTORCH_CUDA_ALLOC_CONF=value)
        self.assertIn(("-e", f"PYTORCH_CUDA_ALLOC_CONF={value}"), zip(args, args[1:]))
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", args)

    def test_empty_pytorch_cuda_alloc_conf_is_omitted(self):
        args = self.launch(PYTORCH_CUDA_ALLOC_CONF="")
        self.assertFalse(any(arg.partition("=")[0] == "PYTORCH_CUDA_ALLOC_CONF" for arg in args))

    def test_mlp_backend_only_overrides_w4a4(self):
        args = self.launch(NVFP4_MLP_BACKEND="auto", NVFP4_W4A16_BACKEND="auto")
        self.assertNotIn("--kernel-config", args)
        for backend in ("flashinfer_cutlass", "flashinfer_b12x"):
            args = self.launch(NVFP4_MLP_BACKEND=backend, NVFP4_W4A16_BACKEND="auto")
            self.assertEqual(json.loads(args[args.index("--kernel-config") + 1]),
                             {"linear_backend_per_quant": {"nvfp4_w4a4": backend}})
        self.launch(fail="NVFP4_MLP_BACKEND", NVFP4_MLP_BACKEND="invalid")

    def test_w4a16_backend_only_overrides_w4a16(self):
        for backend in ("marlin", "humming"):
            with self.subTest(backend=backend):
                args = self.launch(NVFP4_W4A16_BACKEND=backend)
                config = json.loads(args[args.index("--kernel-config") + 1])
                self.assertEqual(config, {"linear_backend_per_quant": {"nvfp4_w4a16": backend}})
        self.launch(fail="NVFP4_W4A16_BACKEND", NVFP4_W4A16_BACKEND="flashinfer_b12x")

    def test_nvfp4_backend_overrides_share_a_kernel_config(self):
        args = self.launch(NVFP4_MLP_BACKEND="flashinfer_b12x", NVFP4_W4A16_BACKEND="marlin")
        self.assertEqual(args.count("--kernel-config"), 1)
        config = json.loads(args[args.index("--kernel-config") + 1])
        self.assertEqual(config, {"linear_backend_per_quant": {
            "nvfp4_w4a4": "flashinfer_b12x", "nvfp4_w4a16": "marlin",
        }})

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
        self.assertIn("VLLM_MUSE_SPLIT_SWA=1", self.launch(SPLIT_SWA="1"))
        self.launch(fail="SPLIT_SWA", SPLIT_SWA="2")
        nofuse = self.launch(SM120_FUSIONS="0")
        self.assertIn("VLLM_MUSE_SM120_FUSIONS=0", nofuse)
        self.assertIn("VLLM_CACHE_ROOT=/root/.cache/vllm-nofuse", nofuse)
        self.launch(fail="SM120_FUSIONS", SM120_FUSIONS="2")
        self.assertIn("VLLM_MUSE_NVFP4_NATIVE_PREFILL=1", self.launch(NVFP4_NATIVE_PREFILL="1"))
        for value in ("-1", "3", "on", "02"):
            self.launch(fail="NVFP4_NATIVE_PREFILL", NVFP4_NATIVE_PREFILL=value)
        for value in ("0.1", "-1", "nan"):
            self.launch(fail="SSE_KEEP_ALIVE_INTERVAL", SSE_KEEP_ALIVE_INTERVAL=value)
        self.assertIn("--enable-force-include-usage", self.launch(FORCE_INCLUDE_USAGE="1"))
        self.launch(fail="FORCE_INCLUDE_USAGE", FORCE_INCLUDE_USAGE="yes")

    def test_pin_chat_date(self):
        flag = "--default-chat-template-kwargs"
        self.assertNotIn(flag, self.launch())
        self.assertNotIn(flag, self.launch(PIN_CHAT_DATE="0"))
        self.assertNotIn(flag, self.launch(PIN_CHAT_DATE="0", CHAT_DATE="2026-12-28"))

        before_launch = date.today().isoformat()
        args = self.launch(PIN_CHAT_DATE="1")
        self.assertIn(json.loads(args[args.index(flag) + 1]),
                      ({"current_date": before_launch}, {"current_date": date.today().isoformat()}))
        for options in ({}, {"PIN_CHAT_DATE": "1"}):
            args = self.launch(CHAT_DATE="2026-12-28", **options)
            self.assertEqual(json.loads(args[args.index(flag) + 1]), {"current_date": "2026-12-28"})

    def test_rejects_invalid_chat_date_options(self):
        self.launch(fail="PIN_CHAT_DATE must be 0 or 1", PIN_CHAT_DATE="yes", CHAT_DATE="2026-12-28")
        for value in ("2026-2-03", "2026-02-30", "2026-02-29", "0000-01-01", '2026-12-28"'):
            with self.subTest(value=value):
                self.launch(fail="CHAT_DATE must be a valid calendar date in YYYY-MM-DD format",
                            CHAT_DATE=value)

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

    def test_glp_steering_auto_download_and_custom_vector(self):
        home = Path(self.env["HOME"])
        # Missing HF_TOKEN fails before docker when vector is not yet installed
        self.launch(fail="Responsible Use Agreement", GLP_STEERING="1")

        # Auto-download when GLP_STEERING=1 and vector is absent
        payload = "synthetic-glp-gguf"
        sha = hashlib.sha256(payload.encode()).hexdigest()
        sha_stub = home / "sha256sum"
        sha_stub.write_text(
            "#!/bin/bash\nset -eu\n"
            f'read -r expected file; actual=$(/usr/bin/sha256sum "$file" | cut -d" " -f1)\n'
            f'[[ "$actual" == "{sha}" || "$actual" == "$expected" ]] || exit 1\n'
        )
        sha_stub.chmod(0o755)

        args = self.launch(
            GLP_STEERING="1",
            HF_TOKEN="hf_test_token",
            TEST_FETCH_PAYLOAD=payload,
            GLP_ALPHA="0.9",
            GLP_LAYERS="4-51",
        )
        fetched = home / "fetched"
        self.assertTrue(fetched.exists())
        self.assertIn("msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP", fetched.read_text())
        self.assertIn("VLLM_CACHE_ROOT=/root/.cache/vllm-glp", args)
        self.assertIn("VLLM_MUSE_GLP_PATH=/models/glp.gguf", args)
        self.assertIn("VLLM_MUSE_GLP_ALPHA=0.9", args)
        self.assertIn("VLLM_MUSE_GLP_LAYERS=4-51", args)
        self.assertEqual(sum(v.endswith(":ro") for v in args), 3)

        # Second launch reuses installed vector with no download
        fetched.unlink()
        args2 = self.launch(GLP_STEERING="1")
        self.assertFalse(fetched.exists())
        self.assertIn("VLLM_MUSE_GLP_PATH=/models/glp.gguf", args2)
        self.assertFalse(any(a.startswith("VLLM_MUSE_GLP_ALPHA=") for a in args2))

        # Checksum mismatch rejects tampered vector before launching
        sha_stub.unlink()
        self.launch(fail="checksum mismatch", GLP_STEERING="1")

        # Custom GLP_VECTOR implicitly enables steering without downloading
        custom = home / "custom.gguf"
        custom.write_bytes(b"GGUF")
        args_custom = self.launch(GLP_VECTOR=str(custom))
        self.assertIn(f"{custom}:/models/glp.gguf:ro", args_custom)
        self.assertIn("VLLM_CACHE_ROOT=/root/.cache/vllm-glp", args_custom)
        self.assertFalse(fetched.exists())

        # Explicit GLP_STEERING=0 overrides GLP_VECTOR
        args_off = self.launch(GLP_STEERING="0", GLP_VECTOR=str(custom))
        self.assertFalse(any(a.startswith("VLLM_MUSE_GLP_") for a in args_off))

        # Invalid GLP options fail before docker
        self.launch(fail="GLP_STEERING", GLP_STEERING="yes")
        self.launch(fail="GLP_ALPHA", GLP_STEERING="1", GLP_ALPHA="nan")
        self.launch(fail="GLP_LAYERS", GLP_STEERING="1", GLP_LAYERS="4..51")
        self.launch(fail="GLP_VECTOR file not found", GLP_VECTOR=str(home / "missing.gguf"))

    def test_thinkingless_auto_download_custom_adapter_and_glp_coexistence(self):
        home = Path(self.env["HOME"])
        payload = "synthetic-thinkingless-safetensors"
        sha = hashlib.sha256(payload.encode()).hexdigest()
        sha_stub = home / "sha256sum"
        sha_stub.write_text(
            "#!/bin/bash\nset -eu\n"
            f'read -r expected file; actual=$(/usr/bin/sha256sum "$file" | cut -d" " -f1)\n'
            f'[[ "$actual" == "{sha}" || "$actual" == "$expected" ]] || exit 1\n'
        )
        sha_stub.chmod(0o755)

        args = self.launch(
            THINKINGLESS="1",
            TEST_TL_PAYLOAD=payload,
            THINKINGLESS_SCALE="0.75",
        )
        fetched = home / "fetched"
        self.assertTrue(fetched.exists())
        self.assertIn("Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless", fetched.read_text())
        self.assertIn("adapters/peft/adapter_model.safetensors", fetched.read_text())
        self.assertIn("VLLM_CACHE_ROOT=/root/.cache/vllm-tl", args)
        self.assertIn("VLLM_MUSE_THINKINGLESS_PATH=/models/thinkingless.safetensors", args)
        self.assertIn("VLLM_MUSE_THINKINGLESS_SCALE=0.75", args)
        self.assertEqual(sum(v.endswith(":ro") for v in args), 3)

        # Second launch reuses installed adapter with no download
        fetched.unlink()
        args2 = self.launch(THINKINGLESS="1")
        self.assertFalse(fetched.exists())
        self.assertIn("VLLM_MUSE_THINKINGLESS_PATH=/models/thinkingless.safetensors", args2)
        self.assertFalse(any(a.startswith("VLLM_MUSE_THINKINGLESS_SCALE=") for a in args2))

        # Coexistence with GLP_STEERING isolates cache root cleanly
        custom_glp = home / "custom.gguf"
        custom_glp.write_bytes(b"GGUF")
        args_both = self.launch(THINKINGLESS="1", GLP_VECTOR=str(custom_glp))
        self.assertIn("VLLM_CACHE_ROOT=/root/.cache/vllm-glp-tl", args_both)
        self.assertIn("VLLM_MUSE_GLP_PATH=/models/glp.gguf", args_both)
        self.assertIn("VLLM_MUSE_THINKINGLESS_PATH=/models/thinkingless.safetensors", args_both)
        self.assertEqual(sum(v.endswith(":ro") for v in args_both), 4)

        # Checksum mismatch rejects tampered adapter
        sha_stub.unlink()
        self.launch(fail="checksum mismatch", THINKINGLESS="1")

        # Custom THINKINGLESS_ADAPTER implicitly enables Thinkingless
        custom_tl = home / "custom.safetensors"
        custom_tl.write_bytes(b"ST")
        args_custom = self.launch(THINKINGLESS_ADAPTER=str(custom_tl))
        self.assertIn(f"{custom_tl}:/models/thinkingless.safetensors:ro", args_custom)
        self.assertIn("VLLM_CACHE_ROOT=/root/.cache/vllm-tl", args_custom)

        # Explicit THINKINGLESS=0 overrides THINKINGLESS_ADAPTER
        args_off = self.launch(THINKINGLESS="0", THINKINGLESS_ADAPTER=str(custom_tl))
        self.assertFalse(any(a.startswith("VLLM_MUSE_THINKINGLESS_") for a in args_off))

        # Invalid options fail before docker
        self.launch(fail="THINKINGLESS must be 0 or 1", THINKINGLESS="yes")
        self.launch(fail="THINKINGLESS_SCALE", THINKINGLESS="1", THINKINGLESS_SCALE="nan")
        self.launch(fail="THINKINGLESS_EFFORTS", THINKINGLESS="1", THINKINGLESS_EFFORTS="ultra")
        self.launch(fail="THINKINGLESS_ADAPTER file not found", THINKINGLESS_ADAPTER=str(home / "missing.safetensors"))
        args_eff = self.launch(THINKINGLESS_ADAPTER=str(custom_tl), THINKINGLESS_EFFORTS="all")
        self.assertIn("VLLM_MUSE_THINKINGLESS_EFFORTS=all", args_eff)
