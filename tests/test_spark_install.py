"""Run the real installer against local, isolated substitutes for the four hosts."""

import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOSTS = "192.0.2.1 192.0.2.2 192.0.2.3 192.0.2.4"


class SparkInstallTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for directory in ("spark", "scripts", "bin", "transfer", "nccl"):
            (self.root / directory).mkdir()
        for filename in ("spark/build.sh", "spark/install.sh", "spark/cluster.py", "config.sh"):
            shutil.copy2(ROOT / filename, self.root / filename)
        nccl = self.root / "nccl/libnccl.so.2.30.7"
        nccl.write_bytes(b"test NCCL")
        self.env = {
            "PATH": f"{self.root}/bin:{os.defpath}", "HOME": str(self.root),
            "SPARK_HOSTS": HOSTS, "SPARK_STAGE": str(self.root / "transfer"),
            "SPARK_NCCL_DIR": str(nccl.parent),
            "SPARK_NCCL_SHA256": hashlib.sha256(nccl.read_bytes()).hexdigest(),
            "MODEL_ROOT": str(self.root / "head models"),
        }
        self.script("bin/ip", """echo '[{"flags":["LOWER_UP"],"addr_info":[{"local":"192.0.2.1"}]}]'""")
        self.script("bin/docker", r"""
            case "$1" in
              build) echo test-id > "$HOME/image" ;;
              image) cat "$HOME/image" ;;
              save) cat "$HOME/image" ;;
              load) cat > "$HOME/image" ;;
              *) exit 99 ;;
            esac
        """)
        self.script("bin/ssh", r"""
            [[ "$*" == *"StrictHostKeyChecking=yes"* && "$*" == *"-b 192.0.2.1"* ]]
            worker=${@: -2:1}
            export HOME="$HOME/${worker#*@}"
            mkdir -p "$HOME"
            command=${!#}
            command=${command/head\\ models/worker-${worker#*@}}
            exec bash -c "$command"
        """)
        self.script("scripts/verify_weights.sh", r"""
            source "$(dirname "$0")/../config.sh"
            [[ "$(<"$MODEL_DIR/.installed-revision")" == "$MODEL_REVISION" ]]
            [[ "$(<"$DRAFT_DIR/.installed-revision")" == "$DRAFT_REVISION" ]]
            [[ "$(<"$MODEL_DIR/data")" == "target" && "$(<"$DRAFT_DIR/data")" == "draft" ]]
        """)
        subprocess.run(["bash", "-ec", r"""
            source config.sh
            mkdir -p "$MODEL_DIR/.cache" "$DRAFT_DIR"
            echo "$MODEL_REVISION" > "$MODEL_DIR/.installed-revision"
            echo "$DRAFT_REVISION" > "$DRAFT_DIR/.installed-revision"
            echo target > "$MODEL_DIR/data"
            echo draft > "$DRAFT_DIR/data"
        """], cwd=self.root, env=self.env, check=True)

    def script(self, path, body):
        script = self.root / path
        script.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
        script.chmod(0o755)

    def install(self, *args, **overrides):
        result = subprocess.run(
            ["./spark/install.sh", *args], cwd=self.root, env=self.env | overrides,
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(list((self.root / "transfer").iterdir()), [])
        return result

    def test_build_and_distribute_and_handle_existing_weights(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        for worker in HOSTS.split()[1:]:
            self.assertEqual((self.root / worker / "image").read_text(), "test-id\n")
            files = self.root / f"worker-{worker}/meta-models"
            self.assertEqual(sorted(p.read_text().strip() for p in files.glob("*/data")), ["draft", "target"])
            self.assertFalse(list(files.glob("*/.cache")))
        target = self.root / "worker-192.0.2.3/meta-models/Muse-Glimmer-1.5-30B-NVFP4/data"
        target.write_text("changed")
        self.assertNotEqual(self.install("weights").returncode, 0)
        self.assertEqual(target.read_text(), "changed")

    def test_rejects_bad_head_duplicate_hosts_and_wrong_library_before_build(self):
        for env in (
            {"SPARK_HOSTS": "192.0.2.9 " + HOSTS.split(" ", 1)[1]},
            {"SPARK_HOSTS": HOSTS.replace(".4", ".3")},
            {"SPARK_NCCL_DIR": str(self.root / "missing")},
            {"SPARK_NCCL_SHA256": "0" * 64},
        ):
            with self.subTest(env=env):
                self.assertNotEqual(self.install("image", **env).returncode, 0)
                self.assertFalse((self.root / "image").exists())
