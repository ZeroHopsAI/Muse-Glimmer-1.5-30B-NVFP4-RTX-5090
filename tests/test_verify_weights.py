import hashlib
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class VerifyWeightsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.bin = root / "bin"
        self.bin.mkdir()
        for name in ("bash", "cat", "dirname", "mkdir", "sha256sum"):
            command = shutil.which(name)
            self.assertIsNotNone(command, f"Required test command: {name}")
            (self.bin / name).symlink_to(command)

        target = root / "target"
        draft = root / "draft"
        self.env = {
            "PATH": str(self.bin),
            "HOME": str(root),
            "LC_ALL": "C",
            "MODEL_DIR": str(target),
            "DRAFT_DIR": str(draft),
        }
        config = root / "config.sh"
        shutil.copyfile(ROOT / "config.sh", config)
        revisions = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; printf "%s\\n" "$MODEL_REVISION" "$DRAFT_REVISION"',
                "bash",
                config,
            ],
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        for directory, revision in zip((target, draft), revisions, strict=True):
            directory.mkdir()
            (directory / ".installed-revision").write_text(f"{revision}\n")

        self.target_shard = target / "model-00001-of-00005.safetensors"
        self.draft_shard = draft / "model.safetensors"
        source = (ROOT / "scripts/verify_weights.sh").read_text()
        target_source, draft_call, draft_source = source.partition(
            '\nverify_checkpoint "$DRAFT_DIR"'
        )
        self.assertTrue(draft_call)
        self.script = root / "scripts" / "verify_weights.sh"
        self.script.parent.mkdir()
        self.script.write_text(
            self.install_fixtures(target, target_source)
            + draft_call
            + self.install_fixtures(draft, draft_source)
        )

    @staticmethod
    def install_fixtures(directory, source):
        def write_fixture(match):
            name = match[1]
            contents = f"Synthetic fixture for {directory.name}/{name}\n".encode()
            (directory / name).write_bytes(contents)
            return f"{hashlib.sha256(contents).hexdigest()}  {name}"

        return re.sub(r"(?m)^[0-9a-f]{64}  (\S+)$", write_fixture, source)

    def verify(self):
        return subprocess.run(
            ["bash", self.script],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_rejected(self, output):
        result = self.verify()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(output, result.stdout + result.stderr)

    def test_accepts_valid_files_without_filefrag(self):
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count(": OK\n"), 18)

    def test_rejects_changed_config_at_expected_size(self):
        for shard in (self.target_shard, self.draft_shard):
            config = shard.with_name("config.json")
            with self.subTest(checkpoint=shard.parent.name):
                original = config.read_bytes()
                config.write_bytes(original[::-1])
                self.assert_rejected("config.json: FAILED\n")
                config.write_bytes(original)

    def test_rejects_missing_tokenizer(self):
        self.target_shard.with_name("tokenizer.json").unlink()
        self.assert_rejected("tokenizer.json: FAILED open or read")

    def test_installer_checks_reused_snapshots_before_building(self):
        install = self.bin.parent / "install.sh"
        shutil.copyfile(ROOT / "install.sh", install)
        docker = self.bin / "docker"
        docker.write_text(
            "#!/bin/sh\n"
            'echo "docker $1"\n'
            'if [ "$1 $2" = "image inspect" ]; then exit "$MISSING_IMAGE"; fi\n'
        )
        docker.chmod(0o755)
        for valid, missing in ((True, False), (True, True), (False, False)):
            if not valid:
                self.draft_shard.write_bytes(self.draft_shard.read_bytes()[::-1])
            result = subprocess.run(
                ["bash", install],
                env=self.env | {"MISSING_IMAGE": str(int(missing))},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode == 0, valid, result.stderr)
            self.assertEqual("docker pull" in result.stdout, missing)
            self.assertNotIn("docker run", result.stdout)
            self.assertEqual("docker build" in result.stdout, valid)
            self.assertEqual(result.stdout.count(": OK\n"), 18 if valid else 17)

    def test_accepts_valid_files_when_filefrag_fails(self):
        filefrag = self.bin / "filefrag"
        filefrag.write_text("#!/bin/sh\nexit 1\n")
        filefrag.chmod(0o755)
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Extent counts unavailable", result.stderr)

    def test_rejects_wrong_revision(self):
        (self.target_shard.parent / ".installed-revision").write_text("wrong\n")
        self.assert_rejected("expected revision")

    def test_rejects_wrong_shard_count(self):
        self.target_shard.unlink()
        self.assert_rejected("expected 5 safetensors files, found 4")

    def test_rejects_renamed_shard_at_expected_count(self):
        self.target_shard.rename(self.target_shard.with_name("renamed.safetensors"))
        self.assert_rejected(f"{self.target_shard.name}: FAILED open or read")

    def test_rejects_truncated_shard(self):
        self.target_shard.write_bytes(self.target_shard.read_bytes()[:-1])
        self.assert_rejected(f"{self.target_shard.name}: FAILED\n")

    def test_rejects_changed_draft_content_at_expected_size(self):
        self.draft_shard.write_bytes(self.draft_shard.read_bytes()[::-1])
        self.assert_rejected(f"{self.draft_shard.name}: FAILED\n")
