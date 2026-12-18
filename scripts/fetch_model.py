"""Download a pinned Hugging Face snapshot and verify sizes, shards, and revision."""
import json
from pathlib import Path
import sys

from huggingface_hub import HfApi, snapshot_download


def main(repo: str, revision: str, directory: str) -> None:
    target = Path(directory)
    print(f"Downloading {repo}@{revision}", flush=True)
    snapshot_download(repo, revision=revision, local_dir=target, max_workers=8)
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    for sibling in info.siblings:
        path = target / sibling.rfilename
        if not path.is_file() or (sibling.size is not None and path.stat().st_size != sibling.size):
            raise SystemExit(f"Incomplete download: {sibling.rfilename}")
    index = target / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        missing = [name for name in sorted(shards) if not (target / name).exists()]
        if missing:
            raise SystemExit(f"Missing shards: {missing}")
    (target / ".installed-revision").write_text(revision + "\n")
    print(f"Installed {repo}@{revision} ({len(info.siblings)} files) into {target}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
