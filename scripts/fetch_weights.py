"""Download the pinned inference files and verify their original content hashes."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    files = json.loads((ROOT / "weights.json").read_bytes())["files"]
    dest = ROOT / "experiments"
    if not args.verify_only:
        from huggingface_hub import snapshot_download
        snapshot_download("Ethan-Zheng136/Baby", revision=(ROOT / "HF_REVISION").read_text().strip(),
                          allow_patterns=[f["path"] for f in files], local_dir=dest)
    for spec in files:
        path = dest / spec["path"]
        size = path.stat().st_size
        digest = hashlib.sha256() if "sha256" in spec else hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                digest.update(chunk)
        expected = spec.get("sha256") or spec["git_blob"]
        if size != spec["bytes"] or digest.hexdigest() != expected:
            raise ValueError(f"Published hash or size mismatch: {path}")
    print(f"Verified {len(files)} files under {dest}")


if __name__ == "__main__":
    main()
