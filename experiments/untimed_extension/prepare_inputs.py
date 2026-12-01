"""Restore pinned upstream inputs into a user-selected scratch directory."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-repository", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / "baseline/input_hashes.json").read_text())
    for name, expected in manifest["input_sha256"].items():
        if name == "checkpoint.npz":
            revision = manifest["flow_source"]
            path = "reports/experiments/soap_cosine_200k/final_checkpoint.npz"
        else:
            revision = manifest["fem_archive"]
            path = f"results/particle_count/reference/{Path(name).stem}/reference.npz"
        content = git(args.flow_repository, "show", f"{revision}:{path}")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Hash mismatch for {name}")
        target = args.out / name
        if target.exists() and target.read_bytes() != content:
            raise FileExistsError(f"Preserving different existing file {target}")
        target.write_bytes(content)
        print(name, "verified")


if __name__ == "__main__":
    main()
