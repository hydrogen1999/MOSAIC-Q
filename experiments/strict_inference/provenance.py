"""Snapshot only research modules and model artifacts used by this experiment."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
from . import core, prepare, train, predict, controls, score  # noqa: F401 — include all stages in the source snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    repo = Path.cwd().resolve()
    root = Path(args.data)
    snapshot = root / "source_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, module in sorted(sys.modules.items()):
        if not (name == "mosaic_q" or name.startswith(("mosaic_q.", "experiments."))):
            continue
        path = getattr(module, "__file__", None)
        if not path:
            continue
        path = Path(path).resolve()
        if not path.is_relative_to(repo) or path.suffix != ".py":
            continue
        relative = path.relative_to(repo)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        sources[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in Path(__file__).parent.glob("*"):
        if path.is_file():
            relative = path.resolve().relative_to(repo)
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            sources[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    weights = {}
    for name in [core.CHAIN_PATH, core.FROZEN_PORT, core.FROZEN_IMAGE]:
        source = Path(name)
        target = root / "original_checkpoints" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        weights[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    versions = {}
    for package in [
        "torch",
        "numpy",
        "scipy",
        "scikit-learn",
        "networkx",
        "dimod",
        "minorminer",
        "dwave-networkx",
        "dwave-system",
    ]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    def git(*args):
        result = subprocess.run(["git", *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    gpu = None
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
    data = {
        "git_head": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "source_sha256": sources,
        "original_checkpoint_sha256": weights,
        "package_versions": versions,
        "gpu": gpu.stdout.strip() if gpu else None,
        "scope": "Hashes cover the imported project sources and original checkpoints.",
    }
    (root / "provenance.json").write_text(json.dumps(data, indent=2))
    print("PROVENANCE_SAVED", len(sources), "source files")


if __name__ == "__main__":
    main()
