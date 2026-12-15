"""Fresh-process CPU peak RSS for prespecified representative public inputs."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys


def worker(root, path):
    # Imports and checkpoint loading are included in total process RSS.
    from .predict import infer
    from experiments.inversion2_neural.pipeline import load_v3
    from experiments.strict_inference.core import CHAIN_PATH, load_semantic, read_observation
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    blocked = [
        str(root / p) + os.sep for p in ["truth", "photos", "jobs", "raw_samples", "results"]
    ]

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            name = str(Path(os.fsdecode(args[0])).resolve())
            if any(name.startswith(v) for v in blocked):
                raise RuntimeError("Private read in memory probe")

    sys.addaudithook(audit)
    obs, ei = read_observation(path)
    chain, threshold = load_v3(CHAIN_PATH)
    spec = load_semantic(obs["app"], "repaired", root) if obs["app"] != "graph" else None
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    infer(ei, obs["app"], chain, threshold, spec)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 if sys.platform != "darwin" else 1024 * 1024
    return {
        "case_id": obs["case_id"],
        "baseline_peak_rss_mib": baseline / divisor,
        "total_peak_rss_mib": peak / divisor,
        "increment_over_baseline_peak_mib": (peak - baseline) / divisor,
        "private_read_attempts": 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--case")
    a = ap.parse_args()
    root = Path(a.data).resolve()
    if a.case:
        print(json.dumps(worker(root, Path(a.case))))
        return
    # Public benchmark metadata selects seed 8100 at the first and last size.
    specs = json.loads((root / "generation_scaling.json").read_text())
    selected = [
        v for v in specs if v["seed"] == 8100 and v["size_level"] in [0, 5] and v["status"] == "ok"
    ]
    rows = []
    for v in sorted(selected, key=lambda r: (r["family"], r["size_level"])):
        cid = v["case_ids"][0]  # generation order is none, D1, D6
        output = subprocess.check_output(
            [
                sys.executable,
                "-m",
                __package__ + ".memory_probe",
                "--data",
                str(root),
                "--case",
                str(root / "observations/scaling" / f"{cid}.json"),
            ],
            text=True,
        )
        row = dict(
            json.loads(output), family=v["family"], size=v["size"], seed=v["seed"], defense="none"
        )
        rows.append(row)
        print("MEMORY", json.dumps(row), flush=True)
    (root / "memory_probes.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "scope": "Fresh process; one CPU thread; one instance per family/endpoint size (seed8100); total RSS includes runtime, libraries and loaded checkpoints. Increment is over pre-inference peak, not a tensor-only allocation measurement.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
