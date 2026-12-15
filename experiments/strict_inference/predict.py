"""Strict predictions are completed and saved before the scoring process starts."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from experiments.inversion2_neural.pipeline import load_v3
from .core import (
    CHAIN_PATH,
    attack_from_chains,
    chain_predict,
    decode_layout,
    load_semantic,
    read_observation,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-set", choices=["frozen", "repaired"], required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path(args.data).resolve()
    forbidden = str(root / "truth") + os.sep
    audit = {"truth_read_attempts": 0}

    def deny_truth(event, values):
        if event == "open" and isinstance(values[0], (str, bytes, os.PathLike)):
            path = str(Path(os.fsdecode(values[0])).resolve())
            if path.startswith(forbidden):
                audit["truth_read_attempts"] += 1
                raise RuntimeError("Strict inference attempted to read private truth: " + path)

    sys.addaudithook(deny_truth)
    out = root / "predictions" / args.model_set / args.split
    out.mkdir(parents=True, exist_ok=True)
    chain_model, threshold = load_v3(CHAIN_PATH)
    specs = {app: load_semantic(app, args.model_set, root) for app in ["portfolio", "imageseg"]}
    sources = [CHAIN_PATH] + sorted({s[-1] for s in specs.values()})
    manifest = {
        "model_set": args.model_set,
        "chain_threshold": threshold,
        "strict_inputs": ["h", "J", "hardware", "m", "application_identity"],
        "shape_supplied": False,
        "pixel_groups_supplied": False,
        "gt_used_in_strict_inference": False,
        "checkpoint_sha256": {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources
        },
        "cases": [],
    }
    for path in sorted((root / "observations" / args.split).glob("*.json")):
        obs, ei = read_observation(path)
        spec = specs[obs["app"]]
        started = time.monotonic()
        chains = chain_predict(ei, chain_model, threshold)
        groups, roles, bqm = attack_from_chains(ei, chains, spec)
        rg, rr, _ = attack_from_chains(ei, chains, spec, rename_seed=27102026)
        x, y = (
            np.array([groups[i] for i in range(len(chains))]),
            np.array([rg[i] for i in range(len(chains))]),
        )
        disagreements = int(np.triu((x[:, None] == x) != (y[:, None] == y), k=1).sum())
        row = {
            "case_id": obs["case_id"],
            "app": obs["app"],
            "model_set": args.model_set,
            "chains": [sorted(c) for c in chains],
            "groups": groups,
            "roles": roles,
            "renamed_groups": rg,
            "renamed_roles": rr,
            "rename_pair_disagreements": disagreements,
            "n_predicted_chains": len(chains),
            "n_semantic_input_variables": len(groups),
            "semantic_threshold": spec[2],
            "endpoint_corrected": spec[3],
        }
        if obs["app"] == "imageseg":
            row["layout"] = decode_layout(bqm, groups)
            row["renamed_layout"] = decode_layout(bqm, rg)
        row["seconds_including_rename_control"] = time.monotonic() - started
        (out / path.name).write_text(json.dumps(row))
        manifest["cases"].append(
            {
                "case_id": obs["case_id"],
                "prediction_sha256": hashlib.sha256((out / path.name).read_bytes()).hexdigest(),
            }
        )
        print(
            "PREDICT",
            args.model_set,
            obs["case_id"],
            obs["app"],
            len(chains),
            "rename_changes",
            disagreements,
            flush=True,
        )
    manifest.update(audit)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("PREDICTION_DONE", len(manifest["cases"]), audit, flush=True)


if __name__ == "__main__":
    main()
