"""Explicit GT-using controls, run AFTER the separate strict inference process."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import dimod
import numpy as np
import torch
from mosaic_q.metrics.recovery import match_chains
from experiments.image_seg.grid_model import recover_positions
from .core import (
    attack_from_chains,
    canonical_groups,
    contract,
    decode_layout,
    load_semantic,
    read_observation,
    semantic_predict,
)


def truth_object(truth):
    emb = {int(v): qs for v, qs in truth["embedding"].items()}
    q2v = {q: v for v, qs in emb.items() for q in qs}
    return SimpleNamespace(embedding=emb, qubit_to_logical=lambda: q2v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-set", choices=["frozen", "repaired"], required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path(args.data)
    pred_dir = root / "predictions" / args.model_set / "test"
    manifest = json.loads((pred_dir / "manifest.json").read_text())
    assert manifest["truth_read_attempts"] == 0
    out = root / "controls" / args.model_set
    out.mkdir(parents=True, exist_ok=True)
    specs = {app: load_semantic(app, args.model_set, root) for app in ["portfolio", "imageseg"]}
    for case in manifest["cases"]:
        cid = case["case_id"]
        obs, ei = read_observation(root / "observations/test" / f"{cid}.json")
        truth = json.loads((root / "truth/test" / f"{cid}.json").read_text())
        pred = json.loads((pred_dir / f"{cid}.json").read_text())
        chains = [frozenset(c) for c in pred["chains"]]
        matched = match_chains(chains, truth_object(truth))
        bqm = contract(ei, chains)
        retained = {i: v for i, v in matched.items() if v >= 0}
        b = dimod.BinaryQuadraticModel(
            {v: float(bqm.get_linear(i)) for i, v in retained.items()}, {}, 0, dimod.SPIN
        )
        for (i, j), value in bqm.quadratic.items():
            if i in retained and j in retained:
                b.add_quadratic(retained[i], retained[j], float(value))
        sg, sr = semantic_predict(b, specs[obs["app"]])
        groups = canonical_groups({i: sg[v] for i, v in retained.items()})
        roles = {i: sr[v] for i, v in retained.items()} if sr else {}
        legacy = {
            "chains": pred["chains"],
            "groups": groups,
            "roles": roles,
            "matched_ids": matched,
            "n_semantic_input_variables": len(b.variables),
        }
        if obs["app"] == "imageseg":
            legacy["layout"] = decode_layout(b, {v: groups[i] for i, v in retained.items()})
        oracle_chains = sorted(
            [frozenset(qs) for qs in truth["embedding"].values()], key=lambda c: min(c)
        )
        og, roles, ob = attack_from_chains(ei, oracle_chains, specs[obs["app"]])
        oracle = {
            "chains": [sorted(c) for c in oracle_chains],
            "groups": og,
            "roles": roles,
            "n_semantic_input_variables": len(oracle_chains),
        }
        if obs["app"] == "imageseg":
            oracle["layout"] = decode_layout(ob, og)
        record = {"case_id": cid, "legacy": legacy, "oracle_chains": oracle}
        if truth["family"] == "image_grid":
            R, C = truth["params"]["rows"], truth["params"]["cols"]
            true_groups = {v: truth["semantics"][str(v)]["entity"] for v in b.variables}
            pixel_groups = {i: true_groups[v] for i, v in retained.items()}
            A = np.zeros((R * C, R * C))
            for u, v in b.quadratic:
                a, z = true_groups[u], true_groups[v]
                if a != z:
                    A[a, z] = A[z, a] = 1
            pos = recover_positions(A, R, C)
            record["legacy_true_index_layout"] = {
                "chains": pred["chains"],
                "groups": pixel_groups,
                "roles": {},
                "layout": {
                    "positions": {
                        str(i): [int(pos[i]) // C, int(pos[i]) % C] for i in range(R * C)
                    },
                    "shape": [R, C],
                    "method": "original_spectral_with_true_pixel_ids_and_shape",
                },
            }
        (out / f"{cid}.json").write_text(json.dumps(record))
        print("CONTROL", args.model_set, cid, "kept", len(retained), "/", len(chains), flush=True)
    print("CONTROLS_DONE", len(manifest["cases"]), flush=True)


if __name__ == "__main__":
    main()
