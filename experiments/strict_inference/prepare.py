"""Client-side generation; public observations and private labels are separate."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time
import numpy as np
import torch
from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.dataset import labels_from
from experiments.portfolio.generator import dwave_portfolio
from experiments.image_seg.generator import image_seg_qubo
from experiments.image_seg.grid_model import grid_seg_qubo

SETTINGS = [("none", 0.0), ("D1_noise", 0.6), ("D1_noise", 5.0), ("Dtopo_decoy_phys", 1.0)]
SPLITS = {"train": range(1000, 1024), "val": range(2000, 2006), "test": range(7000, 7010)}


def make(family, split, seed, index):
    test = split == "test"
    if family == "portfolio":
        n = 12 if test else [6, 8, 10][index % 3]
        bqm, dm, _ = dwave_portfolio(n, seed=seed)
        ent, slack = labels_from("portfolio", bqm, dm)
        pv = []
        for v in sorted(bqm.variables):
            c = (
                dm.share_bits[v][1]
                if v in dm.share_bits
                else dm.slack_bits[v] / dm.slack_granularity
            )
            pv.append(int(np.clip(round(np.log2(max(c, 1e-9))), 0, 7)))
        params = {"assets": n}
    elif family == "image_cg":
        d, k = (5, 2 + index % 2) if test else [(3, 2), (3, 3), (4, 2), (4, 3)][index % 4]
        bqm, dm, _ = image_seg_qubo(d, k, seed=seed)
        ent, slack = labels_from("imageseg", bqm, dm)
        pv = np.zeros(len(ent), int)
        params = {"rows": d, "cols": d, "k": k}
    else:
        rows, cols = ([(5, 6), (6, 7)] if test else [(3, 4), (4, 5)])[index % 2]
        k = 3
        bqm, dm, _ = grid_seg_qubo(rows, cols, k=k, seed=seed)
        ent = np.array([dm["bit_to_px_label"][v][0] for v in sorted(bqm.variables)])
        slack, pv = np.zeros(len(ent), int), np.zeros(len(ent), int)
        params = {"rows": rows, "cols": cols, "k": k}
    semantics = {
        str(v): {"entity": int(e), "slack": int(s), "pv": int(p)}
        for v, e, s, p in zip(sorted(bqm.variables), ent, slack, pv)
    }
    return bqm, semantics, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()
    root = Path(args.out)
    for folder in ["observations", "truth"]:
        for split in args.splits.split(","):
            (root / folder / split).mkdir(parents=True, exist_ok=True)
    log = root / "generation.jsonl"
    failures = []
    for split in args.splits.split(","):
        for family in ["portfolio", "image_cg", "image_grid"]:
            for i, seed in enumerate(SPLITS[split]):
                stem = f"{split}|{family}|{seed}"
                ids = [
                    hashlib.sha256(f"{stem}|{d}|{s}".encode()).hexdigest()[:20] for d, s in SETTINGS
                ]
                if all((root / "truth" / split / f"{cid}.json").exists() for cid in ids):
                    continue
                started = time.monotonic()
                try:
                    bqm, semantics, params = make(family, split, seed, i)
                    ei, gt = embed_problem(bqm, "advantage_system4", 16, None, seed)
                    for (defense, strength), cid in zip(SETTINGS, ids):
                        defended, _ = defended_ei(ei, gt, defense, strength, seed)
                        obs = {
                            "case_id": cid,
                            "app": "portfolio" if family == "portfolio" else "imageseg",
                            "h": [[int(q), float(w)] for q, w in sorted(defended.h.items())],
                            "J": [
                                [int(u), int(v), float(w)]
                                for (u, v), w in sorted(defended.J.items())
                            ],
                            "hardware": defended.hardware,
                            "m": defended.m,
                        }
                        truth = {
                            "case_id": cid,
                            "family": family,
                            "seed": seed,
                            "split": split,
                            "params": params,
                            "defense": defense,
                            "strength": strength,
                            "embedding": {
                                str(v): list(map(int, qs)) for v, qs in gt.embedding.items()
                            },
                            "semantics": semantics,
                            "logical_h": [[int(v), float(w)] for v, w in bqm.linear.items()],
                            "logical_J": [
                                [int(u), int(v), float(w)] for (u, v), w in bqm.quadratic.items()
                            ],
                            "added_couplers": len(set(defended.J) - set(ei.J)),
                        }
                        (root / "observations" / split / f"{cid}.json").write_text(json.dumps(obs))
                        (root / "truth" / split / f"{cid}.json").write_text(json.dumps(truth))
                    row = {
                        "split": split,
                        "family": family,
                        "seed": seed,
                        "params": params,
                        "logical_variables": len(bqm.variables),
                        "qubits": len(ei.qubits()),
                        "seconds": round(time.monotonic() - started, 3),
                    }
                    with log.open("a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                except Exception as exc:
                    failure = {
                        "split": split,
                        "family": family,
                        "seed": seed,
                        "error": repr(exc),
                        "seconds": time.monotonic() - started,
                    }
                    failures.append(failure)
                    print("FAILURE", json.dumps(failure), flush=True)
    (root / "generation_failures.json").write_text(json.dumps(failures, indent=2))
    (root / "environment.json").write_text(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            },
            indent=2,
        )
    )
    print("GENERATION_DONE", len(failures), "failures", flush=True)


if __name__ == "__main__":
    main()
