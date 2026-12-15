"""Evaluate deterministic portfolio decoding after chain recovery under defenses."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.pipeline import (
    CHIP,
    HERE,
    M,
    inv1_chains,
    load_v3,
    recovered_bqm,
)
from experiments.portfolio.decode import recover_sigma, rel_err_upto_scale
from experiments.portfolio.generator import dwave_portfolio
from experiments.portfolio.inversion2 import infer_decode_map, map_accuracy

# Canonical D1-D6 set (matches train_defense.py / pipeline.py). D6 = Dtopo_decoy_phys is N/A for
# portfolio (dense embedding leaves no free inter-chain coupler) but is measured for completeness.
DEFAULT_DEFENSES = (
    "none",
    "D1_noise",
    "D2_intrachain_asym",
    "D3_varied_strength",
    "D4_weightpreserving",
    "D5_h_redistribute",
    "Dtopo_decoy_phys",
)


def score_portfolio(n: int, seed: int, defense: str, s: float, v3, v3_thr) -> dict:
    """One instance: defended pipeline -> deterministic un-encode -> map accuracy + context metrics."""
    bqm, dm, gt = dwave_portfolio(n, seed=seed)  # SPIN bqm + ground-truth DecodeMap + semantics
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    ei_d, _ = defended_ei(ei, g, defense, s, seed)  # defense perturbs couplers, not the embedding
    chains, inv1_ari, _cstar = inv1_chains(v3, v3_thr, ei_d, g)
    brec = recovered_bqm(ei_d, chains, g)  # recovered logical SPIN QUBO (decoy filter off)
    out = {
        "inv1_ari": float(inv1_ari),
        "n_rec": int(brec.num_variables),
        "map_acc": 0.0,
        "sigma_relerr": float("nan"),
        "ok": 0,
    }
    if brec.num_variables < 2:
        return out
    try:  # a crash IS the measurement: the hardcoded
        inferred, _diag = infer_decode_map(
            brec, gt.price
        )  # un-encode reads the value channel D1 destroys
        out["map_acc"] = float(map_accuracy(inferred, dm))
        out["ok"] = 1
    except Exception:  # under defense this legitimately fails
        return out
    try:  # context only: covariance up to the 490x ceiling
        sig_hat, _gh = recover_sigma(brec, inferred, gt.price)
        out["sigma_relerr"] = float(rel_err_upto_scale(sig_hat, gt.sigma))
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--defenses",
        default=",".join(DEFAULT_DEFENSES),
        help="comma list from: " + ",".join(DEFAULT_DEFENSES),
    )
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument(
        "--sizes", default="12", help="comma list of held-out portfolio sizes n (train max is 10)"
    )
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="runs/unencode/baseline_portfolio.json")
    args = ap.parse_args()

    v3, v3_thr = load_v3()
    sizes = [int(x) for x in args.sizes.split(",")]
    rows = []
    for defense in args.defenses.split(","):
        s = 0.0 if defense == "none" else args.strength
        agg = defaultdict(list)
        n_fail = n_tot = 0
        for n in sizes:
            for seed in range(args.seeds):
                r = score_portfolio(n, seed, defense, s, v3, v3_thr)
                n_tot += 1
                n_fail += 1 - r["ok"]
                agg["inv1_ari"].append(r["inv1_ari"])
                agg["map_acc"].append(r["map_acc"])
                if not np.isnan(r["sigma_relerr"]):
                    agg["sigma_relerr"].append(r["sigma_relerr"])
        row = {
            "defense": defense,
            "s": s,
            "app": "portfolio",
            "inv1_ari": round(float(np.mean(agg["inv1_ari"])), 3),
            "map_acc": round(float(np.mean(agg["map_acc"])), 3),
            "fail_rate": round(n_fail / max(n_tot, 1), 3),
            "sigma_relerr": (
                round(float(np.median(agg["sigma_relerr"])), 3) if agg["sigma_relerr"] else None
            ),
        }
        rows.append(row)
        print(
            f"  {defense:20s} inv1={row['inv1_ari']:.3f}  map_acc={row['map_acc']:.3f}  "
            f"fail={row['fail_rate']:.2f}  sig_relerr={row['sigma_relerr']}",
            flush=True,
        )

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)


if __name__ == "__main__":
    main()
