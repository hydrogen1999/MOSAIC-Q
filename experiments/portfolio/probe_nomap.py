from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import dimod
import numpy as np

from mosaic_q.attack.coefficients import deaggregate
from mosaic_q.attack.structure import refine_with_h
from mosaic_q.embedding.embed import embed_problem
from mosaic_q.metrics.partition import partition_scores
from mosaic_q.metrics.recovery import match_chains

from experiments.portfolio.decode import recover_sigma, rel_err_upto_scale
from experiments.portfolio.generator import dwave_portfolio
from experiments.portfolio.inversion2 import infer_decode_map, map_accuracy

CHIP, M = "advantage_system4", 16

def _recovered_bqm_abs(ei, chains, gt) -> dimod.BinaryQuadraticModel:

    matched = match_chains(chains, gt)
    _, j_rec = deaggregate(ei, chains)
    bqm = dimod.BinaryQuadraticModel(dimod.SPIN)
    for (ia, ib), w in j_rec.items():
        la, lb = matched.get(ia), matched.get(ib)
        if la is not None and lb is not None and la >= 0 and lb >= 0 and la != lb:
            bqm.add_quadratic(la, lb, abs(float(w)))
    return bqm

def run_one(n: int, seed: int) -> dict:
    bqm, dm, gt = dwave_portfolio(n, seed=seed)
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    chains = refine_with_h(ei)
    truth = [frozenset(c) for c in g.embedding.values()]
    ps = partition_scores(chains, truth, sorted(ei.qubits()))

    # clean-QUBO structured no-map (reference: pure decoder, no attack noise)
    dm_c, diag_c = infer_decode_map(bqm, gt.price)
    sig_c, _ = recover_sigma(bqm, dm_c, gt.price, alpha=gt.alpha)
    clean = {"map_acc": map_accuracy(dm_c, dm),
             "sigma_relerr": rel_err_upto_scale(sig_c, gt.sigma), "n_clusters": diag_c["n_clusters"]}

    # recovered-QUBO structured no-map (the real attack)
    rec = {"map_acc": float("nan"), "sigma_relerr": float("nan"), "n_clusters": -1, "err": None}
    try:
        brec = _recovered_bqm_abs(ei, chains, g)
        dm_hat, diag = infer_decode_map(brec, gt.price)
        sig_hat, _ = recover_sigma(brec, dm_hat, gt.price, alpha=gt.alpha)
        rec = {"map_acc": map_accuracy(dm_hat, dm),
               "sigma_relerr": rel_err_upto_scale(sig_hat, gt.sigma),
               "n_clusters": diag["n_clusters"], "err": None}
    except Exception as e:  # noqa: BLE001
        rec["err"] = f"{type(e).__name__}: {e}"

    return {"n_stocks": n, "seed": seed, "logical_vars": bqm.num_variables,
            "chain_ari": round(float(ps.get("ari", float("nan"))), 4),
            "clean_map_acc": round(clean["map_acc"], 4),
            "clean_sigma_relerr": round(float(clean["sigma_relerr"]), 6),
            "rec_map_acc": round(float(rec["map_acc"]), 4),
            "rec_sigma_relerr": round(float(rec["sigma_relerr"]), 4),
            "rec_n_clusters": rec["n_clusters"], "rec_err": rec["err"]}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="6,8", help="comma-separated stock counts")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tag", default="", help="output filename tag (e.g. host)")
    args = ap.parse_args()
    ns = [int(x) for x in args.n.split(",")]

    print(f"structured NO-MAP second inversion on {CHIP} (classical, 0 QPU)", file=sys.stderr)
    print("clean = decoder on the exact QUBO; rec = decoder on the MOSAIC-Q-recovered QUBO.\n",
          file=sys.stderr)
    rows = []
    for n in ns:
        for seed in range(args.seeds):
            try:
                r = run_one(n, seed)
            except Exception as e:  # noqa: BLE001
                print(f"  n={n} s{seed} FATAL {type(e).__name__}: {e}", file=sys.stderr)
                continue
            rows.append(r)
            print(f"  n={r['n_stocks']:2d} s{seed} vars={r['logical_vars']:2d} ARI={r['chain_ari']:.2f} "
                  f"| CLEAN map={r['clean_map_acc']:.2f} Sig={r['clean_sigma_relerr']:.1e} "
                  f"| REC map={r['rec_map_acc']:.2f} Sig={r['rec_sigma_relerr']:.3f}"
                  + (f" ERR={r['rec_err']}" if r["rec_err"] else ""), file=sys.stderr)

    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    (out / f"portfolio_nomap_{'_'.join(map(str, ns))}{tag}.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {len(rows)} rows -> {out}", file=sys.stderr)

if __name__ == "__main__":
    main()
