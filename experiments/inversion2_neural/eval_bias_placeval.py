from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.pipeline import (CHIP, HERE, M, inv1_chains, load_decoder,
                                                    load_v3, recovered_bqm)
from experiments.inversion2_neural.unencode_gnn import DEFENSES, unencode_labels
from experiments.portfolio.generator import dwave_portfolio

def bias_rank_placeval(bqm, grouping) -> np.ndarray:

    qs = sorted(bqm.variables)
    habs = np.array([abs(float(bqm.get_linear(v))) for v in qs])
    pv = np.zeros(len(qs), dtype=np.int64)
    for gid in np.unique(grouping):
        idx = np.where(grouping == gid)[0]
        order = idx[np.argsort(habs[idx], kind="stable")]      # ascending |h| -> exponent 0,1,2,...
        for rank, i in enumerate(order):
            pv[i] = rank
    return pv

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="12")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--out", default="runs/unencode/bias_placeval_baseline.json")
    args = ap.parse_args()

    v3, thr = load_v3()
    decode_fn, _ = load_decoder("v2c")                          # deployed tree grouping (2a)
    sizes = [int(x) for x in args.sizes.split(",")]
    rows = []
    for defense in DEFENSES:
        s = 0.0 if defense == "none" else args.strength
        agg = defaultdict(list)
        for n in sizes:
            for seed in range(args.seeds):
                bqm, dm, _gt = dwave_portfolio(n, seed=seed)
                ei, g = embed_problem(bqm, CHIP, M, None, seed)
                ei_d, _ = defended_ei(ei, g, defense, s, seed)
                chains, _ari, cstar = inv1_chains(v3, thr, ei_d, g)
                brec = recovered_bqm(ei_d, chains, g)
                if brec.num_variables < 2:
                    continue
                ent_true, slack, pv_true = unencode_labels(brec, dm)
                share = slack == 0
                if not share.any():
                    continue
                pv_true_grp = bias_rank_placeval(brec, ent_true)
                agg["acc_true_grp"].append(float((pv_true_grp[share] == pv_true[share]).mean()))
                try:
                    grp_tree = np.asarray(decode_fn(brec, cstar))
                    pv_tree = bias_rank_placeval(brec, grp_tree)
                    agg["acc_tree_grp"].append(float((pv_tree[share] == pv_true[share]).mean()))
                except Exception:
                    agg["acc_tree_grp"].append(0.0)
        row = {"defense": defense, "s": s, "app": "portfolio", "n_eval": len(agg["acc_true_grp"]),
               "pv_acc_true_grp": round(float(np.mean(agg["acc_true_grp"])), 3),
               "pv_acc_tree_grp": round(float(np.mean(agg["acc_tree_grp"])), 3)}
        rows.append(row)
        print(f"  {defense:20s} pv_acc(true_grp)={row['pv_acc_true_grp']:.3f}  "
              f"pv_acc(tree_grp)={row['pv_acc_tree_grp']:.3f}", flush=True)

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
