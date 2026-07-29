from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import dimod
import numpy as np

from mosaic_q.attack.dequadratize import infer_ancillas
from mosaic_q.embedding.embed import embed_problem
from mosaic_q.quadratize import quadratize, random_hubo
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.pipeline import CHIP, HERE, M, inv1_chains, load_v3, recovered_bqm

DEFENSES = ("none", "D1_noise", "D2_intrachain_asym", "D3_varied_strength",
            "D4_weightpreserving", "D5_h_redistribute", "Dtopo_decoy_phys")

def make_qubo(n, seed, lam, n_terms, order=3):

    poly = random_hubo(n=n, n_terms=n_terms, order=order, seed=seed)
    bqm, key = quadratize(poly, strength=lam)
    relabel = {v: i for i, v in enumerate(sorted(bqm.variables, key=str))}   # string ancilla names -> int
    bqm_int = bqm.relabel_variables(relabel, inplace=False)
    ancilla_ids = {relabel[v] for v in key.ancillas}
    return bqm_int.change_vartype(dimod.SPIN, inplace=False), ancilla_ids

def f1(detected: set, true: set) -> float:
    if not true and not detected:
        return 1.0
    tp = len(detected & true)
    prec = tp / len(detected) if detected else 0.0
    rec = tp / len(true) if true else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--n-terms", type=int, default=10)
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--out", default="runs/unencode/graph_gadget_step0.json")
    args = ap.parse_args()

    v3, thr = load_v3()
    rows = []
    for defense in DEFENSES:
        s = 0.0 if defense == "none" else args.strength
        agg = defaultdict(list)
        for seed in range(args.seeds):
            bqm_spin, ancilla_ids = make_qubo(args.n, seed, args.lam, args.n_terms)
            ei, g = embed_problem(bqm_spin, CHIP, M, None, seed)
            ei_d, _ = defended_ei(ei, g, defense, s, seed)
            chains, inv1_ari, _c = inv1_chains(v3, thr, ei_d, g)
            brec = recovered_bqm(ei_d, chains, g)
            if brec.num_variables < 2:
                continue
            brec_bin = brec.change_vartype(dimod.BINARY, inplace=False)
            present = set(brec.variables)
            true = ancilla_ids & present
            detected = set(infer_ancillas(brec_bin).keys()) & present
            agg["inv1_ari"].append(float(inv1_ari))
            agg["anc_f1"].append(f1(detected, true))
            agg["n_anc"].append(len(true))
        row = {"defense": defense, "s": s,
               "inv1_ari": round(float(np.mean(agg["inv1_ari"])), 3),
               "anc_f1": round(float(np.mean(agg["anc_f1"])), 3),
               "n_anc": round(float(np.mean(agg["n_anc"])), 1)}
        rows.append(row)
        print(f"  {defense:20s} inv1={row['inv1_ari']:.3f}  anc_f1={row['anc_f1']:.3f}  "
              f"(avg {row['n_anc']} ancillas)", flush=True)

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
