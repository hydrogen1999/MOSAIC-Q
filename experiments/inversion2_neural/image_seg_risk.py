from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from mosaic_q.embedding.embed import embed_problem
from experiments.image_seg.grid_model import _neighbours, grid_seg_qubo, pixel_adjacency, recover_positions
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.pipeline import CHIP, M, inv1_chains, load_v3, recovered_bqm

def adj_preserve(pred_flat, rows, cols) -> float:

    pos = {i: (int(pred_flat[i]) // cols, int(pred_flat[i]) % cols) for i in range(rows * cols)}
    edges = list(_neighbours(rows, cols))
    ok = [abs(pos[i][0] - pos[j][0]) + abs(pos[i][1] - pos[j][1]) == 1 for i, j in edges]
    return float(np.mean(ok)) if ok else float("nan")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--defenses", default="none,D1_noise,Dtopo_decoy_phys")
    args = ap.parse_args()
    v3, thr = load_v3()
    for defense in args.defenses.split(","):
        s = 0.0 if defense == "none" else args.strength
        agg = defaultdict(list)
        for seed in range(args.seeds):
            bqm, _dm, _gt = grid_seg_qubo(args.rows, args.cols, args.k, seed)
            ei, g = embed_problem(bqm, CHIP, M, None, seed)
            ei_d, _ = defended_ei(ei, g, defense, s, seed)
            chains, inv1_ari, _c = inv1_chains(v3, thr, ei_d, g)
            brec = recovered_bqm(ei_d, chains, g)
            if brec.num_variables < 2:
                continue
            present = sorted(brec.variables)
            dm_rec = {"bit_to_px_label": {v: (v // args.k, v % args.k) for v in present},
                      "n_pixels": args.rows * args.cols, "n_labels": args.k}
            A = pixel_adjacency(brec, dm_rec)
            try:
                pred = recover_positions(A, args.rows, args.cols)
                ap_score = adj_preserve(pred, args.rows, args.cols)
            except Exception:
                ap_score = float("nan")
            frac_present = len(present) / (args.rows * args.cols * args.k)
            agg["inv1"].append(float(inv1_ari))
            agg["adj_preserve"].append(ap_score)
            agg["frac_bits"].append(frac_present)
        print(f"  {defense:10s} inv1={np.nanmean(agg['inv1']):.3f}  "
              f"spectral_adj_preserve={np.nanmean(agg['adj_preserve']):.3f}  "
              f"bits_recovered={np.nanmean(agg['frac_bits']):.2f}", flush=True)

if __name__ == "__main__":
    main()
