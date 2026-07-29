from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.dataset import generate, labels_from, size_split
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.hybrid import (HybridPairDecoder, group_via_hybrid, hybrid_instance,
                                                  train_hybrid)
from experiments.inversion2_neural.pipeline import CHIP, M, inv1_chains, load_v3, recovered_bqm

DEFENSES = ["none", "D1_noise", "D2_intrachain_asym", "D3_varied_strength",
            "D4_weightpreserving", "D5_h_redistribute", "Dtopo_decoy_phys"]
HERE = os.path.dirname(__file__)
CKPT = os.path.join(HERE, "runs", "inv2_v2b_hybrid", "decoder_v2b_hybrid.pt")

def _strengths(d):
    if d == "none":
        return [0.0]
    if d == "Dtopo_decoy_phys":
        return [0.5, 1.0, 2.0, 3.0]
    if d == "D1_noise":
        return [0.2, 0.4, 0.6, 0.8, 1.0]
    return [0.6]

def _recovered(app, params, seed, defense, s, v3, v3t):
    bqm, dm = generate(app, seed, **params)
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    ei_d, _ = defended_ei(ei, g, defense, s, seed)
    chains, _, cstar = inv1_chains(v3, v3t, ei_d, g)
    brec = recovered_bqm(ei_d, chains, g)
    return (brec, dm, cstar) if brec.num_variables >= 2 else (None, None, None)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    v3, v3t = load_v3()
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)

    if args.eval_only:
        model = HybridPairDecoder()
        model.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    else:
        tr, _ = size_split()
        tr = tr[::2]
        insts = []
        for app, params, seed in tr:
            for d in DEFENSES:
                for s in _strengths(d):
                    brec, dm, cstar = _recovered(app, params, seed, d, s, v3, v3t)
                    if brec is not None:
                        insts.append(hybrid_instance(app, brec, dm, cstar))
        print(f"[hybrid] {len(insts)} recovered training instances", flush=True)
        model, loss = train_hybrid(insts, epochs=args.epochs)
        torch.save({"state_dict": model.state_dict()}, CKPT)
        print(f"SAVED {CKPT} (loss {loss:.4f})", flush=True)

    # HELD-OUT sizes (n=12, d5): NOT in the hybrid's training set -> leak-free. 3-way: hybrid vs pure-v2b vs v1.
    from experiments.inversion2_neural.baselines import structural_grouping
    from experiments.inversion2_neural.pair_model import group_via_pairs
    from experiments.inversion2_neural.pipeline import load_v2b
    pure, _ = load_v2b(os.path.join(HERE, "runs", "inv2_v2b_defense", "decoder_v2b_defense.pt"))
    test = [("portfolio", {"n": 12}), ("imageseg", {"dims": 5, "k": 2})]
    rows = []
    for d in DEFENSES:
        s = 0.0 if d == "none" else 0.6
        agg = {a: defaultdict(list) for a in ("imageseg", "portfolio")}
        for app, params in test:
            for seed in range(3):
                brec, dm, cstar = _recovered(app, params, seed, d, s, v3, v3t)
                if brec is None:
                    continue
                ent, _ = labels_from(app, brec, dm)
                agg[app]["hybrid"].append(grouping_ari(group_via_hybrid(model, brec, 0.5, cstar), ent))
                agg[app]["pure"].append(grouping_ari(group_via_pairs(pure, brec, brec.num_variables, 0.5, cstar), ent))
                try:
                    agg[app]["v1"].append(grouping_ari(structural_grouping(app, brec), ent))
                except Exception:
                    agg[app]["v1"].append(float("nan"))
        for app in ("imageseg", "portfolio"):
            r = {"defense": d, "app": app,
                 **{k: round(float(np.nanmean(agg[app][k])), 3) for k in ("hybrid", "pure", "v1")}}
            rows.append(r)
            print(f"  {d:18s} {app:10s} hybrid={r['hybrid']:.3f} pure={r['pure']:.3f} v1={r['v1']:.3f}",
                  flush=True)
    json.dump(rows, open(os.path.join(os.path.dirname(CKPT), "eval.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
