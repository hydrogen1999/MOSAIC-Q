from __future__ import annotations

import argparse
import json
import os

import torch

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.dataset import generate, labels_from, size_split
from experiments.inversion2_neural.pair_model import precompute, train_pair_decoder
from experiments.inversion2_neural.pipeline import CHIP, M, inv1_chains, load_v3, recovered_bqm

DEFENSES = ["none", "D1_noise", "D2_intrachain_asym", "D3_varied_strength",
            "D4_weightpreserving", "D5_h_redistribute", "Dtopo_decoy_phys"]

def recovered_features(app, params, seed, defense, s, v3, v3t):

    bqm, dm = generate(app, seed, **params)
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    ei_d, _ = defended_ei(ei, g, defense, s, seed)
    chains, _, cstar = inv1_chains(v3, v3t, ei_d, g)
    brec = recovered_bqm(ei_d, chains, g)
    if brec.num_variables < 2:
        return None
    ent, _ = labels_from(app, brec, dm)
    feats, lab, _ = precompute(brec, ent, cstar)
    return feats, lab

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=700)
    ap.add_argument("--out", default="runs/inv2_v2b_defense")
    args = ap.parse_args()
    v3, v3t = load_v3()
    tr, _ = size_split()
    tr = tr[::2]                                          # subsample specs; multi-strength adds the volume

    # multi-strength augmentation: the stressors (D1 noise, D6 decoy) at several strengths/densities so
    # v2b sees the full corruption range; the harmless value defenses at one representative strength.
    def strengths_for(d):
        if d == "none":
            return [0.0]
        if d == "Dtopo_decoy_phys":
            return [0.5, 1.0, 2.0, 3.0]
        if d == "D1_noise":
            return [0.2, 0.4, 0.6, 0.8, 1.0]
        return [args.strength]

    feats, labs = [], []
    for app, params, seed in tr:
        for d in DEFENSES:
            for s in strengths_for(d):
                r = recovered_features(app, params, seed, d, s, v3, v3t)
                if r is not None:
                    feats.append(r[0]); labs.append(r[1])
    print(f"[defense-aware] {len(feats)} recovered instances, "
          f"{sum(len(f) for f in feats)} pooled pairs", flush=True)
    model, loss = train_pair_decoder(feats, labs, epochs=args.epochs)

    here = os.path.dirname(__file__)
    out = os.path.join(here, args.out)
    os.makedirs(out, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "thr": 0.5,
                "apps": ("imageseg", "portfolio"), "defense_aware": True},
               os.path.join(out, "decoder_v2b_defense.pt"))
    json.dump({"train_loss": round(loss, 5), "n_instances": len(feats), "defenses": DEFENSES},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("SAVED " + os.path.join(out, "decoder_v2b_defense.pt"), flush=True)

if __name__ == "__main__":
    main()
