from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np

from experiments.inversion2_neural.ablation_arch import STRENGTHS, TEST, _recovered
from experiments.inversion2_neural.dataset import labels_from, size_split
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.pair_model import precompute
from experiments.inversion2_neural.pipeline import load_v3
from experiments.inversion2_neural.tree_decoder import group_via_tree, load_tree, save_tree, train_tree

CKPT = os.path.join(os.path.dirname(__file__), "models", "v2c_trees", "decoder_gbm.joblib")

def _heldout(bundle, v3, v3t) -> dict:
    out = defaultdict(list)
    for d in ("none", "D1_noise", "Dtopo_decoy_phys"):
        s = 0.0 if d == "none" else 0.6
        for app, params in TEST:
            for seed in range(3):
                brec, dm, cstar = _recovered(app, params, seed, d, s, v3, v3t)
                if brec is not None:
                    ent, _ = labels_from(app, brec, dm)
                    out[(d, app)].append(grouping_ari(group_via_tree(bundle, brec, cstar), ent))
    return {f"{d}|{app}": round(float(np.mean(v)), 3) for (d, app), v in out.items()}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    v3, v3t = load_v3()

    if args.eval_only:
        bundle = load_tree(CKPT)
        print(f"[tree] loaded {CKPT} ({len(bundle['feature_names'])} feat)", flush=True)
    else:
        tr, _ = size_split()
        tr = tr[::2]
        feats_list, labs_list = [], []
        for app, params, seed in tr:
            for d, ss in STRENGTHS.items():
                for s in ss:
                    brec, dm, cstar = _recovered(app, params, seed, d, s, v3, v3t)
                    if brec is not None:
                        f, l, _ = precompute(brec, labels_from(app, brec, dm)[0], cstar)
                        feats_list.append(f); labs_list.append(l)
        n_pairs = int(sum(len(f) for f in feats_list))
        bundle = train_tree(feats_list, labs_list, seed=args.seed)
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        save_tree(bundle, CKPT)
        print(f"[tree] trained on {n_pairs} pairs, saved -> {CKPT}", flush=True)

    ev = _heldout(bundle, v3, v3t)
    for k in sorted(ev):
        print(f"  {k:28s} ARI={ev[k]:.3f}", flush=True)

if __name__ == "__main__":
    main()
