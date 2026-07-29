from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from experiments.inversion2_neural.baselines import structural_grouping
from experiments.inversion2_neural.dataset import generate, labels_from, size_split
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.pair_model import group_via_pairs, precompute, train_pair_decoder

THRS = (0.3, 0.4, 0.5, 0.6, 0.7)

def _load(specs):
    out = []
    for app, params, seed in specs:
        bqm, dm = generate(app, seed, **params)
        ent, _ = labels_from(app, bqm, dm)
        feats, lab, _ = precompute(bqm, ent)
        out.append((app, bqm, ent, feats, lab))
    return out

def _ari(model, data, thr):
    d = defaultdict(list)
    for app, bqm, ent, _, _ in data:
        d[app].append(grouping_ari(group_via_pairs(model, bqm, len(ent), thr), ent))
    return {a: float(np.mean(v)) for a, v in d.items()}

def _v1(data):
    d = defaultdict(list)
    for app, bqm, ent, _, _ in data:
        d[app].append(grouping_ari(structural_grouping(app, bqm), ent))
    return {a: float(np.mean(v)) for a, v in d.items()}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apps", default="imageseg,portfolio")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="runs/inv2_v2b")
    args = ap.parse_args()
    apps = tuple(args.apps.split(","))

    tr, te = size_split(apps)
    train, test = _load(tr), _load(te)
    model, loss = train_pair_decoder([x[3] for x in train], [x[4] for x in train],
                                     epochs=args.epochs, lr=args.lr)
    thr = max(THRS, key=lambda t: float(np.mean(list(_ari(model, train, t).values()))))
    summary = {"apps": list(apps), "thr": thr, "train_loss": round(loss, 5),
               "train_ari_v2b": _ari(model, train, thr), "test_ari_v2b": _ari(model, test, thr),
               "test_ari_v1": _v1(test), "n_train": len(train), "n_test": len(test)}
    here = os.path.dirname(__file__)
    out = os.path.join(here, args.out)
    os.makedirs(out, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "thr": thr, "apps": apps},
               os.path.join(out, "decoder_v2b.pt"))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("SUMMARY " + json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
