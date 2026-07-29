from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from experiments.inversion2_neural.baselines import structural_grouping
from experiments.inversion2_neural.dataset import build_from, generate, size_split
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.model import NodeGroupGNN, collate, group_from_embeddings, pair_loss

THRS = (0.3, 0.4, 0.5, 0.6, 0.7)

def _load(specs):

    out = []
    for app, params, seed in specs:
        bqm, dm = generate(app, seed, **params)
        out.append(((app, params, seed), build_from(app, bqm, dm), bqm))
    return out

def _v2_scores(model, loaded, thr):

    v2 = defaultdict(list)
    model.eval()
    for (app, _, _), inst, _ in loaded:
        with torch.no_grad():
            emb, _ = model(collate([inst]))
        v2[app].append(grouping_ari(group_from_embeddings(emb, thr), inst["entity"]))
    return {a: float(np.mean(v)) for a, v in v2.items()}

def _v1_scores(loaded):

    v1 = defaultdict(list)
    for (app, _, _), inst, bqm in loaded:
        v1[app].append(grouping_ari(structural_grouping(app, bqm), inst["entity"]))
    return {a: float(np.mean(v)) for a, v in v1.items()}

def _best_thr(model, train):
    return max(THRS, key=lambda t: float(np.mean(list(_v2_scores(model, train, t).values()))))

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apps", default="imageseg,portfolio")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--scale", type=float, default=5.0, help="contrastive temperature (higher = crisper)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--out", default="runs/inv2_v2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    apps = tuple(args.apps.split(","))

    tr_specs, te_specs = size_split(apps)
    train, test = _load(tr_specs), _load(te_specs)
    here = os.path.dirname(__file__)
    out = os.path.join(here, args.out)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.jsonl"), "w")

    def log(**kw):
        logf.write(json.dumps(kw) + "\n"); logf.flush()

    tr_n = sorted({t[1]["n_nodes"] for t in train}); te_n = sorted({t[1]["n_nodes"] for t in test})
    log(event="start", apps=apps, n_train=len(train), n_test=len(test),
        train_node_sizes=[tr_n[0], tr_n[-1]], test_node_sizes=[te_n[0], te_n[-1]])
    print(f"[inv2] train {len(train)} (nodes {tr_n[0]}-{tr_n[-1]}), test {len(test)} "
          f"(nodes {te_n[0]}-{te_n[-1]})", flush=True)

    v1_test = _v1_scores(test)                         # model-independent -> compute once
    log(event="v1_baseline", test_ari_v1=v1_test)
    model = NodeGroupGNN(d=args.dim, n_blocks=args.blocks)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    insts = [t[1] for t in train]
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(len(insts))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch):
            b = collate([insts[j] for j in order[i:i + args.batch]])
            opt.zero_grad()
            emb, _ = model(b)
            loss = pair_loss(emb, b["entity"], b["batch"], scale=args.scale)
            loss.backward(); opt.step()
            tot += float(loss); nb += 1
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            thr = _best_thr(model, train)
            tr2 = _v2_scores(model, train, thr)
            te2 = _v2_scores(model, test, thr)
            log(event="epoch", ep=ep + 1, loss=round(tot / max(nb, 1), 4), thr=thr,
                train_ari=tr2, test_ari_v2=te2, test_ari_v1=v1_test)
            print(f"  ep{ep + 1:4d} loss={tot / max(nb, 1):.3f} thr={thr} "
                  f"test_v2={ {k: round(v, 3) for k, v in te2.items()} }", flush=True)

    thr = _best_thr(model, train)
    te2 = _v2_scores(model, test, thr)
    torch.save({"state_dict": model.state_dict(), "dim": args.dim, "blocks": args.blocks,
                "thr": thr, "apps": apps}, os.path.join(out, "decoder_v2.pt"))
    # diagnostic (NOT an attack claim): per-app best-on-test threshold, to tell a threshold-transfer gap
    # (oracle >> train-selected) from a real embedding size-gen gap (oracle ~ train-selected).
    by_thr = {t: _v2_scores(model, test, t) for t in THRS}
    oracle = {a: max(by_thr[t][a] for t in THRS) for a in te2}
    tr2 = _v2_scores(model, train, thr)
    summary = {"apps": list(apps), "thr": thr, "train_ari_v2": tr2, "test_ari_v2": te2,
               "test_ari_v2_oracle_thr": oracle, "test_ari_v1": v1_test,
               "n_train": len(train), "n_test": len(test)}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    log(event="done", **summary)
    print("SUMMARY " + json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
