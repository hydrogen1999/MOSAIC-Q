from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from experiments.inversion1_defense.dataset import (InversionDataset, collate, load_instance,
                                                    load_manifest, split_names)
from experiments.inversion1_defense.eval import chain_ari, chains_from_scores, edge_prf
from experiments.inversion1_defense.model import EdgeStateGNN

THRESHOLDS = np.linspace(0.1, 0.9, 17)

def graph_balanced_loss(logits: Tensor, y: Tensor, refuted: Tensor, graph: Tensor, ng: int,
                        lam: float) -> Tensor:

    sp_neg = torch.nn.functional.softplus(logits)      # penalizes predicting positive on y=0
    sp_pos = torch.nn.functional.softplus(-logits)      # penalizes predicting negative on y=1
    pos = (y > 0.5)
    neg = (~pos) & (~refuted)
    lpos = _masked_graph_mean(sp_pos, pos, graph, ng)   # per-graph mean positive loss
    lneg = _masked_graph_mean(sp_neg, neg, graph, ng)   # per-graph mean unresolved-negative loss
    return _nanmean(lpos) + lam * _nanmean(lneg)

def _masked_graph_mean(vals: Tensor, mask: Tensor, graph: Tensor, ng: int) -> Tensor:
    s = torch.zeros(ng, device=vals.device).index_add_(0, graph, vals * mask.float())
    c = torch.zeros(ng, device=vals.device).index_add_(0, graph, mask.float())
    return torch.where(c > 0, s / c.clamp(min=1), torch.full_like(s, float("nan")))

def _nanmean(t: Tensor) -> Tensor:
    m = ~torch.isnan(t)
    return (t[m].mean() if m.any() else torch.zeros((), device=t.device))

@torch.no_grad()
def evaluate(model: EdgeStateGNN, names: list[str], data_dir: str, meta: dict, device: str,
             thresholds=THRESHOLDS) -> dict:

    model.eval()
    per_thr_ari = {float(t): [] for t in thresholds}
    rows = []
    for nm in names:
        inst = load_instance(os.path.join(data_dir, nm + ".npz"))
        batch = collate([inst])
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        logits = model.masked_logits(model(batch), batch["refuted"])
        prob = torch.sigmoid(logits).cpu().numpy()
        edges = inst["edges"].numpy()
        chain = inst["chain_id"].numpy()
        refuted = inst["refuted"].numpy()
        cl = edges[refuted] if refuted.any() else None
        n = inst["n_nodes"]
        aris = {}
        for t in thresholds:
            aris[float(t)] = chain_ari(n, edges, prob >= t, chain, cannot_link=cl)
            per_thr_ari[float(t)].append(aris[float(t)])
        r = meta[nm]
        rows.append({"name": nm, "app": r["app"], "defense": r["defense"], "size_key": r["size_key"],
                     "strength": r["strength"], "baseline": r["effective"], "aris": aris,
                     "prob": prob, "label": inst["edge_label"].numpy()})
    return {"per_thr_ari": per_thr_ari, "rows": rows}

def _by_strength(rows: list[dict], thr: float) -> dict:

    by = defaultdict(lambda: {"ari": [], "base": []})
    per_app = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["strength"]]["ari"].append(r["aris"][thr]); by[r["strength"]]["base"].append(r["baseline"])
        per_app[r["strength"]][r["app"]].append(r["aris"][thr])
    return {str(s): {"ari": round(statistics.mean(by[s]["ari"]), 4),
                     "baseline": round(statistics.mean(by[s]["base"]), 4), "n": len(by[s]["ari"]),
                     "per_app": {a: round(statistics.mean(v), 4) for a, v in sorted(per_app[s].items())}}
            for s in sorted(by)}

def _best_threshold(per_thr_ari: dict) -> tuple[float, float]:
    means = {t: float(np.mean(v)) for t, v in per_thr_ari.items()}
    best = max(means, key=means.get)
    return best, means[best]

def _stratify(rows: list[dict], thr: float) -> dict:
    by = defaultdict(lambda: {"ari": [], "base": []})
    for r in rows:
        key = f"{r['app']}|{r['defense']}"
        by[key]["ari"].append(r["aris"][thr]); by[key]["base"].append(r["baseline"])
    return {k: {"ari": round(statistics.mean(v["ari"]), 4), "baseline": round(statistics.mean(v["base"]), 4),
                "delta": round(statistics.mean(v["ari"]) - statistics.mean(v["base"]), 4), "n": len(v["ari"])}
            for k, v in sorted(by.items())}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v2")
    ap.add_argument("--out", default="runs/mvp")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init", default=None, help="checkpoint to initialize from (fine-tune); adopts its architecture")
    ap.add_argument("--split", default="embedding")     # or leave_app_out / leave_large_out
    ap.add_argument("--holdout-app", default=None)
    ap.add_argument("--only-defense", default=None, help="isolate one defense: train/eval on none + this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = os.path.join(os.path.dirname(__file__), args.data)
    out_dir = os.path.join(os.path.dirname(__file__), args.out)
    os.makedirs(out_dir, exist_ok=True)
    manifest = load_manifest(data_dir)
    if args.only_defense:                                # isolate one defense (+ the no-defense baseline)
        keep = {"none", args.only_defense}
        manifest = [r for r in manifest if r["defense"] in keep]
    meta = {r["name"]: r for r in manifest}
    sp = split_names(manifest, mode=args.split, seed=args.seed, holdout_app=args.holdout_app)
    log = open(os.path.join(out_dir, "metrics.jsonl"), "w")

    def emit(rec):
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec))

    emit({"event": "split", "mode": args.split, "train": len(sp["train"]), "val": len(sp["val"]),
          "test": len(sp["test"]), "device": device})

    ds = InversionDataset(data_dir, sp["train"])
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate,
                    num_workers=6, persistent_workers=True)   # parallel npz load: digit-scale instances are heavy
    n_edge_feat = load_instance(os.path.join(data_dir, sp["train"][0] + ".npz"))["edge_feat"].shape[1]
    emit({"event": "model", "n_edge_feat": n_edge_feat, "dim": args.dim})
    if args.init:                                        # fine-tune: adopt the checkpoint's architecture + weights
        init_path = args.init if os.path.isabs(args.init) else os.path.join(os.path.dirname(__file__), args.init)
        ck = torch.load(init_path, map_location=device)
        model = EdgeStateGNN(d=ck.get("dim", args.dim), n_edge_feat=n_edge_feat).to(device)
        model.load_state_dict(ck["state_dict"])
        emit({"event": "init", "from": args.init, "dim": ck.get("dim", args.dim)})
    else:
        model = EdgeStateGNN(d=args.dim, n_edge_feat=n_edge_feat).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val, best_state, best_thr = -1.0, None, 0.5
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for batch in dl:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad()
            l_full = graph_balanced_loss(model(batch), batch["edge_label"], batch["refuted"],
                                         batch["edge_graph"], batch["n_graphs"], args.lam)
            l_nov = graph_balanced_loss(model(batch, mask_value=True), batch["edge_label"],
                                        batch["refuted"], batch["edge_graph"], batch["n_graphs"], args.lam)
            loss = l_full + 0.5 * l_nov
            loss.backward(); opt.step()
            tot += float(loss)
        sched.step()
        if ep % 3 == 0 or ep == args.epochs - 1:
            ev = evaluate(model, sp["val"], data_dir, meta, device)
            thr, val_ari = _best_threshold(ev["per_thr_ari"])
            base = statistics.mean(meta[n]["effective"] for n in sp["val"])
            emit({"event": "epoch", "ep": ep, "loss": round(tot / max(1, len(dl)), 4),
                  "val_ari": round(val_ari, 4), "val_baseline": round(base, 4),
                  "val_delta": round(val_ari - base, 4), "thr": round(thr, 3)})
            if val_ari > best_val:
                best_val, best_thr = val_ari, thr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "n_edge_feat": n_edge_feat, "dim": args.dim,
                "best_thr": best_thr, "test_names": sp["test"]}, os.path.join(out_dir, "model.pt"))
    test_ev = evaluate(model, sp["test"], data_dir, meta, device)
    strata = _stratify(test_ev["rows"], best_thr)
    test_ari = statistics.mean(r["aris"][best_thr] for r in test_ev["rows"])
    test_base = statistics.mean(r["baseline"] for r in test_ev["rows"])
    summary = {"split": args.split, "holdout_app": args.holdout_app, "only_defense": args.only_defense,
               "best_thr": round(best_thr, 3), "best_val_ari": round(best_val, 4),
               "test_ari": round(test_ari, 4), "test_baseline": round(test_base, 4),
               "test_delta": round(test_ari - test_base, 4), "n_test": len(test_ev["rows"]),
               "by_strength": _by_strength(test_ev["rows"], best_thr), "strata": strata}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    emit({"event": "summary", **{k: summary[k] for k in ("best_thr", "test_ari", "test_baseline", "test_delta")}})
    for k, v in strata.items():
        emit({"event": "stratum", "group": k, **v})
    log.close()

if __name__ == "__main__":
    main()
