from __future__ import annotations

import argparse
import json
import os
import statistics
import warnings

warnings.filterwarnings("ignore")   # sklearn ARI emits a per-call UserWarning; keep the log readable

import torch
from torch.utils.data import DataLoader

from experiments.inversion1_defense.arch_variants import GATv2, GCN, GINE, EdgeMLP, GraphSAGE
from experiments.inversion1_defense.dataset import (InversionDataset, collate, load_instance,
                                                    load_manifest, split_names)
from experiments.inversion1_defense.model import EdgeStateGNN
from experiments.inversion1_defense.train import (THRESHOLDS, _best_threshold, _stratify, evaluate,
                                                  graph_balanced_loss)

ARCHS = {"EdgeMLP (no graph)": EdgeMLP, "GCN": GCN, "GraphSAGE": GraphSAGE, "GINE (edge-feat)": GINE,
         "GATv2 (attention)": GATv2, "EdgeStateGNN (proposed)": EdgeStateGNN}

def train_one(cls, sp, data_dir, meta, args, device):
    torch.manual_seed(args.seed)
    ds = InversionDataset(data_dir, sp["train"])
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate)
    n_edge_feat = load_instance(os.path.join(data_dir, sp["train"][0] + ".npz"))["edge_feat"].shape[1]
    model = cls(d=args.dim, n_edge_feat=n_edge_feat).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_val, best_state, best_thr = -1.0, None, 0.5
    for ep in range(args.epochs):
        model.train()
        for batch in dl:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad()
            l_full = graph_balanced_loss(model(batch), batch["edge_label"], batch["refuted"],
                                         batch["edge_graph"], batch["n_graphs"], args.lam)
            l_nov = graph_balanced_loss(model(batch, mask_value=True), batch["edge_label"],
                                        batch["refuted"], batch["edge_graph"], batch["n_graphs"], args.lam)
            (l_full + 0.5 * l_nov).backward()
            opt.step()
        sched.step()
        if ep % 3 == 0 or ep == args.epochs - 1:
            ev = evaluate(model, sp["val"], data_dir, meta, device)
            thr, val_ari = _best_threshold(ev["per_thr_ari"])
            if val_ari > best_val:
                best_val, best_thr = val_ari, thr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    ev = evaluate(model, sp["test"], data_dir, meta, device)
    strata = _stratify(ev["rows"], best_thr)
    test_ari = statistics.mean(r["aris"][best_thr] for r in ev["rows"])
    test_base = statistics.mean(r["baseline"] for r in ev["rows"])
    return {"test_ari": round(test_ari, 4), "test_baseline": round(test_base, 4),
            "best_thr": round(best_thr, 3), "n_params": n_params, "strata": strata}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v4")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--subsample", type=int, default=3, help="keep every k-th train instance (speed)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = os.path.join(os.path.dirname(__file__), args.data)
    manifest = load_manifest(data_dir)
    meta = {r["name"]: r for r in manifest}
    sp = split_names(manifest, mode="embedding", seed=args.seed)
    sp["train"] = sp["train"][::args.subsample]
    print(f"[abl1] train={len(sp['train'])} val={len(sp['val'])} test={len(sp['test'])} device={device} "
          f"epochs={args.epochs}", flush=True)

    rows = []
    for name, cls in ARCHS.items():
        r = train_one(cls, sp, data_dir, meta, args, device)
        r["model"] = name
        rows.append(r)
        defc = {k.split("|")[1]: v["ari"] for k, v in r["strata"].items() if k.startswith("maxcut")}
        print(f"  {name:26s} test_ari={r['test_ari']:.4f} base={r['test_baseline']:.4f} "
              f"params={r['n_params']/1e3:.0f}k  maxcut/defense={defc}", flush=True)

    out = os.path.join(os.path.dirname(__file__), "runs", "ablation_arch1.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
