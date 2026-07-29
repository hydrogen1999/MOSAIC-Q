from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict

import numpy as np
import torch

from experiments.inversion1_defense.dataset import collate, load_instance, load_manifest
from experiments.inversion1_defense.eval import chain_ari, chain_break_rate
from experiments.inversion1_defense.model import EdgeStateGNN

def _neural_ari(model, inst, thr, device):
    batch = collate([inst])
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        logits = model.masked_logits(model(batch), batch["refuted"])
    prob = torch.sigmoid(logits).cpu().numpy()
    edges, refuted = inst["edges"].numpy(), inst["refuted"].numpy()
    cl = edges[refuted] if refuted.any() else None
    return chain_ari(inst["n_nodes"], edges, prob >= thr, inst["chain_id"].numpy(), cannot_link=cl)

def _mean(x):
    return round(statistics.mean(x), 4) if x else None

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v4")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="runs/pareto")
    args = ap.parse_args()
    here = os.path.dirname(__file__)
    data_dir = os.path.join(here, args.data)
    out_dir = os.path.join(here, args.out)
    os.makedirs(out_dir, exist_ok=True)
    manifest = load_manifest(data_dir)

    model = thr = test_set = None
    if args.model:
        ckpt = torch.load(os.path.join(here, args.model), map_location="cpu", weights_only=False)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = EdgeStateGNN(d=ckpt["dim"], n_edge_feat=ckpt["n_edge_feat"]).to(device).eval()
        model.load_state_dict(ckpt["state_dict"])
        thr, test_set = ckpt["best_thr"], set(ckpt["test_names"])

    cells: dict = defaultdict(lambda: {"break": [], "base": [], "neural": []})
    for r in manifest:
        if r["defense"] == "none":
            continue
        inst = load_instance(os.path.join(data_dir, r["name"] + ".npz"))
        br = chain_break_rate(inst["n_nodes"], inst["edges"].numpy(),
                              inst["edge_feat"][:, 0].numpy(), inst["chain_id"].numpy())
        c = cells[(r["defense"], r["strength"])]
        c["break"].append(br); c["base"].append(r["effective"])
        if model is not None and r["name"] in test_set:
            c["neural"].append(_neural_ari(model, inst, thr, device))

    rows = [{"defense": d, "strength": s, "n": len(v["break"]),
             "chain_break_rate": _mean(v["break"]), "baseline_ari": _mean(v["base"]),
             "neural_ari": _mean(v["neural"])} for (d, s), v in sorted(cells.items())]
    json.dump(rows, open(os.path.join(out_dir, "pareto.json"), "w"), indent=1)

    print(f"{'defense':22s} {'s':>4s} {'break_rate':>10s} {'base_ARI':>9s} {'neural_ARI':>10s} {'n':>4s}")
    for r in rows:
        print(f"{r['defense']:22s} {r['strength']:>4} {r['chain_break_rate']:>10.3f} "
              f"{r['baseline_ari']:>9.3f} {str(r['neural_ari']):>10s} {r['n']:>4}")
    _figure(rows, out_dir)

def _figure(rows, out_dir) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["pdf.fonttype"] = 42          # no Type-3 fonts (venue rule)
        matplotlib.rcParams["ps.fonttype"] = 42
        import matplotlib.pyplot as plt
    except Exception as e:                                 # data still written; figure optional
        print(f"(figure skipped: {e})")
        return
    colors = {"D1_noise": "#d1495b", "D2_intrachain_asym": "#2e7d32",
              "D3_varied_strength": "#1565c0", "D4_weightpreserving": "#a15fb0"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, key, title in [(axes[0], "baseline_ari", "Hardcoded attacker"),
                           (axes[1], "neural_ari", "Neural attacker")]:
        for d in colors:
            pts = [(r["chain_break_rate"], r[key], r["strength"]) for r in rows
                   if r["defense"] == d and r[key] is not None]
            if not pts:
                continue
            pts.sort(key=lambda t: t[2])
            xs, ys, ss = zip(*pts)
            ax.plot(xs, ys, "-o", color=colors[d], label=d.split("_")[0], ms=4, lw=1.2)
        ax.set_xlabel("chain-break rate (utility cost)")
        ax.set_ylabel("attack chain-ARI (privacy: lower = better defense)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(os.path.join(out_dir, "pareto.pdf"))
    fig.savefig(os.path.join(out_dir, "pareto.png"), dpi=150)
    print(f"figure -> {out_dir}/pareto.{{pdf,png}}")

if __name__ == "__main__":
    main()
