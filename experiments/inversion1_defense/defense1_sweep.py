from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict

import numpy as np
import torch

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.dataset import collate, instance_from_arrays
from experiments.inversion1_defense.datagen_v2 import embedding_tasks
from experiments.inversion1_defense.eval import chain_ari, chain_break_rate
from experiments.inversion1_defense.harness import baseline_channels, defended_ei, featurize
from experiments.inversion1_defense.model import EdgeStateGNN

CHIP, M = "advantage_system4", 16
STRENGTHS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]

def value_snr(ei, q2c, s: float) -> float:

    chain = [abs(float(ei.J[e])) for e in ei.J if q2c.get(e[0]) is not None and q2c.get(e[0]) == q2c.get(e[1])]
    prob = [abs(float(ei.J[e])) for e in ei.J if q2c.get(e[0]) != q2c.get(e[1])]
    if not chain:
        return float("nan")
    cs = float(np.median(chain))
    gap = cs - (float(np.mean(prob)) if prob else 0.0)
    return float("inf") if s == 0 else gap / (s * cs / math.sqrt(3.0))

def neural_ari(model, feat, thr, device) -> float:
    inst = instance_from_arrays(feat["node_feat"], feat["edges"], feat["edge_feat"],
                                feat["edge_label"], feat["chain_id"])
    batch = collate([inst])
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        logits = model.masked_logits(model(batch), batch["refuted"])
    prob = torch.sigmoid(logits).cpu().numpy()
    edges, refuted = inst["edges"].numpy(), inst["refuted"].numpy()
    cl = edges[refuted] if refuted.any() else None
    return chain_ari(inst["n_nodes"], edges, prob >= thr, inst["chain_id"].numpy(), cannot_link=cl)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/def_D1_noise/model.pt")
    ap.add_argument("--out", default="runs/defense1_sweep")
    ap.add_argument("--stride", type=int, default=8)         # subsample embeddings for speed
    ap.add_argument("--defense", default="D1_noise")
    ap.add_argument("--strengths", default=None, help="comma-list; default = module STRENGTHS")
    args = ap.parse_args()
    strengths = STRENGTHS if args.strengths is None else [float(x) for x in args.strengths.split(",")]
    here = os.path.dirname(__file__)
    ckpt = torch.load(os.path.join(here, args.model), map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EdgeStateGNN(d=ckpt["dim"], n_edge_feat=ckpt["n_edge_feat"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    thr = ckpt["best_thr"]

    tasks = embedding_tasks()[:: args.stride]
    cells: dict = defaultdict(lambda: {"hard": [], "neural": [], "break": [], "snr": []})
    appcells: dict = defaultdict(lambda: defaultdict(lambda: {"neural": [], "break": []}))
    for t in tasks:
        ei, g = embed_problem(t["mk"](), CHIP, M, None, t["seed"])
        q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
        for s in strengths:
            ei_d, _ = defended_ei(ei, g, args.defense, s, t["seed"])
            feat = featurize(ei_d, g)
            na = neural_ari(model, feat, thr, device)
            br = chain_break_rate(feat["n_nodes"], feat["edges"], feat["edge_feat"][:, 0], feat["chain_id"])
            c = cells[s]
            c["hard"].append(baseline_channels(ei_d, g)["effective"])
            c["neural"].append(na)
            c["break"].append(br)
            c["snr"].append(value_snr(ei, q2c, s) if args.defense == "D1_noise" else float("nan"))
            ac = appcells[s][t["app"]]
            ac["neural"].append(na)
            ac["break"].append(br)

    rows = []
    for s in sorted(cells):
        c = cells[s]
        finite_snr = [x for x in c["snr"] if math.isfinite(x)]
        rows.append({"strength": s, "eps_over_cs": s, "n": len(c["hard"]),
                     "hardcoded_ari": round(statistics.mean(c["hard"]), 4),
                     "neural_ari": round(statistics.mean(c["neural"]), 4),
                     "chain_break_rate": round(statistics.mean(c["break"]), 4),
                     "value_snr": round(statistics.median(finite_snr), 3) if finite_snr else None})
    approws = []
    for s in sorted(appcells):
        for app in sorted(appcells[s]):
            ac = appcells[s][app]
            approws.append({"strength": s, "app": app, "n": len(ac["neural"]),
                            "neural_ari": round(statistics.mean(ac["neural"]), 4),
                            "chain_break_rate": round(statistics.mean(ac["break"]), 4)})
    os.makedirs(os.path.join(here, args.out), exist_ok=True)
    json.dump(rows, open(os.path.join(here, args.out, "defense1_sweep.json"), "w"), indent=1)
    json.dump(approws, open(os.path.join(here, args.out, "defense1_sweep_perapp.json"), "w"), indent=1)
    print(f"{'eps/cs':>7s} {'hardcoded':>10s} {'neural':>8s} {'break_rate':>11s} {'value_SNR':>10s} {'n':>4s}")
    for r in rows:
        print(f"{r['strength']:>7} {r['hardcoded_ari']:>10.3f} {r['neural_ari']:>8.3f} "
              f"{r['chain_break_rate']:>11.3f} {str(r['value_snr']):>10s} {r['n']:>4}")
    print("--- per application ---")
    for r in approws:
        print(f"  s={r['strength']:>4}  {r['app']:14s} neural={r['neural_ari']:.3f}  break={r['chain_break_rate']:.3f}  n={r['n']}")

if __name__ == "__main__":
    main()
