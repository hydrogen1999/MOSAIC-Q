from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.datagen_v2 import embedding_tasks
from experiments.inversion1_defense.dataset import collate, instance_from_arrays
from experiments.inversion1_defense.eval import chain_ari, chain_break_rate
from experiments.inversion1_defense.harness import defended_ei, featurize
from experiments.inversion1_defense.model import EdgeStateGNN

STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 50.0, 75.0, 100.0]

def _ari(model, feat, thr, dev, mask=False):
    it = instance_from_arrays(feat["node_feat"], feat["edges"], feat["edge_feat"],
                              feat["edge_label"], feat["chain_id"])
    b = collate([it]); b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    with torch.no_grad():
        lg = model.masked_logits(model(b, mask_value=mask), b["refuted"])
    p = torch.sigmoid(lg).cpu().numpy(); e = it["edges"].numpy(); r = it["refuted"].numpy()
    return chain_ari(it["n_nodes"], e, p >= thr, it["chain_id"].numpy(),
                     cannot_link=(e[r] if r.any() else None))

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/def_D1_noise/model.pt")
    ap.add_argument("--out", default="runs/defense1_perapp/sweep100.json")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--defense", default="D1_noise", help="D1_noise / D2_intrachain_asym / D3.. / D4.. / D5..")
    ap.add_argument("--strengths", default=None, help="comma-list; default = module STRENGTHS")
    args = ap.parse_args()
    strengths = STRENGTHS if args.strengths is None else [float(x) for x in args.strengths.split(",")]
    here = os.path.dirname(__file__)
    ck = torch.load(os.path.join(here, args.model), map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = EdgeStateGNN(d=ck["dim"], n_edge_feat=ck["n_edge_feat"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    thr = ck["best_thr"]

    tasks = embedding_tasks()[:: args.stride]
    emb = [(t["app"], embed_problem(t["mk"](), "advantage_system4", 16, None, t["seed"]), t["seed"])
           for t in tasks]
    rows = []
    for s in strengths:
        acc = defaultdict(lambda: {"full": [], "topo": [], "brk": []})
        for app, (ei, g), seed in emb:
            ei_d, _ = defended_ei(ei, g, args.defense, s, seed)
            feat = featurize(ei_d, g)
            d = acc[app]
            d["full"].append(_ari(model, feat, thr, dev, False))
            d["topo"].append(_ari(model, feat, thr, dev, True))
            d["brk"].append(chain_break_rate(feat["n_nodes"], feat["edges"],
                                             feat["edge_feat"][:, 0], feat["chain_id"]))
        for app, d in acc.items():
            rows.append({"app": app, "strength": s, "n": len(d["full"]),
                         "full_mean": round(float(np.mean(d["full"])), 4),
                         "full_min": round(float(np.min(d["full"])), 4),
                         "topo_mean": round(float(np.mean(d["topo"])), 4),
                         "break": round(float(np.mean(d["brk"])), 4)})
        print(f"eps/c*={s} done", flush=True)
    out = os.path.join(here, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print(f"wrote {out} ({len(rows)} rows)")

if __name__ == "__main__":
    main()
