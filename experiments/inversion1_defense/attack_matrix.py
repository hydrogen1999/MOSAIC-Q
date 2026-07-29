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
from experiments.inversion1_defense.eval import chain_ari
from experiments.inversion1_defense.harness import baseline_channels, defended_ei, featurize
from experiments.inversion1_defense.model import EdgeStateGNN

VALUE = [0.2, 0.4, 0.6, 0.8]
DECOY = [0.5, 1.0, 2.0, 3.0]
DEFENSES = {
    "none": [0.0],
    "D1_noise": VALUE, "D2_intrachain_asym": VALUE, "D3_varied_strength": VALUE,
    "D4_weightpreserving": VALUE, "D5_h_redistribute": VALUE,
    "Dtopo_decoy_phys": DECOY,
}

def _ari(model, feat, thr, dev):
    it = instance_from_arrays(feat["node_feat"], feat["edges"], feat["edge_feat"],
                              feat["edge_label"], feat["chain_id"])
    b = collate([it]); b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    with torch.no_grad():
        lg = model.masked_logits(model(b, mask_value=False), b["refuted"])
    p = torch.sigmoid(lg).cpu().numpy(); e = it["edges"].numpy(); r = it["refuted"].numpy()
    return chain_ari(it["n_nodes"], e, p >= thr, it["chain_id"].numpy(),
                     cannot_link=(e[r] if r.any() else None))

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=6)
    args = ap.parse_args()
    here = os.path.dirname(__file__)
    ck = torch.load(os.path.join(here, args.model), map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = EdgeStateGNN(d=ck["dim"], n_edge_feat=ck["n_edge_feat"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    thr = ck["best_thr"]

    tasks = embedding_tasks()[:: args.stride]
    emb = [(t["app"], embed_problem(t["mk"](), "advantage_system4", 16, None, t["seed"]), t["seed"])
           for t in tasks]
    # cell[(app, defense)] -> {"ari": [...], "base": [...]}
    cell = defaultdict(lambda: {"ari": [], "base": []})
    for defense, strengths in DEFENSES.items():
        for s in strengths:
            for app, (ei, g), seed in emb:
                ei_d, _ = defended_ei(ei, g, defense, s, seed)
                feat = featurize(ei_d, g)
                cell[(app, defense)]["ari"].append(_ari(model, feat, thr, dev))
                cell[(app, defense)]["base"].append(baseline_channels(ei_d, g)["effective"])
        print(f"{defense} done", flush=True)

    rows = []
    for (app, defense), d in cell.items():
        rows.append({"app": app, "defense": defense, "n": len(d["ari"]),
                     "ari": round(float(np.mean(d["ari"])), 4),
                     "ari_min": round(float(np.min(d["ari"])), 4),
                     "baseline": round(float(np.mean(d["base"])), 4)})
    out = os.path.join(here, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print(f"wrote {out} ({len(rows)} cells)")

if __name__ == "__main__":
    main()
