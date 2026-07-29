from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict

import torch

from experiments.inversion1_defense.dataset import load_manifest, split_names
from experiments.inversion1_defense.model import EdgeStateGNN
from experiments.inversion1_defense.train import _best_threshold, evaluate

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)          # e.g. models/attack_v1_base/model.pt
    ap.add_argument("--data", default="data_v4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    here = os.path.dirname(__file__)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = os.path.join(here, args.data)
    manifest = load_manifest(data_dir)
    meta = {r["name"]: r for r in manifest}
    sp = split_names(manifest, mode="embedding", seed=0)
    ck = torch.load(os.path.join(here, args.model), map_location="cpu", weights_only=False)
    model = EdgeStateGNN(d=ck["dim"], n_edge_feat=ck["n_edge_feat"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    ev = evaluate(model, sp["test"], data_dir, meta, dev)
    thr, _ = _best_threshold(ev["per_thr_ari"])
    cells = defaultdict(list)
    for r in ev["rows"]:
        cells[(r["app"], r["defense"])].append(r["aris"][thr])
    rows = [{"app": a, "defense": d, "ari": round(statistics.mean(v), 4),
             "ari_std": round(statistics.stdev(v), 4) if len(v) > 1 else 0.0, "n": len(v)}
            for (a, d), v in cells.items()]
    json.dump(rows, open(os.path.join(here, args.out), "w"), indent=1)
    print(f"wrote {args.out}: {len(rows)} cells (thr={thr:.2f})", flush=True)

if __name__ == "__main__":
    main()
