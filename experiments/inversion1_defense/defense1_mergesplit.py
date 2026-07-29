from __future__ import annotations

import argparse

import numpy as np
import torch

from mosaic_q.embedding.embed import embed_problem
from mosaic_q.metrics.partition import partition_scores
from experiments.inversion1_defense.datagen_v2 import embedding_tasks
from experiments.inversion1_defense.dataset import collate, instance_from_arrays
from experiments.inversion1_defense.eval import _assemble, edge_prf
from experiments.inversion1_defense.harness import defended_ei, featurize
from experiments.inversion1_defense.model import EdgeStateGNN

def analyze(model, feat, thr, dev):
    it = instance_from_arrays(feat["node_feat"], feat["edges"], feat["edge_feat"],
                              feat["edge_label"], feat["chain_id"])
    b = collate([it]); b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    with torch.no_grad():
        lg = model.masked_logits(model(b), b["refuted"])
    p = torch.sigmoid(lg).cpu().numpy(); e = it["edges"].numpy(); r = it["refuted"].numpy()
    ci = it["chain_id"].numpy(); n = it["n_nodes"]
    pred = p >= thr
    prec, rec, _ = edge_prf(pred, feat["edge_label"].astype(bool))
    recov = _assemble(n, e, pred, None, (e[r] if r.any() else None))
    truth = {}
    for node, c in enumerate(ci):
        truth.setdefault(int(c), set()).add(node)
    d = partition_scores(recov, [frozenset(v) for v in truth.values()], list(range(n)))
    return d["ari"], d["ami"], prec, rec, len(recov), len(truth)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/def_D1_noise/model.pt")
    ap.add_argument("--app", default="maxcut")
    ap.add_argument("--strength", type=float, default=2.0)
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()
    import os
    here = os.path.dirname(__file__)
    ck = torch.load(os.path.join(here, args.model), map_location="cpu", weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = EdgeStateGNN(d=ck["dim"], n_edge_feat=ck["n_edge_feat"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"]); thr = ck["best_thr"]

    tasks = [t for t in embedding_tasks() if t["app"] == args.app][:: args.stride]
    res = []
    for t in tasks:
        ei, g = embed_problem(t["mk"](), "advantage_system4", 16, None, t["seed"])
        ei_d, _ = defended_ei(ei, g, "D1_noise", args.strength, t["seed"])
        res.append(analyze(model, featurize(ei_d, g), thr, dev))
    res = np.array(res)
    ari, ami, prec, rec, nrec, ntrue = res.T
    print(f"{args.app} eps/c*={args.strength} (n={len(res)}): ARI {ari.mean():.3f} | AMI {ami.mean():.3f} | "
          f"edge precision {prec.mean():.3f} recall {rec.mean():.3f} | "
          f"recovered/true chains {np.mean(nrec / ntrue):.3f} (>1 over-split, <1 over-merge)")
    print("  5 worst-ARI instances (ARI, AMI, prec, recall, n_rec, n_true):")
    for i in np.argsort(ari)[:5]:
        tag = "MERGE" if nrec[i] < ntrue[i] else "SPLIT"
        print(f"    ARI={ari[i]:.3f} AMI={ami[i]:.3f} prec={prec[i]:.3f} recall={rec[i]:.3f} "
              f"n_rec={int(nrec[i])} n_true={int(ntrue[i])} ({tag})")

if __name__ == "__main__":
    main()
