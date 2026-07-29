from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import dimod
import numpy as np
import torch
import torch.nn.functional as F

from mosaic_q.attack.dequadratize import infer_ancillas
from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.dataset import _graph_arrays
from experiments.inversion2_neural.graph_gadget_step0 import f1, make_qubo
from experiments.inversion2_neural.model import NodeGroupGNN, collate
from experiments.inversion2_neural.pipeline import CHIP, HERE, M, inv1_chains, load_v3, recovered_bqm

TRAIN_DEFENSES = ("none", "D1_noise", "D2_intrachain_asym", "D3_varied_strength",
                  "D4_weightpreserving", "D5_h_redistribute", "Dtopo_decoy_phys")
REPORT_DEFENSES = ("none", "D1_noise")
LAMS = (3.0, 5.0, 8.0, 10.0)

def make_instance(ei, g, ancilla_ids, v3, thr, defense, s, seed):
    ei_d, _ = defended_ei(ei, g, defense, s, seed)
    chains, _ari, _c = inv1_chains(v3, thr, ei_d, g)
    brec = recovered_bqm(ei_d, chains, g)
    if brec.num_variables < 2:
        return None
    qs, nf, (edges, ef) = _graph_arrays(brec)
    anc = np.array([1.0 if v in ancilla_ids else 0.0 for v in qs], dtype=np.float32)
    return {"node_feat": nf, "edges": edges, "edge_feat": ef,
            "entity": np.zeros(len(qs), dtype=np.int64), "ancilla": anc, "n_nodes": len(qs),
            "qs": list(qs), "brec_bin": brec.change_vartype(dimod.BINARY, inplace=False),
            "ancilla_ids": set(ancilla_ids), "present": set(qs)}

def gen_pool(v3, thr, n, n_terms, seeds, defenses, strength, rng):
    pool = []
    for seed in seeds:
        lam = float(rng.choice(LAMS))
        try:
            bqm_spin, ancilla_ids = make_qubo(n, seed, lam, n_terms)
            ei, g = embed_problem(bqm_spin, CHIP, M, None, seed)
        except Exception:
            continue
        for defense in defenses:
            s = 0.0 if defense == "none" else strength
            try:
                it = make_instance(ei, g, ancilla_ids, v3, thr, defense, s, seed)
            except Exception:
                it = None
            if it is not None:
                pool.append((it, {"defense": defense}))
    return pool

def train(pool, *, epochs, lr=2e-3, batch_size=8, seed=0, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = NodeGroupGNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    insts = [it for it, _ in pool]
    for _ in range(epochs):
        order = rng.permutation(len(insts))
        for i in range(0, len(order), batch_size):
            b = collate([insts[j] for j in order[i:i + batch_size]])
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            opt.zero_grad()
            _emb, anc_logit = model(b)
            y = b["ancilla"]
            pw = ((1 - y).sum() / y.sum().clamp(min=1)).detach()               # ancillas are a minority
            loss = F.binary_cross_entropy_with_logits(anc_logit, y, pos_weight=pw)
            loss.backward()
            opt.step()
    return model

def gnn_detect(model, it, device="cpu") -> set:
    b = collate([it])
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
    model.eval()
    with torch.no_grad():
        _emb, anc_logit = model(b)
    pred = (torch.sigmoid(anc_logit).cpu().numpy() > 0.5)
    return {it["qs"][i] for i in range(len(pred)) if pred[i]}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--n-terms", type=int, default=10)
    ap.add_argument("--train-seeds", type=int, default=24)
    ap.add_argument("--eval-seeds", type=int, default=16)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/unencode/graph_gadget_gnn.json")
    args = ap.parse_args()

    v3, thr = load_v3()
    print("generating training pool (defense-aware, mixed lambda)...", flush=True)
    train_pool = gen_pool(v3, thr, args.n, args.n_terms, range(args.train_seeds), TRAIN_DEFENSES,
                          args.strength, np.random.default_rng(0))
    print(f"  {len(train_pool)} training instances; training on {args.device}...", flush=True)
    model = train(train_pool, epochs=args.epochs, device=args.device)

    print("generating held-out eval pool...", flush=True)
    eval_pool = gen_pool(v3, thr, args.n, args.n_terms, range(100, 100 + args.eval_seeds),
                         REPORT_DEFENSES, args.strength, np.random.default_rng(1000))

    agg = defaultdict(lambda: defaultdict(list))
    for it, meta in eval_pool:
        true = it["ancilla_ids"] & it["present"]
        gnn = gnn_detect(model, it, device=args.device) & it["present"]
        hard = set(infer_ancillas(it["brec_bin"]).keys()) & it["present"]
        agg[meta["defense"]]["gnn"].append(f1(gnn, true))
        agg[meta["defense"]]["hardcode"].append(f1(hard, true))

    rows = []
    for defense in REPORT_DEFENSES:
        d = agg[defense]
        row = {"defense": defense, "n": len(d["gnn"]),
               "gnn_f1": round(float(np.mean(d["gnn"])), 3),
               "hardcode_f1": round(float(np.mean(d["hardcode"])), 3)}
        rows.append(row)
        print(f"  {defense:12s} n={row['n']:2d}  GNN_f1={row['gnn_f1']:.3f}  "
              f"hardcode_f1={row['hardcode_f1']:.3f}", flush=True)

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
