from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_mutual_info_score

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.dataset import _graph_arrays, labels_from
from experiments.inversion2_neural.model import NodeGroupGNN, _mlp, group_from_embeddings, pair_loss
from experiments.inversion2_neural.pipeline import CHIP, HERE, M, inv1_chains, load_v3, recovered_bqm
from experiments.inversion2_neural.unencode_gnn import _pow2
from experiments.portfolio.generator import dwave_portfolio

N_COEF = 24  # coefficient classes 0..23 (share coeffs are small ints; class index = coefficient value)
TRAIN_DEFENSES = ("none", "D1_noise", "D2_intrachain_asym", "D3_varied_strength",
                  "D4_weightpreserving", "D5_h_redistribute", "Dtopo_decoy_phys")
REPORT_DEFENSES = ("none", "D1_noise")            # the informative cells for the stratified table

def sample_encoding(rng) -> dict:

    return {"encoding": str(rng.choice(["binary", "bounded", "arithmetic", "random"])),
            "gamma_factor": float(10.0 ** rng.uniform(-1.5, 1.0)),   # returns- to penalty-dominant
            "alpha": float(rng.uniform(0.3, 0.8)),
            "max_bits": int(rng.integers(2, 5))}

def coeff_labels(bqm, dm):

    qs = sorted(bqm.variables)
    ent, slack = labels_from("portfolio", bqm, dm)
    coeff = np.zeros(len(qs), dtype=np.int64)
    for i, v in enumerate(qs):
        if v in dm.share_bits:
            coeff[i] = dm.share_bits[v][1]
        elif v in dm.slack_bits:
            coeff[i] = int(round(dm.slack_bits[v] / dm.slack_granularity))
    return ent, slack.astype(np.float32), np.clip(coeff, 0, N_COEF - 1)

def make_instance(bqm, dm):
    qs, nf, (edges, ef) = _graph_arrays(bqm)
    ent, slack, coeff = coeff_labels(bqm, dm)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    ef = np.asarray(ef, dtype=np.float32).reshape(-1, 3)
    habs = np.array([abs(float(bqm.get_linear(v))) for v in qs])
    if len(edges):
        hp = np.array([[_pow2(habs[a], habs[b])] for a, b in edges], dtype=np.float32)
        ef4 = np.concatenate([ef, hp], axis=1)
    else:
        ef4 = np.zeros((0, 4), dtype=np.float32)
    return {"node_feat": np.asarray(nf, dtype=np.float32), "edges": edges, "edge_feat": ef4,
            "entity": ent, "slack": slack, "coeff": coeff, "n_nodes": len(qs)}

def collate_ec(insts):
    nf, ei, ef, ent, slack, coeff, batch = [], [], [], [], [], [], []
    off = 0
    for gi, it in enumerate(insts):
        n = it["n_nodes"]
        nf.append(torch.as_tensor(it["node_feat"], dtype=torch.float32))
        e = torch.as_tensor(it["edges"], dtype=torch.long).reshape(-1, 2)
        if e.numel():
            ei.append(torch.cat([e, e.flip(1)], 0) + off)
            fe = torch.as_tensor(it["edge_feat"], dtype=torch.float32).reshape(-1, 4)
            ef.append(torch.cat([fe, fe], 0))
        ent.append(torch.as_tensor(it["entity"], dtype=torch.long))
        slack.append(torch.as_tensor(it["slack"], dtype=torch.float32))
        coeff.append(torch.as_tensor(it["coeff"], dtype=torch.long))
        batch.append(torch.full((n,), gi, dtype=torch.long))
        off += n
    return {"node_feat": torch.cat(nf), "entity": torch.cat(ent), "slack": torch.cat(slack),
            "coeff": torch.cat(coeff), "batch": torch.cat(batch), "n_nodes": off,
            "edge_index": torch.cat(ei) if ei else torch.zeros(0, 2, dtype=torch.long),
            "edge_feat": torch.cat(ef) if ef else torch.zeros(0, 4)}

class CoeffUnencodeGNN(NodeGroupGNN):
    def __init__(self, d=64, n_blocks=3, n_node_feat=2, n_edge_feat=4, n_coef=N_COEF):
        super().__init__(n_node_feat=n_node_feat, n_edge_feat=n_edge_feat, d=d, n_blocks=n_blocks)
        self.coef = _mlp(d + n_node_feat, d, n_coef)

    def forward_all(self, batch):
        z = self.node_enc(batch["node_feat"])
        e = self.edge_enc(batch["edge_feat"]) if batch["edge_feat"].numel() else batch["edge_feat"]
        for blk in self.blocks:
            z = blk(z, batch["edge_index"], e)
        emb = F.normalize(self.proj(z), dim=-1)
        return emb, self.anc(z).squeeze(-1), self.coef(torch.cat([z, batch["node_feat"]], dim=-1))

# ------------------------------------------------------------------ deterministic baselines
# Both are given the TRUE grouping (isolate coefficient recovery), computed from the instance's node bias
# feature node_feat[:,0] = |h|/maxh -- the global scale cancels in both the rank and the ratio, so it is
# sufficient for rank2k (ordering) and sqrt (|h_i|/|h_min|).

def _habs_from_instance(it) -> np.ndarray:
    return np.asarray(it["node_feat"], dtype=np.float64)[:, 0]

def det_rank2k_true(it) -> np.ndarray:

    habs, ent = _habs_from_instance(it), it["entity"]
    pred = np.zeros(len(habs), dtype=np.int64)
    for gid in np.unique(ent):
        idx = np.where(ent == gid)[0]
        for r, i in enumerate(idx[np.argsort(habs[idx], kind="stable")]):
            pred[i] = min(2 ** r, N_COEF - 1)
    return pred

def det_sqrt_true(it) -> np.ndarray:

    habs, ent = _habs_from_instance(it), it["entity"]
    pred = np.zeros(len(habs), dtype=np.int64)
    for gid in np.unique(ent):
        idx = np.where(ent == gid)[0]
        hmin = float(habs[idx].min())
        for i in idx:
            pred[i] = int(np.clip(round(np.sqrt(habs[i] / hmin)) if hmin > 1e-12 else 1, 1, N_COEF - 1))
    return pred

# ------------------------------------------------------------------ data / train / eval

def gen_pool(v3, thr, sizes, seeds, defenses, strength, rng):

    pool = []
    for n in sizes:
        for seed in seeds:
            enc = sample_encoding(rng)
            try:
                bqm, dm, _gt = dwave_portfolio(n, seed=seed, alpha=enc["alpha"], max_bits=enc["max_bits"],
                                               encoding=enc["encoding"], gamma_factor=enc["gamma_factor"])
                ei, g = embed_problem(bqm, CHIP, M, None, seed)
            except Exception:
                continue                                   # skip instances that fail to embed
            for defense in defenses:
                s = 0.0 if defense == "none" else strength
                ei_d, _ = defended_ei(ei, g, defense, s, seed)
                chains, _ari, _c = inv1_chains(v3, thr, ei_d, g)
                brec = recovered_bqm(ei_d, chains, g)
                if brec.num_variables >= 2:
                    meta = {"encoding": enc["encoding"], "defense": defense,
                            "gamma_hi": enc["gamma_factor"] >= 1.0}
                    pool.append((make_instance(brec, dm), meta))
    return pool

def train(pool, *, epochs, lr=2e-3, batch_size=8, seed=0, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CoeffUnencodeGNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    insts = [it for it, _ in pool]
    for _ in range(epochs):
        order = rng.permutation(len(insts))
        for i in range(0, len(order), batch_size):
            b = collate_ec([insts[j] for j in order[i:i + batch_size]])
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            opt.zero_grad()
            emb, slack_logit, coef_logits = model.forward_all(b)
            sw = ((1 - b["slack"]).sum() / b["slack"].sum().clamp(min=1)).detach()
            loss = (pair_loss(emb, b["entity"], b["batch"])
                    + F.binary_cross_entropy_with_logits(slack_logit, b["slack"], pos_weight=sw)
                    + F.cross_entropy(coef_logits, b["coeff"]))
            loss.backward()
            opt.step()
    return model

def coeff_acc(pred, true, slack) -> float:
    share = slack == 0
    return float((pred[share] == true[share]).mean()) if share.any() else float("nan")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sizes", default="6,8,10")
    ap.add_argument("--eval-size", type=int, default=12)
    ap.add_argument("--train-seeds", type=int, default=8)
    ap.add_argument("--eval-seeds", type=int, default=12)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/unencode/encoding_robustness.json")
    args = ap.parse_args()

    v3, thr = load_v3()
    tr_rng = np.random.default_rng(0)
    ev_rng = np.random.default_rng(1000)                       # disjoint encodings from training
    tr_sizes = [int(x) for x in args.train_sizes.split(",")]

    print("generating training pool (defense-aware, mixed encodings)...", flush=True)
    train_pool = gen_pool(v3, thr, tr_sizes, range(args.train_seeds), TRAIN_DEFENSES, args.strength, tr_rng)
    print(f"  {len(train_pool)} training instances; training on {args.device}...", flush=True)
    model = train(train_pool, epochs=args.epochs, device=args.device)

    print("generating held-out eval pool...", flush=True)
    eval_pool = gen_pool(v3, thr, [args.eval_size], range(100, 100 + args.eval_seeds), REPORT_DEFENSES,
                         args.strength, ev_rng)

    model.eval()
    agg = defaultdict(lambda: defaultdict(list))
    for it, meta in eval_pool:
        b = collate_ec([it])
        b = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in b.items()}
        with torch.no_grad():
            emb, _slk, coef_logits = model.forward_all(b)
        true, slack = it["coeff"], it["slack"]
        # deterministic baselines are given the TRUE grouping (isolate coefficient recovery)
        key = (meta["encoding"], meta["defense"])
        agg[key]["gnn"].append(coeff_acc(coef_logits.argmax(-1).cpu().numpy(), true, slack))
        agg[key]["rank2k"].append(coeff_acc(det_rank2k_true(it), true, slack))
        agg[key]["sqrt"].append(coeff_acc(det_sqrt_true(it), true, slack))
        agg[key]["grp_ari"].append(float(adjusted_mutual_info_score(it["entity"], group_from_embeddings(emb.cpu()))))

    rows = []
    for (enc, defense), d in sorted(agg.items()):
        row = {"encoding": enc, "defense": defense, "n": len(d["gnn"]),
               **{k: round(float(np.mean(d[k])), 3) for k in ("gnn", "rank2k", "sqrt", "grp_ari")}}
        rows.append(row)
        print(f"  {enc:8s} {defense:12s} n={row['n']:2d}  GNN={row['gnn']:.3f}  "
              f"rank2k={row['rank2k']:.3f}  sqrt={row['sqrt']:.3f}  grp_ari={row['grp_ari']:.3f}", flush=True)

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
