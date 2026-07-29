from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from mosaic_q.embedding.embed import embed_problem
from experiments.image_seg.grid_model import _neighbours, grid_seg_qubo, recover_positions
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.model import NodeGroupGNN, _mlp
from experiments.inversion2_neural.pipeline import CHIP, HERE, M, inv1_chains, load_v3, recovered_bqm

TRAIN_DEFENSES = ("none", "D1_noise", "Dtopo_decoy_phys")
REPORT_DEFENSES = ("none", "D1_noise", "Dtopo_decoy_phys")
MAG_THR = 0.5   # magnitude-clean hardcode: drop pixel-edges with |J| >= MAG_THR * c*

def adj_preserve(pred_flat, rows, cols) -> float:
    pos = {i: (int(pred_flat[i]) // cols, int(pred_flat[i]) % cols) for i in range(rows * cols)}
    edges = list(_neighbours(rows, cols))
    return (float(np.mean([abs(pos[i][0] - pos[j][0]) + abs(pos[i][1] - pos[j][1]) == 1 for i, j in edges]))
            if edges else float("nan"))

def layout_score(edge_set, n_pix, rows, cols) -> float:
    A = np.zeros((n_pix, n_pix))
    for pu, pv in edge_set:
        A[pu, pv] = A[pv, pu] = 1.0
    try:
        return adj_preserve(recover_positions(A, rows, cols), rows, cols)
    except Exception:
        return float("nan")

def build_pixel_graph(brec, rows, cols, k, cstar):

    present_pix = sorted({v // k for v in brec.variables})
    pidx = {p: i for i, p in enumerate(present_pix)}
    ew: dict = defaultdict(float); ec: dict = defaultdict(int)
    for (u, v), w in brec.quadratic.items():
        pu, pv = u // k, v // k
        if pu != pv:
            key = (min(pu, pv), max(pu, pv))
            ew[key] = max(ew[key], abs(float(w))); ec[key] += 1
    deg: dict = defaultdict(int)
    for pu, pv in ew:
        deg[pu] += 1; deg[pv] += 1
    grid = {(min(i, j), max(i, j)) for i, j in _neighbours(rows, cols)}
    cs = cstar if cstar else 1.0
    max_ew = max(ew.values()) if ew else 1.0                # decoys are the largest inter-pixel coupler (c*)
    A_raw = np.zeros((rows * cols, rows * cols))            # raw (decoy-corrupted) spectral layout, for the
    for (pu, pv) in ew:                                     # structural feature: a decoy connects pixels the
        A_raw[pu, pv] = A_raw[pv, pu] = 1.0                 # layout places far apart (long-range shortcut)
    try:
        lay = recover_positions(A_raw, rows, cols)
        lpos = {i: (int(lay[i]) // cols, int(lay[i]) % cols) for i in range(rows * cols)}
    except Exception:
        lpos = {i: (i // cols, i % cols) for i in range(rows * cols)}
    node_feat = np.array([[deg[p] / 8.0] for p in present_pix], dtype=np.float32)
    edges, efeat, elabel, orig = [], [], [], []
    for (pu, pv), w in ew.items():
        edges.append((pidx[pu], pidx[pv]))
        ldist = (abs(lpos[pu][0] - lpos[pv][0]) + abs(lpos[pu][1] - lpos[pv][1])) / (rows + cols)
        efeat.append([w / cs, w / max_ew, ldist, ec[(pu, pv)] / k])   # layout-distance = long-range decoy signal
        elabel.append(1.0 if (pu, pv) in grid else 0.0)
        orig.append((pu, pv))
    return {"node_feat": node_feat, "edges": np.array(edges, dtype=np.int64).reshape(-1, 2),
            "edge_feat": np.array(efeat, dtype=np.float32).reshape(-1, 4),
            "edge_label": np.array(elabel, dtype=np.float32), "orig": orig,
            "n_pix": rows * cols, "rows": rows, "cols": cols, "ew": dict(ew), "cstar": cs, "max_ew": max_ew}

def collate(insts):
    nf, ei, ef, se, sef, sl = [], [], [], [], [], []
    off = 0
    for it in insts:
        n = len(it["node_feat"])
        nf.append(torch.as_tensor(it["node_feat"], dtype=torch.float32))
        e = torch.as_tensor(it["edges"], dtype=torch.long).reshape(-1, 2)
        fe = torch.as_tensor(it["edge_feat"], dtype=torch.float32).reshape(-1, 4)
        if e.numel():
            ei.append(torch.cat([e, e.flip(1)], 0) + off)          # bidirectional for message passing
            ef.append(torch.cat([fe, fe], 0))
            se.append(e + off)                                     # one-direction edges to score
            sef.append(fe)
            sl.append(torch.as_tensor(it["edge_label"], dtype=torch.float32))
        off += n
    return {"node_feat": torch.cat(nf) if nf else torch.zeros(0, 1),
            "edge_index": torch.cat(ei) if ei else torch.zeros(0, 2, dtype=torch.long),
            "edge_feat": torch.cat(ef) if ef else torch.zeros(0, 4),
            "score_edges": torch.cat(se) if se else torch.zeros(0, 2, dtype=torch.long),
            "score_efeat": torch.cat(sef) if sef else torch.zeros(0, 4),
            "score_label": torch.cat(sl) if sl else torch.zeros(0)}

class EdgeCleaner(torch.nn.Module):
    def __init__(self, d: int = 64, n_edge_feat: int = 4):
        super().__init__()
        self.gnn = NodeGroupGNN(n_node_feat=1, n_edge_feat=n_edge_feat, d=d)
        self.head = _mlp(2 * d + n_edge_feat, 64, 1)

    def forward(self, batch):
        emb, _ = self.gnn(batch)
        e = batch["score_edges"]
        if e.numel() == 0:
            return torch.zeros(0)
        zi, zj = emb[e[:, 0]], emb[e[:, 1]]
        return self.head(torch.cat([zi * zj, (zi - zj).abs(), batch["score_efeat"]], dim=-1)).squeeze(-1)

def sample_grid(rng):
    # grids where the spectral layout is reliable on clean (small/tiny grids give degenerate eigenmodes)
    return {"rows": int(rng.integers(5, 7)), "cols": int(rng.integers(6, 8)),
            "k": 3, "sigma": float(rng.choice([30.0, 40.0, 50.0]))}

def gen_pool(v3, thr, specs, defenses, strength):
    pool = []
    for p, seed in specs:
        try:
            bqm, _dm, _gt = grid_seg_qubo(p["rows"], p["cols"], p["k"], seed, sigma=p["sigma"])
            ei, g = embed_problem(bqm, CHIP, M, None, seed)
        except Exception:
            continue
        for defense in defenses:
            s = 0.0 if defense == "none" else strength
            try:
                ei_d, _ = defended_ei(ei, g, defense, s, seed)
                chains, _ari, cstar = inv1_chains(v3, thr, ei_d, g)
                brec = recovered_bqm(ei_d, chains, g)
                if brec.num_variables >= 2:
                    it = build_pixel_graph(brec, p["rows"], p["cols"], p["k"], cstar)
                    pool.append((it, {"defense": defense}))
            except Exception:
                continue
    return pool

def train(pool, *, epochs, lr=2e-3, batch_size=8, seed=0, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EdgeCleaner().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    insts = [it for it, _ in pool]
    for _ in range(epochs):
        order = rng.permutation(len(insts))
        for i in range(0, len(order), batch_size):
            b = collate([insts[j] for j in order[i:i + batch_size]])
            if b["score_edges"].numel() == 0:
                continue
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            opt.zero_grad()
            logit = model(b); y = b["score_label"]
            pw = ((1 - y).sum() / y.sum().clamp(min=1)).detach()   # decoys can outnumber real edges
            F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw).backward()
            opt.step()
    return model

def eval_instance(model, it, device="cpu") -> dict:
    n_pix, rows, cols = it["n_pix"], it["rows"], it["cols"]
    raw = layout_score(it["orig"], n_pix, rows, cols)
    thr = MAG_THR * it["cstar"]                                # naive magnitude hardcode: drop chain-strength tier
    magclean = layout_score([o for o in it["orig"] if it["ew"][o] < thr], n_pix, rows, cols)
    b = collate([it])
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(b)).cpu().numpy() if b["score_edges"].numel() else np.zeros(0)
    gnn = layout_score([o for o, pr in zip(it["orig"], prob) if pr > 0.5], n_pix, rows, cols)
    oracle = layout_score([o for o, lab in zip(it["orig"], it["edge_label"]) if lab >= 0.5], n_pix, rows, cols)
    return {"raw": raw, "magclean": magclean, "gnn": gnn, "oracle": oracle}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-seeds", type=int, default=32)
    ap.add_argument("--eval-seeds", type=int, default=14)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/unencode/image_seg_layout.json")
    args = ap.parse_args()

    v3, thr = load_v3()
    tr_rng = np.random.default_rng(0); ev_rng = np.random.default_rng(1000)
    tr_specs = [(sample_grid(tr_rng), s) for s in range(args.train_seeds)]
    ev_specs = [(sample_grid(ev_rng), 100 + s) for s in range(args.eval_seeds)]

    print("generating training pool (defense-aware, mixed grids)...", flush=True)
    train_pool = gen_pool(v3, thr, tr_specs, TRAIN_DEFENSES, args.strength)
    print(f"  {len(train_pool)} training instances; training on {args.device}...", flush=True)
    model = train(train_pool, epochs=args.epochs, device=args.device)

    print("generating held-out eval pool...", flush=True)
    eval_pool = gen_pool(v3, thr, ev_specs, REPORT_DEFENSES, args.strength)

    agg = defaultdict(lambda: defaultdict(list))
    for it, meta in eval_pool:
        m = eval_instance(model, it, device=args.device)
        for kk in ("raw", "magclean", "gnn", "oracle"):
            agg[meta["defense"]][kk].append(m[kk])
    rows = []
    for defense in REPORT_DEFENSES:
        d = agg[defense]
        row = {"defense": defense, "n": len(d["gnn"]),
               **{kk: round(float(np.nanmean(d[kk])), 3) for kk in ("gnn", "oracle", "magclean", "raw")}}
        rows.append(row)
        print(f"  {defense:18s} n={row['n']:2d}  GNN={row['gnn']:.3f}  oracle={row['oracle']:.3f}  "
              f"mag-clean={row['magclean']:.3f}  raw-spectral={row['raw']:.3f}", flush=True)

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
