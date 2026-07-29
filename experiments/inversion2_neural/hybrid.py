from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering

from experiments.inversion2_neural.dataset import _graph_arrays, labels_from
from experiments.inversion2_neural.features import N_FEAT, pair_features
from experiments.inversion2_neural.model import NodeGroupGNN, _mlp

def hybrid_instance(app, bqm, dm, cstar=None):

    qs, nf, (edges, ef) = _graph_arrays(bqm)
    pairs, rel = pair_features(bqm, cstar)
    ent, _ = labels_from(app, bqm, dm)
    return {"node_feat": nf, "edges": edges, "edge_feat": ef, "pairs": pairs,
            "rel": rel, "entity": ent, "n_nodes": len(qs)}

class HybridPairDecoder(nn.Module):
    def __init__(self, n_rel: int = N_FEAT, d: int = 48, n_blocks: int = 3, hidden: int = 64):
        super().__init__()
        self.gnn = NodeGroupGNN(d=d, n_blocks=n_blocks)          # -> L2-normalized node embeddings
        self.head = _mlp(n_rel + 2 * d, hidden, 1)

    def forward(self, batch):
        emb, _ = self.gnn(batch)
        p = batch["pairs"]
        zi, zj = emb[p[:, 0]], emb[p[:, 1]]
        x = torch.cat([batch["rel"], zi * zj, (zi - zj).abs()], dim=-1)
        return self.head(x).squeeze(-1)

def collate_hybrid(insts: list[dict]) -> dict:
    nf, ei, ef, pairs, rel, lab = [], [], [], [], [], []
    offset = 0
    for it in insts:
        n = it["n_nodes"]
        nf.append(torch.as_tensor(it["node_feat"], dtype=torch.float32))
        e = torch.as_tensor(it["edges"], dtype=torch.long).reshape(-1, 2)
        if e.numel():
            ei.append(torch.cat([e, e.flip(1)], 0) + offset)
            fe = torch.as_tensor(it["edge_feat"], dtype=torch.float32).reshape(-1, 3)
            ef.append(torch.cat([fe, fe], 0))
        pr = torch.as_tensor(it["pairs"], dtype=torch.long).reshape(-1, 2)
        pairs.append(pr + offset)
        rel.append(torch.as_tensor(it["rel"], dtype=torch.float32).reshape(-1, N_FEAT))
        ent = torch.as_tensor(it["entity"], dtype=torch.long)
        lab.append((ent[pr[:, 0]] == ent[pr[:, 1]]).float() if pr.numel() else torch.zeros(0))
        offset += n
    return {"node_feat": torch.cat(nf),
            "edge_index": torch.cat(ei) if ei else torch.zeros(0, 2, dtype=torch.long),
            "edge_feat": torch.cat(ef) if ef else torch.zeros(0, 3),
            "pairs": torch.cat(pairs), "rel": torch.cat(rel), "label": torch.cat(lab)}

def train_hybrid(insts, *, epochs: int = 300, lr: float = 2e-3, batch_size: int = 8, seed: int = 0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HybridPairDecoder()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    last = 0.0
    for _ in range(epochs):
        order = rng.permutation(len(insts))
        for i in range(0, len(order), batch_size):
            b = collate_hybrid([insts[j] for j in order[i:i + batch_size]])
            opt.zero_grad()
            y = b["label"]
            pw = ((1 - y).sum() / y.sum().clamp(min=1)).detach()
            loss = F.binary_cross_entropy_with_logits(model(b), y, pos_weight=pw)
            loss.backward(); opt.step(); last = loss.item()
    return model, last

def group_via_hybrid(model, bqm, sim_threshold: float = 0.5, cstar=None) -> np.ndarray:
    qs, nf, (edges, ef) = _graph_arrays(bqm)
    pairs, rel = pair_features(bqm, cstar)
    n = len(qs)
    if len(pairs) == 0:
        return np.zeros(n, dtype=np.int64)
    b = collate_hybrid([{"node_feat": nf, "edges": edges, "edge_feat": ef, "pairs": pairs,
                         "rel": rel, "entity": np.zeros(n, dtype=np.int64), "n_nodes": n}])
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(b)).numpy()
    d = np.ones((n, n))
    for (i, j), p in zip(pairs, prob):
        d[i, j] = d[j, i] = 1.0 - float(p)
    np.fill_diagonal(d, 0.0)
    lab = AgglomerativeClustering(metric="precomputed", linkage="average",
                                  distance_threshold=1.0 - sim_threshold, n_clusters=None).fit_predict(d)
    return lab.astype(np.int64)
