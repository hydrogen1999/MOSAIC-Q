from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))

def _scatter_mean(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = src.new_zeros(n, src.size(-1)).index_add(0, index, src)              # non-inplace (autograd-safe)
    cnt = src.new_zeros(n).index_add(0, index, src.new_ones(src.size(0)))
    return out / cnt.clamp(min=1).unsqueeze(-1)

def _scatter_max(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    # include_self=False -> nodes with no incoming edge keep the 0 init; others get the true max. Non-inplace.
    out = src.new_zeros(n, src.size(-1))
    return out.scatter_reduce(0, index.unsqueeze(-1).expand(-1, src.size(-1)), src,
                              reduce="amax", include_self=False)

class _MPBlock(nn.Module):

    def __init__(self, d: int):
        super().__init__()
        self.msg = _mlp(3 * d, d, d)
        self.upd = _mlp(3 * d, d, d)                                    # [z, mean, max]

    def forward(self, z, edge_index, e):
        if edge_index.numel() == 0:
            return z
        src, dst = edge_index[:, 0], edge_index[:, 1]
        m = self.msg(torch.cat([z[src], z[dst], e], dim=-1))
        agg = torch.cat([_scatter_mean(m, dst, z.size(0)), _scatter_max(m, dst, z.size(0))], dim=-1)
        return z + self.upd(torch.cat([z, agg], dim=-1))

class NodeGroupGNN(nn.Module):
    def __init__(self, n_node_feat: int = 2, n_edge_feat: int = 3, d: int = 64, n_blocks: int = 3):
        super().__init__()
        self.node_enc = _mlp(n_node_feat, d, d)
        self.edge_enc = _mlp(n_edge_feat, d, d)
        self.blocks = nn.ModuleList([_MPBlock(d) for _ in range(n_blocks)])
        self.proj = nn.Linear(d, d)
        self.anc = _mlp(d, d, 1)                                        # per-node ancilla logit

    def forward(self, batch):
        z = self.node_enc(batch["node_feat"])
        e = self.edge_enc(batch["edge_feat"]) if batch["edge_feat"].numel() else batch["edge_feat"]
        for blk in self.blocks:
            z = blk(z, batch["edge_index"], e)
        emb = F.normalize(self.proj(z), dim=-1)                         # unit vectors -> cosine = dot
        return emb, self.anc(z).squeeze(-1)

def collate(insts: list[dict]) -> dict:

    nf, ei, ef, ent, anc, batch = [], [], [], [], [], []
    offset = 0
    for gi, it in enumerate(insts):
        n = it["n_nodes"]
        nf.append(torch.as_tensor(it["node_feat"], dtype=torch.float32))
        e = torch.as_tensor(it["edges"], dtype=torch.long).reshape(-1, 2)
        if e.numel():
            ei.append(torch.cat([e, e.flip(1)], 0) + offset)           # both directions
            fe = torch.as_tensor(it["edge_feat"], dtype=torch.float32).reshape(-1, 3)
            ef.append(torch.cat([fe, fe], 0))
        ent.append(torch.as_tensor(it["entity"], dtype=torch.long))
        anc.append(torch.as_tensor(it["ancilla"], dtype=torch.float32))
        batch.append(torch.full((n,), gi, dtype=torch.long))
        offset += n
    return {"node_feat": torch.cat(nf), "entity": torch.cat(ent), "ancilla": torch.cat(anc),
            "batch": torch.cat(batch), "n_nodes": offset,
            "edge_index": torch.cat(ei) if ei else torch.zeros(0, 2, dtype=torch.long),
            "edge_feat": torch.cat(ef) if ef else torch.zeros(0, 3)}

def pair_loss(emb: torch.Tensor, entity: torch.Tensor, batch: torch.Tensor, scale: float = 5.0):

    n = emb.size(0)
    sim = scale * (emb @ emb.t())
    same = (entity[:, None] == entity[None, :]).float()
    mask = (batch[:, None] == batch[None, :]) & ~torch.eye(n, dtype=torch.bool, device=emb.device)
    s, y = sim[mask], same[mask]
    pos_weight = ((1 - y).sum() / y.sum().clamp(min=1)).detach()
    return F.binary_cross_entropy_with_logits(s, y, pos_weight=pos_weight)

def group_from_embeddings(emb: torch.Tensor, sim_threshold: float = 0.5) -> np.ndarray:

    from sklearn.cluster import AgglomerativeClustering
    with torch.no_grad():
        n = emb.size(0)
        if n <= 1:
            return np.zeros(n, dtype=np.int64)
        d = (1.0 - (emb @ emb.t())).clamp(min=0).cpu().numpy()
    np.fill_diagonal(d, 0.0)
    lab = AgglomerativeClustering(metric="precomputed", linkage="average",
                                  distance_threshold=1.0 - sim_threshold, n_clusters=None).fit_predict(d)
    return lab.astype(np.int64)
