from __future__ import annotations

import torch
from torch import Tensor, nn

from experiments.inversion1_defense.model import (EDGE_VALUE_BASE, NEG_INF, NODE_VALUE_COLS, _mlp,
                                                  _seg_mean_max, _sym_edge_feat)

class _Base(nn.Module):
    @staticmethod
    def masked_logits(logits: Tensor, refuted: Tensor) -> Tensor:
        return torch.where(refuted, torch.full_like(logits, NEG_INF), logits)

    def _prep(self, batch: dict, mask_value: bool) -> tuple[Tensor, Tensor]:
        x, ef = batch["x"].clone(), _sym_edge_feat(batch["edge_feat"])
        if mask_value:
            x[:, NODE_VALUE_COLS] = 0.0
            ef[:, self.edge_value_cols] = 0.0
        return x, ef

class EdgeMLP(_Base):

    def __init__(self, d: int = 96, blocks: int = 3, dropout: float = 0.1,
                 n_node_feat: int = 2, n_edge_feat: int = 6):
        super().__init__()
        self.edge_value_cols = EDGE_VALUE_BASE + [c for c in (6, 7, 8) if c < n_edge_feat]
        self.node_in = _mlp(n_node_feat, d, d)
        self.edge_in = _mlp(n_edge_feat, d, d)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, batch: dict, mask_value: bool = False) -> Tensor:
        x, ef = self._prep(batch, mask_value)
        a, b = batch["edges"][:, 0], batch["edges"][:, 1]
        h, g = self.node_in(x), self.edge_in(ef)
        z = torch.cat([g, h[a] + h[b], (h[a] - h[b]).abs()], dim=1)
        return self.head(z).squeeze(-1)

class _NodeGNN(_Base):

    def __init__(self, d: int = 96, blocks: int = 3, dropout: float = 0.1,
                 n_node_feat: int = 2, n_edge_feat: int = 6):
        super().__init__()
        self.d, self.blocks = d, blocks
        self.edge_value_cols = EDGE_VALUE_BASE + [c for c in (6, 7, 8) if c < n_edge_feat]
        self.node_in = _mlp(n_node_feat, d, d)
        self.edge_in = _mlp(n_edge_feat, d, d)
        self.ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(blocks))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self._build(d, blocks)

    def _build(self, d: int, blocks: int) -> None:
        raise NotImplementedError

    def _update(self, h: Tensor, g: Tensor, ctx: dict, ell: int) -> Tensor:
        raise NotImplementedError

    def forward(self, batch: dict, mask_value: bool = False) -> Tensor:
        x, ef = self._prep(batch, mask_value)
        n = batch["x"].shape[0]
        a, b = batch["edges"][:, 0], batch["edges"][:, 1]
        center, other, e_of = batch["inc_center"], batch["inc_other"], batch["inc_edge"]
        ctx = {"n": n, "center": center, "other": other, "e_of": e_of}
        h, g = self.node_in(x), self.edge_in(ef)
        for ell in range(self.blocks):
            h = self.ln[ell](self._update(h, g, ctx, ell))
        z = torch.cat([g, h[a] + h[b], (h[a] - h[b]).abs()], dim=1)
        return self.head(z).squeeze(-1)

class GCN(_NodeGNN):

    def _build(self, d: int, blocks: int) -> None:
        self.lin = nn.ModuleList(nn.Linear(d, d) for _ in range(blocks))

    def _update(self, h: Tensor, g: Tensor, ctx: dict, ell: int) -> Tensor:
        n, center, other = ctx["n"], ctx["center"], ctx["other"]
        deg = torch.zeros(n, device=h.device).index_add_(0, center, torch.ones_like(center, dtype=h.dtype))
        norm = (deg[center] * deg[other]).clamp(min=1.0).rsqrt().unsqueeze(1)
        m = self.lin[ell](h)[other] * norm
        agg = torch.zeros_like(h).index_add_(0, center, m)
        return h + self.drop(torch.nn.functional.silu(agg))

class GraphSAGE(_NodeGNN):

    def _build(self, d: int, blocks: int) -> None:
        self.msg = nn.ModuleList(_mlp(d, d, d) for _ in range(blocks))
        self.up = nn.ModuleList(_mlp(d + 2 * d, d, d) for _ in range(blocks))

    def _update(self, h: Tensor, g: Tensor, ctx: dict, ell: int) -> Tensor:
        n, center, other = ctx["n"], ctx["center"], ctx["other"]
        allsub = torch.ones(center.shape[0], dtype=torch.bool, device=h.device)
        agg = _seg_mean_max(self.msg[ell](h[other]), center, n, allsub)     # (N, 2d)
        return h + self.drop(self.up[ell](torch.cat([h, agg], dim=1)))

PlainGNN = GraphSAGE   # backward-compat alias (the first-round vanilla baseline)

class GINE(_NodeGNN):

    def _build(self, d: int, blocks: int) -> None:
        self.eps = nn.ParameterList(nn.Parameter(torch.zeros(1)) for _ in range(blocks))
        self.edge_lin = nn.ModuleList(nn.Linear(d, d) for _ in range(blocks))
        self.up = nn.ModuleList(_mlp(d, d, d) for _ in range(blocks))

    def _update(self, h: Tensor, g: Tensor, ctx: dict, ell: int) -> Tensor:
        n, center, other, e_of = ctx["n"], ctx["center"], ctx["other"], ctx["e_of"]
        m = torch.nn.functional.silu(h[other] + self.edge_lin[ell](g[e_of]))
        agg = torch.zeros_like(h).index_add_(0, center, m)
        return h + self.drop(self.up[ell]((1 + self.eps[ell]) * h + agg))

class GATv2(_NodeGNN):

    def _build(self, d: int, blocks: int) -> None:
        self.w_s = nn.ModuleList(nn.Linear(d, d) for _ in range(blocks))
        self.w_t = nn.ModuleList(nn.Linear(d, d) for _ in range(blocks))
        self.w_e = nn.ModuleList(nn.Linear(d, d) for _ in range(blocks))
        self.att = nn.ModuleList(nn.Linear(d, 1) for _ in range(blocks))
        self.lrelu = nn.LeakyReLU(0.2)

    def _update(self, h: Tensor, g: Tensor, ctx: dict, ell: int) -> Tensor:
        n, center, other, e_of = ctx["n"], ctx["center"], ctx["other"], ctx["e_of"]
        pre = self.lrelu(self.w_s[ell](h[center]) + self.w_t[ell](h[other]) + self.w_e[ell](g[e_of]))
        score = self.att[ell](pre).squeeze(1)                              # (M,) GATv2 order
        mx = torch.full((n,), NEG_INF, device=h.device).scatter_reduce(0, center, score, reduce="amax",
                                                                        include_self=True)
        ex = (score - mx[center]).exp()
        den = torch.zeros(n, device=h.device).index_add_(0, center, ex)
        alpha = (ex / den[center].clamp(min=1e-9)).unsqueeze(1)
        agg = torch.zeros_like(h).index_add_(0, center, alpha * self.w_t[ell](h[other]))
        return h + self.drop(agg)
