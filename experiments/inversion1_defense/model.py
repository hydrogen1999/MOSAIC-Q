from __future__ import annotations

import torch
from torch import Tensor, nn

# which input columns are magnitude/"value" (masked in the no-value pass) vs topology (always kept)
NODE_VALUE_COLS = [0]            # |h|/max   (keep degree/max)
EDGE_VALUE_BASE = [0, 1, 2, 5]   # |J| ratios + |dh|   (keep support_refuted[3], common_nbrs[4]);
                                 # hardcoded-vote cols (>=6, value-derived) are added per model width
NEG_INF = -30.0

def _mlp(din: int, dout: int, dh: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(din, dh), nn.SiLU(), nn.Linear(dh, dout))

def _sym_edge_feat(ef: Tensor) -> Tensor:

    lo = torch.minimum(ef[:, 1], ef[:, 2]).unsqueeze(1)
    hi = torch.maximum(ef[:, 1], ef[:, 2]).unsqueeze(1)
    return torch.cat([ef[:, :1], lo, hi, ef[:, 3:]], dim=1)

def _seg_mean_max(vals: Tensor, idx: Tensor, n: int, sub: Tensor) -> Tensor:

    d = vals.shape[1]
    m = sub.unsqueeze(1).float()
    s = torch.zeros(n, d, device=vals.device, dtype=vals.dtype).index_add_(0, idx, vals * m)
    c = torch.zeros(n, 1, device=vals.device, dtype=vals.dtype).index_add_(0, idx, m)
    mean = s / c.clamp(min=1.0)
    neg = torch.full_like(vals, NEG_INF)
    src = torch.where(sub.unsqueeze(1), vals, neg)
    mx = torch.full((n, d), NEG_INF, device=vals.device, dtype=vals.dtype)
    mx = mx.scatter_reduce(0, idx.unsqueeze(1).expand(-1, d), src, reduce="amax", include_self=True)
    mx = torch.where(mx <= NEG_INF + 1.0, torch.zeros_like(mx), mx)
    return torch.cat([mean, mx], dim=1)

class EdgeStateGNN(nn.Module):
    def __init__(self, d: int = 96, blocks: int = 3, dropout: float = 0.1,
                 n_node_feat: int = 2, n_edge_feat: int = 6):
        super().__init__()
        self.blocks = blocks
        # votes (cols 6-8) are value-derived -> masked in the no-value pass; motif walk-counts (>=9) are
        # pure topology -> always kept
        self.edge_value_cols = EDGE_VALUE_BASE + [c for c in (6, 7, 8) if c < n_edge_feat]
        self.node_in = _mlp(n_node_feat, d, d)
        self.edge_in = _mlp(n_edge_feat, d, d)
        # node update: [h, mean/max over refuted, mean/max over unresolved] -> d   (msg width 2d each -> 4d)
        self.msg = nn.ModuleList(_mlp(2 * d, d, d) for _ in range(blocks))
        self.node_up = nn.ModuleList(_mlp(d + 4 * d, d, d) for _ in range(blocks))
        self.tri = nn.ModuleList(_mlp(2 * d, d, d) for _ in range(blocks))       # triangle-state channel
        self.edge_up = nn.ModuleList(_mlp(d + 2 * d + 2 * d, d, d) for _ in range(blocks))  # +T (mean,max)
        self.ln_n = nn.ModuleList(nn.LayerNorm(d) for _ in range(blocks))
        self.ln_e = nn.ModuleList(nn.LayerNorm(d) for _ in range(blocks))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear((blocks + 1) * d + 2 * d, d), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, batch: dict, mask_value: bool = False) -> Tensor:
        x, ef = batch["x"].clone(), _sym_edge_feat(batch["edge_feat"])
        if mask_value:
            x[:, NODE_VALUE_COLS] = 0.0
            ef[:, self.edge_value_cols] = 0.0
        n = batch["x"].shape[0]
        a, b = batch["edges"][:, 0], batch["edges"][:, 1]
        center, other, e_of = batch["inc_center"], batch["inc_other"], batch["inc_edge"]
        ref_dir = batch["refuted"][e_of]                       # refuted flag per directed incidence entry
        th, t1, t2 = batch["tri_host"], batch["tri_e1"], batch["tri_e2"]
        n_edges = ef.shape[0]

        h = self.node_in(x)
        g = self.edge_in(ef)
        gs = [g]
        for ell in range(self.blocks):
            msg = self.msg[ell](torch.cat([h[other], g[e_of]], dim=1))      # (2E, d)
            agg = torch.cat([_seg_mean_max(msg, center, n, ref_dir),
                             _seg_mean_max(msg, center, n, ~ref_dir)], dim=1)  # (N, 4d)
            h_new = self.ln_n[ell](h + self.drop(self.node_up[ell](torch.cat([h, agg], dim=1))))
            if th.numel() > 0:                                 # triangle-state channel (symmetric in w's two edges)
                tmsg = self.tri[ell](torch.cat([g[t1] + g[t2], (g[t1] - g[t2]).abs()], dim=1))
                tri = _seg_mean_max(tmsg, th, n_edges, torch.ones(tmsg.shape[0], dtype=torch.bool,
                                                                  device=g.device))
            else:
                tri = g.new_zeros(n_edges, 2 * g.shape[1])
            e_ctx = torch.cat([g, h[a] + h[b], (h[a] - h[b]).abs(), tri], dim=1)  # symmetric
            g_new = self.ln_e[ell](g + self.drop(self.edge_up[ell](e_ctx)))
            h, g = h_new, g_new
            gs.append(g)
        z = torch.cat(gs + [h[a] + h[b], (h[a] - h[b]).abs()], dim=1)
        return self.head(z).squeeze(-1)                        # (E,) raw logits

    @staticmethod
    def masked_logits(logits: Tensor, refuted: Tensor) -> Tensor:

        return torch.where(refuted, torch.full_like(logits, NEG_INF), logits)
