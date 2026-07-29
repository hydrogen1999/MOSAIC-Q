from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

class TunedMLP(nn.Module):
    def __init__(self, n_feat: int = 7, d: int = 128, depth: int = 4, dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(n_feat, d), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout)]
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)

class ResMLP(nn.Module):
    def __init__(self, n_feat: int = 7, d: int = 128, blocks: int = 4, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(n_feat, d)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
            for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x: Tensor) -> Tensor:
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.head(h).squeeze(-1)

class FTTransformer(nn.Module):
    def __init__(self, n_feat: int = 7, d: int = 64, heads: int = 8, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_feat, d) * 0.02)   # per-feature embedding (scaled by value)
        self.bias = nn.Parameter(torch.zeros(n_feat, d))
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                         batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x: Tensor) -> Tensor:
        tok = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)   # (B, n_feat, d)
        cls = self.cls.unsqueeze(0).expand(x.shape[0], -1, -1)                      # (B, 1, d)
        h = self.enc(torch.cat([cls, tok], dim=1))                                 # (B, n_feat+1, d)
        return self.head(h[:, 0]).squeeze(-1)

def train_scorer(build_fn, X: np.ndarray, y: np.ndarray, epochs: int = 200, lr: float = 2e-3,
                 batch: int = 4096, seed: int = 0):

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    pos_w = ((yt < 0.5).sum() / (yt > 0.5).sum().clamp(min=1)).reshape(1)
    model = build_fn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    n = Xt.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g, device=device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            lossf(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        sched.step()
    model.eval()

    def predict_proba(f: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(model(torch.as_tensor(f, dtype=torch.float32, device=device))).cpu().numpy()

    return predict_proba
