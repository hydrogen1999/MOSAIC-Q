from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering

from experiments.inversion2_neural.features import N_FEAT, pair_features

class PairDecoder(nn.Module):
    def __init__(self, n_feat: int = N_FEAT, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

def precompute(bqm, entity: np.ndarray, cstar: float | None = None):

    pairs, feats = pair_features(bqm, cstar)
    lab = ((entity[pairs[:, 0]] == entity[pairs[:, 1]]).astype(np.float32)
           if len(pairs) else np.zeros(0, np.float32))
    return feats, lab, pairs

def train_pair_decoder(feats_list, labels_list, *, epochs: int = 400, lr: float = 3e-3, seed: int = 0):
    torch.manual_seed(seed)
    x = torch.as_tensor(np.concatenate(feats_list))
    y = torch.as_tensor(np.concatenate(labels_list))
    pos_weight = ((1 - y).sum() / y.sum().clamp(min=1)).detach()
    model = PairDecoder()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    last = 0.0
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=pos_weight)
        loss.backward(); opt.step(); last = loss.item()
    return model, last

def group_via_pairs(model, bqm, n_nodes: int, sim_threshold: float = 0.5, cstar: float | None = None) -> np.ndarray:

    pairs, feats = pair_features(bqm, cstar)
    if len(pairs) == 0:
        return np.zeros(n_nodes, dtype=np.int64)
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.as_tensor(feats))).numpy()
    d = np.ones((n_nodes, n_nodes))
    for (i, j), p in zip(pairs, prob):
        d[i, j] = d[j, i] = 1.0 - float(p)
    np.fill_diagonal(d, 0.0)
    lab = AgglomerativeClustering(metric="precomputed", linkage="average",
                                  distance_threshold=1.0 - sim_threshold, n_clusters=None).fit_predict(d)
    return lab.astype(np.int64)
