import numpy as np
import torch

from experiments.inversion2_neural.dataset import build_instance
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.model import (NodeGroupGNN, collate, group_from_embeddings, pair_loss)

def test_forward_shapes_size_invariant():
    small = collate([build_instance("portfolio", 0, n=6)])
    large = collate([build_instance("portfolio", 0, n=12), build_instance("imageseg", 0, dims=3, k=2)])
    model = NodeGroupGNN(d=32, n_blocks=2)
    for b in (small, large):
        emb, anc = model(b)
        assert emb.shape == (b["n_nodes"], 32)
        assert anc.shape == (b["n_nodes"],)
        assert torch.allclose(emb.norm(dim=-1), torch.ones(b["n_nodes"]), atol=1e-4)   # L2-normalized

def _train_one(app, params, steps=1000, seed=0):
    torch.manual_seed(seed)
    inst = build_instance(app, 0, **params)
    b = collate([inst])
    model = NodeGroupGNN(d=48, n_blocks=3)
    with torch.no_grad():
        ari0 = grouping_ari(group_from_embeddings(model(b)[0]), inst["entity"])   # untrained
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        emb, _ = model(b)
        loss = pair_loss(emb, b["entity"], b["batch"])
        loss.backward(); opt.step(); losses.append(loss.item())
    with torch.no_grad():
        ari1 = grouping_ari(group_from_embeddings(model(b)[0]), inst["entity"])    # trained
    return losses, ari0, ari1

def test_smoke_portfolio_learns_grouping():
    losses, ari0, ari1 = _train_one("portfolio", {"n": 6}, steps=1500)
    assert losses[-1] < 0.6 * losses[0]              # loss clearly decreases
    assert ari1 >= 0.85 and ari1 > ari0 + 0.4        # portfolio grouping overfits ~exactly

def test_smoke_imageseg_learns_grouping():
    losses, ari0, ari1 = _train_one("imageseg", {"dims": 3, "k": 2}, steps=1500)
    assert losses[-1] < 0.6 * losses[0]
    assert ari1 >= 0.60 and ari1 > ari0 + 0.4        # learns the grouping (full quality is T4/T5)
