import numpy as np
import torch

from experiments.inversion1_defense.dataset import collate, instance_from_arrays
from experiments.inversion1_defense.eval import edge_prf
from experiments.inversion1_defense.model import EdgeStateGNN
from experiments.inversion1_defense.train import graph_balanced_loss

# two 4-node chains {0..3},{4..7}; intra edges labelled 1, cross edges labelled 0, with a value cue
EDGES = np.array([[0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [6, 7], [3, 4], [0, 5], [2, 6]])
CHAIN = np.array([0, 0, 0, 0, 1, 1, 1, 1])
LABEL = (CHAIN[EDGES[:, 0]] == CHAIN[EDGES[:, 1]]).astype(np.int64)

def _instance():
    rng = np.random.default_rng(0)
    nf = rng.random((8, 2)).astype(np.float32)
    ef = rng.random((len(EDGES), 6)).astype(np.float32)
    ef[:, 0] = np.where(LABEL == 1, 1.0, 0.3)          # chain couplers stronger -> a learnable cue
    ef[:, 3] = 0.0                                       # none refuted (keep all edges in play)
    return instance_from_arrays(nf, EDGES, ef, LABEL, CHAIN)

def test_overfit_single_instance():
    torch.manual_seed(0)
    batch = collate([_instance()])
    model = EdgeStateGNN(d=48)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)
    losses = []
    for _ in range(250):
        opt.zero_grad()
        loss = graph_balanced_loss(model(batch), batch["edge_label"], batch["refuted"],
                                   batch["edge_graph"], batch["n_graphs"], lam=2.0)
        loss.backward(); opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.3 * losses[0]                 # loss dropped substantially
    model.eval()
    with torch.no_grad():
        pred = torch.sigmoid(model(batch)).numpy() >= 0.5
    _, _, f1 = edge_prf(pred, LABEL.astype(bool))
    assert f1 >= 0.9                                     # the instance is (nearly) memorized
