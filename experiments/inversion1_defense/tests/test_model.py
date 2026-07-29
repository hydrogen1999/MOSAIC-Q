import numpy as np
import torch

from experiments.inversion1_defense.dataset import collate, instance_from_arrays
from experiments.inversion1_defense.model import EdgeStateGNN

EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 5], [2, 4]])
CHAIN = np.array([0, 0, 0, 1, 1, 1])

def _inst(seed=0):
    rng = np.random.default_rng(seed)
    nf = rng.random((6, 2)).astype(np.float32)
    ef = rng.random((len(EDGES), 6)).astype(np.float32)
    el = (CHAIN[EDGES[:, 0]] == CHAIN[EDGES[:, 1]]).astype(np.int64)
    return nf, ef, el

def test_forward_shape_and_finite():
    nf, ef, el = _inst()
    batch = collate([instance_from_arrays(nf, EDGES, ef, el, CHAIN)])
    model = EdgeStateGNN(d=32).eval()
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (len(EDGES),)
    assert torch.isfinite(logits).all()

def test_value_mask_pass_runs():
    nf, ef, el = _inst()
    batch = collate([instance_from_arrays(nf, EDGES, ef, el, CHAIN)])
    model = EdgeStateGNN(d=32).eval()
    with torch.no_grad():
        out = model(batch, mask_value=True)
    assert torch.isfinite(out).all()

def test_node_permutation_equivariance():
    nf, ef, el = _inst()
    model = EdgeStateGNN(d=32).eval()
    with torch.no_grad():
        base = model(collate([instance_from_arrays(nf, EDGES, ef, el, CHAIN)]))
        perm = np.array([3, 0, 5, 1, 4, 2])           # old id -> new id
        nf_p = np.empty_like(nf); nf_p[perm] = nf
        chain_p = np.empty_like(CHAIN); chain_p[perm] = CHAIN
        edges_p = perm[EDGES]                          # same edge order, relabeled endpoints
        permd = model(collate([instance_from_arrays(nf_p, edges_p, ef, el, chain_p)]))
    assert torch.allclose(base, permd, atol=1e-4)     # per-edge logits invariant to node relabeling
