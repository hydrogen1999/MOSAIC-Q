import numpy as np

from experiments.inversion1_defense.eval import chain_ari, chain_break_rate, edge_prf

EDGES = np.array([[0, 1], [1, 2], [3, 4], [4, 5], [2, 3]], dtype=np.int64)
CHAIN_ID = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
GT_LABEL = np.array([1, 1, 1, 1, 0], dtype=np.int64)   # 1 iff same chain
N = 6

def test_ground_truth_edges_score_ari_1():
    # feeding the true same-chain edges through assembly recovers the chains exactly
    assert chain_ari(N, EDGES, GT_LABEL.astype(bool), CHAIN_ID) == 1.0

def test_all_negative_is_singleton_floor_below_1():
    # predicting no same-chain edge -> every qubit its own chain -> strictly worse than truth
    ari = chain_ari(N, EDGES, np.zeros(len(EDGES), bool), CHAIN_ID)
    assert ari < 1.0

def test_all_positive_merges_across_logical_edge():
    # predicting every coupler same-chain merges the two chains via 2-3 -> not perfect
    assert chain_ari(N, EDGES, np.ones(len(EDGES), bool), CHAIN_ID) < 1.0

def test_cannot_link_blocks_the_catastrophic_merge():
    # even predicting ALL edges positive, forbidding the refuted 2-3 pair keeps the chains apart
    cl = np.array([[2, 3]], dtype=np.int64)
    assert chain_ari(N, EDGES, np.ones(len(EDGES), bool), CHAIN_ID, cannot_link=cl) == 1.0

def test_edge_prf_perfect_on_ground_truth():
    p, r, f = edge_prf(GT_LABEL.astype(bool), GT_LABEL.astype(bool))
    assert (p, r, f) == (1.0, 1.0, 1.0)

def test_edge_prf_counts_a_missed_positive():
    pred = GT_LABEL.astype(bool).copy()
    pred[0] = False                     # miss one true same-chain edge
    p, r, f = edge_prf(pred, GT_LABEL.astype(bool))
    assert r < 1.0 and p == 1.0         # recall drops, precision intact

def test_chain_break_rate_flags_externally_pulled_qubits():
    # qubits 2 and 3 have external coupling (2-3, weight 1.0) exceeding their internal (0.5) -> at risk
    rel_j = np.array([0.5, 0.5, 0.5, 0.5, 1.0])           # edges 0-1,1-2,3-4,4-5, and cross 2-3
    br = chain_break_rate(N, EDGES, rel_j, CHAIN_ID)
    assert abs(br - 2 / 6) < 1e-9                          # 2 of 6 multi-chain qubits at risk

def test_chain_break_rate_zero_when_chains_dominate():
    rel_j = np.array([1.0, 1.0, 1.0, 1.0, 0.1])           # strong internal, weak cross -> no break
    assert chain_break_rate(N, EDGES, rel_j, CHAIN_ID) == 0.0
