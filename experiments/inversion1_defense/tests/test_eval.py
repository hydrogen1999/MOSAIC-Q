import numpy as np

from experiments.inversion1_defense.eval import chain_ari, chain_break_rate, edge_prf

EDGES = np.array([[0, 1], [1, 2], [3, 4], [4, 5], [2, 3]], dtype=np.int64)
CHAIN_ID = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
GT_LABEL = np.array([1, 1, 1, 1, 0], dtype=np.int64)
N = 6

def test_ground_truth_edges_score_ari_1():

    assert chain_ari(N, EDGES, GT_LABEL.astype(bool), CHAIN_ID) == 1.0

def test_all_negative_is_singleton_floor_below_1():

    ari = chain_ari(N, EDGES, np.zeros(len(EDGES), bool), CHAIN_ID)
    assert ari < 1.0

def test_all_positive_merges_across_logical_edge():

    assert chain_ari(N, EDGES, np.ones(len(EDGES), bool), CHAIN_ID) < 1.0

def test_cannot_link_blocks_the_catastrophic_merge():

    cl = np.array([[2, 3]], dtype=np.int64)
    assert chain_ari(N, EDGES, np.ones(len(EDGES), bool), CHAIN_ID, cannot_link=cl) == 1.0

def test_edge_prf_perfect_on_ground_truth():
    p, r, f = edge_prf(GT_LABEL.astype(bool), GT_LABEL.astype(bool))
    assert (p, r, f) == (1.0, 1.0, 1.0)

def test_edge_prf_counts_a_missed_positive():
    pred = GT_LABEL.astype(bool).copy()
    pred[0] = False
    p, r, f = edge_prf(pred, GT_LABEL.astype(bool))
    assert r < 1.0 and p == 1.0

def test_chain_break_rate_flags_externally_pulled_qubits():

    rel_j = np.array([0.5, 0.5, 0.5, 0.5, 1.0])
    br = chain_break_rate(N, EDGES, rel_j, CHAIN_ID)
    assert abs(br - 2 / 6) < 1e-9

def test_chain_break_rate_zero_when_chains_dominate():
    rel_j = np.array([1.0, 1.0, 1.0, 1.0, 0.1])
    assert chain_break_rate(N, EDGES, rel_j, CHAIN_ID) == 0.0
