import inspect

import networkx as nx

import mosaic_q.attack.chains as chains_mod
from mosaic_q.attack import ChainInferConfig, contract, infer_chains, two_means_threshold
from mosaic_q.embedding import embed_problem, physical_gauge
from mosaic_q.metrics import edge_prf, recovered_logical_edges
from mosaic_q.problems import maxcut_ising

CS = 2.0

def _embed(n: int = 6, m: int = 3, seed: int = 0):
    graph = nx.complete_graph(n)
    return embed_problem(maxcut_ising(graph), "pegasus", m, CS, seed)

def test_attack_module_is_key_blind() -> None:

    source = inspect.getsource(chains_mod)
    for forbidden in ("GroundTruthEmbedding", "qubit_to_logical", "contract_with_key"):
        assert forbidden not in source, f"ADR 0003 violated: attack references {forbidden}"

def test_two_means_splits_bimodal_magnitudes() -> None:
    assert 1.0 < two_means_threshold([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]) < 2.0

def test_two_means_on_single_scale_finds_no_chains() -> None:
    # If every coupler has the same magnitude, nothing should look like a chain.
    assert two_means_threshold([1.0, 1.0, 1.0]) > 1.0

def test_adaptive_recovers_true_chains_when_clean() -> None:
    ei, gt = _embed()
    inferred = set(infer_chains(ei, ChainInferConfig(method="adaptive")))
    assert inferred == {frozenset(chain) for chain in gt.embedding.values()}

def test_adaptive_is_gauge_invariant() -> None:

    ei, gt = _embed()
    gauged, _ = physical_gauge(ei, seed=2, fraction=0.5)
    truth = set(gt.logical_J)

    clean_f1 = edge_prf(recovered_logical_edges(ei, infer_chains(ei), gt), truth)[2]
    gauged_f1 = edge_prf(recovered_logical_edges(gauged, infer_chains(gauged), gt), truth)[2]

    assert clean_f1 == 1.0
    assert gauged_f1 == 1.0

def test_contract_on_true_chains_reproduces_logical_graph() -> None:
    ei, gt = _embed()
    chains = [frozenset(chain) for chain in gt.embedding.values()]
    assert len(contract(ei, chains)) == len(gt.logical_J)

def test_edge_prf_basic() -> None:
    assert edge_prf({(0, 1), (1, 2)}, {(0, 1), (1, 2)}) == (1.0, 1.0, 1.0)
    assert edge_prf(set(), {(0, 1)}) == (0.0, 0.0, 0.0)
    precision, recall, _ = edge_prf({(0, 1), (5, 6)}, {(0, 1)})
    assert precision == 0.5
    assert recall == 1.0
