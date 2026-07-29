import dwave_networkx as dnx
import networkx as nx

from mosaic_q.embedding import contract_with_key, embed_problem
from mosaic_q.problems import maxcut_ising

CHAIN_STRENGTH = 2.0

def _embed_k(n: int = 6, m: int = 3, seed: int = 0):
    graph = nx.complete_graph(n)
    ei, gt = embed_problem(
        maxcut_ising(graph), hardware="pegasus", m=m, chain_strength=CHAIN_STRENGTH, seed=seed
    )
    return ei, gt, graph

def test_variable_with_bias_but_no_coupling_still_gets_a_chain() -> None:

    graph = nx.complete_graph(4)
    bqm = maxcut_ising(graph)
    bqm.add_variable(99, 1.0)  # carries a bias, participates in no coupling
    ei, gt = embed_problem(bqm, hardware="pegasus", m=3, chain_strength=CHAIN_STRENGTH, seed=0)
    assert set(gt.embedding) == set(bqm.variables)
    assert len(gt.embedding[99]) >= 1

def test_dense_graph_forces_chains() -> None:
    ei, gt, graph = _embed_k(6)
    # K6 does not embed natively on Pegasus -> at least one multi-qubit chain.
    assert max(len(c) for c in gt.embedding.values()) > 1
    # The physical problem uses at least as many qubits as logical variables.
    assert len(ei.h) >= graph.number_of_nodes()

def test_roundtrip_recovers_logical_with_key() -> None:
    ei, gt, graph = _embed_k(6)
    _, recovered_J = contract_with_key(ei, gt)
    assert set(recovered_J) == {tuple(sorted(e)) for e in graph.edges()}
    for value in recovered_J.values():
        assert abs(value - 1.0) < 1e-9  # original MaxCut coupling J=1.0

def test_chains_are_connected_in_topology() -> None:
    ei, gt, _ = _embed_k(6)
    target = dnx.pegasus_graph(3)
    for chain in gt.embedding.values():
        assert nx.is_connected(target.subgraph(chain))

def test_chain_couplers_are_ferromagnetic() -> None:
    ei, gt, _ = _embed_k(6)
    phys_to_logical = {q: lv for lv, chain in gt.embedding.items() for q in chain}
    intra = [w for (a, b), w in ei.J.items() if phys_to_logical[a] == phys_to_logical[b]]
    assert intra  # dense graph -> chain couplers exist
    assert all(w < 0 for w in intra)  # chains are ferromagnetic (negative J)

def test_embedded_ising_carries_no_key() -> None:
    ei, _, _ = _embed_k(6)
    # The attack-facing object exposes only the physical problem + public topology info
    # (hardware/m are known to any adversary) — never the embedding key.
    assert set(vars(ei)) == {"h", "J", "hardware", "m"}
