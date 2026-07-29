import random

import networkx as nx

from mosaic_q.embedding import (
    add_decoys,
    contract_with_key,
    embed_problem,
    physical_gauge,
    randomize_chain_strength,
)
from mosaic_q.problems import ising_energy, maxcut_ising

CS = 2.0

def _embed(n: int = 6, m: int = 3, seed: int = 0):
    graph = nx.complete_graph(n)
    ei, gt = embed_problem(maxcut_ising(graph), "pegasus", m, CS, seed)
    return ei, gt, graph

def _chain_edges(ei, gt):
    p2l = gt.qubit_to_logical()
    return {e for e in ei.J if p2l.get(e[0]) is not None and p2l.get(e[0]) == p2l.get(e[1])}

def test_randomize_leaves_problem_couplers_untouched() -> None:
    ei, gt, _ = _embed()
    obf = randomize_chain_strength(ei, gt, sigma=0.5, seed=1)
    chains = _chain_edges(ei, gt)
    for edge, weight in ei.J.items():
        if edge not in chains:
            assert obf.J[edge] == weight

def test_upward_only_randomize_never_weakens_a_chain() -> None:

    ei, gt, _ = _embed()
    obf = randomize_chain_strength(ei, gt, sigma=0.5, seed=1)
    chains = _chain_edges(ei, gt)
    mags = [abs(obf.J[e]) for e in chains]
    assert all(obf.J[e] < 0 for e in chains)  # still ferromagnetic
    assert min(mags) >= CS - 1e-9  # never weakened
    assert max(mags) > CS  # but no longer a single repeated value

def test_symmetric_randomize_is_the_self_sabotaging_variant() -> None:

    ei, gt, _ = _embed()
    chains = _chain_edges(ei, gt)
    weakened = [
        min(abs(randomize_chain_strength(ei, gt, 0.8, s, upward_only=False).J[e]) for e in chains)
        for s in range(20)
    ]
    assert any(m < CS for m in weakened), "symmetric jitter must be able to weaken a chain"
    upward = [
        min(abs(randomize_chain_strength(ei, gt, 0.8, s, upward_only=True).J[e]) for e in chains)
        for s in range(20)
    ]
    assert all(m >= CS - 1e-9 for m in upward), "upward-only must never weaken a chain"

def test_jitter_destroys_the_repeated_value_spike() -> None:

    ei, gt, _ = _embed()
    chains = _chain_edges(ei, gt)
    assert len({round(abs(ei.J[e]), 6) for e in chains}) == 1  # one repeated value
    obf = randomize_chain_strength(ei, gt, sigma=1e-3, seed=1)
    assert len({round(abs(obf.J[e]), 6) for e in chains}) > 1

def test_gauge_preserves_spectrum() -> None:
    ei, _, _ = _embed()
    gauged, flipped = physical_gauge(ei, seed=2, fraction=0.5)
    rng = random.Random(7)
    for _ in range(5):
        spins = {q: rng.choice([-1, 1]) for q in sorted(ei.qubits())}
        gauged_spins = {q: (-s if q in flipped else s) for q, s in spins.items()}
        original = ising_energy(ei.h, ei.J, spins)
        transformed = ising_energy(gauged.h, gauged.J, gauged_spins)
        assert abs(original - transformed) < 1e-9

def test_gauge_preserves_magnitudes_but_flips_signs() -> None:
    ei, _, _ = _embed()
    gauged, _flipped = physical_gauge(ei, seed=2, fraction=0.5)
    assert {e: abs(w) for e, w in ei.J.items()} == {e: abs(w) for e, w in gauged.J.items()}
    assert any(gauged.J[e] != w for e, w in ei.J.items())

def test_decoys_disconnected_and_logical_still_recoverable() -> None:
    ei, gt, graph = _embed()
    obf = add_decoys(ei, n_decoy_nodes=4, chain_strength=CS, seed=3)
    assert len(obf.qubits()) > len(ei.qubits())  # decoy qubits were added

    # the real logical problem is still exactly recoverable with the key
    _, recovered_J = contract_with_key(obf, gt)
    assert set(recovered_J) == {tuple(sorted(e)) for e in graph.edges()}

    # no coupler bridges the real and decoy components
    real = set(gt.qubit_to_logical())
    for a, b in obf.J:
        assert (a in real) == (b in real)
