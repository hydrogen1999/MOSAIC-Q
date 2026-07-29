import networkx as nx
import pytest

from mosaic_q.attack.structure import (
    h_group_chains,
    refine_with_h,
    repeated_atoms,
    support_components,
)
from mosaic_q.embedding import embed_problem, physical_gauge, randomize_chain_strength
from mosaic_q.problems import maxcut_ising, mis_ising

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

def _mis(seed: int = 0, n: int = 20):
    return embed_problem(
        mis_ising(nx.gnp_random_graph(n, 0.3, seed=seed)), "pegasus", 6, None, seed
    )

def _exact(chains, gt) -> float:
    true = {frozenset(c) for c in gt.embedding.values()}
    return len(true & set(chains)) / len(true) if true else float("nan")

def test_support_and_h_together_beat_either_alone() -> None:

    ei, gt = _mis(0)
    both = _exact(refine_with_h(ei), gt)
    assert both > _exact(support_components(ei), gt)
    assert both > _exact(h_group_chains(ei), gt)
    assert both > 0.8

def test_recovery_is_invariant_to_every_J_value_policy() -> None:

    ei, gt = _mis(0)
    base = refine_with_h(ei)
    assert set(refine_with_h(randomize_chain_strength(ei, gt, 0.8, 0))) == set(base)
    assert set(refine_with_h(physical_gauge(ei, 0)[0])) == set(base)

def test_h_channel_is_empty_on_maxcut() -> None:

    graph = nx.gnp_random_graph(20, 0.3, seed=0)
    ei, gt = embed_problem(maxcut_ising(graph, weights="logunif", seed=0), "pegasus", 6, None, 0)
    assert _exact(h_group_chains(ei), gt) == 0.0

def test_mis_problem_couplers_repeat_refuting_spikes_premise() -> None:

    ei, gt = _mis(0)
    q2l = gt.qubit_to_logical()
    chain_edges = {e for e in ei.J if q2l.get(e[0]) is not None and q2l[e[0]] == q2l.get(e[1])}
    stats = repeated_atoms(ei, chain_edges)
    assert stats["n_distinct"] <= 5
    # the largest repeated group of PROBLEM couplers dwarfs the number of chain couplers
    assert stats["largest_repeat"] > len(chain_edges)

def test_weighted_maxcut_couplers_mostly_do_not_repeat() -> None:

    graph = nx.gnp_random_graph(20, 0.3, seed=0)
    ei, gt = embed_problem(maxcut_ising(graph, weights="logunif", seed=0), "pegasus", 6, None, 0)
    q2l = gt.qubit_to_logical()
    chain_edges = {e for e in ei.J if q2l.get(e[0]) is not None and q2l[e[0]] == q2l.get(e[1])}
    stats = repeated_atoms(ei, chain_edges)
    assert stats["n_distinct"] > 0.8 * stats["n_problem_couplers"]

def test_spike_selects_by_magnitude_not_by_count_and_the_guard_does_not_fire_on_mis() -> None:

    from collections import Counter

    from mosaic_q.attack.chains import spike_edges

    for seed in range(3):
        ei, gt = _mis(seed)
        q2l = gt.qubit_to_logical()
        chain_edges = {e for e in ei.J if q2l.get(e[0]) is not None and q2l[e[0]] == q2l.get(e[1])}
        mags = {e: round(abs(w), 6) for e, w in ei.J.items()}
        repeated = [v for v, c in Counter(mags.values()).items() if c >= 2]

        # problem couplers repeat, and more often than chains do
        assert len(repeated) > 1
        # ...but the chain magnitude is the HIGHEST repeat, which is what spike selects on
        assert max(repeated) == pytest.approx(next(iter({mags[e] for e in chain_edges})))
        picked = set(spike_edges(ei))
        assert picked == chain_edges
        assert picked, "the guard must NOT fire on a problem that genuinely has chains"
