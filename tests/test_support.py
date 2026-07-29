import networkx as nx
import pytest

from mosaic_q.attack.support import refuted_chain_edges, support_evidence
from mosaic_q.embedding import embed_problem, physical_gauge, randomize_chain_strength
from mosaic_q.embedding.embed import EmbeddedIsing
from mosaic_q.problems import maxcut_ising, mis_ising

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

def _chain_edges(ei, gt):
    q2l = gt.qubit_to_logical()
    return {e for e in ei.J if q2l.get(e[0]) is not None and q2l[e[0]] == q2l.get(e[1])}

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_never_accuses_a_real_chain_edge(seed: int) -> None:

    bqm = mis_ising(nx.gnp_random_graph(20, 0.3, seed=seed))
    ei, gt = embed_problem(bqm, "pegasus", 6, None, seed)
    assert not (refuted_chain_edges(ei) & _chain_edges(ei, gt))

def test_refutes_a_useful_share_of_problem_couplers() -> None:
    bqm = mis_ising(nx.gnp_random_graph(20, 0.3, seed=0))
    ei, _ = embed_problem(bqm, "pegasus", 6, None, 0)
    assert support_evidence(ei)["refuted_fraction"] > 0.2

def test_verdict_is_invariant_under_every_value_policy() -> None:

    bqm = mis_ising(nx.gnp_random_graph(20, 0.3, seed=0))
    ei, gt = embed_problem(bqm, "pegasus", 6, None, 0)
    base = refuted_chain_edges(ei)

    assert refuted_chain_edges(randomize_chain_strength(ei, gt, 0.8, 0)) == base
    assert refuted_chain_edges(physical_gauge(ei, 0)[0]) == base
    for tau in (0.01, 73.0):
        scaled = EmbeddedIsing(
            h={q: v * tau for q, v in ei.h.items()},
            J={e: w * tau for e, w in ei.J.items()},
            hardware=ei.hardware,
            m=ei.m,
        )
        assert refuted_chain_edges(scaled) == base

def test_support_ignores_the_objective_entirely() -> None:

    graph = nx.gnp_random_graph(20, 0.3, seed=0)
    ei_mis, _ = embed_problem(mis_ising(graph), "pegasus", 6, None, 0)
    ei_log, _ = embed_problem(maxcut_ising(graph, weights="logunif", seed=0), "pegasus", 6, None, 0)
    assert refuted_chain_edges(ei_mis) == refuted_chain_edges(ei_log)
