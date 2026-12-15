import networkx as nx
import pytest

from mosaic_q.attack.structure import refine_with_h
from mosaic_q.embedding import embed_problem
from mosaic_q.metrics.partition import partition_scores, singleton_baseline
from mosaic_q.problems import mis_ising

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

def _instance(n: int = 20, p: float = 0.3, seed: int = 0):
    ei, gt = embed_problem(
        mis_ising(nx.gnp_random_graph(n, p, seed=seed)), "pegasus", 6, None, seed
    )
    truth = [frozenset(c) for c in gt.embedding.values()]
    return ei, gt, truth, sorted(ei.qubits())

def test_do_nothing_scores_exactly_zero_on_ari_and_ami() -> None:

    ei, _gt, truth, qubits = _instance()
    s = partition_scores(singleton_baseline(qubits), truth, qubits)
    assert s["ari"] == pytest.approx(0.0, abs=1e-6)
    assert s["ami"] == pytest.approx(0.0, abs=1e-6)

def test_singleton_baseline_can_have_high_recall_and_low_precision() -> None:
    # Freeze the partition because embedding heuristics vary across platforms.
    qubits = list(range(6))
    truth = [frozenset(c) for c in [(0,), (1,), (2, 3), (4, 5)]]
    s = partition_scores(singleton_baseline(qubits), truth, qubits)
    assert s["chain_recall"] == 0.5
    assert s["chain_precision"] == pytest.approx(2 / 6, abs=1e-4)
    assert s["recall_floor"] == s["chain_recall"]
    assert s["multi_only_recall"] == 0.0


def test_perfect_recovery_scores_one_everywhere() -> None:
    ei, _gt, truth, qubits = _instance()
    s = partition_scores(truth, truth, qubits)
    assert s["ari"] == pytest.approx(1.0)
    assert s["ami"] == pytest.approx(1.0)
    assert s["chain_f1"] == pytest.approx(1.0)

def test_the_real_attack_beats_the_floor_on_every_measure() -> None:
    ei, _gt, truth, qubits = _instance()
    s = partition_scores(refine_with_h(ei), truth, qubits)
    assert s["ari"] > 0.5
    assert s["ami"] > 0.5
    assert s["chain_recall"] > s["recall_floor"]

def test_the_floor_is_reported_beside_the_number() -> None:

    ei, _gt, truth, qubits = _instance()
    s = partition_scores(refine_with_h(ei), truth, qubits)
    for key in ("recall_floor", "singleton_fraction", "multi_only_recall", "ari", "ami"):
        assert key in s

def test_multi_only_recall_ignores_the_free_chains() -> None:

    ei, _gt, truth, qubits = _instance()
    s = partition_scores(singleton_baseline(qubits), truth, qubits)
    assert s["multi_only_recall"] == pytest.approx(0.0)
