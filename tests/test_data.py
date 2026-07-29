import networkx as nx
import pytest

from mosaic_q.data import list_graphs, load_graph

SYNTH = ["complete", "er", "geometric", "sbm"]
REAL = ["karate", "florentine", "lesmis"]

def test_every_synthetic_family_accepts_n() -> None:

    for name in SYNTH:
        graph = load_graph(name, seed=0, n=12)
        assert graph.number_of_nodes() == 12, f"{name} ignored or rejected n"

def test_synthetic_is_deterministic() -> None:
    for name in SYNTH:
        a = load_graph(name, seed=0)
        b = load_graph(name, seed=0)
        assert set(a.edges()) == set(b.edges())

def test_synthetic_varies_with_seed() -> None:
    a = load_graph("er", seed=0)
    b = load_graph("er", seed=1)
    assert set(a.edges()) != set(b.edges())

def test_real_graphs_nonempty() -> None:
    for name in REAL:
        g = load_graph(name)
        assert g.number_of_nodes() > 0
        assert g.number_of_edges() > 0

def test_nodes_normalized_and_simple() -> None:
    g = load_graph("sbm", seed=3)
    assert set(g.nodes()) == set(range(g.number_of_nodes()))
    assert nx.number_of_selfloops(g) == 0

def test_unknown_name_raises() -> None:
    with pytest.raises(KeyError):
        load_graph("does-not-exist")

def test_list_graphs_covers_all() -> None:
    assert set(list_graphs()) >= set(SYNTH) | set(REAL)

def test_real_subgraphs_are_independent_hosts_with_real_structure() -> None:

    import networkx as nx

    from mosaic_q.data import load_graph

    hosts = [load_graph("lesmis_sub", seed=s, n=20) for s in range(6)]
    assert len({frozenset(g.edges()) for g in hosts}) > 1, "hosts must actually differ"
    for g in hosts:
        assert nx.is_connected(g)
        density = g.number_of_edges() / (g.number_of_nodes() * (g.number_of_nodes() - 1) / 2)
        # real structure retained: ER's clustering equals its density by construction
        assert nx.average_clustering(g) > 1.5 * density
