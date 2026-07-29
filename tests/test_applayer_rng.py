import networkx as nx
import numpy as np
import pytest

from mosaic_q.applayer import (
    add_cloned_decoys,
    add_logical_decoys,
    add_model_matched_decoys,
)
from mosaic_q.data import load_graph

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

def test_model_matched_decoys_do_not_land_on_real_nodes() -> None:
    for seed in range(5):
        graph = load_graph("geometric", seed=seed, n=14)
        augmented, decoys = add_model_matched_decoys(graph, 6, seed)
        real_pos = {tuple(np.round(graph.nodes[v]["pos"], 9)) for v in graph.nodes()}
        for decoy in decoys:
            pos = tuple(np.round(augmented.nodes[decoy]["pos"], 9))
            assert pos not in real_pos, f"decoy {decoy} duplicates a real node's position"

def test_decoy_stream_is_independent_of_the_graph_stream() -> None:

    graph = load_graph("geometric", seed=0, n=14)
    augmented, decoys = add_model_matched_decoys(graph, 6, 0)
    first_real = [graph.nodes[v]["pos"] for v in sorted(graph.nodes())[:6]]
    decoy_pos = [augmented.nodes[d]["pos"] for d in sorted(decoys)]
    assert not all(np.allclose(a, b) for a, b in zip(first_real, decoy_pos, strict=True)), (
        "decoy positions replay the graph generator's stream"
    )

def test_decoy_insertion_stays_deterministic_in_seed() -> None:

    graph = load_graph("er", seed=3, n=12)
    a1, d1 = add_logical_decoys(graph, 4, 3)
    a2, d2 = add_logical_decoys(graph, 4, 3)
    assert d1 == d2
    assert nx.utils.graphs_equal(a1, a2)

def test_clone_copies_a_real_neighbourhood() -> None:
    graph = load_graph("geometric", seed=0, n=14)
    augmented, decoys = add_cloned_decoys(graph, 6, 0, perturb=0.0)
    for decoy in decoys:
        nd = set(augmented.neighbors(decoy))
        assert any(nd == set(graph.neighbors(v)) for v in graph.nodes())
