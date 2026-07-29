from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import networkx as nx

def _complete(seed: int, n: int = 12) -> nx.Graph:

    return nx.complete_graph(n)

def _erdos_renyi(seed: int, n: int = 12, p: float = 0.3) -> nx.Graph:
    return nx.gnp_random_graph(n, p, seed=seed)

def _geometric(seed: int, n: int = 12, radius: float = 0.45) -> nx.Graph:
    return nx.random_geometric_graph(n, radius, seed=seed)

def _sbm(
    seed: int, n: int = 12, blocks: int = 2, p_in: float = 0.6, p_out: float = 0.05
) -> nx.Graph:

    sizes = [n // blocks] * blocks
    sizes[0] += n - sum(sizes)  # absorb the remainder into the first block
    probs = [[p_in if i == j else p_out for j in range(blocks)] for i in range(blocks)]
    return nx.stochastic_block_model(sizes, probs, seed=seed)

def _real_subgraph(seed: int, n: int = 20, source: str = "lesmis") -> nx.Graph:

    base = nx.convert_node_labels_to_integers(nx.Graph(_REAL[source]()))
    rng = random.Random(f"subgraph:{source}:{seed}")
    if base.number_of_nodes() <= n:
        return base
    start = rng.choice(list(base.nodes()))
    chosen = {start}
    frontier = list(base.neighbors(start))
    while len(chosen) < n and frontier:
        rng.shuffle(frontier)
        node = frontier.pop()
        if node in chosen:
            continue
        chosen.add(node)
        frontier.extend(u for u in base.neighbors(node) if u not in chosen)
    if len(chosen) < n:  # snowball stalled inside a small component; top up at random
        rest = [v for v in base.nodes() if v not in chosen]
        chosen.update(rng.sample(rest, min(n - len(chosen), len(rest))))
    sub = base.subgraph(chosen).copy()
    largest = max(nx.connected_components(sub), key=len)
    return nx.Graph(sub.subgraph(largest))

_SYNTH: dict[str, Callable[..., Any]] = {
    "complete": _complete,
    "er": _erdos_renyi,
    "geometric": _geometric,
    "sbm": _sbm,
    "lesmis_sub": lambda seed, n=20: _real_subgraph(seed, n, "lesmis"),
    "karate_sub": lambda seed, n=20: _real_subgraph(seed, n, "karate"),
}
_REAL: dict[str, Callable[[], Any]] = {
    "karate": nx.karate_club_graph,
    "florentine": nx.florentine_families_graph,
    "lesmis": nx.les_miserables_graph,
}

def list_graphs() -> list[str]:

    return sorted([*_SYNTH, *_REAL])

def load_graph(name: str, seed: int = 0, **params: Any) -> nx.Graph:

    if name in _SYNTH:
        graph = _SYNTH[name](seed=seed, **params)
    elif name in _REAL:
        graph = _REAL[name]()
    else:
        raise KeyError(f"unknown graph {name!r}; known: {list_graphs()}")
    graph = nx.convert_node_labels_to_integers(nx.Graph(graph))
    graph.remove_edges_from(nx.selfloop_edges(graph))
    return graph
