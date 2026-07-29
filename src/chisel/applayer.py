from __future__ import annotations

import itertools
import random
from typing import Any

import networkx as nx

def _stream(name: str, seed: int) -> random.Random:

    return random.Random(f"{name}:{seed}")

def topology_trim(
    bqm: Any, o: int, seed: int = 0
) -> tuple[list[int], list[Any], list[dict[int, int]]]:

    rng = _stream("trim", seed)
    variables = sorted(bqm.variables)
    trimmed = sorted(rng.sample(variables, min(o, len(variables))))
    subproblems: list[Any] = []
    assignments: list[dict[int, int]] = []
    for bits in itertools.product((-1, 1), repeat=len(trimmed)):
        sub = bqm.copy()
        for variable, value in zip(trimmed, bits, strict=True):
            sub.fix_variable(variable, value)
        subproblems.append(sub)
        assignments.append(dict(zip(trimmed, bits, strict=True)))
    return trimmed, subproblems, assignments

def value_guard(bqm: Any, seed: int = 0) -> tuple[Any, float]:

    rng = _stream("value_guard", seed)
    tau = 10.0 ** rng.uniform(-2.0, 2.0)
    scaled = bqm.copy()
    scaled.scale(tau)
    return scaled, tau

def add_logical_decoys(
    graph: nx.Graph, n_decoy: int, seed: int = 0, p_decoy: float = 0.3
) -> tuple[nx.Graph, set[int]]:

    augmented = nx.Graph(graph)
    start = max(augmented.nodes(), default=-1) + 1
    decoys = set(range(start, start + n_decoy))
    augmented.add_nodes_from(decoys)
    rng = _stream("decoy_naive", seed)
    targets = list(augmented.nodes())
    for decoy in decoys:
        for other in targets:
            if other != decoy and rng.random() < p_decoy:
                augmented.add_edge(decoy, other)
    return augmented, decoys

def add_degree_matched_decoys(
    graph: nx.Graph, n_decoy: int, seed: int = 0
) -> tuple[nx.Graph, set[int]]:

    augmented = nx.Graph(graph)
    real_degrees = [d for _, d in graph.degree()]
    start = max(augmented.nodes(), default=-1) + 1
    decoys = set(range(start, start + n_decoy))
    augmented.add_nodes_from(decoys)
    rng = _stream("decoy_degree", seed)
    candidates = list(graph.nodes())
    for decoy in decoys:
        target_degree = rng.choice(real_degrees) if real_degrees else 1
        for other in rng.sample(candidates, min(target_degree, len(candidates))):
            augmented.add_edge(decoy, other)
    return augmented, decoys

def add_model_matched_decoys(
    graph: nx.Graph, n_decoy: int, seed: int = 0, radius: float = 0.45
) -> tuple[nx.Graph, set[int]]:

    if not all("pos" in graph.nodes[v] for v in graph.nodes()):
        raise ValueError("model-matched decoys need the host's latent positions ('pos')")
    augmented = nx.Graph(graph)
    start = max(augmented.nodes(), default=-1) + 1
    decoys = set(range(start, start + n_decoy))
    rng = _stream("decoy_model", seed)
    for decoy in decoys:
        pos = (rng.random(), rng.random())
        augmented.add_node(decoy, pos=pos)
        for other in list(augmented.nodes()):
            if other == decoy:
                continue
            other_pos = augmented.nodes[other]["pos"]
            dist = sum((a - b) ** 2 for a, b in zip(pos, other_pos, strict=True)) ** 0.5
            if dist < radius:
                augmented.add_edge(decoy, other)
    return augmented, decoys

def add_cloned_decoys(
    graph: nx.Graph, n_decoy: int, seed: int = 0, perturb: float = 0.0
) -> tuple[nx.Graph, set[int]]:

    augmented = nx.Graph(graph)
    start = max(augmented.nodes(), default=-1) + 1
    decoys = set(range(start, start + n_decoy))
    rng = _stream("decoy_clone", seed)
    sources = list(graph.nodes())
    for decoy in decoys:
        source = rng.choice(sources)
        neighbours = list(graph.neighbors(source))
        keep = [v for v in neighbours if rng.random() >= perturb]
        pool = [v for v in sources if v != source and v not in keep]
        rewired = rng.sample(pool, min(len(neighbours) - len(keep), len(pool)))
        augmented.add_node(decoy)
        for other in keep + rewired:
            augmented.add_edge(decoy, other)
    return augmented, decoys
