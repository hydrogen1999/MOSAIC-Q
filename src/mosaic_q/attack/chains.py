from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import networkx as nx

from mosaic_q.embedding.embed import Edge, EmbeddedIsing

@dataclass(frozen=True)
class ChainInferConfig:

    method: str = "spike"  # "spike" (MOSAIC-Q) | "adaptive" | "naive" (baseline)
    naive_threshold: float = 1.5
    spike_decimals: int = 6
    max_chain_fraction: float = 0.5

def spike_edges(
    ei: EmbeddedIsing, decimals: int = 6, max_chain_fraction: float = 0.5
) -> list[Edge]:

    magnitudes = {edge: round(abs(w), decimals) for edge, w in ei.J.items()}
    counts = Counter(magnitudes.values())
    repeated = [value for value, count in counts.items() if count >= 2]
    if not repeated:
        return []
    chain_value = max(repeated)
    selected = [edge for edge, value in magnitudes.items() if value == chain_value]

    probe = nx.Graph()
    probe.add_nodes_from(ei.qubits())
    probe.add_edges_from(selected)
    largest = max((len(c) for c in nx.connected_components(probe)), default=0)
    if largest > max_chain_fraction * max(len(ei.qubits()), 1):
        return []
    return selected

def two_means_threshold(values: list[float], iters: int = 100) -> float:

    if not values:
        return 0.0
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return hi + 1.0  # degenerate: one scale only -> nothing looks like a chain
    c_lo, c_hi = lo, hi
    for _ in range(iters):
        mid = (c_lo + c_hi) / 2.0
        left = [v for v in values if v <= mid]
        right = [v for v in values if v > mid]
        if not left or not right:
            break
        n_lo = sum(left) / len(left)
        n_hi = sum(right) / len(right)
        if abs(n_lo - c_lo) < 1e-12 and abs(n_hi - c_hi) < 1e-12:
            break
        c_lo, c_hi = n_lo, n_hi
    return (c_lo + c_hi) / 2.0

def infer_chains(ei: EmbeddedIsing, cfg: ChainInferConfig | None = None) -> list[frozenset[int]]:

    cfg = cfg or ChainInferConfig()
    if cfg.method == "naive":
        chain_edges = [e for e, w in ei.J.items() if w < -cfg.naive_threshold]
    elif cfg.method == "adaptive":
        threshold = two_means_threshold([abs(w) for w in ei.J.values()])
        chain_edges = [e for e, w in ei.J.items() if abs(w) > threshold]
    elif cfg.method == "spike":
        chain_edges = spike_edges(ei, cfg.spike_decimals, cfg.max_chain_fraction)
    else:
        raise KeyError(f"unknown method {cfg.method!r}; use 'spike', 'adaptive' or 'naive'")

    graph = nx.Graph()
    graph.add_nodes_from(ei.qubits())
    graph.add_edges_from(chain_edges)
    return [frozenset(component) for component in nx.connected_components(graph)]

def contract(ei: EmbeddedIsing, chains: list[frozenset[int]]) -> set[tuple[int, int]]:

    owner = {q: i for i, chain in enumerate(chains) for q in chain}
    edges: set[tuple[int, int]] = set()
    for a, b in ei.J:
        ia, ib = owner.get(a), owner.get(b)
        if ia is None or ib is None or ia == ib:
            continue
        edges.add((ia, ib) if ia < ib else (ib, ia))
    return edges
