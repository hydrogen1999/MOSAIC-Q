from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import networkx as nx

from mosaic_q.attack.support import refuted_chain_edges
from mosaic_q.embedding.embed import Edge, EmbeddedIsing, canonical_edge, target_graph

def compatible_graph(
    ei: EmbeddedIsing, target: Any = None, refuted: set[Edge] | None = None
) -> nx.Graph:

    target = target_graph(ei.hardware, ei.m) if target is None else target
    if refuted is None:
        refuted = refuted_chain_edges(ei, target)
    graph = nx.Graph()
    graph.add_nodes_from(ei.qubits())
    for edge in ei.J:
        if edge not in refuted:
            graph.add_edge(*edge)
    return graph

def support_components(
    ei: EmbeddedIsing, target: Any = None, refuted: set[Edge] | None = None
) -> list[frozenset[int]]:

    return [
        frozenset(c) for c in nx.connected_components(compatible_graph(ei, target, refuted))
    ]

def h_group_chains(ei: EmbeddedIsing, decimals: int = 9) -> list[frozenset[int]]:

    buckets: dict[float, set[int]] = defaultdict(set)
    for qubit, bias in ei.h.items():
        buckets[round(abs(float(bias)), decimals)].add(qubit)
    chains: list[frozenset[int]] = []
    adjacency = nx.Graph()
    adjacency.add_nodes_from(ei.qubits())
    adjacency.add_edges_from(ei.J)
    for members in buckets.values():
        sub = adjacency.subgraph(members)
        chains.extend(frozenset(c) for c in nx.connected_components(sub))
    return chains

def repeated_atoms(ei: EmbeddedIsing, chain_edges: set[Any], decimals: int = 9) -> dict[str, Any]:

    problem = [round(abs(float(w)), decimals) for e, w in ei.J.items() if e not in chain_edges]
    counts = Counter(problem)
    repeated = {v: c for v, c in counts.items() if c > 1}
    return {
        "n_problem_couplers": len(problem),
        "n_distinct": len(counts),
        "n_repeated_values": len(repeated),
        "couplers_in_repeated_groups": sum(repeated.values()),
        "largest_repeat": max(repeated.values(), default=0),
    }

def refine_with_h(ei: EmbeddedIsing, target: Any = None) -> list[frozenset[int]]:

    # Hoist the refutation set OUT of the loop. It used to be recomputed once per edge —
    # O(E) calls of an O(E·d) routine, i.e. O(E²·d) — which made the whole attack look
    # quadratic in measurement while the analysis said linear. The measurement was right and
    # the implementation was wrong; the analysis was describing code that did not exist.
    refuted = refuted_chain_edges(ei, target)
    components = support_components(ei, target, refuted)
    by_h: dict[int, float] = {q: round(abs(float(b)), 9) for q, b in ei.h.items()}
    adjacency = nx.Graph()
    adjacency.add_nodes_from(ei.qubits())
    adjacency.add_edges_from(e for e in ei.J if canonical_edge(e) not in refuted)
    refined: list[frozenset[int]] = []
    for component in components:
        groups: dict[float, set[int]] = defaultdict(set)
        for q in component:
            groups[by_h.get(q, 0.0)].add(q)
        for members in groups.values():
            sub = adjacency.subgraph(members)
            refined.extend(frozenset(c) for c in nx.connected_components(sub))
    return refined
