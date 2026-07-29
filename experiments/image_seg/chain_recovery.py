from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx

from mosaic_q.attack.structure import support_components
from mosaic_q.attack.support import refuted_chain_edges

def detect_chain_value(ei) -> float:

    absw = [round(abs(float(w)), 6) for w in ei.J.values()]
    repeated = [v for v, c in Counter(absw).items() if c > 1]
    return max(repeated) if repeated else max(absw, default=0.0)

def refine_structure_aware(ei, target: Any = None) -> list[frozenset[int]]:

    refuted = refuted_chain_edges(ei, target)
    components = support_components(ei, target, refuted)
    chain_val = detect_chain_value(ei)
    tol = 1e-6 * (1.0 + chain_val)
    chain_graph = nx.Graph()
    chain_graph.add_nodes_from(ei.qubits())
    chain_graph.add_edges_from(
        e for e, w in ei.J.items() if abs(abs(float(w)) - chain_val) <= tol
    )
    refined: list[frozenset[int]] = []
    for component in components:
        sub = chain_graph.subgraph(component)
        refined.extend(frozenset(cc) for cc in nx.connected_components(sub))
    return refined
