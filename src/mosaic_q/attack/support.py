from __future__ import annotations

from typing import Any

from mosaic_q.embedding.embed import Edge, EmbeddedIsing, canonical_edge, target_graph

def refuted_chain_edges(ei: EmbeddedIsing, target: Any = None) -> set[Edge]:

    target = target_graph(ei.hardware, ei.m) if target is None else target
    used = ei.qubits()
    present = set(ei.J)
    refuted: set[Edge] = set()
    for a, b in ei.J:
        common = (set(target.neighbors(a)) & set(target.neighbors(b))) & used
        for p in common:
            if (canonical_edge((a, p)) in present) != (canonical_edge((b, p)) in present):
                refuted.add(canonical_edge((a, b)))
                break
    return refuted

def support_evidence(ei: EmbeddedIsing, target: Any = None) -> dict[str, Any]:

    refuted = refuted_chain_edges(ei, target)
    return {
        "n_edges": len(ei.J),
        "n_refuted": len(refuted),
        "refuted_fraction": len(refuted) / len(ei.J) if ei.J else 0.0,
        "refuted": refuted,
    }
