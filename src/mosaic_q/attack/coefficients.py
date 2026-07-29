from __future__ import annotations

from mosaic_q.embedding.embed import Edge, EmbeddedIsing

def deaggregate(
    ei: EmbeddedIsing, chains: list[frozenset[int]]
) -> tuple[dict[int, float], dict[Edge, float]]:

    owner = {q: i for i, chain in enumerate(chains) for q in chain}
    logical_h: dict[int, float] = {}
    for q, bias in ei.h.items():
        i = owner.get(q)
        if i is not None:
            logical_h[i] = logical_h.get(i, 0.0) + bias
    logical_J: dict[Edge, float] = {}
    for (a, b), weight in ei.J.items():
        ia, ib = owner.get(a), owner.get(b)
        if ia is None or ib is None or ia == ib:
            continue  # chain-internal coupler carries no logical coupling
        key = (ia, ib) if ia < ib else (ib, ia)
        logical_J[key] = logical_J.get(key, 0.0) + weight
    return logical_h, logical_J
