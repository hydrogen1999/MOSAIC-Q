from __future__ import annotations

from collections import Counter
from typing import Any

import dimod

def infer_penalty(bqm: dimod.BinaryQuadraticModel, decimals: int = 6) -> float | None:

    if not bqm.quadratic:
        return None
    counts = Counter(round(float(v), decimals) for v in bqm.quadratic.values())
    negatives = {v: c for v, c in counts.items() if v < 0 and c >= 2}
    if not negatives:
        return None
    most = max(negatives.items(), key=lambda kv: (kv[1], -abs(kv[0])))
    return -most[0] / 2.0

def infer_ancillas(
    bqm: dimod.BinaryQuadraticModel, penalty: float | None = None, tol: float = 1e-6
) -> dict[Any, tuple[Any, Any]]:

    lam = infer_penalty(bqm) if penalty is None else penalty
    if lam is None or lam <= 0:
        return {}
    found: dict[Any, tuple[Any, Any]] = {}
    for v in bqm.variables:
        if abs(float(bqm.linear[v]) - 3.0 * lam) > tol * max(1.0, abs(3.0 * lam)):
            continue
        partners = [u for u, w in bqm.adj[v].items() if abs(float(w) + 2.0 * lam) <= tol * lam]
        if len(partners) != 2:
            continue
        a, b = partners
        joining = bqm.adj[a].get(b)
        if joining is None or abs(float(joining) - lam) > tol * lam:
            continue
        found[v] = (a, b)
    return found

def expand(ancillas: dict[Any, tuple[Any, Any]], variable: Any) -> frozenset[Any]:

    if variable not in ancillas:
        return frozenset((variable,))
    seen: set[Any] = set()

    def walk(v: Any) -> frozenset[Any]:
        if v not in ancillas or v in seen:
            return frozenset((v,))
        seen.add(v)
        a, b = ancillas[v]
        return walk(a) | walk(b)

    return walk(variable)

def dequadratize(
    bqm: dimod.BinaryQuadraticModel, ancillas: dict[Any, tuple[Any, Any]], penalty: float
) -> dict[frozenset[Any], float]:

    recovered: dict[frozenset[Any], float] = {}
    for (u, v), w in bqm.quadratic.items():
        u_anc, v_anc = u in ancillas, v in ancillas
        if u_anc and abs(float(w) + 2.0 * penalty) <= 1e-6 * penalty and v in ancillas[u]:
            continue  # motif edge, not objective
        if v_anc and abs(float(w) + 2.0 * penalty) <= 1e-6 * penalty and u in ancillas[v]:
            continue
        # a +lambda edge between an ancilla's two partners belongs to its motif, not the objective
        if not u_anc and not v_anc and any({u, v} == set(pair) for pair in ancillas.values()):
            continue
        term = expand(ancillas, u) | expand(ancillas, v)
        if len(term) < 2:
            continue
        recovered[term] = recovered.get(term, 0.0) + float(w)
    return recovered
