from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import dimod

@dataclass(frozen=True)
class QuadratizationKey:

    poly: dict[frozenset[int], float]
    ancillas: dict[Any, tuple[Any, Any]]  # ancilla -> the pair it replaces
    strength: float

def random_hubo(
    n: int = 12,
    n_terms: int = 8,
    order: int = 3,
    seed: int = 0,
    low: float = 0.5,
    high: float = 2.0,
) -> dict[tuple[int, ...], float]:

    rng = random.Random(f"hubo:{seed}")
    terms: dict[tuple[int, ...], float] = {}
    guard = 0
    while len(terms) < n_terms and guard < 100 * n_terms:
        guard += 1
        term = tuple(sorted(rng.sample(range(n), order)))
        if term in terms:
            continue
        terms[term] = rng.uniform(low, high) * rng.choice((-1.0, 1.0))
    return terms

def quadratize(
    poly: dict[tuple[int, ...], float], strength: float = 5.0
) -> tuple[dimod.BinaryQuadraticModel, QuadratizationKey]:

    terms: Any = {tuple(t): float(w) for t, w in poly.items()}
    bqm = dimod.higherorder.utils.make_quadratic(terms, strength=strength, vartype=dimod.BINARY)
    ancillas: dict[Any, tuple[Any, Any]] = {}
    for v in bqm.variables:
        if isinstance(v, str) and "*" in v:
            a, b = v.split("*", 1)
            ancillas[v] = (_coerce(a), _coerce(b))
    return bqm, QuadratizationKey(
        poly={frozenset(t): w for t, w in poly.items()},
        ancillas=ancillas,
        strength=strength,
    )

def _coerce(token: str) -> Any:
    try:
        return int(token)
    except ValueError:
        return token
