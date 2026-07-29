from __future__ import annotations

import random
from collections import defaultdict

from chisel.embedding.embed import Edge, EmbeddedIsing

SOLVER_RANGES: dict[str, dict[str, tuple[float, float] | None]] = {
    "advantage": {
        "h_range": (-4.0, 4.0),
        "extended_j_range": (-2.0, 1.0),
        "per_qubit_coupling_range": (-18.0, 15.0),
        "per_group_coupling_range": None,
    },
    "advantage2": {
        "h_range": (-6.0, 6.0),
        "extended_j_range": (-2.0, 1.0),
        "per_qubit_coupling_range": None,
        "per_group_coupling_range": (-13.0, 10.0),
    },
}

def generation(hardware: str) -> str:

    name = hardware.lower()
    if name.startswith("advantage2") or name.startswith("zephyr"):
        return "advantage2"
    return "advantage"

def ranges_for(hardware: str) -> dict[str, tuple[float, float] | None]:
    return SOLVER_RANGES[generation(hardware)]

H_RANGE = (-4.0, 4.0)
J_RANGE = (-1.0, 1.0)

EXTENDED_J_RANGE = (-2.0, 1.0)

PER_QUBIT_COUPLING_RANGE = (-18.0, 15.0)
PER_GROUP_COUPLING_RANGE = (-13.0, 10.0)

def scale_factor(
    ei: EmbeddedIsing,
    h_range: tuple[float, float] | None = None,
    j_range: tuple[float, float] | None = None,
    per_qubit_coupling_range: tuple[float, float] | None = None,
    _explicit: bool = False,
) -> float:

    spec = ranges_for(ei.hardware)
    if h_range is None:
        h_range = spec["h_range"] or H_RANGE
    if j_range is None:
        j_range = spec["extended_j_range"] or EXTENDED_J_RANGE
    if per_qubit_coupling_range is None and not _explicit:
        per_qubit_coupling_range = (
            spec["per_qubit_coupling_range"] or spec["per_group_coupling_range"]
        )

    terms = [0.0]
    h_vals = list(ei.h.values())
    if h_vals:
        terms.append(max(h_vals) / h_range[1])
        terms.append(min(h_vals) / h_range[0])
    j_vals = list(ei.J.values())
    if j_vals:
        terms.append(max(j_vals) / j_range[1])
        terms.append(min(j_vals) / j_range[0])
    if per_qubit_coupling_range is not None and ei.J:
        total: dict[int, float] = defaultdict(float)
        for (a, b), w in ei.J.items():
            total[a] += w
            total[b] += w
        terms.append(max(total.values()) / per_qubit_coupling_range[1])
        terms.append(min(total.values()) / per_qubit_coupling_range[0])
    factor = max(terms)
    return factor if factor > 0 else 1.0

def apply_scaling(ei: EmbeddedIsing, alpha: float) -> EmbeddedIsing:

    return EmbeddedIsing(
        h={q: v / alpha for q, v in ei.h.items()},
        J={e: v / alpha for e, v in ei.J.items()},
        hardware=ei.hardware,
        m=ei.m,
    )

def inject_ice(ei: EmbeddedIsing, ice_sigma: float, seed: int = 0) -> EmbeddedIsing:

    rng = random.Random(seed)
    new_h = {q: v + rng.gauss(0.0, ice_sigma) for q, v in ei.h.items()}
    new_J: dict[Edge, float] = {e: v + rng.gauss(0.0, ice_sigma) for e, v in ei.J.items()}
    return EmbeddedIsing(h=new_h, J=new_J, hardware=ei.hardware, m=ei.m)

def problem_coupler_rms(ei: EmbeddedIsing, chain_edges: set[Edge]) -> float:

    values = [w for e, w in ei.J.items() if e not in chain_edges]
    if not values:
        return 0.0
    return float((sum(w * w for w in values) / len(values)) ** 0.5)
