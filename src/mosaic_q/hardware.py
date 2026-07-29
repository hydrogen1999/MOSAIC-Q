from __future__ import annotations

import random
from collections import defaultdict

from mosaic_q.embedding.embed import Edge, EmbeddedIsing

# Read from the live solvers, not from docs: the published tables describe a FAMILY, and the
# generations differ. Advantage (Pegasus) and Advantage2 (Zephyr) do NOT share h_range.
#
#   solver              h_range      extended_j_range  per_qubit        per_group
#   Advantage_system4   [-4, 4]      [-2, 1]           [-18, 15]        absent
#   Advantage_system6   [-4, 4]      [-2, 1]           [-18, 15]        absent
#   Advantage2_system1  [-6, 6]      [-2, 1]           absent           [-13, 10]
#
# Treating h_range as a global (-4, 4) silently mis-scaled every Zephyr result: alpha divides
# by max(h)/h_range[1], so a Zephyr problem was charged against 4 where the hardware allows 6.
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

# Defaults remain the Advantage/Pegasus values, since that is the deployed chip we model.
H_RANGE = (-4.0, 4.0)
J_RANGE = (-1.0, 1.0)
# auto_scale fills the EXTENDED J range, which is ASYMMETRIC: a ferromagnetic coupler gets
# twice the headroom of an antiferromagnetic one. Chain couplers are ferromagnetic, so the
# hardware charges them half of what a symmetric model assumes -- and a gauge that flips a
# coupler's sign therefore CHANGES alpha, which a symmetric model reports as free.
EXTENDED_J_RANGE = (-2.0, 1.0)
# Aggregate limit on the total coupling incident to one qubit. dimod's normalize has no such
# concept, so a dimod-derived model cannot see the real cost of strong chains: an interior
# chain qubit carries two chain couplers plus its problem couplers against this bound.
PER_QUBIT_COUPLING_RANGE = (-18.0, 15.0)  # Advantage / Pegasus
PER_GROUP_COUPLING_RANGE = (-13.0, 10.0)  # Advantage2 / Zephyr

def scale_factor(
    ei: EmbeddedIsing,
    h_range: tuple[float, float] | None = None,
    j_range: tuple[float, float] | None = None,
    per_qubit_coupling_range: tuple[float, float] | None = None,
    _explicit: bool = False,
) -> float:

    # Ranges follow the SOLVER GENERATION unless the caller overrides them: Zephyr's h_range is
    # [-6, 6], not Pegasus's [-4, 4], and only one of per_qubit/per_group exists per generation.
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
