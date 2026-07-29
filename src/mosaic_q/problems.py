from __future__ import annotations

import math
import random

import dimod
import networkx as nx

Edge = tuple[int, int]
WEIGHTS = ("unit", "uniform", "logunif")

def maxcut_ising(
    graph: nx.Graph,
    weights: str = "unit",
    seed: int = 0,
    low: float = 0.1,
    high: float = 2.0,
) -> dimod.BinaryQuadraticModel:

    if weights not in WEIGHTS:
        raise KeyError(f"unknown weights {weights!r}; use one of {WEIGHTS}")
    rng = random.Random(seed)

    def draw() -> float:
        if weights == "unit":
            return 1.0
        if weights == "uniform":
            return rng.uniform(low, high)
        return low * math.exp(rng.uniform(0.0, math.log(high / low)))

    quadratic = {(int(u), int(v)): draw() for u, v in graph.edges()}
    return dimod.BinaryQuadraticModel({}, quadratic, 0.0, dimod.SPIN)

def mis_ising(graph: nx.Graph, penalty: float = 2.0) -> dimod.BinaryQuadraticModel:

    binary = dimod.BinaryQuadraticModel(
        {int(i): -1.0 for i in graph.nodes()},
        {(int(u), int(v)): penalty for u, v in graph.edges()},
        0.0,
        dimod.BINARY,
    )
    return binary.change_vartype(dimod.SPIN, inplace=False)

def ising_energy(h: dict[int, float], J: dict[Edge, float], spins: dict[int, int]) -> float:

    energy = sum(bias * spins[q] for q, bias in h.items())
    energy += sum(w * spins[a] * spins[b] for (a, b), w in J.items())
    return float(energy)
