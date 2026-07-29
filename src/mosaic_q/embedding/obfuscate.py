from __future__ import annotations

import random

import minorminer
import networkx as nx
from dwave import embedding as dwave_embedding
from dwave.embedding.chain_strength import uniform_torque_compensation

from mosaic_q.embedding.embed import (
    Edge,
    EmbeddedIsing,
    GroundTruthEmbedding,
    canonical_edge,
    target_graph,
)
from mosaic_q.problems import maxcut_ising

def _stream(name: str, seed: int) -> random.Random:

    return random.Random(f"{name}:{seed}")

def randomize_chain_strength(
    ei: EmbeddedIsing,
    gt: GroundTruthEmbedding,
    sigma: float,
    seed: int = 0,
    upward_only: bool = True,
) -> EmbeddedIsing:

    rng = _stream("chain_jitter", seed)
    phys_to_logical = gt.qubit_to_logical()
    new_J: dict[Edge, float] = {}
    for edge, weight in ei.J.items():
        la, lb = phys_to_logical.get(edge[0]), phys_to_logical.get(edge[1])
        is_chain = la is not None and la == lb
        if not is_chain:
            new_J[edge] = weight
            continue
        factor = 1.0 + (rng.uniform(0.0, sigma) if upward_only else rng.uniform(-sigma, sigma))
        new_J[edge] = weight * factor
    return EmbeddedIsing(h=dict(ei.h), J=new_J, hardware=ei.hardware, m=ei.m)

def physical_gauge(
    ei: EmbeddedIsing, seed: int = 0, fraction: float = 0.5
) -> tuple[EmbeddedIsing, frozenset[int]]:

    rng = _stream("gauge", seed)
    flipped = frozenset(q for q in sorted(ei.qubits()) if rng.random() < fraction)
    new_h = {q: (-b if q in flipped else b) for q, b in ei.h.items()}
    new_J: dict[Edge, float] = {}
    for (a, b), weight in ei.J.items():
        new_J[(a, b)] = -weight if (a in flipped) ^ (b in flipped) else weight
    return EmbeddedIsing(h=new_h, J=new_J, hardware=ei.hardware, m=ei.m), flipped

def add_decoys(
    ei: EmbeddedIsing,
    n_decoy_nodes: int = 4,
    chain_strength: float | None = None,
    seed: int = 0,
    weights: str = "logunif",
) -> EmbeddedIsing:

    target = target_graph(ei.hardware, ei.m)
    used = ei.qubits()
    free_sub = target.subgraph([q for q in target.nodes() if q not in used])
    decoy_bqm = maxcut_ising(nx.complete_graph(n_decoy_nodes), weights=weights, seed=seed)
    if chain_strength is None:
        chain_strength = float(uniform_torque_compensation(decoy_bqm))
    emb = minorminer.find_embedding(
        list(decoy_bqm.quadratic), list(free_sub.edges()), random_seed=seed
    )
    if not emb:
        return ei  # no room for a decoy on the free qubits
    adj = {n: set(free_sub.neighbors(n)) for n in free_sub.nodes()}
    decoy_phys = dwave_embedding.embed_bqm(decoy_bqm, emb, adj, chain_strength=chain_strength)
    new_h = dict(ei.h)
    new_h.update({int(k): float(v) for k, v in decoy_phys.linear.items()})
    new_J = dict(ei.J)
    new_J.update({canonical_edge(k): float(v) for k, v in decoy_phys.quadratic.items()})
    return EmbeddedIsing(h=new_h, J=new_J, hardware=ei.hardware, m=ei.m)
