"""Compilation and serialization; these client-side functions may use the key."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import dimod
import minorminer
import networkx as nx
import numpy as np
from dwave.embedding import embed_bqm
from dwave.embedding.chain_strength import uniform_torque_compensation
from mosaic_q.embedding.embed import EmbeddedIsing, GroundTruthEmbedding, canonical_edge


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(value, indent=2, allow_nan=False))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    # Persist both the contents and rename before a paid job may be submitted.
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def serialize_bqm(bqm):
    b = bqm.change_vartype(dimod.SPIN, inplace=False)
    return {
        "h": [[int(v), float(w)] for v, w in sorted(b.linear.items())],
        "J": [[int(u), int(v), float(w)] for (u, v), w in sorted(b.quadratic.items())],
        "offset": float(b.offset),
        "vartype": "SPIN",
    }


def deserialize_bqm(data):
    if data["vartype"] != "SPIN":
        raise ValueError("Expected a SPIN objective")
    return dimod.BinaryQuadraticModel(
        dict(data["h"]), {(u, v): w for u, v, w in data["J"]}, data["offset"], dimod.SPIN
    )


def validate_embedding(logical, target, embedding):
    if set(embedding) != set(logical.variables):
        raise ValueError("Incomplete embedding")
    owner = {}
    for v, qs in embedding.items():
        if not qs or not set(qs) <= set(target):
            raise ValueError("Invalid chain nodes")
        if not nx.is_connected(target.subgraph(qs)):
            raise ValueError("Disconnected chain")
        for q in qs:
            if q in owner:
                raise ValueError("Overlapping chains")
            owner[q] = v
    implemented = {
        frozenset((owner[u], owner[v]))
        for u, v in target.edges
        if u in owner and v in owner and owner[u] != owner[v]
    }
    if any(frozenset((u, v)) not in implemented for u, v in logical.quadratic):
        raise ValueError("Unimplemented logical edge")


def compile_on_graph(logical, target, seed, config, hardware, m, chain_strength=None):
    source = nx.Graph()
    source.add_nodes_from(logical.variables)
    source.add_edges_from(logical.quadratic)
    embedding = minorminer.find_embedding(source, target, random_seed=seed, threads=1, **config)
    used = {q for qs in embedding.values() for q in qs}
    for v in source:
        if v not in embedding and source.degree(v) == 0:
            available = sorted(set(target) - used)
            if not available:
                raise RuntimeError("No hardware node for isolated variable")
            embedding[v] = [available[0]]
            used.add(available[0])
    validate_embedding(logical, target, embedding)
    if chain_strength is None:
        chain_strength = float(uniform_torque_compensation(logical))
        if not np.isfinite(chain_strength) or chain_strength <= 0:
            chain_strength = 1.0
    physical = embed_bqm(
        logical, embedding, {q: set(target[q]) for q in target}, chain_strength=chain_strength
    )
    ei = EmbeddedIsing(
        {int(q): float(w) for q, w in physical.linear.items()},
        {canonical_edge(e): float(w) for e, w in physical.quadratic.items()},
        hardware,
        m,
    )
    gt = GroundTruthEmbedding(
        {int(v): list(map(int, qs)) for v, qs in embedding.items()},
        {int(v): float(w) for v, w in logical.linear.items()},
        {canonical_edge(e): float(w) for e, w in logical.quadratic.items()},
        chain_strength,
    )
    return ei, gt


def defend(ei, gt, target, kind, strength, seed):
    rng = np.random.default_rng(seed)
    owner = gt.qubit_to_logical()
    J = dict(ei.J)
    within = [e for e in J if owner[e[0]] == owner[e[1]]]
    scale = float(np.median([abs(J[e]) for e in within])) if within else 1.0
    if kind == "D1_noise":
        for e in sorted(J):
            J[e] += float(rng.uniform(-strength, strength)) * scale
    elif kind == "Dtopo_decoy_phys":
        available = sorted(
            canonical_edge(e)
            for e in target.edges
            if canonical_edge(e) not in J
            and e[0] in owner
            and e[1] in owner
            and owner[e[0]] != owner[e[1]]
        )
        count = min(int(strength * len(within)), len(available)) if within else 0
        for i in rng.choice(len(available), size=count, replace=False) if count else []:
            J[available[i]] = -scale
    elif kind != "none":
        raise ValueError(kind)
    return replace(ei, J=J), len(set(J) - set(ei.J))


def observation(ei, case_id, app):
    return {
        "case_id": case_id,
        "app": app,
        "h": [[q, w] for q, w in sorted(ei.h.items())],
        "J": [[u, v, w] for (u, v), w in sorted(ei.J.items())],
        "hardware": ei.hardware,
        "m": ei.m,
    }
