from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dwave_networkx as dnx
import minorminer
import networkx as nx
from dwave import embedding as dwave_embedding
from dwave.embedding.chain_strength import uniform_torque_compensation

Edge = tuple[int, int]

_TOPOLOGIES = {
    "pegasus": dnx.pegasus_graph,
    "zephyr": dnx.zephyr_graph,
    "chimera": dnx.chimera_graph,
}

_CHIP_CACHE: dict[str, Any] = {}

def chip_graph(name: str = "advantage_system4") -> Any:

    if name in _CHIP_CACHE:
        return _CHIP_CACHE[name]
    path = Path(__file__).resolve().parents[1] / "data" / f"{name}_defects.json"
    if not path.exists():
        raise KeyError(f"no cached chip {name!r} at {path}")
    spec = json.loads(path.read_text())
    graph = _TOPOLOGIES[spec["topology"]](spec["shape"])
    graph.remove_nodes_from(spec["dead_qubits"])
    graph.remove_edges_from([tuple(e) for e in spec["dead_couplers"]])
    if graph.number_of_nodes() != spec["working_qubits"]:
        raise RuntimeError(
            f"reconstructed {name} has {graph.number_of_nodes()} qubits, "
            f"expected {spec['working_qubits']}"
        )
    _CHIP_CACHE[name] = graph
    return graph

def target_graph(hardware: str, m: int) -> Any:

    if hardware.startswith("advantage"):
        return chip_graph(hardware)
    if hardware not in _TOPOLOGIES:
        raise KeyError(f"unknown hardware {hardware!r}; known: {sorted(_TOPOLOGIES)}")
    return _TOPOLOGIES[hardware](m)

def canonical_edge(pair: Any) -> Edge:

    a, b = int(pair[0]), int(pair[1])
    return (a, b) if a <= b else (b, a)

@dataclass(frozen=True)
class EmbeddedIsing:

    h: dict[int, float]
    J: dict[Edge, float]
    hardware: str
    m: int

    def qubits(self) -> set[int]:

        return set(self.h) | {q for edge in self.J for q in edge}

@dataclass(frozen=True)
class GroundTruthEmbedding:

    embedding: dict[int, list[int]]
    logical_h: dict[int, float]
    logical_J: dict[Edge, float]
    chain_strength: float

    def qubit_to_logical(self) -> dict[int, int]:

        return {q: lv for lv, chain in self.embedding.items() for q in chain}

def embed_problem(
    logical_bqm: Any,
    hardware: str = "pegasus",
    m: int = 3,
    chain_strength: float | None = None,
    seed: int = 0,
) -> tuple[EmbeddedIsing, GroundTruthEmbedding]:

    if chain_strength is None:
        chain_strength = float(uniform_torque_compensation(logical_bqm))
    target = target_graph(hardware, m)
    # The source must be a GRAPH, not an edge list: a variable that carries a bias but no
    # coupling (e.g. one whose every neighbour was trimmed away) appears in no edge, so an
    # edge-list source silently drops it and embed_bqm then raises MissingChainError. Such
    # variables are legitimate and still need a chain.
    source = nx.Graph()
    source.add_nodes_from(logical_bqm.variables)
    source.add_edges_from(logical_bqm.quadratic)
    emb = minorminer.find_embedding(source, target, random_seed=seed)
    if not emb:
        raise RuntimeError(f"minorminer found no embedding on {hardware}(m={m}); try larger m")
    missing = set(logical_bqm.variables) - set(emb)
    if missing:
        raise RuntimeError(
            f"embedding covers {len(emb)}/{len(logical_bqm.variables)} variables on "
            f"{hardware}(m={m}); missing {sorted(missing)}"
        )
    target_adj = {n: set(target.neighbors(n)) for n in target.nodes()}
    physical = dwave_embedding.embed_bqm(
        logical_bqm, emb, target_adj, chain_strength=chain_strength
    )
    ei = EmbeddedIsing(
        h={int(k): float(v) for k, v in physical.linear.items()},
        J={canonical_edge(k): float(v) for k, v in physical.quadratic.items()},
        hardware=hardware,
        m=m,
    )
    gt = GroundTruthEmbedding(
        embedding={int(k): [int(q) for q in v] for k, v in emb.items()},
        logical_h={int(k): float(v) for k, v in logical_bqm.linear.items()},
        logical_J={canonical_edge(k): float(v) for k, v in logical_bqm.quadratic.items()},
        chain_strength=chain_strength,
    )
    return ei, gt

def embed_with(
    logical_bqm: Any,
    embedding: dict[int, list[int]],
    hardware: str = "pegasus",
    m: int = 3,
    chain_strength: float | None = None,
) -> tuple[EmbeddedIsing, GroundTruthEmbedding]:

    if chain_strength is None:
        chain_strength = float(uniform_torque_compensation(logical_bqm))
    missing = set(logical_bqm.variables) - set(embedding)
    if missing:
        raise RuntimeError(f"template embedding does not cover variables {sorted(missing)}")
    target = target_graph(hardware, m)
    target_adj = {n: set(target.neighbors(n)) for n in target.nodes()}
    physical = dwave_embedding.embed_bqm(
        logical_bqm, embedding, target_adj, chain_strength=chain_strength
    )
    ei = EmbeddedIsing(
        h={int(k): float(v) for k, v in physical.linear.items()},
        J={canonical_edge(k): float(v) for k, v in physical.quadratic.items()},
        hardware=hardware,
        m=m,
    )
    gt = GroundTruthEmbedding(
        embedding={int(k): [int(q) for q in v] for k, v in embedding.items()},
        logical_h={int(k): float(v) for k, v in logical_bqm.linear.items()},
        logical_J={canonical_edge(k): float(v) for k, v in logical_bqm.quadratic.items()},
        chain_strength=chain_strength,
    )
    return ei, gt

def contract_with_key(
    ei: EmbeddedIsing, gt: GroundTruthEmbedding
) -> tuple[dict[int, float], dict[Edge, float]]:

    phys_to_logical = gt.qubit_to_logical()
    logical_h: dict[int, float] = {}
    for q, bias in ei.h.items():
        lv = phys_to_logical.get(q)
        if lv is not None:
            logical_h[lv] = logical_h.get(lv, 0.0) + bias
    logical_J: dict[Edge, float] = {}
    for (a, b), weight in ei.J.items():
        la, lb = phys_to_logical.get(a), phys_to_logical.get(b)
        if la is None or lb is None or la == lb:
            continue  # decoy qubit (unmapped) or chain-internal coupler
        key = canonical_edge((la, lb))
        logical_J[key] = logical_J.get(key, 0.0) + weight
    return logical_h, logical_J
