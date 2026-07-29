from __future__ import annotations

from collections import Counter

from mosaic_q.attack.chains import contract
from mosaic_q.attack.coefficients import deaggregate
from mosaic_q.embedding.embed import (
    Edge,
    EmbeddedIsing,
    GroundTruthEmbedding,
    canonical_edge,
)

def match_chains(chains: list[frozenset[int]], gt: GroundTruthEmbedding) -> dict[int, int]:

    phys_to_logical = gt.qubit_to_logical()
    candidates: list[tuple[int, int, int]] = []
    for i, chain in enumerate(chains):
        votes = Counter(phys_to_logical[q] for q in chain if q in phys_to_logical)
        candidates.extend((overlap, i, variable) for variable, overlap in votes.items())
    candidates.sort(reverse=True)  # largest overlap wins the claim; deterministic ties

    matched: dict[int, int] = {}
    claimed: set[int] = set()
    for _overlap, i, variable in candidates:
        if i in matched or variable in claimed:
            continue
        matched[i] = variable
        claimed.add(variable)
    for i in range(len(chains)):
        matched.setdefault(i, -(i + 1))
    return matched

def chain_accuracy(chains: list[frozenset[int]], gt: GroundTruthEmbedding) -> float:

    true_chains = {frozenset(chain) for chain in gt.embedding.values()}
    if not true_chains:
        return 0.0
    return len(true_chains & set(chains)) / len(true_chains)

def recovered_logical_edges(
    ei: EmbeddedIsing, chains: list[frozenset[int]], gt: GroundTruthEmbedding
) -> set[Edge]:

    matched = match_chains(chains, gt)
    edges: set[Edge] = set()
    for ia, ib in contract(ei, chains):
        la, lb = matched[ia], matched[ib]
        if la == lb:
            continue
        edges.add(canonical_edge((la, lb)))
    return edges

def coefficient_error(
    ei: EmbeddedIsing, chains: list[frozenset[int]], gt: GroundTruthEmbedding
) -> dict[str, float]:

    matched = match_chains(chains, gt)
    _, recovered_J = deaggregate(ei, chains)
    errors: list[float] = []
    hit: set[Edge] = set()
    for (ia, ib), weight in recovered_J.items():
        la, lb = matched[ia], matched[ib]
        if la == lb:
            continue
        key = canonical_edge((la, lb))
        true_weight = gt.logical_J.get(key)
        if true_weight is None:
            continue
        hit.add(key)
        errors.append(abs(abs(weight) - abs(true_weight)) / max(abs(true_weight), 1e-12))
    coverage = len(hit) / len(gt.logical_J) if gt.logical_J else 0.0
    if not errors:
        return {"median_rel_err": 1.0, "mean_rel_err": 1.0, "coverage": coverage}
    errors.sort()
    return {
        "median_rel_err": errors[len(errors) // 2],
        "mean_rel_err": sum(errors) / len(errors),
        "coverage": coverage,
    }

def edge_prf(recovered: set[Edge], truth: set[Edge]) -> tuple[float, float, float]:

    true_positives = len(recovered & truth)
    precision = true_positives / len(recovered) if recovered else 0.0
    recall = true_positives / len(truth) if truth else 0.0
    if precision + recall == 0.0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)
