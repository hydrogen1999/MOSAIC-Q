from __future__ import annotations

import numpy as np

from mosaic_q.metrics.partition import partition_scores

def _assemble(n_nodes: int, edges: np.ndarray, selected: np.ndarray,
              order: np.ndarray | None, cannot_link: np.ndarray | None) -> list[frozenset]:

    parent = list(range(n_nodes))
    forbid: dict[int, set[int]] = {i: set() for i in range(n_nodes)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if cannot_link is not None:
        for a, b in cannot_link:
            ra, rb = find(int(a)), find(int(b))
            forbid[ra].add(rb)
            forbid[rb].add(ra)

    idxs = order if order is not None else np.nonzero(selected)[0]
    for e in idxs:
        if not selected[e]:
            continue
        a, b = int(edges[e, 0]), int(edges[e, 1])
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if rb in forbid[ra] or ra in forbid[rb]:
            continue                                    # cannot-link: skip this merge
        parent[rb] = ra                                 # merge rb -> ra
        forbid[ra] |= forbid[rb]
        for r in forbid[rb]:                            # rewrite others' references rb -> ra
            forbid[r].discard(rb)
            forbid[r].add(ra)

    comps: dict[int, set[int]] = {}
    for x in range(n_nodes):
        comps.setdefault(find(x), set()).add(x)
    return [frozenset(c) for c in comps.values()]

def chains_from_scores(n_nodes: int, edges: np.ndarray, scores: np.ndarray, threshold: float,
                       cannot_link: np.ndarray | None = None) -> list[frozenset]:

    selected = scores >= threshold
    order = np.argsort(-scores)
    return _assemble(n_nodes, edges, selected, order, cannot_link)

def chain_ari(n_nodes: int, edges: np.ndarray, pred_pos_mask: np.ndarray, chain_id: np.ndarray,
              cannot_link: np.ndarray | None = None) -> float:

    recovered = _assemble(n_nodes, np.asarray(edges), np.asarray(pred_pos_mask, bool), None, cannot_link)
    truth: dict[int, set[int]] = {}
    for node, c in enumerate(np.asarray(chain_id)):
        truth.setdefault(int(c), set()).add(node)
    truth_sets = [frozenset(v) for v in truth.values()]
    return float(partition_scores(recovered, truth_sets, list(range(n_nodes)))["ami"])

def chain_break_rate(n_nodes: int, edges: np.ndarray, rel_j: np.ndarray, chain_id: np.ndarray) -> float:

    edges = np.asarray(edges)
    chain_id = np.asarray(chain_id)
    intra = np.zeros(n_nodes)
    ext = np.zeros(n_nodes)
    for e in range(len(edges)):
        a, b = int(edges[e, 0]), int(edges[e, 1])
        w = float(rel_j[e])
        if chain_id[a] == chain_id[b]:
            intra[a] += w; intra[b] += w
        else:
            ext[a] += w; ext[b] += w
    vals, counts = np.unique(chain_id, return_counts=True)
    size = dict(zip(vals.tolist(), counts.tolist()))
    multi = np.array([size[int(c)] > 1 for c in chain_id])
    denom = int(multi.sum())
    if denom == 0:
        return 0.0
    return float(np.sum((ext > intra) & multi) / denom)

def edge_prf(pred_mask: np.ndarray, true_mask: np.ndarray) -> tuple[float, float, float]:

    pred = np.asarray(pred_mask, bool)
    true = np.asarray(true_mask, bool)
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    p = 1.0 if tp + fp == 0 else tp / (tp + fp)
    r = 1.0 if tp + fn == 0 else tp / (tp + fn)
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f
