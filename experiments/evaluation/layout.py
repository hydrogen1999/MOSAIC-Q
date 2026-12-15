"""Rectangular layout from public graph distances, allowing missing/extra groups."""

import itertools
import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from experiments.strict_inference.core import exact_grid


def robust_grid_layout(graph):
    graph = nx.Graph(graph)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    exact = exact_grid(graph)
    if exact is not None:
        pos, shape, _ = exact
        return {
            "positions": {str(v): list(p) for v, p in pos.items()},
            "shape": shape,
            "method": "exact_corner_distances",
            "observed_edge_fit": 1.0,
        }
    if not len(graph):
        return None
    component = max(nx.connected_components(graph), key=lambda c: (len(c), -min(c)))
    nodes = sorted(component)
    sub = graph.subgraph(nodes)
    n = len(nodes)
    if n < 6:
        return None
    candidates = [v for v in nodes if sub.degree(v) <= 2]
    if len(candidates) < 3:
        candidates = [v for v in nodes if sub.degree(v) <= 3]
    distances = {v: dict(nx.single_source_shortest_path_length(sub, v)) for v in candidates}
    candidates = sorted(candidates, key=lambda v: (-sum(distances[v].values()), v))[:12]
    idx = {v: i for i, v in enumerate(nodes)}
    edges = np.array([(idx[a], idx[b]) for a, b in sub.edges], int)
    best_by_shape = {}
    for a, b, c in itertools.permutations(candidates, 3):
        dab, dac = distances[a][b], distances[a][c]
        if dab > dac or min(dab, dac) < 1:
            continue
        if abs(distances[b][c] - dab - dac) > 2:
            continue
        h, w = dab + 1, dac + 1
        area = h * w
        if not 0.65 * n <= area <= 1.5 * n:
            continue
        da, db, dc = [np.array([distances[v][u] for u in nodes], float) for v in [a, b, c]]
        rr = (da - db + h - 1) / 2
        cc = (da - dc + w - 1) / 2
        r, c0 = np.rint(rr).astype(int), np.rint(cc).astype(int)
        valid = (r >= 0) & (r < h) & (c0 >= 0) & (c0 < w)
        duplicate = int(valid.sum()) - len(set((r[valid] * w + c0[valid]).tolist()))
        u, v = edges.T
        good = valid[u] & valid[v] & (np.abs(r[u] - r[v]) + np.abs(c0[u] - c0[v]) == 1)
        fit = 2 * good.sum() / max(len(edges) + 2 * area - h - w, 1)
        score = (
            fit
            - 0.2 * (duplicate + (~valid).sum()) / n
            - 0.05 * np.mean(abs(rr - r) + abs(cc - c0))
        )
        key = (h, w)
        if key not in best_by_shape or score > best_by_shape[key][0]:
            best_by_shape[key] = (score, h, w, da, db, dc)
    if not best_by_shape:
        return None
    finalists = sorted(best_by_shape.values(), key=lambda x: x[0], reverse=True)[:8]
    best = None
    for _, h, w, da, db, dc in finalists:
        cells = np.array([(r, c) for r in range(h) for c in range(w)])
        r, c = cells.T
        expected = np.stack([r + c, h - 1 - r + c, r + w - 1 - c], axis=1)
        observed = np.stack([da, db, dc], axis=1)
        cost = np.abs(observed[:, None, :] - expected[None, :, :]).sum(axis=2)
        ii, jj = linear_sum_assignment(cost)
        pos = {nodes[i]: tuple(map(int, cells[j])) for i, j in zip(ii, jj)}
        good = sum(
            a in pos and b in pos and abs(pos[a][0] - pos[b][0]) + abs(pos[a][1] - pos[b][1]) == 1
            for a, b in sub.edges
        )
        fit = 2 * good / max(len(edges) + 2 * h * w - h - w, 1)
        key = (fit, -float(cost[ii, jj].mean()), len(pos))
        if best is None or key > best[0]:
            best = (key, pos, [h, w])
    key, pos, shape = best
    return {
        "positions": {str(v): list(p) for v, p in pos.items()},
        "shape": shape,
        "method": "robust_corner_distances",
        "observed_edge_fit": float(key[0]),
        "groups_without_position": len(graph) - len(pos),
        "scope": "Dimensions inferred from graph; no true coordinates, counts or pixel indices.",
    }
