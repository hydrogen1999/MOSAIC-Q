from __future__ import annotations

import networkx as nx
import numpy as np

def _graph_arrays(bqm):

    qs = sorted(bqm.variables)
    idx = {v: i for i, v in enumerate(qs)}
    h = {i: abs(float(bqm.linear.get(v, 0.0))) for i, v in enumerate(qs)}
    maxh = max(h.values(), default=1.0) or 1.0
    g = nx.Graph(); g.add_nodes_from(range(len(qs)))
    absj: dict[tuple[int, int], float] = {}
    for (a, b), w in bqm.quadratic.items():
        e = (min(idx[a], idx[b]), max(idx[a], idx[b]))
        g.add_edge(*e); absj[e] = abs(float(w))
    maxj = max(absj.values(), default=1.0) or 1.0
    deg = dict(g.degree()); maxdeg = max(deg.values(), default=1) or 1
    max_inc = {i: max((absj[(min(i, j), max(i, j))] for j in g.neighbors(i)), default=maxj)
               for i in range(len(qs))}
    node_feat = np.array([[h[i] / maxh, deg[i] / maxdeg] for i in range(len(qs))], dtype=np.float32)
    edges, efeat = [], []
    for a, b in g.edges():
        j = absj[(min(a, b), max(a, b))]
        edges.append((a, b)); efeat.append([j / maxj, j / max_inc[a], j / max_inc[b]])
    return qs, node_feat, (np.array(edges, dtype=np.int64).reshape(-1, 2),
                           np.array(efeat, dtype=np.float32).reshape(-1, 3))

def generate(app: str, seed: int, **params):

    if app == "imageseg":
        from experiments.image_seg.generator import image_seg_qubo
        bqm, dm, _ = image_seg_qubo(params["dims"], params["k"], seed=seed)
    elif app == "portfolio":
        from experiments.portfolio.generator import dwave_portfolio
        bqm, dm, _ = dwave_portfolio(params["n"], seed=seed)
    else:
        raise ValueError(f"unknown app {app!r}")
    return bqm, dm

def labels_from(app: str, bqm, dm) -> tuple[np.ndarray, np.ndarray]:

    qs = sorted(bqm.variables)
    ancilla = np.zeros(len(qs), dtype=np.int64)
    if app == "imageseg":
        entity = np.array([dm.bit_to_px_case[v][0] for v in qs], dtype=np.int64)   # pixel
    elif app == "portfolio":
        entity = np.empty(len(qs), dtype=np.int64)
        for i, v in enumerate(qs):
            if v in dm.share_bits:
                entity[i] = dm.share_bits[v][0]                                    # stock
            else:
                entity[i] = dm.n_stocks; ancilla[i] = 1                            # shared slack group
    else:
        raise ValueError(f"unknown app {app!r}")
    remap = {e: k for k, e in enumerate(sorted({int(x) for x in entity}))}         # contiguous 0..K-1
    entity = np.array([remap[int(x)] for x in entity], dtype=np.int64)
    return entity, ancilla

def build_from(app: str, bqm, dm) -> dict:

    qs, nf, (edges, ef) = _graph_arrays(bqm)
    entity, ancilla = labels_from(app, bqm, dm)
    return {"app": app, "node_feat": nf, "edges": edges, "edge_feat": ef,
            "entity": entity, "ancilla": ancilla,
            "n_nodes": len(qs), "n_entities": int(entity.max()) + 1}

def build_instance(app: str, seed: int, **params) -> dict:

    return build_from(app, *generate(app, seed, **params))

# ---- size-generalization split: TRAIN on small instances, TEST on larger held-out sizes ----
_TRAIN = ([("imageseg", {"dims": d, "k": k}, s) for d, k in [(3, 2), (3, 3), (4, 2), (4, 3)]
           for s in range(10)]
          + [("portfolio", {"n": n}, s) for n in (6, 8, 10) for s in range(10)])
_TEST = ([("imageseg", {"dims": d, "k": k}, s) for d, k in [(5, 2), (5, 3)] for s in range(5)]
         + [("portfolio", {"n": n}, s) for n in (12, 16, 20) for s in range(5)])

def size_split(apps: tuple[str, ...] = ("imageseg", "portfolio")):

    keep = set(apps)
    tr = [x for x in _TRAIN if x[0] in keep]
    te = [x for x in _TEST if x[0] in keep]
    return tr, te
