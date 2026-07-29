from __future__ import annotations

import numpy as np

from experiments.portfolio.generator import DecodeMap

def coupling_matrix(bqm) -> tuple[np.ndarray, list]:
    vars_ = sorted(bqm.variables)
    idx = {v: i for i, v in enumerate(vars_)}
    m = len(vars_)
    mat = np.zeros((m, m))
    for (a, b), w in bqm.quadratic.items():
        mat[idx[a], idx[b]] = mat[idx[b], idx[a]] = float(w)
    return mat, vars_

def _pair_residual(mat: np.ndarray, i: int, j: int) -> float | None:

    m = mat.shape[0]
    cols = [l for l in range(m) if l != i and l != j
            and abs(mat[i, l]) > 1e-12 and abs(mat[j, l]) > 1e-12]
    if len(cols) < 2:
        return None
    r = mat[i, cols] / mat[j, cols]
    mean = float(np.mean(r))
    return float(np.std(r)) / abs(mean) if abs(mean) > 1e-12 else None

def cluster_by_proportion(mat: np.ndarray, tol: float = 1e-9) -> np.ndarray:

    m = mat.shape[0]
    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(m):
        for j in range(i + 1, m):
            rr = _pair_residual(mat, i, j)
            if rr is not None and rr < tol:
                parent[find(i)] = find(j)
    roots = [find(i) for i in range(m)]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([remap[r] for r in roots])

def _relative_weights(mat: np.ndarray, members: np.ndarray) -> np.ndarray:

    pivot = int(members[0])
    member_set = set(members.tolist())
    outside = [l for l in range(mat.shape[0]) if l not in member_set and abs(mat[pivot, l]) > 1e-12]
    ws = []
    for i in members:
        rr = [mat[int(i), l] / mat[pivot, l] for l in outside]
        ws.append(float(np.median(rr)))
    w = np.array(ws)
    return w / w.min()  # smallest place-value (2^0) normalised to 1

def infer_decode_map(bqm, price: np.ndarray, *, tol: float = 1e-9) -> tuple[DecodeMap, dict]:

    mat, vars_ = coupling_matrix(bqm)
    labels = cluster_by_proportion(mat, tol=tol)
    clusters = sorted(set(labels.tolist()))
    n = len(price)
    m = len(vars_)
    rownorm = np.linalg.norm(mat, axis=1)
    g = float(price.min())

    members = {c: np.where(labels == c)[0] for c in clusters}
    mult = {}       # cluster -> {bit index: place-value multiplier 1,2,4,...}
    base_w = {}     # cluster -> price proxy (row-norm / multiplier)
    for c in clusters:
        r = np.round(_relative_weights(mat, members[c])).astype(int)
        mult[c] = dict(zip(members[c].tolist(), r.tolist()))
        base_w[c] = float(np.median([rownorm[i] / mu for i, mu in mult[c].items()]))

    order_p = list(np.argsort(price))
    best = None  # (score, slack_cluster, cluster_to_stock)
    for cstar in clusters:
        others = sorted((c for c in clusters if c != cstar), key=lambda c: base_w[c])
        c2s = {others[k]: int(order_p[k]) for k in range(len(others))}
        w = np.zeros(m)
        for c in clusters:
            for i, mu in mult[c].items():
                w[i] = g * mu if c == cstar else price[c2s[c]] * mu
        sm = list(mult[cstar])
        gpairs = [2.0 * mat[a, b] / (w[a] * w[b]) for a in sm for b in sm
                  if a != b and w[a] * w[b] != 0]
        if not gpairs:
            continue
        gamma = float(np.median(gpairs))
        resid = mat - 0.5 * gamma * np.outer(w, w)
        np.fill_diagonal(resid, 0.0)  # M has no self-coupling; the rank-1 diagonal is spurious
        score = float(np.linalg.norm(resid[sm]) / (np.linalg.norm(resid) + 1e-30))
        if best is None or score < best[0]:
            best = (score, cstar, c2s)

    _, slack_c, cluster_to_stock = best
    share_bits: dict[int, tuple[int, int]] = {}
    slack_bits: dict[int, float] = {}
    for c in clusters:
        for i, mu in mult[c].items():
            var = vars_[int(i)]
            if c == slack_c:
                slack_bits[var] = g * float(mu)
            else:
                share_bits[var] = (cluster_to_stock[c], int(mu))

    dm = DecodeMap(share_bits, slack_bits, g, n)
    diag = {"n_clusters": len(clusters), "n_stocks": n,
            "slack_cluster_size": int((labels == slack_c).sum()), "slack_score": best[0]}
    return dm, diag

def map_accuracy(inferred: DecodeMap, truth: DecodeMap) -> float:

    total = len(truth.share_bits) + len(truth.slack_bits)
    ok = 0
    for v, sp in truth.share_bits.items():
        if v in inferred.share_bits and inferred.share_bits[v] == sp:
            ok += 1
    for v in truth.slack_bits:
        if v in inferred.slack_bits:
            ok += 1
    return ok / total if total else float("nan")
