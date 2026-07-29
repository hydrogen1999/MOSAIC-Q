from __future__ import annotations

from dataclasses import dataclass

import dimod
import numpy as np

@dataclass(frozen=True)
class GridTruth:
    image: np.ndarray
    rows: int
    cols: int
    n_labels: int

def _neighbours(rows, cols):
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                yield i, i + 1
            if r + 1 < rows:
                yield i, i + cols

def grid_seg_qubo(rows: int, cols: int, k: int = 2, seed: int = 0, sigma: float = 40.0,
                  gamma: float | None = None, image: np.ndarray | None = None):

    rng = np.random.default_rng(seed)
    if image is None:
        protos = rng.integers(30, 226, (k, 3)).astype(float)
        lab0 = rng.integers(0, k, (rows, cols))
        for _ in range(3):  # smooth the labels so regions are contiguous
            lab0 = np.round(np.clip(lab0 + rng.normal(0, 0.3, lab0.shape), 0, k - 1)).astype(int)
        img = protos[lab0] + rng.normal(0, 6, (rows, cols, 3))
    else:
        img = image.astype(float)
        from sklearn.cluster import KMeans
        protos = KMeans(k, n_init=4, random_state=seed).fit(img.reshape(-1, 3)).cluster_centers_
    n = rows * cols
    colors = img.reshape(n, 3)

    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    bit = {i * k + c: (i, c) for i in range(n) for c in range(k)}
    # neighbour smoothness (this is where the GRID lives)
    for i, j in _neighbours(rows, cols):
        w = float(np.exp(-np.sum((colors[i] - colors[j]) ** 2) / (2 * sigma ** 2)))
        for c in range(k):
            bqm.add_quadratic(i * k + c, j * k + c, -w)   # reward same label for similar neighbours
    # data term: bias each pixel toward its nearest prototype
    for i in range(n):
        d = np.sum((protos - colors[i]) ** 2, axis=1)
        for c in range(k):
            bqm.add_linear(i * k + c, float(d[c] / (sigma ** 2)))
    # one-hot penalty
    if gamma is None:
        gamma = 5.0
    for i in range(n):
        terms = [(i * k + c, 1.0) for c in range(k)]
        for a in terms:
            for b in terms:
                (bqm.add_linear(a[0], gamma) if a[0] == b[0] else bqm.add_quadratic(a[0], b[0], gamma))
        for a in terms:
            bqm.add_linear(a[0], -2.0 * gamma)
        bqm.offset += gamma

    dm = {"bit_to_px_label": bit, "n_pixels": n, "n_labels": k}
    return bqm.change_vartype(dimod.SPIN, inplace=False), dm, GridTruth(img, rows, cols, k)

def pixel_adjacency(bqm, dm):

    n = dm["n_pixels"]; k = dm["n_labels"]
    A = np.zeros((n, n))
    onehot_pairs = {tuple(sorted((i * k + a, i * k + b))) for i in range(n) for a in range(k) for b in range(k)}
    for (u, v), w in bqm.quadratic.items():
        key = tuple(sorted((u, v)))
        if key in onehot_pairs:
            continue                                  # skip within-pixel one-hot couplings
        pu, pv = dm["bit_to_px_label"][u][0], dm["bit_to_px_label"][v][0]
        if pu != pv:
            A[pu, pv] = A[pv, pu] = 1.0
    return A

def recover_positions(A, rows, cols):

    long_ax, short_ax = (cols, rows) if cols >= rows else (rows, cols)
    L = np.diag(A.sum(1)) - A
    _, vecs = np.linalg.eigh(L)
    v_long, v_short = vecs[:, 1], vecs[:, 2]           # lower mode along the longer axis

    def levels(v, groupsize):
        rank = np.argsort(np.argsort(v))               # 0..n-1
        return rank // groupsize                        # contiguous ordinal groups

    a = levels(v_long, short_ax)                        # 0..long_ax-1
    b = levels(v_short, long_ax)                        # 0..short_ax-1
    row, col = (b, a) if cols >= rows else (a, b)       # map back to (row, col)
    return (row * cols + col).astype(int)
