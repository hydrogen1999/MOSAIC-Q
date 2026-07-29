from __future__ import annotations

import numpy as np

from experiments.image_seg.generator import DecodeMap

class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)

def recover_weight(bqm, dm: DecodeMap) -> np.ndarray:

    jq = {tuple(sorted(k)): float(v) for k, v in bqm.quadratic.items()}
    n, k = dm.n_pixels, dm.n_cases
    w = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            vals = [4.0 * jq[key] for c in range(k)
                    if (key := tuple(sorted((i * k + c, j * k + c)))) in jq]
            if vals:
                w[i, j] = w[j, i] = float(np.mean(vals))
    np.fill_diagonal(w, 0.0)
    return w

def infer_weight_nomap(bqm, *, strong_frac: float = 0.5) -> tuple[np.ndarray, dict]:

    vars_ = sorted(bqm.variables)
    idx = {v: i for i, v in enumerate(vars_)}
    m = len(vars_)
    absj = {tuple(sorted(k)): abs(float(v)) for k, v in bqm.quadratic.items()}
    if not absj:
        return np.zeros((0, 0)), {"n_pixels": 0, "n_cases": 0}
    thr = strong_frac * max(absj.values())

    pix, cas = _UF(m), _UF(m)
    for (a, b), w in absj.items():
        if w > thr:
            pix.union(idx[a], idx[b])           # one-hot -> same pixel
        elif w > 1e-12:
            cas.union(idx[a], idx[b])           # objective same-case -> same case

    px_root = sorted({pix.find(i) for i in range(m)})
    cs_root = sorted({cas.find(i) for i in range(m)})
    px_of = {r: p for p, r in enumerate(px_root)}
    cs_of = {r: c for c, r in enumerate(cs_root)}
    npx, ncs = len(px_root), len(cs_root)

    bit_of = {}
    bit_pixel = {}
    for i in range(m):
        p, c = px_of[pix.find(i)], cs_of[cas.find(i)]
        bit_of[(p, c)] = i
        bit_pixel[vars_[i]] = p

    w_hat = np.full((npx, npx), np.nan)
    for p in range(npx):
        for q in range(p + 1, npx):
            vals = []
            for c in range(ncs):
                a, b = bit_of.get((p, c)), bit_of.get((q, c))
                if a is None or b is None:
                    continue
                key = tuple(sorted((vars_[a], vars_[b])))
                if key in absj:
                    vals.append(4.0 * absj[key])
            if vals:
                w_hat[p, q] = w_hat[q, p] = float(np.mean(vals))
    np.fill_diagonal(w_hat, 0.0)
    return w_hat, {"n_pixels": npx, "n_cases": ncs, "bit_pixel": bit_pixel}

def align_pixels(bit_pixel: dict, dm: DecodeMap) -> np.ndarray:

    npx = dm.n_pixels
    perm = np.full(npx, -1)
    seen = {}
    for var, inferred_p in bit_pixel.items():
        true_p = dm.bit_to_px_case[var][0]
        seen.setdefault(inferred_p, true_p)
    for inferred_p, true_p in seen.items():
        perm[true_p] = inferred_p
    return perm

def weight_rel_err(w_hat: np.ndarray, w_true: np.ndarray) -> float:
    mask = np.isfinite(w_hat)
    if mask.sum() == 0 or w_hat.shape != w_true.shape:
        return float("nan")
    return float(np.linalg.norm(w_hat[mask] - w_true[mask]) / (np.linalg.norm(w_true[mask]) + 1e-12))
