from __future__ import annotations

import math

import numpy as np

from experiments.portfolio.generator import DecodeMap

def _quad(bqm) -> dict[tuple[str, str], float]:
    return {tuple(sorted(k)): float(v) for k, v in bqm.quadratic.items()}

def recover_gamma(bqm, dm: DecodeMap) -> float:

    jq = _quad(bqm)
    slack = list(dm.slack_bits)
    vals = []
    for i in range(len(slack)):
        for j in range(i + 1, len(slack)):
            key = tuple(sorted((slack[i], slack[j])))
            if key in jq:
                vi, vj = dm.slack_bits[slack[i]], dm.slack_bits[slack[j]]
                vals.append(2.0 * jq[key] / (vi * vj))
    return float(np.median(vals)) if vals else 0.0

def recover_sigma(bqm, dm: DecodeMap, price: np.ndarray, alpha: float = 1.0,
                  gamma: float | None = None) -> tuple[np.ndarray, float]:

    jq = _quad(bqm)
    if gamma is None:
        gamma = recover_gamma(bqm, dm)
    n = dm.n_stocks
    acc = np.zeros((n, n))
    cnt = np.zeros((n, n))
    share = list(dm.share_bits)
    for i in range(len(share)):
        for j in range(i + 1, len(share)):
            vi, vj = share[i], share[j]
            (a, pvi), (b, pvj) = dm.share_bits[vi], dm.share_bits[vj]
            key = tuple(sorted((vi, vj)))
            if key not in jq:
                continue
            m = 2.0 * jq[key] / (price[a] * price[b] * pvi * pvj)  # = alpha*cov[a,b] + gamma
            acc[a, b] += m
            cnt[a, b] += 1
            if a != b:
                acc[b, a] += m
                cnt[b, a] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mbar = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    sigma_hat = (mbar - gamma) / alpha
    return sigma_hat, float(gamma)

def sigma_from_weights(bqm, dm: DecodeMap, alpha: float,
                       weights: dict[int, float]) -> tuple[np.ndarray, float]:

    jq = _quad(bqm)
    slack = list(dm.slack_bits)
    gv = []
    for i in range(len(slack)):
        for j in range(i + 1, len(slack)):
            key = tuple(sorted((slack[i], slack[j])))
            if key in jq:
                gv.append(2.0 * jq[key] / (weights[slack[i]] * weights[slack[j]]))
    gamma = float(np.median(gv)) if gv else 0.0
    n = dm.n_stocks
    acc = np.zeros((n, n))
    cnt = np.zeros((n, n))
    share = list(dm.share_bits)
    for i in range(len(share)):
        for j in range(i + 1, len(share)):
            vi, vj = share[i], share[j]
            (a, _), (b, _) = dm.share_bits[vi], dm.share_bits[vj]
            key = tuple(sorted((vi, vj)))
            if key not in jq:
                continue
            m = 2.0 * jq[key] / (weights[vi] * weights[vj])
            acc[a, b] += m
            cnt[a, b] += 1
            if a != b:
                acc[b, a] += m
                cnt[b, a] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mbar = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return (mbar - gamma) / alpha, gamma

def recover_sigma_nomap(bqm, n_stocks: int | None = None, alpha: float = 1.0
                        ) -> tuple[np.ndarray, dict]:

    from sklearn.cluster import AgglomerativeClustering

    vars_ = sorted(bqm.variables)
    m = len(vars_)
    idx = {v: i for i, v in enumerate(vars_)}
    mat = np.zeros((m, m))
    for (a, b), w in bqm.quadratic.items():
        mat[idx[a], idx[b]] = mat[idx[b], idx[a]] = float(w)

    ev, evec = np.linalg.eigh(mat)
    j = int(np.argmax(np.abs(ev)))
    u = evec[:, j]
    u = u * (1.0 if u[int(np.argmax(np.abs(u)))] > 0 else -1.0)
    w = np.abs(u) * math.sqrt(abs(ev[j]) + 1e-18)
    w = np.maximum(w, 1e-9)

    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(~np.eye(m, dtype=bool), 2.0 * mat / np.outer(w, w), 0.0)
    gamma = float(np.median(k[~np.eye(m, dtype=bool)]))
    kc = k - gamma
    np.fill_diagonal(kc, 0.0)

    rown = np.linalg.norm(kc, axis=1)
    slack = rown < 0.25 * (np.median(rown) + 1e-12)   # slack rows collapse after removing gamma
    share = np.where(~slack)[0]
    diag = {"gamma_hat": gamma, "n_slack_inferred": int(slack.sum()),
            "gamma_over_cov": float(gamma / (np.median(np.abs(kc[np.ix_(share, share)])) + 1e-12))}
    if len(share) < 2:
        return np.full((n_stocks or 1, n_stocks or 1), np.nan), diag

    rows = kc[np.ix_(share, share)]
    norm = np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12
    feats = rows / norm
    if n_stocks is None:
        cl = AgglomerativeClustering(n_clusters=None, distance_threshold=0.5, metric="cosine",
                                     linkage="average").fit(feats)
    else:
        cl = AgglomerativeClustering(n_clusters=min(n_stocks, len(share)), metric="cosine",
                                     linkage="average").fit(feats)
    labels = cl.labels_
    ns = int(labels.max()) + 1
    sigma_hat = np.full((ns, ns), np.nan)
    for a in range(ns):
        ia = share[labels == a]
        for b in range(ns):
            ib = share[labels == b]
            pairs = [kc[i, jj] for i in ia for jj in ib if i != jj]
            if pairs:
                sigma_hat[a, b] = float(np.mean(pairs)) / alpha
    diag["n_stocks_inferred"] = ns
    return sigma_hat, diag

def rel_err_upto_scale(sigma_hat: np.ndarray, sigma: np.ndarray) -> float:

    mask = np.isfinite(sigma_hat)
    if mask.sum() == 0:
        return float("nan")
    a, b = sigma_hat[mask], sigma[mask]
    scale = float(a @ b) / float(a @ a) if float(a @ a) > 0 else 0.0  # best-fit b ~ scale*a
    return float(np.linalg.norm(scale * a - b) / (np.linalg.norm(b) + 1e-12))
