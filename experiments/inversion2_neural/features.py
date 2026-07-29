from __future__ import annotations

import numpy as np

FEATURE_NAMES = ["prop_row", "coupling", "row_cos", "shared_strong", "dh", "h_pow2", "coupling_vs_cstar"]
N_FEAT = len(FEATURE_NAMES)

def coupling_matrix(bqm):
    qs = sorted(bqm.variables)
    idx = {v: i for i, v in enumerate(qs)}
    n = len(qs)
    m = np.zeros((n, n))
    for (a, b), w in bqm.quadratic.items():
        m[idx[a], idx[b]] = m[idx[b], idx[a]] = abs(float(w))              # gauge-free
    h = np.array([abs(float(bqm.linear.get(v, 0.0))) for v in qs])
    return m, h

def pair_features(bqm, cstar: float | None = None) -> tuple[np.ndarray, np.ndarray]:

    m, h = coupling_matrix(bqm)
    n = m.shape[0]
    maxm = m.max() or 1.0
    maxh = h.max() or 1.0
    strong = 0.5 * maxm
    ar = np.arange(n)
    pairs, feats = [], []
    for i in range(n):
        mi = m[i]
        for j in range(i + 1, n):
            mj = m[j]
            um = (ar != i) & (ar != j)                                     # union support mask (excl i,j)
            colmask = um & (mi > 1e-12) & (mj > 1e-12)                      # shared columns
            if colmask.sum() >= 2:
                r = mi[colmask] / mj[colmask]
                resid = float(np.std(r) / (abs(np.mean(r)) + 1e-12))        # 0 same-stock, >0 cross
                prop = min(-np.log10(resid + 1e-15), 15.0) / 15.0          # -> ~1 same, ~0.54 cross
            else:
                prop = 0.0
            coupling = float(mi[j] / maxm)                                  # direct edge strength (one-hot)
            a, b = mi[um], mj[um]
            row_cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            shared = float(np.sum((mi > strong) & (mj > strong) & um)) / max(n, 1)
            dh = float(abs(h[i] - h[j]) / maxh)
            # h_pow2: is |h_i|/|h_j| a power of two? same-stock bits have h proportional to 2^place (the
            # price/return base cancels), so their ratio is EXACTLY 2^(a-b); cross-stock is not. Reads the
            # BIAS channel, which D1 (coupler-only noise) leaves intact -> a D1-robust same-entity signal.
            if h[i] > 1e-9 and h[j] > 1e-9:
                lr = np.log2(h[i] / h[j])
                h_pow2 = float(np.exp(-4.0 * abs(lr - round(lr))))     # ~1 if power-of-2 ratio, ~0 else
            else:
                h_pow2 = 0.0
            cvc = (min(float(mi[j] / cstar), 2.0) if cstar and cstar > 0 else coupling)  # ~1 = decoy tier
            pairs.append((i, j))
            feats.append([prop, coupling, row_cos, shared, dh, h_pow2, cvc])
    return np.array(pairs, np.int64).reshape(-1, 2), np.array(feats, np.float32).reshape(-1, N_FEAT)
