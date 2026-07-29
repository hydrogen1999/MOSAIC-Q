from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from experiments.inversion2_neural.features import FEATURE_NAMES, pair_features

def train_tree(feats_list: list, labs_list: list, seed: int = 0, n_estimators: int = 300,
               max_depth: int = 3) -> dict:

    X = np.concatenate(feats_list)
    y = np.concatenate(labs_list)
    scaler = StandardScaler().fit(X)
    model = GradientBoostingClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                       random_state=seed).fit(scaler.transform(X), y)
    return {"scaler": scaler, "model": model, "feature_names": list(FEATURE_NAMES), "seed": seed}

def save_tree(bundle: dict, path: str) -> None:
    import joblib
    joblib.dump(bundle, path)

def load_tree(path: str) -> dict:
    import joblib
    return joblib.load(path)

def pair_proba(bundle: dict, feats: np.ndarray) -> np.ndarray:

    return bundle["model"].predict_proba(bundle["scaler"].transform(feats))[:, 1]

def group_via_tree(bundle: dict, bqm, cstar: float | None = None, sim_threshold: float = 0.5) -> np.ndarray:

    pairs, feats = pair_features(bqm, cstar)
    n = len(sorted(bqm.variables))
    if len(pairs) == 0:
        return np.zeros(n, dtype=np.int64)
    prob = pair_proba(bundle, feats)
    dist = np.ones((n, n))
    for (i, j), p in zip(pairs, prob):
        dist[i, j] = dist[j, i] = 1.0 - float(p)
    np.fill_diagonal(dist, 0.0)
    return AgglomerativeClustering(metric="precomputed", linkage="average", distance_threshold=1.0 - sim_threshold,
                                   n_clusters=None).fit_predict(dist).astype(np.int64)
