from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.dataset import generate, labels_from, size_split
from experiments.inversion2_neural.deep_tabular import FTTransformer, ResMLP, TunedMLP, train_scorer
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.features import pair_features
from experiments.inversion2_neural.pair_model import precompute
from experiments.inversion2_neural.pipeline import CHIP, M, inv1_chains, load_v3, recovered_bqm

STRENGTHS = {"none": [0.0], "D1_noise": [0.2, 0.4, 0.6, 0.8, 1.0], "Dtopo_decoy_phys": [0.5, 1.0, 2.0, 3.0]}
TEST = [("portfolio", {"n": 12}), ("imageseg", {"dims": 5, "k": 2})]
SEEDS = [0, 1, 2]
COLS = [("none", "imageseg"), ("D1_noise", "imageseg"), ("D1_noise", "portfolio"), ("Dtopo_decoy_phys", "imageseg")]

def _recovered(app, params, seed, d, s, v3, v3t):
    bqm, dm = generate(app, seed, **params)
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    ei_d, _ = defended_ei(ei, g, d, s, seed)
    chains, _, cstar = inv1_chains(v3, v3t, ei_d, g)
    brec = recovered_bqm(ei_d, chains, g)
    return (brec, dm, cstar) if brec.num_variables >= 2 else (None, None, None)

def _cluster(prob_fn, bqm, cstar, thr=0.5):
    pairs, feats = pair_features(bqm, cstar)
    n = len(sorted(bqm.variables))
    if len(pairs) == 0:
        return np.zeros(n, dtype=np.int64)
    prob = prob_fn(feats)
    dist = np.ones((n, n))
    for (i, j), p in zip(pairs, prob):
        dist[i, j] = dist[j, i] = 1.0 - float(p)
    np.fill_diagonal(dist, 0.0)
    return AgglomerativeClustering(metric="precomputed", linkage="average", distance_threshold=1.0 - thr,
                                   n_clusters=None).fit_predict(dist).astype(np.int64)

def _sklearn(factory, Xs, y, scaler, seed):
    clf = factory(seed).fit(Xs, y)
    return lambda f: clf.predict_proba(scaler.transform(f))[:, 1]

def _torch(build_fn, Xs, y, scaler, seed, epochs):
    raw = train_scorer(build_fn, Xs, y, epochs=epochs, seed=seed)
    return lambda f: raw(scaler.transform(f))

MODELS = {
    "linear (logreg)": ("sk", lambda s: LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random forest": ("sk", lambda s: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                             n_jobs=-1, random_state=s)),
    "extra trees": ("sk", lambda s: ExtraTreesClassifier(n_estimators=300, class_weight="balanced",
                                                        n_jobs=-1, random_state=s)),
    "grad boosting": ("sk", lambda s: GradientBoostingClassifier(random_state=s)),
    "MLP-shallow": ("pt", lambda: TunedMLP(depth=2, d=64)),
    "MLP-deep": ("pt", lambda: TunedMLP(depth=4, d=128)),
    "ResMLP": ("pt", lambda: ResMLP(d=128, blocks=4)),
    "FT-Transformer": ("pt", lambda: FTTransformer(d=64, heads=8, layers=3)),
}

def main() -> None:
    v3, v3t = load_v3()
    tr, _ = size_split()
    tr = tr[::2]

    # training pairs (once)
    feats_list, labs_list = [], []
    for app, params, seed in tr:
        for d, ss in STRENGTHS.items():
            for s in ss:
                brec, dm, cstar = _recovered(app, params, seed, d, s, v3, v3t)
                if brec is not None:
                    f, l, _ = precompute(brec, labels_from(app, brec, dm)[0], cstar)
                    feats_list.append(f); labs_list.append(l)
    X = np.concatenate(feats_list); y = np.concatenate(labs_list)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    print(f"[abl2] {X.shape[0]} pairs x {X.shape[1]} feat; models={len(MODELS)} x seeds={len(SEEDS)}", flush=True)

    # held-out test instances (once): (defense, app_name, brec, entity, cstar)
    test_insts = []
    for d in ("none", "D1_noise", "Dtopo_decoy_phys"):
        s = 0.0 if d == "none" else 0.6
        for app, params in TEST:
            for seed in range(3):
                brec, dm, cstar = _recovered(app, params, seed, d, s, v3, v3t)
                if brec is not None:
                    test_insts.append((d, app, brec, labels_from(app, brec, dm)[0], cstar))

    rows = []
    for name, (kind, factory) in MODELS.items():
        per_seed = {c: [] for c in COLS}                          # (defense,app) -> [seed means]
        for seed in SEEDS:
            pf = (_sklearn(factory, Xs, y, scaler, seed) if kind == "sk"
                  else _torch(factory, Xs, y, scaler, seed, epochs=200))
            agg = defaultdict(list)
            for d, app, brec, ent, cstar in test_insts:
                agg[(d, app)].append(grouping_ari(_cluster(pf, brec, cstar), ent))
            for c in COLS:
                if agg[c]:
                    per_seed[c].append(float(np.mean(agg[c])))
        r = {"model": name}
        for c in COLS:
            vals = per_seed[c]
            r["_".join((c[0][:4], c[1][:3]))] = [round(float(np.mean(vals)), 3),
                                                 round(float(np.std(vals)), 3)] if vals else [None, None]
        rows.append(r)
        d1i, d1p = r["D1_n_ima"], r["D1_n_por"]
        d6i, cl = r["Dtop_ima"], r["none_ima"]
        print(f"  {name:16s} clean_img={cl[0]:.3f}±{cl[1]:.3f}  D1_img={d1i[0]:.3f}±{d1i[1]:.3f}  "
              f"D1_port={d1p[0]:.3f}±{d1p[1]:.3f}  D6_img={d6i[0]:.3f}±{d6i[1]:.3f}", flush=True)

    out = os.path.join(os.path.dirname(__file__), "runs", "ablation_arch.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
