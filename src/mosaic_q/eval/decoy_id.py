from __future__ import annotations

import argparse
import random
from typing import Any

import networkx as nx
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mosaic_q.applayer import (
    add_cloned_decoys,
    add_degree_matched_decoys,
    add_logical_decoys,
    add_model_matched_decoys,
    topology_trim,
    value_guard,
)
from mosaic_q.attack import ChainInferConfig, contract, deaggregate, infer_chains
from mosaic_q.data import load_graph
from mosaic_q.embedding import embed_problem, embed_with
from mosaic_q.eval.degree_leak import auc
from mosaic_q.metrics import match_chains
from mosaic_q.problems import maxcut_ising, mis_ising

FEATURES = (
    "chain_len",
    "rec_degree",
    "abs_h",
    "gram_diag",
    "rec_clust",
    "rec_tri",
    "max_jacc",
)

DECOY_SCHEMES = ("naive", "degree_matched", "clone", "clone_perturbed", "model_matched")

def _insert_decoys(
    real: Any, scheme: str, n_decoy: int, seed: int, p_decoy: float
) -> tuple[Any, set[int]]:
    if scheme == "naive":
        return add_logical_decoys(real, n_decoy, seed, p_decoy)
    if scheme == "degree_matched":
        return add_degree_matched_decoys(real, n_decoy, seed)
    if scheme == "clone":
        return add_cloned_decoys(real, n_decoy, seed, perturb=0.0)
    if scheme == "clone_perturbed":
        return add_cloned_decoys(real, n_decoy, seed, perturb=0.3)
    if scheme == "model_matched":
        return add_model_matched_decoys(real, n_decoy, seed)
    raise KeyError(f"unknown decoy scheme {scheme!r}; known: {DECOY_SCHEMES}")

def _max_jaccard(graph: nx.Graph) -> dict[int, float]:

    neighbourhoods = {v: set(graph.neighbors(v)) - {v} for v in graph.nodes()}
    scores: dict[int, float] = {}
    for v, nv in neighbourhoods.items():
        best = 0.0
        for u, nu in neighbourhoods.items():
            if u == v:
                continue
            union = nv | nu
            if not union:
                continue
            best = max(best, len(nv & nu) / len(union))
        scores[v] = best
    return scores

def _logical(graph: Any, problem: str, seed: int) -> Any:
    if problem == "mis":
        return mis_ising(graph)
    return maxcut_ising(graph, weights=problem, seed=seed)

def batch_features(
    problem: str = "mis",
    family: str = "er",
    n: int = 14,
    n_decoy: int = 6,
    o: int = 4,
    m: int = 6,
    decoy_scheme: str = "naive",
    method: str = "adaptive",
    use_value_guard: bool = True,
    p_decoy: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:

    real = load_graph(family, seed=seed, n=n)
    graph, decoys = _insert_decoys(real, decoy_scheme, n_decoy, seed, p_decoy)

    logical = _logical(graph, problem, seed)
    trimmed, subproblems, _ = topology_trim(logical, o, seed)
    _, template_gt = embed_problem(subproblems[0], "pegasus", m, None, seed)
    embedding = template_gt.embedding

    submissions = []
    for index, sub in enumerate(subproblems):
        obf, _tau = value_guard(sub, seed * 1000 + index) if use_value_guard else (sub, 1.0)
        ei, _ = embed_with(obf, embedding, "pegasus", m, None)
        submissions.append(ei)

    # ---- keyless attack ----
    chains = infer_chains(submissions[0], ChainInferConfig(method=method))
    rows = []
    for ei in submissions:
        rec_h, rec_J = deaggregate(ei, chains)
        scale = max((abs(w) for w in rec_J.values()), default=1.0)
        rows.append([rec_h.get(i, 0.0) / scale for i in range(len(chains))])
    observed = np.array(rows, dtype=float)
    recovered_h = observed.mean(axis=0)
    centred = observed - recovered_h
    gram = centred.T @ centred / len(observed)

    # The recovered contracted graph is the adversary's real object: they see not just each
    # variable's degree but the LOCAL STRUCTURE around it. A decoy wired in uniformly at
    # random has no reason to sit inside its neighbours' cliques, so clustering separates it
    # from a real variable in any workload whose graph is not itself uniformly random.
    recovered = nx.Graph()
    recovered.add_nodes_from(range(len(chains)))
    recovered.add_edges_from(contract(submissions[0], chains))
    rec_degree = dict(recovered.degree())
    rec_clust = nx.clustering(recovered)
    rec_tri = nx.triangles(recovered)
    max_jacc = _max_jaccard(recovered)

    # ---- scoring (uses the key; the attack never did) ----
    matched = match_chains(chains, template_gt)
    retained = {v for v in logical.variables if v not in trimmed}
    feats, labels = [], []
    for i in range(len(chains)):
        variable = matched[i]
        if variable not in retained:
            continue
        feats.append(
            [
                float(len(chains[i])),
                float(rec_degree[i]),
                abs(float(recovered_h[i])),
                float(gram[i][i]),
                float(rec_clust[i]),
                float(rec_tri[i]),
                float(max_jacc[i]),
            ]
        )
        labels.append(variable in decoys)
    return np.array(feats, dtype=float), np.array(labels, dtype=bool)

def chance_floor(n_pos: int, n_neg: int, reps: int = 2000, seed: int = 0) -> float:

    rng = random.Random(f"floor:{n_pos}:{n_neg}:{seed}")
    stats = []
    for _ in range(reps):
        labels = [True] * n_pos + [False] * n_neg
        scores = [rng.random() for _ in labels]
        a = auc(scores, labels)
        if a == a:
            stats.append(max(a, 1 - a))
    return round(float(sum(stats) / len(stats)), 4) if stats else float("nan")

def _bootstrap_ci(
    per_instance_scores: list[tuple[list[float], list[bool]]],
    reps: int = 400,
    seed: int = 0,
) -> tuple[float, float]:

    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(reps):
        picked = [rng.choice(per_instance_scores) for _ in per_instance_scores]
        scores = [s for sc, _ in picked for s in sc]
        labels = [b for _, lb in picked for b in lb]
        a = auc(scores, labels)
        if a == a:
            stats.append(max(a, 1 - a))
    if not stats:
        return (float("nan"), float("nan"))
    stats.sort()
    lo = stats[int(0.025 * len(stats))]
    hi = stats[min(int(0.975 * len(stats)), len(stats) - 1)]
    return (round(lo, 3), round(hi, 3))

def _perm_pvalue(
    grouped: list[tuple[list[float], list[bool]]], reps: int = 1000, seed: int = 0
) -> float:

    rng = random.Random(seed)
    observed = _auc_of(grouped)
    if observed != observed:
        return float("nan")
    hits = 0
    for _ in range(reps):
        shuffled = []
        for scores, labels in grouped:
            perm = list(labels)
            rng.shuffle(perm)
            shuffled.append((scores, perm))
        if _auc_of(shuffled) >= observed:
            hits += 1
    return (hits + 1) / (reps + 1)

def _cv_scores(
    per_instance: list[tuple[np.ndarray, np.ndarray]], model: str
) -> list[tuple[list[float], list[bool]]]:

    out: list[tuple[list[float], list[bool]]] = []
    for i, (f_i, y_i) in enumerate(per_instance):
        train_x = np.vstack([f for j, (f, _) in enumerate(per_instance) if j != i])
        train_y = np.concatenate([lab for j, (_, lab) in enumerate(per_instance) if j != i])
        if len(set(train_y.tolist())) < 2 or len(set(y_i.tolist())) < 1:
            continue
        clf: Any = (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
            if model == "logistic"
            else GradientBoostingClassifier(random_state=0)
        )
        clf.fit(train_x, train_y)
        out.append((clf.predict_proba(f_i)[:, 1].tolist(), y_i.tolist()))
    return out

def _auc_of(grouped: list[tuple[list[float], list[bool]]]) -> float:
    a = auc([s for sc, _ in grouped for s in sc], [b for _, lb in grouped for b in lb])
    return round(max(a, 1 - a), 3) if a == a else float("nan")

def decoy_id(
    problem: str = "mis",
    family: str = "er",
    n: int = 14,
    n_decoy: int = 6,
    o: int = 4,
    decoy_scheme: str = "naive",
    method: str = "adaptive",
    p_decoy: float = 0.3,
    seeds: int = 10,
) -> dict[str, Any]:

    per_instance = [
        batch_features(
            problem=problem,
            family=family,
            n=n,
            n_decoy=n_decoy,
            o=o,
            decoy_scheme=decoy_scheme,
            method=method,
            p_decoy=p_decoy,
            seed=s,
        )
        for s in range(seeds)
    ]
    x_all = np.vstack([f for f, _ in per_instance])
    y_all = np.concatenate([lab for _, lab in per_instance])

    # per-channel identifiability (no learning at all)
    single = {}
    for j, name in enumerate(FEATURES):
        a = auc(x_all[:, j].tolist(), y_all.tolist())
        single[name] = round(max(a, 1 - a), 3) if a == a else float("nan")

    logistic = _cv_scores(per_instance, "logistic")
    ci = _bootstrap_ci(logistic)
    return {
        "problem": problem,
        "decoy_scheme": decoy_scheme,
        "family": family,
        "n_instances": seeds,
        "n_scored": len(y_all),
        "decoy_rate": round(float(y_all.mean()), 3),
        "p_decoy": p_decoy,
        **{f"auc_{k}": v for k, v in single.items()},
        "auc_logistic": _auc_of(logistic),
        "auc_logistic_lo": ci[0],
        "auc_logistic_hi": ci[1],
        "p_vs_chance": round(_perm_pvalue(logistic), 4),
        # NOT 0.5: max(a,1-a) is biased upward under the null. Print it beside every AUC.
        "chance_floor": chance_floor(int(y_all.sum()), int((~y_all).sum())),
        "auc_boosted": _auc_of(_cv_scores(per_instance, "boosted")),
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.decoy_id")
    parser.add_argument("--problem", default="mis")
    parser.add_argument("--n", type=int, default=14)
    parser.add_argument("--n-decoy", type=int, default=6)
    parser.add_argument("--o", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args(argv)

    method = "adaptive" if args.problem == "mis" else "spike"
    header = (
        f"{'family':<11}{'scheme':<16}{'rec_deg':>9}{'rec_clust':>10}{'rec_tri':>8}"
        f"{'max_jacc':>9}{'logistic':>10}{'FLOOR':>8}{'95% CI':>16}{'p':>8}"
    )
    print(f"[decoy design space | {args.problem} n={args.n} +{args.n_decoy} | o={args.o}]")
    print("AUC 0.5 = camouflage holds; 1.0 = decoys fully exposed. Leave-one-instance-out CV.")
    print()
    print("Each scheme fixes the channel the previous one leaked through:")
    print("  naive          - uniform attachment; leaks density unless p_decoy == host p")
    print("  degree_matched - matches marginal degree; still leaks local clustering")
    print("  clone          - copies a real neighbourhood: inherits degree AND clustering,")
    print("                   model-free. Does it leave a signature of its own?")
    print("  clone_perturbed- clone with 30% of the copied edges rewired")
    print(header)
    print("-" * len(header))
    for family in ("er", "geometric", "sbm", "complete"):
        for scheme in DECOY_SCHEMES:
            try:
                r = decoy_id(
                    problem=args.problem,
                    family=family,
                    n=args.n,
                    n_decoy=args.n_decoy,
                    o=args.o,
                    decoy_scheme=scheme,
                    method=method,
                    p_decoy=0.3,
                    seeds=args.seeds,
                )
            except ValueError:
                # model_matched needs the host's latent parameters; only geometric carries them
                print(f"{family:<11}{scheme:<16}{'— host carries no latent generator —':>46}")
                continue
            ci = f"[{r['auc_logistic_lo']:.3f}, {r['auc_logistic_hi']:.3f}]"
            print(
                f"{family:<11}{scheme:<16}{r['auc_rec_degree']:>9.3f}{r['auc_rec_clust']:>10.3f}"
                f"{r['auc_rec_tri']:>8.3f}{r['auc_max_jacc']:>9.3f}"
                f"{r['auc_logistic']:>10.3f}{r['chance_floor']:>8.3f}{ci:>16}"
                f"{r['p_vs_chance']:>8.4f}"
            )
        print()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
