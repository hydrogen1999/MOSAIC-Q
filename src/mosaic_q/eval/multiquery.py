from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from mosaic_q.applayer import add_logical_decoys, topology_trim, value_guard
from mosaic_q.attack import ChainInferConfig, deaggregate, infer_chains
from mosaic_q.data import load_graph
from mosaic_q.embedding import embed_problem, embed_with
from mosaic_q.eval.degree_leak import auc
from mosaic_q.metrics import match_chains
from mosaic_q.problems import maxcut_ising, mis_ising

def _logical(graph: Any, problem: str, seed: int) -> Any:
    if problem == "mis":
        return mis_ising(graph)
    return maxcut_ising(graph, weights=problem, seed=seed)

def _column_relerr(a_hat: np.ndarray, a_true: np.ndarray) -> float:

    o = a_true.shape[1]
    used: set[int] = set()
    worst = 0.0
    for j in range(o):
        target = a_true[:, j]
        denom = float(np.linalg.norm(target)) or 1.0
        best = float("inf")
        best_k = -1
        for k in range(o):
            if k in used:
                continue
            col = a_hat[:, k]
            cc = float(col @ col) or 1.0
            alpha = float(target @ col) / cc  # best scalar (carries the sign)
            e = float(np.linalg.norm(alpha * col - target)) / denom
            if e < best:
                best, best_k = e, k
        used.add(best_k)
        worst = max(worst, best)
    return worst

def _ica_coupling_error(
    centred: np.ndarray,
    index_of: dict[int, int],
    retained: list[int],
    decoys: set[int],
    trimmed: list[int],
    logical: Any,
) -> tuple[float, int]:

    real = [v for v in retained if v not in decoys and v in index_of]
    if len(trimmed) == 0 or len(real) == 0 or len(centred) <= len(trimmed):
        return float("nan"), 0
    cols = [index_of[v] for v in real]
    x = centred[:, cols]  # 2^o x |real|
    a_true = np.array(
        [[float(logical.quadratic.get((min(v, k), max(v, k)), 0.0)) for k in trimmed] for v in real]
    )
    # Recovery is exact IFF this has full column rank. A trimmed variable with too few retained
    # neighbours makes its column dependent, and its coupling is then entangled with another's —
    # a genuine identifiability boundary, not an estimator failure. rank == o => exact.
    rank_deficit = len(trimmed) - int(np.linalg.matrix_rank(a_true)) if np.any(a_true) else len(
        trimmed
    )
    if not np.any(a_true):
        return float("nan"), rank_deficit
    a_hat = _robust_ica_mixing(x, len(trimmed))
    if a_hat is None:
        return float("nan"), rank_deficit
    return _column_relerr(a_hat, a_true), rank_deficit

def _robust_ica_mixing(x: np.ndarray, o: int, restarts: int = 16) -> np.ndarray | None:

    from sklearn.decomposition import FastICA

    best_mixing, best_q = None, float("inf")
    for r in range(restarts):
        try:
            ica = FastICA(
                n_components=o, whiten="unit-variance", max_iter=6000, tol=1e-12, random_state=r
            )
            sources = ica.fit_transform(x)
        except Exception:  # noqa: BLE001 - a failed restart is skipped, not fatal
            continue
        mags = np.abs(sources)
        # |s| should be constant (all sources +/-1); its spread per component measures the miss
        q = float(np.max(np.std(mags, axis=0) / (np.mean(mags, axis=0) + 1e-12)))
        if q < best_q:
            best_q, best_mixing = q, np.asarray(ica.mixing_)
    return best_mixing

def multiquery_attack(
    problem: str = "mis",
    family: str = "er",
    n: int = 14,
    o: int = 4,
    m: int = 6,
    use_value_guard: bool = True,
    n_decoy: int = 0,
    method: str = "adaptive",
    seed: int = 0,
) -> dict[str, Any]:

    real_graph = load_graph(family, seed=seed, n=n)
    if n_decoy:
        graph, decoys = add_logical_decoys(real_graph, n_decoy, seed)
    else:
        graph, decoys = real_graph, set()
    logical = _logical(graph, problem, seed)
    trimmed, subproblems, _assignments = topology_trim(logical, o, seed)

    # One template embedding, reused across the family — Enigma's own recommendation.
    _, template_gt = embed_problem(subproblems[0], "pegasus", m, None, seed)
    embedding = template_gt.embedding

    submissions = []
    for index, sub in enumerate(subproblems):
        obfuscated, _tau = value_guard(sub, seed * 1000 + index) if use_value_guard else (sub, 1.0)
        ei, _gt = embed_with(obfuscated, embedding, "pegasus", m, None)
        submissions.append(ei)

    # ---------------- keyless attack ----------------
    chains = infer_chains(submissions[0], ChainInferConfig(method=method))
    rows: list[list[float]] = []
    for ei in submissions:
        rec_h, rec_J = deaggregate(ei, chains)
        # ValueGuard's tau is a global scalar; the retained-retained couplings are invariant
        # across the family, so normalising by their max removes it exactly.
        scale = max((abs(w) for w in rec_J.values()), default=1.0)
        rows.append([rec_h.get(i, 0.0) / scale for i in range(len(chains))])
    observed = np.array(rows, dtype=float)

    recovered_h = observed.mean(axis=0)  # z cancels over the full hypercube
    centred = observed - recovered_h
    recovered_gram = centred.T @ centred / len(observed)

    # ---------------- scoring (uses the key; the attack never did) ----------------
    matched = match_chains(chains, template_gt)
    retained = [v for v in sorted(logical.variables) if v not in trimmed]
    true_retained_J = [
        abs(w) for (a, b), w in logical.quadratic.items() if a in retained and b in retained
    ]
    norm = max(true_retained_J, default=1.0)

    h_errors: list[float] = []
    gram_pairs: list[tuple[float, float]] = []
    index_of: dict[int, int] = {}
    h_scores: list[float] = []
    gram_scores: list[float] = []
    decoy_flags: list[bool] = []
    for i in range(len(chains)):
        variable = matched[i]
        if variable in retained:
            index_of[variable] = i
            # Can the batch itself tell decoys from real variables? The Gram diagonal
            # (sum_k J_ik^2 over the TRIMMED k) is a signal no single submission carries:
            # trimming is exactly what destroyed those couplings.
            h_scores.append(abs(float(recovered_h[i])))
            gram_scores.append(float(recovered_gram[i][i]))
            decoy_flags.append(variable in decoys)
            if variable in decoys:
                continue  # score recovery of the REAL problem only
            true_h = float(logical.linear.get(variable, 0.0)) / norm
            if abs(true_h) > 1e-9:
                h_errors.append(abs(recovered_h[i] - true_h) / abs(true_h))

    # true Gram of the trimmed couplings: G[u][v] = sum_k J_uk J_vk / norm^2
    for u in retained:
        for v in retained:
            if u not in index_of or v not in index_of:
                continue
            true_g = 0.0
            for k in trimmed:
                juk = logical.quadratic.get((min(u, k), max(u, k)), 0.0)
                jvk = logical.quadratic.get((min(v, k), max(v, k)), 0.0)
                true_g += float(juk) * float(jvk)
            true_g /= norm * norm
            gram_pairs.append((recovered_gram[index_of[u]][index_of[v]], true_g))

    gram_true = np.array([t for _, t in gram_pairs])
    gram_rec = np.array([r for r, _ in gram_pairs])
    denom = float(np.abs(gram_true).max()) or 1.0
    gram_err = float(np.abs(gram_rec - gram_true).max() / denom)
    gram_corr = (
        float(np.corrcoef(gram_rec, gram_true)[0, 1])
        if len(set(gram_true.tolist())) > 1
        else float("nan")
    )

    def _ident(scores: list[float]) -> float:
        if not decoys:
            return float("nan")
        a = auc(scores, decoy_flags)
        return round(max(a, 1 - a), 3) if a == a else float("nan")

    # The Gram is the covariance's limit; ICA on the raw 2^o observations recovers the trimmed
    # couplings THEMSELVES, up to gauge — this is what makes it exact recovery, not just A A^T.
    ica_err, rank_deficit = _ica_coupling_error(
        centred, index_of, retained, decoys, trimmed, logical
    )

    return {
        "problem": problem,
        "n": n,
        "o": o,
        "n_decoy": len(decoys),
        "coupling_ica_relerr": round(ica_err, 6) if ica_err == ica_err else float("nan"),
        "coupling_rank_deficit": rank_deficit,  # 0 => J_{R,T} full rank => recovery exact
        "n_submissions": len(subproblems),
        "value_guard": use_value_guard,
        "median_h_rel_err": round(float(np.median(h_errors)), 6) if h_errors else float("nan"),
        "max_h_rel_err": round(float(np.max(h_errors)), 6) if h_errors else float("nan"),
        "gram_max_rel_err": round(gram_err, 6),
        "gram_corr": round(gram_corr, 4),
        "ident_from_h": _ident(h_scores),
        "ident_from_gram_diag": _ident(gram_scores),
        "n_retained_scored": len(h_errors),
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.multiquery")
    parser.add_argument("--problem", default="mis")
    parser.add_argument("--family", default="er")
    parser.add_argument("--n", type=int, default=14)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument("--n-decoy", type=int, default=6)
    parser.add_argument("--method", default="adaptive", help="adaptive | spike | naive")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    header = (
        f"{'o':>3}{'#subs':>7}{'VGuard':>8}{'decoys':>8}{'med h relErr':>14}"
        f"{'max h relErr':>14}{'gram relErr':>13}{'ident|h':>9}{'ident|G':>9}"
    )
    print(
        f"[{args.problem} / {args.family} n={args.n} / method={args.method}]"
        "  attack = mean & covariance of the batch"
    )
    print(header)
    print("-" * len(header))
    for o in (2, 4, 6):
        for vg in (False, True):
            for nd in (0, args.n_decoy):
                r = multiquery_attack(
                    problem=args.problem,
                    family=args.family,
                    n=args.n,
                    o=o,
                    m=args.m,
                    use_value_guard=vg,
                    n_decoy=nd,
                    method=args.method,
                    seed=args.seed,
                )
                print(
                    f"{r['o']:>3}{r['n_submissions']:>7}{str(r['value_guard']):>8}"
                    f"{r['n_decoy']:>8}{r['median_h_rel_err']:>14.2e}"
                    f"{r['max_h_rel_err']:>14.2e}{r['gram_max_rel_err']:>13.2e}"
                    f"{r['ident_from_h']:>9.3f}{r['ident_from_gram_diag']:>9.3f}"
                )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
