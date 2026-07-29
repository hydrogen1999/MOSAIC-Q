from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from mosaic_q.applayer import add_degree_matched_decoys, add_logical_decoys
from mosaic_q.attack import ChainInferConfig, contract, infer_chains
from mosaic_q.data import load_graph
from mosaic_q.embedding import embed_problem
from mosaic_q.metrics import match_chains
from mosaic_q.problems import maxcut_ising, mis_ising

def auc(scores: list[float], labels: list[bool]) -> float:

    positives = [s for s, flag in zip(scores, labels, strict=True) if flag]
    negatives = [s for s, flag in zip(scores, labels, strict=True) if not flag]
    if not positives or not negatives:
        return float("nan")
    total = 0.0
    for p in positives:
        for n in negatives:
            total += 1.0 if p > n else (0.5 if p == n else 0.0)
    return total / (len(positives) * len(negatives))

def degree_leak(
    family: str = "er",
    n: int = 20,
    n_decoy: int = 6,
    p_decoy: float = 0.3,
    m: int = 6,
    problem: str = "mis",
    decoy_scheme: str = "naive",
    method: str = "adaptive",
    seed: int = 0,
) -> dict[str, Any]:

    real = load_graph(family, seed=seed, n=n)
    if decoy_scheme == "naive":
        full, decoys = add_logical_decoys(real, n_decoy, seed, p_decoy)
    else:
        full, decoys = add_degree_matched_decoys(real, n_decoy, seed)

    logical = (
        mis_ising(full) if problem == "mis" else maxcut_ising(full, weights=problem, seed=seed)
    )
    ei, gt = embed_problem(logical, "pegasus", m, None, seed)

    # (a) mechanism, with the key
    variables = sorted(gt.embedding)
    true_len = [float(len(gt.embedding[v])) for v in variables]
    degrees = [float(full.degree(v)) for v in variables]
    corr = (
        float(np.corrcoef(true_len, degrees)[0, 1])
        if len({*true_len}) > 1 and len({*degrees}) > 1
        else float("nan")
    )

    # (b) what a keyless adversary actually recovers
    chains = infer_chains(ei, ChainInferConfig(method=method))
    matched = match_chains(chains, gt)  # scoring only — the attack never sees this
    recovered_degree: dict[int, int] = dict.fromkeys(range(len(chains)), 0)
    for a, b in contract(ei, chains):
        recovered_degree[a] += 1
        recovered_degree[b] += 1

    lens: list[float] = []
    degs: list[float] = []
    flags: list[bool] = []
    for i, chain in enumerate(chains):
        variable = matched[i]
        if variable < 0:
            continue  # unmatched/synthetic chain
        lens.append(float(len(chain)))
        degs.append(float(recovered_degree[i]))
        flags.append(variable in decoys)

    auc_len = auc(lens, flags)
    auc_deg = auc(degs, flags)
    return {
        "problem": problem,
        "family": family,
        "n": n,
        "n_decoy": n_decoy,
        "decoy_scheme": decoy_scheme,
        "corr_chainlen_degree": round(corr, 3),
        "auc_from_chain_len": round(auc_len, 3),
        "auc_from_recovered_degree": round(auc_deg, 3),
        "identifiability_len": round(max(auc_len, 1 - auc_len), 3),
        "identifiability_deg": round(max(auc_deg, 1 - auc_deg), 3),
        "n_scored": len(flags),
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.degree_leak")
    parser.add_argument("--problem", default="mis")
    parser.add_argument("--family", default="er")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--n-decoy", type=int, default=6)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args(argv)

    header = (
        f"{'scheme':<16}{'corr(len,deg)':>15}{'AUC len':>9}{'AUC deg':>9}"
        f"{'ident len':>11}{'ident deg':>11}"
    )
    print(f"[{args.problem} / {args.family} n={args.n} +{args.n_decoy} decoys]")
    print(header)
    print("-" * len(header))
    for scheme in ("naive", "degree_matched"):
        rows = [
            degree_leak(
                family=args.family,
                n=args.n,
                n_decoy=args.n_decoy,
                m=args.m,
                problem=args.problem,
                decoy_scheme=scheme,
                seed=s,
            )
            for s in range(args.seeds)
        ]
        agg = {
            k: float(np.nanmean([r[k] for r in rows]))
            for k in (
                "corr_chainlen_degree",
                "auc_from_chain_len",
                "auc_from_recovered_degree",
                "identifiability_len",
                "identifiability_deg",
            )
        }
        print(
            f"{scheme:<16}{agg['corr_chainlen_degree']:>15.3f}"
            f"{agg['auc_from_chain_len']:>9.3f}{agg['auc_from_recovered_degree']:>9.3f}"
            f"{agg['identifiability_len']:>11.3f}{agg['identifiability_deg']:>11.3f}"
        )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
