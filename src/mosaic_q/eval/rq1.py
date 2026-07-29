from __future__ import annotations

import argparse
from typing import Any

import networkx as nx

from mosaic_q.attack import ChainInferConfig, infer_chains
from mosaic_q.embedding import (
    EmbeddedIsing,
    GroundTruthEmbedding,
    add_decoys,
    embed_problem,
    physical_gauge,
    randomize_chain_strength,
)
from mosaic_q.metrics import chain_accuracy, edge_prf, recovered_logical_edges
from mosaic_q.problems import maxcut_ising

REGIMES = ("clean", "randomize", "gauge", "gauge+randomize", "gauge+randomize+decoys")
METHODS = ("naive", "adaptive", "spike")

def apply_regime(
    ei: EmbeddedIsing, gt: GroundTruthEmbedding, regime: str, sigma: float, seed: int
) -> EmbeddedIsing:

    if "randomize" in regime:
        ei = randomize_chain_strength(ei, gt, sigma=sigma, seed=seed)
    if "gauge" in regime:
        ei, _ = physical_gauge(ei, seed=seed)
    if "decoys" in regime:
        ei = add_decoys(ei, n_decoy_nodes=4, chain_strength=gt.chain_strength, seed=seed)
    return ei

def run_rq1(
    n: int = 6,
    m: int = 3,
    chain_strength: float | None = None,
    sigma: float = 0.5,
    seed: int = 0,
    regimes: tuple[str, ...] = REGIMES,
) -> list[dict[str, Any]]:

    graph = nx.complete_graph(n)
    base_ei, gt = embed_problem(maxcut_ising(graph), "pegasus", m, chain_strength, seed)
    truth = set(gt.logical_J)
    rows: list[dict[str, Any]] = []
    for regime in regimes:
        ei = apply_regime(base_ei, gt, regime, sigma, seed)
        for method in METHODS:
            chains = infer_chains(ei, ChainInferConfig(method=method))
            edges = recovered_logical_edges(ei, chains, gt)
            precision, recall, f1 = edge_prf(edges, truth)
            rows.append(
                {
                    "regime": regime,
                    "method": method,
                    "precision": round(precision, 3),
                    "recall": round(recall, 3),
                    "edge_f1": round(f1, 3),
                    "chain_acc": round(chain_accuracy(chains, gt), 3),
                    "n_chains": len(chains),
                }
            )
    return rows

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.rq1", description="RQ1: naive vs MOSAIC-Q")
    parser.add_argument("--n", type=int, default=6, help="logical graph size (complete graph)")
    parser.add_argument("--m", type=int, default=3, help="Pegasus size parameter")
    parser.add_argument(
        "--chain-strength",
        type=float,
        default=None,
        help="default: Ocean's uniform_torque_compensation",
    )
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rows = run_rq1(
        n=args.n, m=args.m, chain_strength=args.chain_strength, sigma=args.sigma, seed=args.seed
    )
    header = (
        f"{'regime':<26}{'method':<10}{'prec':>6}{'rec':>7}{'F1':>7}{'chainAcc':>10}{'chains':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['regime']:<26}{row['method']:<10}"
            f"{row['precision']:>6}{row['recall']:>7}{row['edge_f1']:>7}"
            f"{row['chain_acc']:>10}{row['n_chains']:>8}"
        )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
