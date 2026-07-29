from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from mosaic_q.applayer import add_logical_decoys, topology_trim, value_guard
from mosaic_q.data import load_graph
from mosaic_q.embedding import embed_problem
from mosaic_q.embedding.embed import Edge, GroundTruthEmbedding
from mosaic_q.hardware import problem_coupler_rms, scale_factor
from mosaic_q.problems import maxcut_ising, mis_ising

def _logical(graph: Any, problem: str, seed: int) -> Any:
    if problem == "mis":
        return mis_ising(graph)
    return maxcut_ising(graph, weights=problem, seed=seed)

def _chain_edges(gt: GroundTruthEmbedding) -> set[Edge]:

    edges: set[Edge] = set()
    for chain in gt.embedding.values():
        members = set(chain)
        for a in members:
            for b in members:
                if a < b:
                    edges.add((a, b))
    return edges

def compile_cost(
    problem: str = "mis",
    family: str = "er",
    n: int = 20,
    m: int = 6,
    scheme: str = "baseline",
    o: int = 4,
    n_decoy: int = 6,
    seed: int = 0,
) -> dict[str, Any]:

    graph = load_graph(family, seed=seed, n=n)
    if scheme in ("decoys", "all"):
        graph, _decoys = add_logical_decoys(graph, n_decoy, seed)
    logical = _logical(graph, problem, seed)

    calls = 1
    if scheme in ("trim", "all"):
        _trimmed, subproblems, _ = topology_trim(logical, o, seed)
        logical = subproblems[0]
        calls = len(subproblems)
    if scheme in ("value_guard", "all"):
        logical, _tau = value_guard(logical, seed)

    ei, gt = embed_problem(logical, "pegasus", m, None, seed)
    chain_edges = _chain_edges(gt)
    alpha = scale_factor(ei)
    rms = problem_coupler_rms(ei, chain_edges)
    qubits = len(ei.h)
    return {
        "scheme": scheme,
        "logical_vars": len(logical.variables),
        "logical_edges": len(logical.quadratic),
        "qubits": qubits,
        "max_chain": max((len(c) for c in gt.embedding.values()), default=0),
        "chain_strength": round(gt.chain_strength, 3),
        "alpha": round(alpha, 3),
        "calls": calls,
        "qubit_calls": qubits * calls,
        # what the QPU actually implements: problem couplers after the auto-scale divide.
        # This is the signal ICE competes with; smaller = closer to the noise floor.
        "eff_signal": rms / alpha,
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.applayer_cost")
    parser.add_argument("--problem", default="mis")
    parser.add_argument("--family", default="er")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument("--o", type=int, default=10)
    parser.add_argument("--n-decoy", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args(argv)

    header = (
        f"{'scheme':<12}{'vars':>6}{'edges':>7}{'qubits':>8}{'maxchain':>10}"
        f"{'alpha':>8}{'calls':>7}{'qubit*calls':>13}{'eff signal':>12}{'vs base':>9}"
    )
    print(f"[physical price of app-layer obfuscation | {args.problem} / {args.family} n={args.n}]")
    print(f"o={args.o} (Enigma's max), decoys={args.n_decoy}, {args.seeds} seeds")
    print(header)
    print("-" * len(header))
    base_signal = None
    for scheme in ("baseline", "value_guard", "trim", "decoys", "all"):
        rows = [
            compile_cost(
                problem=args.problem,
                family=args.family,
                n=args.n,
                m=args.m,
                scheme=scheme,
                o=args.o,
                n_decoy=args.n_decoy,
                seed=s,
            )
            for s in range(args.seeds)
        ]
        agg = {
            k: float(np.mean([r[k] for r in rows]))
            for k in (
                "logical_vars",
                "logical_edges",
                "qubits",
                "max_chain",
                "alpha",
                "calls",
                "qubit_calls",
                "eff_signal",
            )
        }
        if base_signal is None:
            base_signal = agg["eff_signal"]
        ratio = agg["eff_signal"] / base_signal if base_signal else float("nan")
        print(
            f"{scheme:<12}{agg['logical_vars']:>6.0f}{agg['logical_edges']:>7.0f}"
            f"{agg['qubits']:>8.0f}{agg['max_chain']:>10.1f}{agg['alpha']:>8.2f}"
            f"{agg['calls']:>7.0f}{agg['qubit_calls']:>13.0f}"
            f"{agg['eff_signal']:>12.4f}{ratio:>8.2f}x"
        )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
