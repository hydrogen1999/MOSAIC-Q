from __future__ import annotations

import argparse
import math
from typing import Any

import networkx as nx
import numpy as np

from mosaic_q.attack import ChainInferConfig, infer_chains
from mosaic_q.attack.support import refuted_chain_edges
from mosaic_q.embedding import embed_problem
from mosaic_q.embedding.embed import Edge, EmbeddedIsing, GroundTruthEmbedding
from mosaic_q.hardware import scale_factor
from mosaic_q.metrics import edge_prf, recovered_logical_edges
from mosaic_q.problems import maxcut_ising

METHODS = ("naive", "adaptive", "spike")

def _chain_edges(ei: EmbeddedIsing, gt: GroundTruthEmbedding) -> set[Edge]:
    q2l = gt.qubit_to_logical()
    return {e for e in ei.J if q2l.get(e[0]) is not None and q2l[e[0]] == q2l.get(e[1])}

def torque_requirement(gt: GroundTruthEmbedding) -> dict[int, float]:

    load: dict[int, float] = {}
    for v in gt.embedding:
        load[v] = sum(abs(w) for (a, b), w in gt.logical_J.items() if v in (a, b))
    return load

def frontier_cell(
    n: int = 24,
    mean_degree: float = 4.0,
    weight_range: float = 20.0,
    m: int = 6,
    policy: str = "utc",
    ice_sigma: float = 0.02,
    seed: int = 0,
) -> dict[str, Any]:

    p = min(1.0, mean_degree / (n - 1))
    graph = nx.gnp_random_graph(n, p, seed=seed)
    if graph.number_of_edges() == 0:
        return {}
    low, high = 1.0, weight_range
    logical = maxcut_ising(graph, weights="logunif", seed=seed, low=low, high=high)

    ei, gt = embed_problem(logical, "pegasus", m, None, seed)
    chain_edges = _chain_edges(ei, gt)
    if not chain_edges:
        return {}

    j_prob = [abs(w) for e, w in ei.J.items() if e not in chain_edges]
    j_chain = [abs(w) for e in chain_edges for w in [ei.J[e]]]
    rms = float(np.sqrt(np.mean(np.square(j_prob)))) if j_prob else 0.0
    utc = float(np.mean(j_chain))

    # how much of the problem's own bulk sits ABOVE the chain? that is the hiding room.
    above = sum(1 for v in j_prob if v > utc) / len(j_prob) if j_prob else 0.0

    # attacker retuned per cell: best method wins, and we record which
    best_f1, best_method = -1.0, "none"
    for method in METHODS:
        chains = infer_chains(ei, ChainInferConfig(method=method))
        rec = recovered_logical_edges(ei, chains, gt)
        _precision, _recall, f1 = edge_prf(rec, set(gt.logical_J))
        if f1 > best_f1:
            best_f1, best_method = f1, method

    # the support channel: magnitude-free, so no chain-strength policy touches it
    refuted = refuted_chain_edges(ei)
    prob_edges = set(ei.J) - chain_edges
    support_power = len(refuted & prob_edges) / len(prob_edges) if prob_edges else float("nan")
    support_sound = not (refuted & chain_edges)

    # PHYSICAL VALIDITY. Widening the weight range is the only way to push a chain toward the
    # problem's bulk, but auto_scale divides everything by max|coef|/range, so a wide range
    # drives the SMALLEST couplings under the analog noise floor. A cell where the weakest
    # coupling the QPU implements is below ICE is not private — the problem is simply not
    # being solved. Reporting privacy there would be "privacy by destroying the problem".
    alpha = scale_factor(ei)
    weakest_implemented = min(j_prob) / alpha if j_prob else 0.0
    return {
        "n": n,
        "mean_degree": float(np.mean([d for _, d in graph.degree()])),
        "weight_range": weight_range,
        "ln_range": math.log(weight_range),
        "policy": policy,
        "utc": round(utc, 3),
        "max_j_problem": round(max(j_prob), 3) if j_prob else 0.0,
        "utc_over_max": round(utc / max(j_prob), 3) if j_prob else float("nan"),
        "rms": round(rms, 3),
        "frac_problem_above_chain": round(above, 3),
        "alpha": round(alpha, 3),
        "weakest_implemented": weakest_implemented,
        "physically_valid": weakest_implemented > ice_sigma,
        "attack_f1": round(best_f1, 3),
        "winning_method": best_method,
        "support_refuted_frac": round(support_power, 3),
        "support_sound": support_sound,
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.nogo_frontier")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args(argv)

    print("Frontier over (mean degree, weight range) — the axis that decides whether a chain")
    print("can hide in the problem's own bulk. A chain hides only where d < ln(R).")
    print()
    header = (
        f"{'d-bar':>6}{'range':>8}{'ln R':>7}{'d<lnR':>7}{'UTC/maxJ':>10}{'%prob>chain':>12}"
        f"{'weakest impl':>14}{'PHYSICAL':>10}{'attack F1':>11}{'winner':>9}{'support':>9}"
    )
    print(header)
    print("-" * len(header))
    for mean_degree in (3.0, 6.0, 12.0):
        for weight_range in (20.0, 1e4, 1e8):
            rows = [
                frontier_cell(
                    n=args.n,
                    mean_degree=mean_degree,
                    weight_range=weight_range,
                    m=args.m,
                    seed=s,
                )
                for s in range(args.seeds)
            ]
            rows = [r for r in rows if r]
            if not rows:
                continue
            agg = {
                k: float(np.mean([r[k] for r in rows]))
                for k in (
                    "mean_degree",
                    "utc_over_max",
                    "frac_problem_above_chain",
                    "weakest_implemented",
                    "attack_f1",
                    "support_refuted_frac",
                )
            }
            winners = {r["winning_method"] for r in rows}
            assert all(r["support_sound"] for r in rows), "support detector unsound"
            valid = all(r["physically_valid"] for r in rows)
            hides = agg["mean_degree"] < math.log(weight_range)
            print(
                f"{agg['mean_degree']:>6.1f}{weight_range:>8.0e}{math.log(weight_range):>7.1f}"
                f"{('yes' if hides else 'no'):>7}"
                f"{agg['utc_over_max']:>10.2f}{agg['frac_problem_above_chain']:>11.1%}"
                f"{agg['weakest_implemented']:>14.2e}{('ok' if valid else 'DEAD'):>10}"
                f"{agg['attack_f1']:>11.3f}"
                f"{'/'.join(sorted(winners)):>9}{agg['support_refuted_frac']:>8.1%}"
            )
    print()
    print("'weakest impl' = smallest problem coupler the QPU actually programs, after")
    print("auto_scale. DEAD = it is below the ICE floor (0.02): the cell buys 'privacy' only")
    print("by ceasing to solve the problem, so its attack F1 is not a privacy result.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
