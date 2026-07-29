from __future__ import annotations

import argparse
from typing import Any

import dimod
from dwave.embedding import unembed_sampleset
from dwave.samplers import SimulatedAnnealingSampler

from mosaic_q.attack import ChainInferConfig, infer_chains
from mosaic_q.data import load_graph
from mosaic_q.embedding import embed_problem, randomize_chain_strength
from mosaic_q.hardware import apply_scaling, inject_ice, problem_coupler_rms, scale_factor
from mosaic_q.metrics import edge_prf, recovered_logical_edges
from mosaic_q.problems import maxcut_ising, mis_ising

SIGMAS = (0.0, 0.3, 0.5, 0.8)
METHODS = ("adaptive", "spike")

def _logical(graph: Any, problem: str, seed: int) -> Any:
    if problem == "mis":
        return mis_ising(graph)
    return maxcut_ising(graph, weights=problem, seed=seed)

def frontier(
    problem: str = "mis",
    family: str = "complete",
    n: int = 20,
    m: int = 6,
    sigmas: tuple[float, ...] = SIGMAS,
    ice_sigma: float = 0.02,
    num_reads: int = 200,
    seed: int = 0,
) -> list[dict[str, Any]]:

    graph = load_graph(family, seed=seed, n=n)
    logical = _logical(graph, problem, seed)
    base, gt = embed_problem(logical, "pegasus", m, None, seed)
    sampler = SimulatedAnnealingSampler()
    best_energy = float(sampler.sample(logical, num_reads=num_reads, seed=seed).first.energy)
    truth = set(gt.logical_J)
    phys_to_logical = gt.qubit_to_logical()
    chain_edges = {
        e
        for e in base.J
        if phys_to_logical.get(e[0]) is not None
        and phys_to_logical.get(e[0]) == phys_to_logical.get(e[1])
    }

    rows: list[dict[str, Any]] = []
    for sigma in sigmas:
        submitted = (
            base if sigma == 0.0 else randomize_chain_strength(base, gt, sigma=sigma, seed=seed)
        )

        attack_f1 = 0.0
        for method in METHODS:
            chains = infer_chains(submitted, ChainInferConfig(method=method))
            f1 = edge_prf(recovered_logical_edges(submitted, chains, gt), truth)[2]
            attack_f1 = max(attack_f1, f1)

        alpha = scale_factor(submitted)
        scaled = apply_scaling(submitted, alpha)
        rms = problem_coupler_rms(scaled, chain_edges)
        noisy = inject_ice(scaled, ice_sigma, seed)
        physical = dimod.BinaryQuadraticModel(noisy.h, noisy.J, 0.0, dimod.SPIN)
        sampleset = sampler.sample(physical, num_reads=num_reads, seed=seed)
        unembedded = unembed_sampleset(sampleset, gt.embedding, logical, chain_break_fraction=True)
        p_optimal = float((unembedded.record.energy <= best_energy + 1e-9).mean())
        chain_break = float(unembedded.record.chain_break_fraction.mean())

        rows.append(
            {
                "sigma": sigma,
                "alpha": round(alpha, 3),
                "prob_rms_scaled": round(rms, 4),
                "snr_vs_ice": round(rms / ice_sigma, 2) if ice_sigma else float("inf"),
                "attack_f1": round(attack_f1, 3),
                "p_optimal": round(p_optimal, 3),
                "chain_break": round(chain_break, 3),
            }
        )
    return rows

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.hardware_frontier")
    parser.add_argument("--problem", default="mis", help="mis | unit | uniform | logunif")
    parser.add_argument("--family", default="complete")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument("--ice-sigma", type=float, default=0.02)
    parser.add_argument("--num-reads", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rows = frontier(
        problem=args.problem,
        family=args.family,
        n=args.n,
        m=args.m,
        ice_sigma=args.ice_sigma,
        num_reads=args.num_reads,
        seed=args.seed,
    )
    header = (
        f"{'sigma':>6}{'alpha':>8}{'probRMS':>10}{'SNRvsICE':>10}"
        f"{'attackF1':>10}{'p_opt':>8}{'chainBrk':>10}"
    )
    print(f"[{args.problem}] ICE sigma={args.ice_sigma}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['sigma']:>6}{row['alpha']:>8}{row['prob_rms_scaled']:>10}"
            f"{row['snr_vs_ice']:>10}{row['attack_f1']:>10}{row['p_optimal']:>8}"
            f"{row['chain_break']:>10}"
        )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
