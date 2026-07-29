from __future__ import annotations

import argparse
from typing import Any

import dimod
import networkx as nx
from dwave import embedding as dwave_embedding
from dwave.samplers import SimulatedAnnealingSampler

from mosaic_q.embedding import EmbeddedIsing, embed_problem, randomize_chain_strength
from mosaic_q.problems import maxcut_ising

SIGMAS = (0.0, 0.3, 0.5, 0.8)

def physical_bqm(ei: EmbeddedIsing) -> dimod.BinaryQuadraticModel:

    return dimod.BinaryQuadraticModel(ei.h, ei.J, 0.0, dimod.SPIN)

def probe_chain_strength_utility(
    n: int = 20,
    m: int = 6,
    chain_strength: float | None = None,
    sigmas: tuple[float, ...] = SIGMAS,
    num_reads: int = 200,
    seed: int = 0,
) -> list[dict[str, Any]]:

    graph = nx.complete_graph(n)
    logical = maxcut_ising(graph)
    ei, gt = embed_problem(logical, "pegasus", m, chain_strength, seed)
    sampler = SimulatedAnnealingSampler()

    reference = sampler.sample(logical, num_reads=num_reads, seed=seed)
    best_energy = float(reference.first.energy)

    rows: list[dict[str, Any]] = []
    for sigma in sigmas:
        obfuscated = (
            ei if sigma == 0.0 else randomize_chain_strength(ei, gt, sigma=sigma, seed=seed)
        )
        target = sampler.sample(physical_bqm(obfuscated), num_reads=num_reads, seed=seed)
        unembedded = dwave_embedding.unembed_sampleset(
            target, gt.embedding, logical, chain_break_fraction=True
        )
        energies = unembedded.record.energy
        rows.append(
            {
                "sigma": sigma,
                "chain_break_frac": round(float(unembedded.record.chain_break_fraction.mean()), 3),
                "p_optimal": round(float((energies <= best_energy + 1e-9).mean()), 3),
                "mean_energy": round(float(energies.mean()), 2),
                "best_found": round(float(energies.min()), 2),
                "logical_best": best_energy,
            }
        )
    return rows

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mosaic_q.eval.utility", description="RQ2 slice: utility cost of chain-strength noise"
    )
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument(
        "--chain-strength",
        type=float,
        default=None,
        help="default: Ocean's uniform_torque_compensation",
    )
    parser.add_argument("--num-reads", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rows = probe_chain_strength_utility(
        n=args.n,
        m=args.m,
        chain_strength=args.chain_strength,
        num_reads=args.num_reads,
        seed=args.seed,
    )
    header = (
        f"{'sigma':>6}{'chainBreak':>12}{'p_optimal':>11}{'meanE':>9}{'bestE':>8}{'trueBest':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['sigma']:>6}{row['chain_break_frac']:>12}{row['p_optimal']:>11}"
            f"{row['mean_energy']:>9}{row['best_found']:>8}{row['logical_best']:>10}"
        )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
