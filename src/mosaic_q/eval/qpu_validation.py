from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import dimod
import networkx as nx
import numpy as np
from dwave.embedding.chain_strength import uniform_torque_compensation

from mosaic_q.attack import ChainInferConfig, deaggregate, infer_chains
from mosaic_q.embedding import embed_problem
from mosaic_q.leap import BudgetExceeded, GuardedSampler, QpuBudget
from mosaic_q.problems import mis_ising

def _physical(ei: Any) -> Any:
    return dimod.BinaryQuadraticModel.from_ising(dict(ei.h), dict(ei.J))

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.qpu_validation")
    parser.add_argument("--cap", type=float, required=True, help="hard QPU-second cap")
    parser.add_argument("--solver", default=None, help="default: first QPU the token reaches")
    parser.add_argument("--hardware", default="advantage_system4")
    parser.add_argument("--reads", type=int, default=1000)
    parser.add_argument("--ledger", default="results/qpu_ledger.json")
    parser.add_argument("--dry-run", action="store_true", help="plan only; submits nothing")
    args = parser.parse_args(argv)

    from dwave.embedding import chain_break_frequency, unembed_sampleset
    from dwave.system import DWaveSampler

    token = os.environ.get("DWAVE_API_TOKEN")
    if not token:
        raise SystemExit("set DWAVE_API_TOKEN (never write it to a file)")

    budget = QpuBudget(
        limit_seconds=args.cap, ledger_path=Path(args.ledger), label="qpu-validation"
    )
    qpu = None if args.dry_run else DWaveSampler(token=token, solver=args.solver)
    guard = GuardedSampler(qpu, budget, dry_run=args.dry_run, default_num_reads=args.reads)

    print(f"cap {budget.limit_seconds:.2f}s | spent {budget.spent_seconds():.3f}s")
    print(f"plan: {guard.plan(submissions=36, num_reads=args.reads)}")
    if args.dry_run:
        print("dry run: nothing submitted, nothing charged")
        return 0
    print(f"solver: {qpu.solver.id}\n")  # type: ignore[union-attr]

    # ---------------------------------------------------------------- C1
    print("=== C1: chain break AND solution quality vs chain strength ===")
    print("SA claims stronger is strictly better. Ask the machine.")
    print(f"{'kappa':>7}{'chain J':>10}{'chain break':>13}{'mean energy':>13}{'p(optimal)':>12}")
    print("-" * 55)
    graph = nx.gnp_random_graph(20, 0.25, seed=0)
    logical = mis_ising(graph)
    utc = float(uniform_torque_compensation(logical))
    exact: Any = dimod.ExactSolver
    optimum = float(exact().sample(logical).first.energy)
    try:
        for kappa in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            rows = []
            for seed in range(5):
                ei, gt = embed_problem(logical, args.hardware, 0, kappa * utc, seed)
                ss = guard.sample(
                    _physical(ei),
                    note=f"C1 k={kappa} s={seed}",
                    num_reads=args.reads,
                    auto_scale=True,
                    answer_mode="raw",
                )
                emb = {v: list(c) for v, c in gt.embedding.items()}
                cbf = float(np.mean(chain_break_frequency(ss, emb)))
                lg = unembed_sampleset(ss, emb, logical, chain_break_method=None)
                e = np.asarray(lg.record.energy, dtype=float)
                rows.append((cbf, e.mean(), float(np.mean(np.isclose(e, optimum)))))
            m = [float(np.mean([r[i] for r in rows])) for i in range(3)]
            print(f"{kappa:>7.2f}{kappa * utc:>10.3f}{m[0]:>12.1%}{m[1]:>13.3f}{m[2]:>12.3f}")
    except BudgetExceeded as exc:
        print(f"\nBUDGET STOP (nothing sent): {exc}")
    print(f"\n{budget.summary()}")

    # ---------------------------------------------------------------- C2
    print("\n=== C2: does the KEYLESS-recovered problem anneal to the client's answer? ===")
    print(f"{'seed':>5}{'orig best':>11}{'recovered best':>16}{'exact opt':>11}{'agree':>7}")
    print("-" * 50)
    try:
        for seed in range(3):
            lg = mis_ising(nx.gnp_random_graph(16, 0.25, seed=seed))
            opt = float(exact().sample(lg).first.energy)
            ei, gt = embed_problem(lg, args.hardware, 0, None, seed)
            ss = guard.sample(
                _physical(ei), note=f"C2 orig s={seed}", num_reads=args.reads, auto_scale=True
            )
            orig = unembed_sampleset(ss, {v: list(c) for v, c in gt.embedding.items()}, lg).first

            chains = infer_chains(ei, ChainInferConfig(method="adaptive"))
            rec_h, rec_J = deaggregate(ei, chains)
            recovered = dimod.BinaryQuadraticModel.from_ising(dict(rec_h), dict(rec_J))
            ei2, gt2 = embed_problem(recovered, args.hardware, 0, None, seed)
            ss2 = guard.sample(
                _physical(ei2), note=f"C2 rec s={seed}", num_reads=args.reads, auto_scale=True
            )
            rec = unembed_sampleset(
                ss2, {v: list(c) for v, c in gt2.embedding.items()}, recovered
            ).first

            order = sorted(lg.variables, key=str)
            order2 = sorted(recovered.variables, key=str)
            a = [orig.sample[v] for v in order]
            b = [rec.sample[v] for v in order2]
            agree = a == b or a == [-s for s in b]  # recovery is up to a global gauge
            print(f"{seed:>5}{orig.energy:>11.3f}{rec.energy:>16.3f}{opt:>11.3f}{str(agree):>7}")
    except BudgetExceeded as exc:
        print(f"\nBUDGET STOP (nothing sent): {exc}")

    print(f"\n{budget.summary()}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
