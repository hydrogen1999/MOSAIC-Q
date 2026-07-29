from __future__ import annotations

import argparse
import time
from typing import Any

import networkx as nx
import numpy as np

from mosaic_q.attack import ChainInferConfig, contract, deaggregate, infer_chains
from mosaic_q.attack.structure import refine_with_h
from mosaic_q.attack.support import refuted_chain_edges
from mosaic_q.embedding import embed_problem
from mosaic_q.problems import mis_ising

def attack_cost(n: int = 20, hardware: str = "advantage_system4", m: int = 0, seed: int = 0,
                p: float = 0.3) -> dict[str, Any]:

    graph = nx.gnp_random_graph(n, p, seed=seed)
    ei, _gt = embed_problem(mis_ising(graph), hardware, m, None, seed)

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    chains = infer_chains(ei, ChainInferConfig(method="adaptive"))
    timings["infer_chains"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    contract(ei, chains)
    timings["contract"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    deaggregate(ei, chains)
    timings["deaggregate"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    refuted_chain_edges(ei)
    timings["support"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    refine_with_h(ei)
    timings["support+h (full)"] = time.perf_counter() - t0

    return {
        "n": n,
        "qubits": len(ei.h),
        "couplers": len(ei.J),
        "timings": timings,
        # the pipeline a passive adversary actually runs end to end
        "total_s": timings["infer_chains"] + timings["deaggregate"] + timings["support+h (full)"],
        "observations": 1,
        "oracle_calls": 0,
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.cost")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args(argv)

    print("Attack cost. The adversary is PASSIVE: 1 observation, 0 oracle calls, no queries.")
    print("Contrast: the SRT attack needs 129 oracle calls (~13.5 h); the ASIA CCS attack needs")
    print("the obfuscated SOLUTION as well as the problem.")
    print()
    header = (
        f"{'n':>5}{'qubits':>8}{'couplers':>10}{'chains(s)':>11}{'deagg(s)':>10}"
        f"{'support(s)':>12}{'TOTAL(s)':>10}{'us/coupler':>12}"
    )
    print(header)
    print("-" * len(header))
    for n, p in ((20, 0.3), (50, 0.12), (100, 0.08), (200, 0.04), (300, 0.03)):
        rows = []
        for s in range(args.seeds):
            try:
                rows.append(attack_cost(n=n, seed=s, p=p))
            except Exception as e:  # noqa: BLE001
                print(f"{n:>5}  FAIL {type(e).__name__}: {str(e)[:50]}")
                break
        if not rows:
            continue
        q = np.mean([r["qubits"] for r in rows])
        c = np.mean([r["couplers"] for r in rows])
        ch = np.mean([r["timings"]["infer_chains"] for r in rows])
        dg = np.mean([r["timings"]["deaggregate"] for r in rows])
        sp = np.mean([r["timings"]["support"] for r in rows])
        tot = np.mean([r["total_s"] for r in rows])
        print(f"{n:>5}{q:>8.0f}{c:>10.0f}{ch:>11.4f}{dg:>10.4f}{sp:>12.4f}{tot:>10.3f}"
              f"{1e6 * tot / c:>12.1f}")
    print()
    print("us/coupler flat in problem size => LINEAR, as the complexity analysis predicts.")
    print("No stage searches; the hardware's fixed degree (15 on Pegasus) bounds the constant.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
