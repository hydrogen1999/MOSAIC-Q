from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from mosaic_q.attack.structure import refine_with_h
from mosaic_q.embedding.embed import embed_problem
from mosaic_q.metrics.partition import partition_scores
from experiments.inversion1_defense.harness import defended_ei
from experiments.portfolio.generator import dwave_portfolio

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    bqm, _, _ = dwave_portfolio(args.n, seed=0)
    ei, g = embed_problem(bqm, "advantage_system4", 16, None, 0)
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    ei_d, _ = defended_ei(ei, g, "D5_h_redistribute", args.strength, 0)
    by = defaultdict(list)
    for q, c in q2c.items():
        by[c].append(q)
    multi = [qs for qs in by.values() if len(qs) > 1]

    def within_cv(h):
        vs = [np.std([h.get(q, 0.0) for q in qs]) / (abs(np.mean([h.get(q, 0.0) for q in qs])) + 1e-12)
              for qs in multi]
        return float(np.mean(vs))
    print(f"instance: portfolio n={args.n} | defense D5_h_redistribute s={args.strength}")
    print(f"[1] WITHIN-chain |h| CV: before={within_cv(ei.h):.4f} after={within_cv(ei_d.h):.4f}  "
          f"(D5 makes biases non-uniform within a chain -> breaks h-grouping)")
    sc = np.mean([abs(sum(ei_d.h.get(q, 0.0) for q in qs) - sum(ei.h.get(q, 0.0) for q in qs))
                  / (abs(sum(ei.h.get(q, 0.0) for q in qs)) + 1e-12) for qs in multi])
    print(f"[2] per-chain sum(h) change: {sc * 100:.2f}%  (preserved = zero logical cost)")
    qs0 = multi[0]
    print(f"[3] one chain h before: {[round(ei.h.get(q, 0.0), 2) for q in qs0[:5]]}")
    print(f"    one chain h after : {[round(ei_d.h.get(q, 0.0), 2) for q in qs0[:5]]}")
    print(f"[4] couplings unchanged: {dict(ei_d.J) == dict(ei.J)}")
    truth = [frozenset(c) for c in g.embedding.values()]
    qb = sorted(ei.qubits())
    a0 = partition_scores(refine_with_h(ei), truth, qb)["ari"]
    a1 = partition_scores(refine_with_h(ei_d), truth, qb)["ari"]
    print(f"[5] h-grouping channel ARI: before={a0:.3f} after={a1:.3f}  (D5 breaks this channel)")

if __name__ == "__main__":
    main()
