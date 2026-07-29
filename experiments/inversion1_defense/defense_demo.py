from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from mosaic_q.embedding.embed import embed_problem
from experiments.image_seg.generator import image_seg_qubo
from experiments.inversion1_defense.harness import defended_ei

def _logical(J, q2c):
    inter = defaultdict(float)
    for (a, b), w in J.items():
        ca, cb = q2c.get(a), q2c.get(b)
        if ca is not None and cb is not None and ca != cb:
            inter[(min(ca, cb), max(ca, cb))] += float(w)
    return inter

def _cv(vals):
    v = np.array(vals, float)
    return float(np.std(v) / abs(np.mean(v))) if np.mean(v) else float("nan")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense", default="D2_intrachain_asym")
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--dims", type=int, default=4)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    bqm, _, _ = image_seg_qubo(args.dims, args.k, seed=0)
    ei, g = embed_problem(bqm, "advantage_system4", 16, None, 0)
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    chain_e = [e for e in ei.J if q2c.get(e[0]) is not None and q2c.get(e[0]) == q2c.get(e[1])]
    prob_e = [e for e in ei.J if q2c.get(e[0]) != q2c.get(e[1])]
    ei_d, _ = defended_ei(ei, g, args.defense, args.strength, 0)

    by = defaultdict(list)
    for e in chain_e:
        by[q2c[e[0]]].append(e)
    multi = [es for es in by.values() if len(es) > 1]

    def per_chain_cv(J):                                  # mean coefficient-of-variation WITHIN a chain
        return float(np.mean([_cv([J[e] for e in es]) for es in multi]))

    print(f"instance: image-seg {args.dims}x{args.dims}, K={args.k} | "
          f"{len(chain_e)} chain couplers, {len(prob_e)} problem couplers | defense {args.defense} s={args.strength}")
    print(f"[1] chain couplers  before: {len(set(round(float(ei.J[e]), 6) for e in chain_e))} unique value(s), "
          f"global CV={_cv([ei.J[e] for e in chain_e]):.4f}")
    print(f"    chain couplers  after : global CV={_cv([ei_d.J[e] for e in chain_e]):.4f}, "
          f"|J| range=[{min(abs(float(ei_d.J[e])) for e in chain_e):.0f}, "
          f"{max(abs(float(ei_d.J[e])) for e in chain_e):.0f}] (was all {abs(float(ei.J[chain_e[0]])):.0f})")
    print(f"[1b] WITHIN-chain CV: before={per_chain_cv(ei.J):.4f} after={per_chain_cv(ei_d.J):.4f}  "
          f"(D2 breaks this >0; D3 keeps it 0 -> uniform within, varied across)")

    def sum_change(J):                                    # mean relative change of per-chain sum|J|
        out = []
        for es in multi:
            b = sum(abs(float(ei.J[e])) for e in es)
            out.append(abs(sum(abs(float(J[e])) for e in es) - b) / b if b else 0.0)
        return float(np.mean(out))
    print(f"[1c] per-chain sum|J| change: {sum_change(ei_d.J) * 100:.1f}%  "
          f"(D4 keeps ~0%; D2/D3 change it -> D4 preserves magnitude = why it is weakest)")
    print(f"[2] problem couplers unchanged: {all(ei_d.J[e] == ei.J[e] for e in prob_e)} "
          f"({len(prob_e)} identical)")
    c0 = [qs for qs in by.values() if len(qs) >= 4][0]
    print(f"[3] one chain before: {[round(float(ei.J[e]) / 1e3, 0) for e in c0[:4]]}k  ->  "
          f"after: {[round(float(ei_d.J[e]) / 1e3, 0) for e in c0[:4]]}k")
    lb, la = _logical(ei.J, q2c), _logical(ei_d.J, q2c)
    dlog = max((abs(lb[k] - la.get(k, 0.0)) for k in lb), default=0.0)
    dh = max((abs(float(ei_d.h.get(q, 0.0)) - float(ei.h.get(q, 0.0))) for q in ei.qubits()), default=0.0)
    print(f"[4] logical objective preserved: {dlog < 1e-6 and dh < 1e-6}  "
          f"(max inter-chain coupling diff={dlog:.2e}, max bias diff={dh:.2e})")
    weak = np.mean([abs(float(ei_d.J[e])) < 0.5 * abs(float(ei.J[e])) for e in chain_e])
    flip = np.mean([np.sign(float(ei_d.J[e])) != np.sign(float(ei.J[e])) for e in chain_e])
    print(f"[5] utility effect: {weak * 100:.0f}% chain couplers weakened >2x, {flip * 100:.0f}% sign-flipped")

if __name__ == "__main__":
    main()
