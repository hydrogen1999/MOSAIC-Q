from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import dimod
import numpy as np

from mosaic_q.attack.coefficients import deaggregate
from mosaic_q.attack.structure import refine_with_h
from mosaic_q.embedding.embed import embed_problem
from mosaic_q.metrics.partition import partition_scores
from mosaic_q.metrics.recovery import match_chains

from experiments.image_seg.chain_recovery import refine_structure_aware
from experiments.image_seg.decode import align_pixels, infer_weight_nomap, weight_rel_err
from experiments.image_seg.generator import image_seg_qubo

CHIP, M = "advantage_system4", 16

def _inv2(ei, chains, g, dm, gt):
    matched = match_chains(chains, g)
    _, jr = deaggregate(ei, chains)
    b = dimod.BinaryQuadraticModel(dimod.SPIN)
    for (ia, ib), w in jr.items():
        la, lb = matched.get(ia), matched.get(ib)
        if la is not None and lb is not None and la >= 0 and lb >= 0 and la != lb:
            b.add_quadratic(la, lb, abs(float(w)))
    w_hat, diag = infer_weight_nomap(b)
    if diag["n_pixels"] != dm.n_pixels or diag["n_cases"] != dm.n_cases:
        return None
    perm = align_pixels(diag["bit_pixel"], dm)
    if set(perm.tolist()) != set(range(dm.n_pixels)):
        return None
    return weight_rel_err(w_hat[np.ix_(perm, perm)], gt.weight)

def run_one(dims, k, seed):
    bqm, dm, gt = image_seg_qubo(dims, k, seed=seed)
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    truth = [frozenset(c) for c in g.embedding.values()]
    qb = sorted(ei.qubits())
    out = {"dims": dims, "k": k, "seed": seed}
    for name, chains in (("bias", refine_with_h(ei)), ("struct", refine_structure_aware(ei))):
        e = _inv2(ei, chains, g, dm, gt)
        out[f"ari_{name}"] = round(float(partition_scores(chains, truth, qb).get("ari", float("nan"))), 4)
        out[f"inv2_{name}"] = None if e is None else round(float(e), 8)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", default="3,4")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    print("inversion-1 channel comparison: bias (refine_with_h) vs structure-aware (chain-edge)\n",
          file=sys.stderr)
    rows = []
    for dims in [int(x) for x in args.dims.split(",")]:
        for seed in range(args.seeds):
            r = run_one(dims, args.k, seed)
            rows.append(r)
            print(f"  {dims}x{dims} K={args.k} s{seed}: ARI bias={r['ari_bias']:.3f} "
                  f"struct={r['ari_struct']:.3f} | inv2 bias={r['inv2_bias']} struct={r['inv2_struct']}",
                  file=sys.stderr)
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    (out / f"imageseg_chain_{args.dims.replace(',', '_')}k{args.k}{tag}.json").write_text(
        json.dumps(rows, indent=2))
    print(f"\nwrote {len(rows)} rows", file=sys.stderr)

if __name__ == "__main__":
    main()
