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

from experiments.image_seg.decode import align_pixels, infer_weight_nomap, weight_rel_err
from experiments.image_seg.generator import image_seg_qubo

CHIP, M = "advantage_system4", 16

def _recovered_bqm_abs(ei, chains, g) -> dimod.BinaryQuadraticModel:
    matched = match_chains(chains, g)
    _, j_rec = deaggregate(ei, chains)
    bqm = dimod.BinaryQuadraticModel(dimod.SPIN)
    for (ia, ib), w in j_rec.items():
        la, lb = matched.get(ia), matched.get(ib)
        if la is not None and lb is not None and la >= 0 and lb >= 0 and la != lb:
            bqm.add_quadratic(la, lb, abs(float(w)))
    return bqm

def _score(bqm_dec, dm, gt):
    w_hat, diag = infer_weight_nomap(bqm_dec)
    if diag["n_pixels"] != dm.n_pixels or diag["n_cases"] != dm.n_cases:
        return {"px": diag["n_pixels"], "cases": diag["n_cases"], "relerr": float("nan"), "ok": False}
    perm = align_pixels(diag["bit_pixel"], dm)
    if set(perm.tolist()) != set(range(dm.n_pixels)):
        return {"px": diag["n_pixels"], "cases": diag["n_cases"], "relerr": float("nan"), "ok": False}
    rel = weight_rel_err(w_hat[np.ix_(perm, perm)], gt.weight)
    return {"px": diag["n_pixels"], "cases": diag["n_cases"], "relerr": float(rel), "ok": True}

def run_one(dims: int, k: int, seed: int) -> dict:
    bqm, dm, gt = image_seg_qubo(dims, k, seed=seed)
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    chains = refine_with_h(ei)
    ps = partition_scores(chains, [frozenset(c) for c in g.embedding.values()], sorted(ei.qubits()))
    clean = _score(bqm, dm, gt)
    try:
        rec = _score(_recovered_bqm_abs(ei, chains, g), dm, gt)
    except Exception as e:  # noqa: BLE001
        rec = {"px": -1, "cases": -1, "relerr": float("nan"), "ok": False, "err": str(e)}
    return {"dims": dims, "k": k, "seed": seed, "pixels": dm.n_pixels, "bits": bqm.num_variables,
            "chain_ari": round(float(ps.get("ari", float("nan"))), 4),
            "clean_relerr": round(clean["relerr"], 6), "clean_ok": clean["ok"],
            "rec_relerr": round(rec["relerr"], 4), "rec_ok": rec["ok"]}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", default="3,4", help="comma-separated image side lengths")
    ap.add_argument("--k", type=int, default=3, help="number of segments")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    dims_list = [int(x) for x in args.dims.split(",")]

    print(f"image-seg structured NO-MAP inversion on {CHIP} (classical, 0 QPU)", file=sys.stderr)
    print("clean = decoder on exact QUBO; rec = decoder on MOSAIC-Q-recovered QUBO.\n", file=sys.stderr)
    rows = []
    for dims in dims_list:
        for seed in range(args.seeds):
            try:
                r = run_one(dims, args.k, seed)
            except Exception as e:  # noqa: BLE001
                print(f"  dims={dims} k={args.k} s{seed} FATAL {type(e).__name__}: {e}", file=sys.stderr)
                continue
            rows.append(r)
            print(f"  {dims}x{dims} K={args.k} s{seed} px={r['pixels']:2d} bits={r['bits']:3d} "
                  f"ARI={r['chain_ari']:.2f} | CLEAN relerr={r['clean_relerr']:.1e} ok={r['clean_ok']} "
                  f"| REC relerr={r['rec_relerr']:.3f} ok={r['rec_ok']}", file=sys.stderr)

    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    (out / f"imageseg_nomap_{'_'.join(map(str, dims_list))}k{args.k}{tag}.json").write_text(
        json.dumps(rows, indent=2))
    print(f"\nwrote {len(rows)} rows -> {out}", file=sys.stderr)

if __name__ == "__main__":
    main()
