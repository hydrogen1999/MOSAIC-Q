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
from mosaic_q.metrics.recovery import coefficient_error, match_chains

from experiments.portfolio.decode import recover_sigma, rel_err_upto_scale
from experiments.portfolio.generator import dwave_portfolio

CHIP, M = "advantage_system4", 16

def _recovered_bqm(ei, chains, gt) -> dimod.BinaryQuadraticModel:

    matched = match_chains(chains, gt)
    h_rec, j_rec = deaggregate(ei, chains)
    bqm = dimod.BinaryQuadraticModel(dimod.SPIN)
    for ia, w in h_rec.items():
        la = matched.get(ia)
        if la is not None and la >= 0:
            bqm.add_linear(la, float(w))
    for (ia, ib), w in j_rec.items():
        la, lb = matched.get(ia), matched.get(ib)
        if la is not None and lb is not None and la >= 0 and lb >= 0 and la != lb:
            bqm.add_quadratic(la, lb, float(w))
    return bqm

def run_one(n: int, seed: int) -> dict:
    bqm, dm, gt_sem = dwave_portfolio(n, seed=seed)
    ei, gt = embed_problem(bqm, CHIP, M, None, seed)
    truth = [frozenset(c) for c in gt.embedding.values()]
    qubits = sorted(ei.qubits())
    chains = refine_with_h(ei)

    ps = partition_scores(chains, truth, qubits)
    ce = coefficient_error(ei, chains, gt)

    # inversion-2 sanity on the CLEAN (un-attacked) QUBO: signed, should be ~0
    sig_clean, _ = recover_sigma(bqm, dm, gt_sem.price, alpha=gt_sem.alpha)
    clean = float(np.linalg.norm(np.nan_to_num(sig_clean - gt_sem.sigma)) / np.linalg.norm(gt_sem.sigma))

    # inversion-2 on the RECOVERED QUBO: magnitudes up to scale (gauge), + signed for reference
    brec = _recovered_bqm(ei, chains, gt)
    sig_rec, gam_rec = recover_sigma(brec, dm, gt_sem.price, alpha=gt_sem.alpha)
    inv2_mag = rel_err_upto_scale(np.abs(sig_rec), np.abs(gt_sem.sigma))
    inv2_signed = rel_err_upto_scale(sig_rec, gt_sem.sigma)

    return {
        "n_stocks": n, "seed": seed, "logical_vars": bqm.num_variables,
        "share_bits": len(dm.share_bits), "slack_bits": len(dm.slack_bits),
        "qubits": len(qubits), "maxchain": max((len(c) for c in truth), default=0),
        "inv1_chain_ari": round(float(ps.get("ari", float("nan"))), 4),
        "inv1_coeff_relerr": round(float(ce.get("median_rel_err", float("nan"))), 4),
        "inv1_coeff_coverage": round(float(ce.get("coverage", float("nan"))), 4),
        "inv2_clean_signed_relerr": round(clean, 6),
        "inv2_recovered_mag_relerr": round(float(inv2_mag), 4),
        "inv2_recovered_signed_relerr": round(float(inv2_signed), 4),
    }

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="6,8", help="comma-separated stock counts")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    ns = [int(x) for x in args.n.split(",")]

    print(f"portfolio second-inversion probe on {CHIP} (classical, 0 QPU)", file=sys.stderr)
    print("inv1 = physical->QUBO (chain ARI, coeff rel-err); inv2 = QUBO->covariance (Sigma rel-err, "
          "given decode map). mag = magnitudes up to scale (gauge).\n", file=sys.stderr)

    rows = []
    for n in ns:
        for seed in range(args.seeds):
            try:
                r = run_one(n, seed)
            except Exception as e:  # noqa: BLE001
                print(f"  n={n} seed={seed} FAIL: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            rows.append(r)
            print(f"  n={r['n_stocks']:2d} s{seed} vars={r['logical_vars']:2d} "
                  f"(sh={r['share_bits']}+sl={r['slack_bits']}) qub={r['qubits']:4d} mxch={r['maxchain']:2d} | "
                  f"inv1 ARI={r['inv1_chain_ari']:.3f} coeff_relerr={r['inv1_coeff_relerr']:.3f} "
                  f"cov={r['inv1_coeff_coverage']:.2f} | inv2 clean={r['inv2_clean_signed_relerr']:.1e} "
                  f"REC|mag|={r['inv2_recovered_mag_relerr']:.3f} signed={r['inv2_recovered_signed_relerr']:.3f}",
                  file=sys.stderr)

    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    (out / f"portfolio_{'_'.join(map(str, ns))}.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {len(rows)} rows -> {out}", file=sys.stderr)

if __name__ == "__main__":
    main()
