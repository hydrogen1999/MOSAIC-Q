import numpy as np

from experiments.image_seg.decode import (
    align_pixels, infer_weight_nomap, recover_weight, weight_rel_err,
)
from experiments.image_seg.generator import image_seg_qubo

def test_weight_exact_with_map():
    for seed in range(4):
        for dims, k in [(3, 2), (4, 3), (3, 4)]:
            bqm, dm, gt = image_seg_qubo(dims, k, seed=seed)
            w_hat = recover_weight(bqm, dm)
            mask = np.isfinite(w_hat)
            rel = np.linalg.norm(w_hat[mask] - gt.weight[mask]) / np.linalg.norm(gt.weight[mask])
            assert rel < 1e-6, f"dims={dims} k={k} seed={seed}: weight rel-err {rel}"

def test_structure_detected_without_map():

    for seed in range(4):
        for dims, k in [(3, 2), (4, 3), (3, 4)]:
            bqm, dm, gt = image_seg_qubo(dims, k, seed=seed)
            _, diag = infer_weight_nomap(bqm)
            assert diag["n_pixels"] == dims * dims, f"dims={dims} k={k} s{seed}: {diag['n_pixels']} px"
            assert diag["n_cases"] == k, f"dims={dims} k={k} s{seed}: {diag['n_cases']} cases"

def test_weight_nomap_up_to_permutation():

    for seed in range(4):
        for dims, k in [(3, 2), (4, 3), (3, 4)]:
            bqm, dm, gt = image_seg_qubo(dims, k, seed=seed)
            w_hat, diag = infer_weight_nomap(bqm)
            perm = align_pixels(diag["bit_pixel"], dm)   # perm[true] = inferred
            assert set(perm.tolist()) == set(range(dims * dims)), "pixel alignment not a bijection"
            w_aligned = w_hat[np.ix_(perm, perm)]
            rel = weight_rel_err(w_aligned, gt.weight)
            assert rel < 1e-6, f"dims={dims} k={k} seed={seed}: no-map weight rel-err {rel}"
