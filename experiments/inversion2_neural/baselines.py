from __future__ import annotations

import numpy as np

def structural_grouping(app: str, bqm, *, tol: float = 1e-9) -> np.ndarray:

    qs = sorted(bqm.variables)
    if app == "imageseg":
        from experiments.image_seg.decode import infer_weight_nomap
        _, diag = infer_weight_nomap(bqm)
        bit_pixel = diag["bit_pixel"]                                  # var -> pixel component
        part = np.array([bit_pixel[v] for v in qs], dtype=np.int64)
    elif app == "portfolio":
        from experiments.portfolio.inversion2 import cluster_by_proportion, coupling_matrix
        mat, _ = coupling_matrix(bqm)
        part = cluster_by_proportion(mat, tol=tol)                     # aligned to sorted vars
    else:
        raise ValueError(f"unknown app {app!r}")
    remap = {e: k for k, e in enumerate(sorted({int(x) for x in part}))}
    return np.array([remap[int(x)] for x in part], dtype=np.int64)
