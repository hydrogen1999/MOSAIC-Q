"""Compute the data for the image-seg 'recovered segmentation' figure (embedding + v3 + SA).

The client's private object is the SEGMENTATION of a small image (each pixel's label). It is the ground state
of the submitted QUBO. A keyless provider recovers it by: inversion-1 (chain recovery) -> recovered logical
QUBO -> SOLVE it -> the segmentation. We contrast two inversion-1 attackers, propagated to the reconstructed
segmentation, across clean + defenses:
  - NAIVE   : `refine_structure_aware` (hardcoded chain-edge magnitude; the value-matching baseline)
  - ADAPTIVE: the learned EdgeStateGNN (attack_v3)
The recovered QUBO is relabelled onto true logical ids (match_chains, i.e. the eval alignment) so the solved
one-hot labels decode to a dims x dims segmentation comparable to the ground truth. Saves npz for local
plotting (plot_imageseg_recovery.py).
"""

from __future__ import annotations

import os

import numpy as np

try:
    from dwave.samplers import SimulatedAnnealingSampler
except ImportError:  # older stacks
    from neal import SimulatedAnnealingSampler

from mosaic_q.embedding.embed import embed_problem
from experiments.image_seg.chain_recovery import refine_structure_aware
from experiments.image_seg.generator import image_seg_qubo
from experiments.image_seg.probe import _recovered_bqm_abs
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.pipeline import inv1_chains, load_v3

CHIP, M = "advantage_system4", 16
DIMS, K, SEED = 6, 2, 1
# Value-PRESERVING defenses (zero utility cost -> the submitted answer is unchanged), each of which defeats
# the naive chain-recovery baseline (it assumes uniform chain strength) but not the learned attacker. This
# isolates "the attack recovers the segmentation" from "the defense changed the answer" (which D1/D6 do).
DEFENSES = [
    ("none", 0.0),
    ("D2_intrachain_asym", 0.6),
    ("D3_varied_strength", 0.6),
    ("D4_weightpreserving", 0.6),
]
SA = SimulatedAnnealingSampler()


def _segmentation(bqm, n_px, k, dims):
    """Solve a logical image-seg QUBO (vars = true ids i*k+c) -> dims x dims label map (-1 = pixel not
    recovered)."""
    seg = np.full(n_px, -1, dtype=np.int64)
    if bqm.num_variables >= 2:
        sample = SA.sample(bqm, num_reads=2000, num_sweeps=4000).first.sample
        for px in range(n_px):
            vals = [sample.get(px * k + c, None) for c in range(k)]
            if any(v is not None for v in vals):
                seg[px] = int(np.argmax([(-9 if v is None else v) for v in vals]))
    return seg.reshape(dims, dims)


def _seg_acc(seg, truth, k):
    """Fraction of recovered pixels matching truth, maximised over the k! label permutations (k=2: 2)."""
    from itertools import permutations

    s, t = seg.ravel(), truth.ravel()
    m = s >= 0
    if not m.any():
        return 0.0
    return max(
        float((np.array([p[v] for v in s[m]]) == t[m]).mean()) for p in permutations(range(k))
    )


def main() -> None:
    v3, thr = load_v3()
    bqm, dm, gt = image_seg_qubo(DIMS, K, seed=SEED)
    ei, g = embed_problem(bqm, CHIP, M, None, SEED)
    truth = _segmentation(bqm, dm.n_pixels, K, DIMS)  # the SUBMITTED problem's own solution
    out = {
        "truth": truth.astype(np.int64),
        "gt_labels": gt.labels.reshape(DIMS, DIMS).astype(np.int64),
        "dims": DIMS,
        "k": K,
        "defenses": np.array([d for d, _ in DEFENSES]),
    }
    print(f"  submitted segmentation solved: {DIMS}x{DIMS}, {dm.n_pixels}px, k={K}", flush=True)
    for d, s in DEFENSES:
        ei_d, _ = defended_ei(ei, g, d, s, SEED)
        naive_chains = refine_structure_aware(ei_d)  # value-matching baseline
        adapt_chains, ari, _ = inv1_chains(v3, thr, ei_d, g)  # learned attacker
        for tag, chains in (("naive", naive_chains), ("adaptive", adapt_chains)):
            brec = _recovered_bqm_abs(ei_d, chains, g)  # relabelled onto true logical ids
            seg = _segmentation(brec, dm.n_pixels, K, DIMS)
            acc = _seg_acc(seg, truth, K)
            out[f"{tag}_{d}_seg"] = seg
            out[f"{tag}_{d}_acc"] = float(acc)
            print(f"  {tag:8s} {d:20s} seg_acc={acc:.2f} n_rec={brec.num_variables}", flush=True)
    path = os.path.join(os.path.dirname(__file__), "imageseg_recovery.npz")
    np.savez(path, **out)
    print("wrote " + path, flush=True)


if __name__ == "__main__":
    main()
