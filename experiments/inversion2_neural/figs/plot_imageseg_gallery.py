"""Optional layout illustration using known grid dimensions and supplied colors.

This visualization reorders the original RGB values according to recovered grid
positions. The evaluation scripts measure grouping and layout separately.
"""

from __future__ import annotations

import glob
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))


import numpy as np  # noqa: E402
from scripts import plot_utils  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


from experiments.image_seg.grid_model import grid_seg_qubo, pixel_adjacency, recover_positions  # noqa: E402

DS = os.environ.get("IMSEG_DATASET", "results/evaluation/photos")
R, C = 40, 52
NPC, NBANDS = 4, 3  # images-per-band, number of bands -> NPC*NBANDS


def load(path):
    a = plt.imread(path).astype(float)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    a = a[..., :3]
    if a.max() <= 1:
        a *= 255
    h, w = a.shape[:2]
    hs, ws = h // R, w // C
    return a[: hs * R, : ws * C].reshape(R, hs, C, ws, 3).mean(axis=(1, 3))


def best_dihedral(recon, img):
    best = None
    for k in range(4):
        for flip in (False, True):
            cc = np.fliplr(np.rot90(recon, k)) if flip else np.rot90(recon, k)
            if cc.shape == img.shape:
                e = float(np.mean((cc - img) ** 2))
                if best is None or e < best[0]:
                    best = (e, np.clip(cc, 0, 255))
    return best


def recover(img):
    colors = img.reshape(R * C, 3)
    bqm, dm, gt = grid_seg_qubo(R, C, k=3, seed=0, image=img)
    A = pixel_adjacency(bqm, dm)
    o = np.zeros((R * C, 3))
    o[recover_positions(A, R, C)] = colors
    return best_dihedral(o.reshape(R, C, 3), img)


def main() -> None:
    found = {
        os.path.basename(p).split(".")[0]: p
        for p in glob.glob(os.path.join(DS, "*.jpg")) + glob.glob(os.path.join(DS, "*.png"))
    }
    got = []
    for nm in sorted(found):
        img = load(found[nm])
        err, rec = recover(img)
        got.append((err, nm, img, rec))
        print(f"  {nm:14s} recon-MSE={err:8.1f}", flush=True)
    keep = got[: NPC * NBANDS]
    if len(keep) < NPC * NBANDS:
        raise SystemExit("Run python scripts/download_data.py photos to obtain the sample images.")
    width = plot_utils.use_venue("neurips", "single")
    panel = width / NPC
    nrow = 2 * NBANDS
    fig, ax = plt.subplots(nrow, NPC, figsize=(width, panel * (R / C) * nrow + 0.30))
    for idx, (_, nm, img, rec) in enumerate(keep):
        band, col = divmod(idx, NPC)
        for j, im in enumerate((img, rec)):
            a = ax[2 * band + j, col]
            a.imshow(np.clip(im, 0, 255) / 255, interpolation="nearest", aspect="equal")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_edgecolor("#1b4965" if j == 1 else "#b0b0b0")
                sp.set_linewidth(1.1 if j == 1 else 0.5)
    for band in range(NBANDS):
        ax[2 * band, 0].set_ylabel("orig.", fontsize=7.5, fontweight="bold", color="0.25")
        ax[2 * band + 1, 0].set_ylabel("recov.", fontsize=7.5, fontweight="bold", color="#1b4965")
    fig.tight_layout(h_pad=0.25, w_pad=0.25, rect=(0.0, 0.0, 1.0, 1.0))
    plot_utils.save(fig, os.path.abspath(os.path.join(_ROOT, "figures", "imageseg_gallery")))
    print(f"wrote figures/imageseg_gallery.{{pdf,png}} ({len(keep)} images, {R}x{C})")


if __name__ == "__main__":
    main()
