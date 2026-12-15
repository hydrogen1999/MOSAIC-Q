"""Attack-model coverage heatmaps (Type-3-safe). Two panels, v1 vs v3, rows = {none, D1..D5, D6-decoy},
cols = applications, cell = mean chain-ARI (annotated). Same colour scale so v1's two cold regions
(D5 on h-informative apps; D6 on sparse apps) visibly warm up under v3.

Run (local): python experiments/inversion1_defense/attack_matrix_plot.py \
    --v1 <v1.json> --v3 <v3.json> --out experiments/inversion1_defense/report/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


from scripts.plot_utils import save, use_venue  # noqa: E402

APPS = ["maxcut", "mis", "imageseg_cg", "portfolio"]
NICE_APP = {"maxcut": "maxcut", "mis": "MIS", "imageseg_cg": "image-seg", "portfolio": "portfolio"}
DEFS = [
    "none",
    "D1_noise",
    "D2_intrachain_asym",
    "D3_varied_strength",
    "D4_weightpreserving",
    "D5_h_redistribute",
    "Dtopo_decoy_phys",
]
NICE_DEF = {
    "none": "none (clean)",
    "D1_noise": "D1 noise",
    "D2_intrachain_asym": "D2 asym",
    "D3_varied_strength": "D3 varied",
    "D4_weightpreserving": "D4 wt-pres",
    "D5_h_redistribute": "D5 h-redist",
    "Dtopo_decoy_phys": "D6 decoy",
}


def _matrix(path: str) -> np.ndarray:
    m = {(r["app"], r["defense"]): r["ari"] for r in json.load(open(path))}
    return np.array([[m[(a, d)] for a in APPS] for d in DEFS])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True)
    ap.add_argument("--v3", required=True)
    ap.add_argument("--out", default="experiments/inversion1_defense/report/figures")
    args = ap.parse_args()
    M1, M3 = _matrix(args.v1), _matrix(args.v3)

    use_venue("neurips", column="double")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for ax, M, title in [
        (axes[0], M1, "v1 (base: none + D1–D4)"),
        (axes[1], M3, "v3 (universal: all six)"),
    ]:
        im = ax.imshow(M, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(APPS)))
        ax.set_xticklabels([NICE_APP[a] for a in APPS], rotation=30, ha="right", fontsize=7)
        ax.set_yticks(range(len(DEFS)))
        ax.set_yticklabels([NICE_DEF[d] for d in DEFS], fontsize=7)
        ax.set_title(title, fontsize=9)
        for i in range(len(DEFS)):
            for j in range(len(APPS)):
                v = M[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    color="black" if v > 0.72 else "white",
                )
        # outline v1's two blind regions
        if title.startswith("v1"):
            for i, j in [(5, 2), (5, 3), (6, 0), (6, 1)]:
                ax.add_patch(
                    plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#111", lw=1.6)
                )
    axes[1].set_yticklabels([])
    cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cbar.set_label("chain-ARI", fontsize=8)
    save(fig, str(Path(args.out) / "attack_matrix"))
    plt.close(fig)
    print("wrote attack_matrix to", args.out)


if __name__ == "__main__":
    main()
