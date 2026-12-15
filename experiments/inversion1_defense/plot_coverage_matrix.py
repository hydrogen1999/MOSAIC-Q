"""Camera-ready re-plot of the attack-model coverage matrix with paper notation. Two heatmaps, the
defense-blind attacker A_{-D} (left) vs the deployed adaptive attacker A (right), rows = conditions, cols =
applications, each cell the mean chain-AMI (annotated, so colourblind- and grayscale-safe). A_{-D}'s cold cells
(its untrained defenses D5, D6) are boxed. Data from coverage_eval.py; rendered via plot_utils (fonttype=42).
"""

from __future__ import annotations

import json
import os


from scripts import plot_utils  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLS = ["maxcut", "mis", "imageseg_cg", "portfolio"]
COL_LABEL = ["MaxCut", "MIS", "image-seg", "portfolio"]
ROWS = [
    "none",
    "D1_noise",
    "D2_intrachain_asym",
    "D3_varied_strength",
    "D4_weightpreserving",
    "D5_h_redistribute",
    "Dtopo_decoy_phys",
]
ROW_LABEL = ["none", "D1", "D2", "D3", "D4", "D5", "D6"]
COLD = {
    ("D5_h_redistribute", "imageseg_cg"),
    ("D5_h_redistribute", "portfolio"),
    ("Dtopo_decoy_phys", "maxcut"),
    ("Dtopo_decoy_phys", "mis"),
}


def _grid(path):
    m = {(r["app"], r["defense"]): r["ari"] for r in json.load(open(path))}
    return np.array([[m.get((a, d), np.nan) for a in COLS] for d in ROWS])


def _panel(ax, M, title, box):
    im = ax.imshow(M, cmap="YlGn", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(COL_LABEL, fontsize=7, rotation=20, ha="right")
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels(ROW_LABEL, fontsize=7)
    ax.set_title(title, fontsize=9)
    for i in range(len(ROWS)):
        for j in range(len(COLS)):
            v = M[i, j]
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if v < 0.72 else "black",
                )
            if box and (ROWS[i], COLS[j]) in COLD:
                ax.add_patch(
                    plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#D55E00", lw=1.6)
                )
    return im


def main() -> None:
    here = os.path.dirname(__file__)
    cov = os.path.join(here, "runs", "coverage")
    width = plot_utils.use_venue("neurips", "double")
    fig, axes = plt.subplots(1, 2, figsize=(width, width * 0.42))
    _panel(
        axes[0],
        _grid(os.path.join(cov, "A_blind.json")),
        "defense-blind $\\mathcal{A}_{-D}$  (mean 0.92)",
        box=True,
    )
    im = _panel(
        axes[1],
        _grid(os.path.join(cov, "A_adaptive.json")),
        "adaptive $\\mathcal{A}$  (mean 0.97)",
        box=False,
    )
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="chain recovery (AMI)")
    plot_utils.save(fig, os.path.join(here, "..", "..", "figures", "coverage_matrix"))
    print("wrote figures/coverage_matrix.{pdf,png}")


if __name__ == "__main__":
    main()
