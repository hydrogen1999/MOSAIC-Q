"""Render the image-seg 'recovered segmentation' figure from imageseg_recovery.npz (local; plot_utils).

Story in one picture: value-preserving defenses (D2/D3/D4, zero utility cost) fool the naive value-matching
attacker into a scrambled/incomplete segmentation, while the learned attacker reconstructs the client's
private segmentation. Rows = attacker; columns = the submitted (private) segmentation, then recovery under
clean + each defense. Renders through plot_utils (fonttype=42, no Type-3 fonts).
"""

from __future__ import annotations

import os
from itertools import permutations

import numpy as np


from scripts import plot_utils  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

HERE = os.path.dirname(__file__)
DEF_LABEL = {
    "none": "Clean",
    "D2_intrachain_asym": "D2 asym.",
    "D3_varied_strength": "D3 varied",
    "D4_weightpreserving": "D4 wt-pres.",
}
MISSING, SEG_A, SEG_B = "#d4d4d4", "#1b4965", "#f4a259"  # gray / deep-blue / amber
CMAP = ListedColormap([MISSING, SEG_A, SEG_B])


def _align(seg, truth, k):
    """Permute the k label ids to best match truth (labels are only defined up to permutation)."""
    m = seg >= 0
    best, best_sc = seg, -1.0
    for p in permutations(range(k)):
        mapped = np.where(seg >= 0, np.take(p, np.clip(seg, 0, k - 1)), -1)
        sc = float((mapped[m] == truth[m]).mean()) if m.any() else 0.0
        if sc > best_sc:
            best_sc, best = sc, mapped
    return best


def main() -> None:
    d = np.load(os.path.join(HERE, "imageseg_recovery.npz"))
    truth = d["truth"]
    k = int(d["k"])
    defenses = [x.decode() if isinstance(x, bytes) else str(x) for x in d["defenses"]]
    rows = [
        ("naive", "Naive attacker\n(value-matching)"),
        ("adaptive", "Adaptive attacker\n(learned)"),
    ]

    width = plot_utils.use_venue("neurips", "double")
    ncol = 1 + len(defenses)
    fig, axes = plt.subplots(2, ncol, figsize=(width, width * 2.0 / ncol * 1.28))

    for ri, (rkey, rlabel) in enumerate(rows):
        # column 0: the submitted (private) segmentation
        ax = axes[ri, 0]
        ax.imshow(truth + 1, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
        ax.set_ylabel(rlabel, fontsize=8)
        if ri == 0:
            ax.set_title("Submitted\n(private)", fontsize=8, fontweight="bold")
        for ci, dname in enumerate(defenses, start=1):
            ax = axes[ri, ci]
            seg = _align(d[f"{rkey}_{dname}_seg"], truth, k)
            acc = float(d[f"{rkey}_{dname}_acc"])
            ax.imshow(seg + 1, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
            if ri == 0:
                ax.set_title(DEF_LABEL.get(dname, dname), fontsize=8)
            col = "#1a9850" if acc >= 0.75 else "#d73027"
            ax.text(
                0.5,
                -0.09,
                f"acc {acc * 100:.0f}%",
                transform=ax.transAxes,
                ha="center",
                va="top",
                color=col,
                fontsize=8.5,
                fontweight="bold",
            )

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#bbbbbb")
            sp.set_linewidth(0.6)

    fig.text(
        0.5,
        0.02,
        "Two segments = blue / amber; gray = pixel the attacker failed to recover. "
        "D2--D4 have zero utility cost (the submitted answer is unchanged).",
        ha="center",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1.0), w_pad=0.5, h_pad=1.8)
    plot_utils.save(fig, os.path.join(HERE, "imageseg_recovery"))


if __name__ == "__main__":
    main()
