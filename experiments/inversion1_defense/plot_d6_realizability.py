"""D6 realizability as a LINE-GRAPH: CDF of per-instance max decoy density (free inter-chain couplers per chain
edge) per application, re-measured on the real chip. Graph problems sit far right (~10x, abundant); image-seg
near 0.7x; portfolio pinned at 0 (decoys impossible). Data: runs/regen/defense_distributions.json."""

import json, os

from scripts import plot_utils
import matplotlib.pyplot as plt
import numpy as np


def main():
    APP = [
        ("maxcut", "MaxCut", "#0072B2"),
        ("mis", "MIS", "#D55E00"),
        ("imageseg_cg", "image-seg", "#009E73"),
        ("portfolio", "portfolio", "#CC79A7"),
    ]
    here = os.path.dirname(__file__)
    d = json.load(open(os.path.join(here, "runs", "regen", "defense_distributions.json")))[
        "density"
    ]
    width = plot_utils.use_venue("neurips", "single")
    fig, ax = plt.subplots(figsize=(width, width * 0.66))
    for key, lab, col in APP:
        v = np.sort(d[key])
        y = np.arange(1, len(v) + 1) / len(v)
        ax.step(
            np.concatenate([[max(v.min(), 1e-2)], v]),
            np.concatenate([[0], y]),
            where="post",
            color=col,
            lw=1.8,
            label=lab,
        )
    ax.axvline(1.0, color="0.5", ls="--", lw=1.0)
    ax.text(1.05, 0.5, "parity (1$\\times$)", color="0.45", fontsize=6.5, rotation=90, va="center")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("max decoy density (free inter-chain couplers / chain edge)", fontsize=7.5)
    ax.set_ylabel("fraction of instances $\\leq$", fontsize=8)
    ax.grid(True, lw=0.4, alpha=0.4)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.55, 0.0), ncol=2)
    ax.annotate(
        "portfolio $\\approx$ 0\ndecoys impossible",
        xy=(0.013, 0.5),
        xytext=(0.04, 0.82),
        color="#b2182b",
        fontsize=6.8,
        fontweight="bold",
        ha="left",
        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.8),
    )
    fig.tight_layout()
    plot_utils.save(fig, os.path.join(here, "..", "..", "figures", "d6_realizability"))
    print("wrote d6_realizability")


if __name__ == "__main__":
    main()
