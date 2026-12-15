"""Per-application figure for PORTFOLIO: the two-channel robustness result. Held-out portfolio grouping-AMI
per defense for BOTH inv-2 decoders (deployed GB-trees $\\mathcal{D}$ vs structural $\\mathcal{D}_0$). Every
physical-layer defense leaves the learned decoder $\\ge0.958$; the one that even dents anything is D1 coefficient
noise, and there the STRUCTURAL decoder collapses to 0 (its VALUE channel -- proportional covariance rows -- is
destroyed) while the learned decoder holds by reading the surviving BIAS channel (place-value biases
$h\\propto p\\,2^{b}$: a same-asset pair's bias ratio is an exact power of two, untouched by coupler-only noise).
Data: pipeline_heldout.json (offline). Rendered via plot_utils (fonttype=42, no Type-3).
Usage: python -m experiments.inversion2_neural.figs.plot_portfolio_channels
"""

from __future__ import annotations

import json
import os


import numpy as np  # noqa: E402
from scripts import plot_utils  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(__file__)
PIPE = os.path.abspath(
    os.path.join(
        HERE, "..", "..", "..", "vendor", "results", "after_defense_aware", "pipeline_heldout.json"
    )
)
LABEL = {
    "none": "none",
    "D1_noise": "D1",
    "D2_intrachain_asym": "D2",
    "D3_varied_strength": "D3",
    "D4_weightpreserving": "D4",
    "D5_h_redistribute": "D5",
    "Dtopo_decoy_phys": "D6",
}
ORDER = [
    "none",
    "D1_noise",
    "D2_intrachain_asym",
    "D3_varied_strength",
    "D4_weightpreserving",
    "D5_h_redistribute",
    "Dtopo_decoy_phys",
]


def main() -> None:
    rows = {r["defense"]: r for r in json.load(open(PIPE)) if r["app"] == "portfolio"}
    struct = [max(rows[d]["inv2_v1"], 0.0) for d in ORDER]
    learned = [rows[d]["inv2"] for d in ORDER]
    xs = np.arange(len(ORDER))
    w = 0.40
    d1 = ORDER.index("D1_noise")

    width = plot_utils.use_venue("neurips", "single")
    fig, ax = plt.subplots(figsize=(width, width * 0.66))

    ax.bar(
        xs - w / 2,
        struct,
        w,
        label="structural $\\mathcal{D}_0$",
        color="#BBBBBB",
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    ax.bar(
        xs + w / 2,
        learned,
        w,
        label="learned $\\mathcal{D}$ (ours)",
        color="#CC79A7",
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )

    # the D1 collapse: structural bar is zero-height -> draw a ghost outline + explicit callout + recovery bracket
    ax.bar(
        d1 - w / 2,
        1.0,
        w,
        facecolor="none",
        edgecolor="#c94b4b",
        linewidth=0.9,
        linestyle=(0, (3, 2)),
        zorder=2,
    )
    ax.annotate(
        "",
        xy=(d1 - w / 2, learned[d1]),
        xytext=(d1 - w / 2, 0.0),
        arrowprops=dict(arrowstyle="<->", color="#c94b4b", lw=1.0),
    )
    ax.text(
        d1 - w / 2 - 0.06,
        0.02,
        "$\\mathcal{D}_0$: 0.00",
        color="#c94b4b",
        fontsize=6.6,
        ha="right",
        va="bottom",
        fontweight="bold",
    )
    ax.annotate(
        "value channel destroyed;\nlearned reads bias channel\n($h\\propto p\\,2^{b}$)",
        xy=(d1 + w / 2, learned[d1]),
        xytext=(d1 + 0.32, 0.52),
        fontsize=6.5,
        color="#a23b72",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#a23b72", lw=0.8),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[d] for d in ORDER], fontsize=8)
    ax.set_ylim(0, 1.06)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("portfolio grouping (AMI)", fontsize=8)
    ax.set_xlabel("physical-layer defense", fontsize=8)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(True, axis="y", lw=0.4, alpha=0.4)
    ax.tick_params(labelsize=7)
    ax.set_axisbelow(True)

    fig.tight_layout()
    plot_utils.save(
        fig, os.path.abspath(os.path.join(HERE, "..", "..", "..", "figures", "portfolio_channels"))
    )
    print("wrote figures/portfolio_channels.{pdf,png}")


if __name__ == "__main__":
    main()
