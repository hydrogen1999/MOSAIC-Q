"""Plot the saved experimental results."""

from __future__ import annotations

import json
import os


from scripts import plot_utils  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

APP_STYLE = {
    "maxcut": ("#0072B2", "o"),
    "mis": ("#D55E00", "s"),
    "imageseg_cg": ("#009E73", "^"),
    "portfolio": ("#CC79A7", "D"),
}
APP_LABEL = {"maxcut": "MaxCut", "mis": "MIS", "imageseg_cg": "image-seg", "portfolio": "portfolio"}
PANELS = [
    ("D1_noise", "D1: coefficient noise"),
    ("D2_intrachain_asym", "D2: intra-chain asym."),
    ("D3_varied_strength", "D3: varied strength"),
    ("D4_weightpreserving", "D4: weight-preserving"),
    ("D5_h_redistribute", "D5: bias redistribution"),
]


def _panel(ax, rows, title):
    by_app = {}
    for r in rows:
        by_app.setdefault(r["app"], []).append(r)
    for app, (col, mk) in APP_STYLE.items():
        recs = sorted(by_app.get(app, []), key=lambda r: r["strength"])
        if not recs:
            continue
        xs = [r["strength"] for r in recs]
        ax.plot(
            xs,
            [r["full_mean"] for r in recs],
            "-",
            color=col,
            marker=mk,
            ms=4.5,
            lw=1.6,
            label=APP_LABEL[app],
            alpha=0.9,
            markeredgecolor="white",
            markeredgewidth=0.4,
        )
    ax.set_ylim(0.80, 1.01)  # zoom: all curves live here; keeps the small differences legible
    ax.set_yticks([0.8, 0.9, 1.0])
    ax.set_xlim(-0.1, 3.1)
    ax.set_xticks([0, 1, 2, 3])
    ax.grid(True, axis="y", lw=0.4, alpha=0.4)
    ax.set_title(title, fontsize=8.5)
    ax.tick_params(labelsize=7)


def main() -> None:
    here = os.path.dirname(__file__)
    ddir = os.path.join(here, "runs", "sweep_A")
    width = plot_utils.use_venue("neurips", "double")
    fig, axes = plt.subplots(2, 3, figsize=(width, width * 0.52), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, (key, title) in zip(axes, PANELS):
        p = os.path.join(ddir, f"{key}.json")
        if os.path.exists(p):
            _panel(ax, json.load(open(p)), title)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("chain recovery (AMI)", fontsize=8)
    for ax in axes[3:]:
        ax.set_xlabel("defense strength $s$", fontsize=8)
    # 6th cell: legend
    leg = axes[5]
    leg.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    leg.legend(
        handles,
        labels,
        loc="center",
        fontsize=8.5,
        frameon=False,
        title="application",
        title_fontsize=8.5,
        handlelength=1.8,
        labelspacing=0.8,
    )
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    plot_utils.save(fig, os.path.join(here, "..", "..", "figures", "value_defense_sweeps"))
    print("wrote figures/value_defense_sweeps.{pdf,png}")


if __name__ == "__main__":
    main()
