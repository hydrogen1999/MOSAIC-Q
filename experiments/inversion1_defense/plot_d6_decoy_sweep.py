"""Camera-ready D6 (topology-decoy) sweep, regenerated with the DEPLOYED models: the defense-blind attacker
A_{-D} (attack_v1_base) collapses as physical-decoy density grows, while the adaptive attacker A
(attack_v3_universal) holds -- the Kerckhoffs point on the one topology defense. Two panels, 4 app lines each,
vs decoy strength. portfolio is flat at 1.0 (decoys impossible there). Data: runs/regen/decoy_{blind,adaptive}.
Rendered via plot_utils (fonttype=42), Okabe-Ito colourblind-safe.
"""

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


def _panel(ax, rows, title):
    by = {}
    for r in rows:
        by.setdefault(r["app"], []).append(r)
    for app, (col, mk) in APP_STYLE.items():
        recs = sorted(by.get(app, []), key=lambda r: r["strength"])
        if recs:
            ax.plot(
                [r["strength"] for r in recs],
                [r["full_mean"] for r in recs],
                "-",
                color=col,
                marker=mk,
                ms=4,
                lw=1.6,
                label=APP_LABEL[app],
                markeredgecolor="white",
                markeredgewidth=0.4,
            )
    ax.axhline(0.5, color="0.65", lw=0.6, ls=":", zorder=0)
    ax.set_ylim(0.35, 1.03)
    ax.set_xlim(-0.1, 3.1)
    ax.set_xlabel("decoy density $s$", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.grid(True, axis="y", lw=0.4, alpha=0.4)
    ax.tick_params(labelsize=7)


def main() -> None:
    here = os.path.dirname(__file__)
    reg = os.path.join(here, "runs", "regen")
    width = plot_utils.use_venue("neurips", "double")
    fig, axes = plt.subplots(1, 2, figsize=(width, width * 0.4), sharey=True)
    _panel(
        axes[0],
        json.load(open(os.path.join(reg, "decoy_blind.json"))),
        "defense-blind $\\mathcal{A}_{-D}$ (collapses)",
    )
    _panel(
        axes[1],
        json.load(open(os.path.join(reg, "decoy_adaptive.json"))),
        "adaptive $\\mathcal{A}$ (holds)",
    )
    axes[0].set_ylabel("chain recovery (AMI)", fontsize=8)
    axes[1].legend(frameon=False, fontsize=7, loc="lower left", ncol=2)
    fig.tight_layout(w_pad=0.6)
    plot_utils.save(fig, os.path.join(here, "..", "..", "figures", "d6_decoy_sweep"))
    print("wrote figures/d6_decoy_sweep.{pdf,png}")


if __name__ == "__main__":
    main()
