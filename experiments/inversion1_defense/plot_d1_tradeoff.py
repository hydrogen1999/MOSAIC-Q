"""D1 coefficient-noise privacy--utility trade-off (supplementary D1): raising the noise $s$ to suppress the
attack only drives up the chain-break rate, and the deployed adaptive attacker survives anyway. Reads
defense1_sweep.json (deployed universal attacker A vs hardcoded A_0 vs 0-QPU chain-break-rate proxy, swept over
noise s = eps/chain-strength on Advantage_system4). Camera-ready via plot_utils (fonttype=42, no
Type-3, AAAI single column, Okabe-Ito colourblind-safe; grayscale-safe via distinct line styles + markers).

Usage: python experiments/inversion1_defense/plot_d1_tradeoff.py --json <sweep.json> --out <stem>
"""

from __future__ import annotations

import argparse
import json


from scripts import plot_utils  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

BLUE, GREY, VERM = "#0072B2", "#666666", "#D55E00"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True, help="output stem (no extension)")
    args = ap.parse_args()
    rows = sorted(json.load(open(args.json)), key=lambda r: r["strength"])
    s = [r["strength"] for r in rows]
    A = [r["neural_ari"] for r in rows]
    A0 = [r["hardcoded_ari"] for r in rows]
    brk = [r["chain_break_rate"] for r in rows]

    width = plot_utils.use_venue("aaai", "single")
    fig, ax = plt.subplots(figsize=(width, width * 0.74))

    # utility cost: chain-break rate rises (filled area = utility lost)
    ax.fill_between(s, brk, 0, color=VERM, alpha=0.10, zorder=1)
    ax.plot(
        s,
        brk,
        "-^",
        color=VERM,
        ms=4,
        lw=1.6,
        zorder=3,
        markeredgecolor="white",
        markeredgewidth=0.4,
    )
    # deployed adaptive attacker: holds across the whole range
    ax.plot(
        s,
        A,
        "-o",
        color=BLUE,
        ms=4.6,
        lw=2.0,
        zorder=5,
        markeredgecolor="white",
        markeredgewidth=0.4,
    )
    # hardcoded attacker: collapses (what a naive defender thinks the noise buys)
    ax.plot(
        s,
        A0,
        "--s",
        color=GREY,
        ms=3.8,
        lw=1.5,
        zorder=4,
        markeredgecolor="white",
        markeredgewidth=0.4,
    )

    # Table-3 operating point marker
    ax.axvline(0.6, color="#AAAAAA", lw=0.8, ls=":", zorder=1)
    ax.text(
        0.68,
        0.05,
        r"Table 3 ($s{=}0.6$)",
        fontsize=6.2,
        color="#666666",
        ha="left",
        va="bottom",
        rotation=90,
    )

    # inline curve labels (no legend box)
    ax.text(
        3.15,
        0.985,
        r"adaptive $\mathcal{A}$ (deployed)",
        fontsize=6.8,
        color=BLUE,
        ha="left",
        va="bottom",
    )
    ax.text(2.65, 0.815, "chain-break rate", fontsize=6.8, color=VERM, ha="left", va="bottom")
    ax.text(2.35, 0.40, r"hardcoded $\mathcal{A}_0$", fontsize=6.8, color=GREY, ha="left", va="top")

    ax.set_xlim(-0.12, 5.15)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel(r"coefficient noise $s$   ($\times$ chain strength $c^\star$)", fontsize=8)
    ax.set_ylabel("recovery (AMI)  /  chain-break", fontsize=8)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(True, lw=0.4, alpha=0.35)
    ax.tick_params(labelsize=7)

    fig.tight_layout(pad=0.4)
    plot_utils.save(fig, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
