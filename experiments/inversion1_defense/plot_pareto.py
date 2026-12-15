"""Render the Defense Pareto figure from pareto.json (torch-free -> runs locally; Type-3-safe fonts).

Two panels (hardcoded vs neural attacker): x = chain-break rate (utility cost), y = attack chain-ARI
(privacy; lower = better defense). One line per defense, one point per strength. Bottom-left = cheap AND
private (the good corner). Usage: python -m experiments.inversion1_defense.plot_pareto --input pareto.json
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # never Type-3 (venue rule)
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "D1_noise": "#d1495b",
    "D2_intrachain_asym": "#2e7d32",
    "D3_varied_strength": "#1565c0",
    "D4_weightpreserving": "#a15fb0",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = json.load(open(args.input))
    out = args.out or os.path.splitext(args.input)[0]

    has_neural = any(r.get("neural_ari") is not None for r in rows)
    panels = [("baseline_ari", "Hardcoded attacker")]
    if has_neural:
        panels.append(("neural_ari", "Neural attacker"))
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4.6 * len(panels), 4.0),
        constrained_layout=True,
        squeeze=False,
        sharey=True,
    )  # shared scale: honest cross-panel compare
    allv = [r[k] for r in rows for k in ("baseline_ari", "neural_ari") if r.get(k) is not None]
    axes[0][0].set_ylim(min(allv) - 0.03, 1.005)
    for ax, (key, title) in zip(axes[0], panels):
        for d, color in COLORS.items():
            pts = sorted(
                [
                    (r["chain_break_rate"], r[key], r["strength"])
                    for r in rows
                    if r["defense"] == d and r.get(key) is not None
                ],
                key=lambda t: t[2],
            )
            if not pts:
                continue
            xs, ys, ss = zip(*pts)
            ax.plot(xs, ys, "-o", color=color, label=d.split("_")[0], ms=5, lw=1.4)
            ax.annotate(
                f"s={ss[-1]}",
                (xs[-1], ys[-1]),
                fontsize=6,
                color=color,
                xytext=(3, 3),
                textcoords="offset points",
            )
        ax.set_xlabel("chain-break rate  (utility cost →)")
        ax.set_ylabel("attack chain-ARI  (privacy: ↓ better defense)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, title="defense")
    fig.suptitle("Defense Pareto: privacy vs. utility cost (per defense × strength)", fontsize=11)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=150)
    print(
        f"wrote {out}.pdf / {out}.png  ({len(rows)} cells, neural={'yes' if has_neural else 'no'})"
    )


if __name__ == "__main__":
    main()
