from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt                    # noqa: E402

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xlabel", default=r"noise level  $\epsilon / c^{*}$  (defense strength →)")
    ap.add_argument("--title", default="Defense 1 (random coupling noise): attack ARI and chain-break vs noise level")
    args = ap.parse_args()
    rows = json.load(open(args.input))
    xs = [r["strength"] for r in rows]

    fig, axL = plt.subplots(figsize=(6.6, 4.3), constrained_layout=True)
    axL.plot(xs, [r["neural_ari"] for r in rows], "-o", color="#1565c0", ms=5, lw=1.8,
             label="neural attack ARI")
    axL.plot(xs, [r["hardcoded_ari"] for r in rows], "--s", color="#d1495b", ms=4, lw=1.5,
             label="hardcoded attack ARI")
    axL.set_xlabel(args.xlabel)
    axL.set_ylabel("attack chain-ARI  (privacy: ↓ better defense)")
    axL.set_ylim(0.4, 1.02)
    axL.grid(True, alpha=0.3)

    axR = axL.twinx()
    axR.plot(xs, [r["chain_break_rate"] for r in rows], ":^", color="#2e7d32", ms=5, lw=1.6,
             label="chain-break rate")
    axR.set_ylabel("chain-break rate  (utility cost →)", color="#2e7d32")
    axR.tick_params(axis="y", labelcolor="#2e7d32")
    axR.set_ylim(0, 1.0)

    lines = axL.get_lines() + axR.get_lines()
    axL.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="center right")
    axL.set_title(args.title)
    fig.savefig(args.out + ".pdf")
    fig.savefig(args.out + ".png", dpi=150)
    print(f"wrote {args.out}.png / .pdf")

if __name__ == "__main__":
    main()
