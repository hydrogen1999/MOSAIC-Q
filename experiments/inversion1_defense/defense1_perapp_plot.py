from __future__ import annotations

import argparse
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt                    # noqa: E402

ORDER = ["imageseg_cg", "portfolio", "mis", "maxcut"]
COLORS = {"maxcut": "#d1495b", "mis": "#e08a1e", "imageseg_cg": "#1565c0", "portfolio": "#2e7d32"}
LABEL = {"maxcut": "maxcut (sparse, h=0)", "mis": "MIS (sparse, h≠0)",
         "imageseg_cg": "image-seg (dense clique)", "portfolio": "portfolio (informative h)"}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xlabel", default=r"noise level  $\epsilon / c^{*}$  (log scale; $\epsilon{=}0$ gives ARI$\approx$1.0)")
    ap.add_argument("--title", default="Defense 1 per application: solid = full model, dashed = that app's topology floor")
    ap.add_argument("--logx", type=int, default=1)
    args = ap.parse_args()
    rows = json.load(open(args.input))
    by = defaultdict(list)
    for r in rows:
        by[r["app"]].append(r)

    fig, ax = plt.subplots(figsize=(7.4, 4.6), constrained_layout=True)
    for app in ORDER:
        rs = sorted((r for r in by[app] if r["strength"] > 0), key=lambda r: r["strength"])
        xs = [r["strength"] for r in rs]
        ax.plot(xs, [r["full_mean"] for r in rs], "-o", color=COLORS[app], ms=4, lw=1.8, label=LABEL[app])
        topo = sum(r["topo_mean"] for r in by[app]) / len(by[app])            # eps-invariant floor
        ax.axhline(topo, ls="--", color=COLORS[app], lw=1.2, alpha=0.6)
    # maxcut worst-case collapse (the tail)
    mc = sorted((r for r in by["maxcut"] if r["strength"] > 0), key=lambda r: r["strength"])
    ax.plot([r["strength"] for r in mc], [r["full_min"] for r in mc], ":", color=COLORS["maxcut"],
            lw=1.2, alpha=0.8, label="maxcut worst-case (min)")
    ax.axhline(0.0, color="0.6", lw=0.8, alpha=0.5)
    if args.logx:
        ax.set_xscale("log")
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel("neural attack chain-ARI")
    ax.set_title(args.title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left", ncol=1)
    fig.savefig(args.out + ".pdf")
    fig.savefig(args.out + ".png", dpi=150)
    print(f"wrote {args.out}.png / .pdf")

if __name__ == "__main__":
    main()
