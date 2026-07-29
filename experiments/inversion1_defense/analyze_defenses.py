from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt                    # noqa: E402

DEF_ORDER = ["D1_noise", "D2_intrachain_asym", "D3_varied_strength", "D4_weightpreserving",
             "D5_h_redistribute"]
COLORS = {"D1_noise": "#d1495b", "D2_intrachain_asym": "#2e7d32", "D3_varied_strength": "#1565c0",
          "D4_weightpreserving": "#a15fb0", "D5_h_redistribute": "#e08a1e"}
LABEL = {d: d.split("_")[0] for d in DEF_ORDER}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    here = os.path.dirname(__file__)
    runs = os.path.join(here, args.runs)
    out = os.path.join(here, args.out) if args.out else os.path.join(runs, "defense_analysis")

    summaries = {}
    for d in DEF_ORDER:
        fp = os.path.join(runs, f"def_{d}", "summary.json")
        if os.path.exists(fp):
            summaries[d] = json.load(open(fp))

    print(f"{'defense':22s} {'strength':>8s} {'neural':>8s} {'hardcoded':>10s} {'gap':>6s} {'n':>4s}")
    combined = {}
    for d, s in summaries.items():
        bs = s["by_strength"]
        combined[d] = bs
        for sk in sorted(bs, key=float):
            row = bs[sk]
            print(f"{d:22s} {sk:>8s} {row['ari']:>8.3f} {row['baseline']:>10.3f} "
                  f"{row['ari'] - row['baseline']:>+6.2f} {row['n']:>4}")
    json.dump(combined, open(out + ".json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
    for d, s in summaries.items():
        bs = s["by_strength"]
        ks = sorted(bs, key=float)                    # keys are str(float): "0.0","0.2",...
        xs = [float(k) for k in ks]
        ax.plot(xs, [bs[k]["ari"] for k in ks], "-o", color=COLORS[d], ms=5, lw=1.6, label=LABEL[d])
        ax.plot(xs, [bs[k]["baseline"] for k in ks], "--", color=COLORS[d], lw=1.2, alpha=0.7)
    ax.set_xlabel("defense strength  (0 = no defense →)")
    ax.set_ylabel("attack chain-ARI")
    ax.set_title("Isolated per-defense attack: neural (solid) vs hardcoded (dashed)")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=min(0.5, ax.get_ylim()[0]))
    ax.legend(title="defense", fontsize=8, ncol=2)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=150)
    print(f"\nfigure -> {out}.png ; data -> {out}.json")

if __name__ == "__main__":
    main()
