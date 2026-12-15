"""Plot the saved experimental results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


from scripts.plot_utils import save, use_venue  # noqa: E402

# Max achievable physical decoy density (cands / chain_couplers), from measure_decoy.py (stride-8).
CAPACITY = {  # app: (median, lo, hi)
    "maxcut": (10.5, 6.25, 28.0),
    "mis": (10.0, 6.25, 28.0),
    "imageseg_cg": (1.49, 0.84, 2.74),
    "portfolio": (0.0, 0.0, 0.0),
}
APPS = ["maxcut", "mis", "imageseg_cg", "portfolio"]
NICE = {"maxcut": "maxcut", "mis": "MIS", "imageseg_cg": "image-seg", "portfolio": "portfolio"}


def _index(path: str) -> dict:
    by: dict = defaultdict(dict)
    for x in json.load(open(path)):
        by[x["app"]][x["strength"]] = x
    return by


def fig_capacity(out: Path) -> None:
    use_venue("neurips", column="single")
    fig, ax = plt.subplots()
    xs = np.arange(len(APPS))
    med = [CAPACITY[a][0] for a in APPS]
    lo = [CAPACITY[a][0] - CAPACITY[a][1] for a in APPS]
    hi = [CAPACITY[a][2] - CAPACITY[a][0] for a in APPS]
    colors = ["#3b7dd8" if CAPACITY[a][0] > 0 else "#c23b3b" for a in APPS]
    ax.bar(
        xs,
        med,
        yerr=[lo, hi],
        capsize=3,
        color=colors,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axhline(1.0, ls="--", lw=0.8, color="gray")
    ax.text(len(APPS) - 0.5, 1.15, "parity (1$\\times$)", fontsize=6, color="gray", ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels([NICE[a] for a in APPS])
    ax.set_ylabel("max physical decoy density")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_yticks([0, 1, 3, 10, 30])
    ax.set_yticklabels(["0", "1", "3", "10", "30"])
    ax.annotate(
        "impossible\n(0 free couplers)",
        xy=(3, 0.02),
        xytext=(2.55, 2.2),
        fontsize=6,
        color="#c23b3b",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#c23b3b", lw=0.7),
    )
    save(fig, str(out / "defense6_capacity"))
    plt.close(fig)


def fig_adaptive(untrained: str, aware: str, out: Path) -> None:
    U, A = _index(untrained), _index(aware)
    all_str = sorted({s for a in APPS if a in A for s in A[a]})
    use_venue("neurips", column="double")
    fig, axes = plt.subplots(1, 4, figsize=(9.0, 2.3), sharey=True)
    for ax, app in zip(axes, APPS):
        S = sorted(A[app]) if app in A else all_str
        au_full = [A[app][s]["full_mean"] for s in S]
        un_full = [U[app][s]["full_mean"] for s in S]
        au_topo = [A[app][s]["topo_mean"] for s in S]
        ax.plot(S, un_full, "o--", color="#c23b3b", lw=1.3, ms=3, label="v1 untrained (full)")
        ax.plot(S, au_full, "o-", color="#2b8a3e", lw=1.8, ms=3.5, label="v2 decoy-aware (full)")
        ax.plot(S, au_topo, "s:", color="#6f42c1", lw=1.1, ms=2.5, label="v2 topology-only")
        ax.set_title(NICE[app], fontsize=8)
        ax.set_xlabel("decoy density $s$")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.25, lw=0.4)
        if app == "portfolio":
            ax.text(
                0.5,
                0.30,
                "decoys\nimpossible",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=7,
                color="#c23b3b",
                style="italic",
            )
    axes[0].set_ylabel("chain ARI")
    axes[0].legend(fontsize=5.6, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    save(fig, str(out / "defense6_adaptive"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    d = "experiments/inversion1_defense/runs"
    ap.add_argument("--untrained", default=f"{d}/decoyphys_perapp/sweep.json")
    ap.add_argument("--aware", default=f"{d}/decoyphys_aware/sweep.json")
    ap.add_argument("--out", default="experiments/inversion1_defense/report/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_capacity(out)
    fig_adaptive(args.untrained, args.aware, out)
    print("wrote defense6_capacity + defense6_adaptive to", out)


if __name__ == "__main__":
    main()
