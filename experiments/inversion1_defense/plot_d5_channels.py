"""D5 channel redundancy (regenerated). D5 collapses the h-grouping channel to ~0 while the effective
best-of-channels attack stays flat -- one closed channel buys nothing. Data: runs/defense5_channels/channels.json.
Rendered via plot_utils (fonttype=42)."""

import json, os

from scripts import plot_utils
import matplotlib.pyplot as plt

here = os.path.dirname(__file__)
d = json.load(open(os.path.join(here, "runs", "defense5_channels", "channels.json")))
d = sorted(d, key=lambda r: r["strength"])
xs = [r["strength"] for r in d]
width = plot_utils.use_venue("neurips", "single")
fig, ax = plt.subplots(figsize=(width, width * 0.62))
ax.plot(
    xs,
    [r["h_grouping_channel"] for r in d],
    "-o",
    color="#D55E00",
    ms=3.5,
    lw=1.6,
    label="h-grouping channel (D5's target)",
)
ax.plot(
    xs,
    [r["effective_attack"] for r in d],
    "-s",
    color="#0072B2",
    ms=3.5,
    lw=1.6,
    label="effective attack $\\mathcal{A}$",
)
ax.axhline(0, color="0.6", lw=0.6, ls=":")
ax.set_xlabel("D5 strength $s$", fontsize=8)
ax.set_ylabel("recovery (AMI)", fontsize=8)
ax.set_ylim(-0.1, 1.03)
ax.legend(frameon=False, fontsize=7, loc="center right")
ax.grid(True, axis="y", lw=0.4, alpha=0.4)
ax.tick_params(labelsize=7)
fig.tight_layout()
plot_utils.save(fig, os.path.join(here, "..", "..", "figures", "d5_channels"))
print("wrote figures/d5_channels")
