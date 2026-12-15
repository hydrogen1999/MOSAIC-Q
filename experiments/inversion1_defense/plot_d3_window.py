"""D3 chain-strength window as a LINE-GRAPH: CDF of per-chain headroom c*/c_min per application. Where a
curve crosses the dashed break line (c*/c_min=1) is the fraction of already-marginal chains. Curves stay
close to 1 -> narrow window -> a valid D3 has little room. Data: runs/regen/defense_distributions.json."""

import json, os

from scripts import plot_utils
import matplotlib.pyplot as plt
import numpy as np

APP = [
    ("maxcut", "MaxCut", "#0072B2"),
    ("mis", "MIS", "#D55E00"),
    ("imageseg_cg", "image-seg", "#009E73"),
    ("portfolio", "portfolio", "#CC79A7"),
]
here = os.path.dirname(__file__)
d = json.load(open(os.path.join(here, "runs", "regen", "defense_distributions.json")))["headroom"]
width = plot_utils.use_venue("neurips", "single")
fig, ax = plt.subplots(figsize=(width, width * 0.66))
for key, lab, col in APP:
    v = np.sort(d[key])
    y = np.arange(1, len(v) + 1) / len(v)
    ax.plot(v, y, color=col, lw=1.7, label=lab)
ax.axvline(1.0, color="#b2182b", ls="--", lw=1.1)
ax.text(1.02, 0.05, "chains break", color="#b2182b", fontsize=6.5, rotation=90, va="bottom")
ax.set_xlim(0.9, 2.6)
ax.set_ylim(0, 1.02)
ax.set_xlabel("chain-strength headroom $c^\\star/c_{\\min}$", fontsize=8)
ax.set_ylabel("fraction of chains $\\leq$", fontsize=8)
ax.grid(True, lw=0.4, alpha=0.4)
ax.tick_params(labelsize=7)
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
plot_utils.save(fig, os.path.join(here, "..", "..", "figures", "d3_window"))
print("wrote d3_window")
