from __future__ import annotations

import json
import os
import sys

sys.path[:0] = ["src", "."]
import numpy as np

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.datagen_v2 import mk_maxcut, mk_mis
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.pipeline import inv1_chains, load_v3

CHIP, M = "zephyr", 6
DEFENSES = ["none", "D1_noise", "Dtopo_decoy_phys"]
APPS = {"maxcut": lambda s: mk_maxcut("reg3", "unit", 32, s),
        "mis": lambda s: mk_mis("reg3", 24, s)}

def main() -> None:
    v3, thr = load_v3()
    rows = []
    for app, mk in APPS.items():
        for defense in DEFENSES:
            strength = 0.0 if defense == "none" else 0.6
            aris = []
            for seed in range(5):
                bqm = mk(seed)
                ei, g = embed_problem(bqm, CHIP, M, None, seed)
                ei_d, _ = defended_ei(ei, g, defense, strength, seed)
                _, inv1_ari, _ = inv1_chains(v3, thr, ei_d, g)
                aris.append(inv1_ari)
            row = {"app": app, "defense": defense, "chip": CHIP,
                   "chain_ari": round(float(np.nanmean(aris)), 3),
                   "std": round(float(np.nanstd(aris)), 3), "n": len(aris)}
            rows.append(row)
            print(f"  {app:8s} {defense:18s} chain-AMI={row['chain_ari']:.3f}±{row['std']:.3f}", flush=True)
    out = os.path.join(os.path.dirname(__file__), "runs", "graph_zephyr.json")
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
