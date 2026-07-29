from __future__ import annotations

import json
import os
import sys

import dimod
import networkx as nx
import numpy as np

from mosaic_q.embedding.embed import embed_problem
from experiments.image_seg.generator import image_seg_qubo
from experiments.inversion1_defense.harness import baseline_channels, defended_ei, featurize
from experiments.portfolio.generator import dwave_portfolio

CHIP, M = "advantage_system4", 16
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def mk_maxcut(seed):                     # graph app: h=0 -> h-grouping is EMPTY (worst case)
    g = nx.random_regular_graph(3, 24, seed=seed)
    r = np.random.default_rng(seed)
    b = dimod.BinaryQuadraticModel(dimod.SPIN)
    for u, v in g.edges():
        b.add_quadratic(int(u), int(v), float(r.uniform(0.5, 2.0)))
    return b

APPS = {
    "imageseg_cg": lambda s: image_seg_qubo(4, 3, seed=s)[0],   # uniform h
    "portfolio":   lambda s: dwave_portfolio(8, seed=s)[0],     # informative h
    "maxcut":      mk_maxcut,                                   # h = 0
}
DEFENSES = [("none", 0.0)] + [(d, s) for d in ("D1_noise", "D2_intrachain_asym", "D3_varied_strength")
                              for s in (0.3, 0.6, 0.9)]
SEEDS = range(3)

def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = []
    for app, mk in APPS.items():
        for seed in SEEDS:
            bqm = mk(seed)
            ei, g = embed_problem(bqm, CHIP, M, None, seed)
            for kind, s in DEFENSES:
                ei_d, _ = defended_ei(ei, g, kind, s, seed)
                feat = featurize(ei_d, g)
                base = baseline_channels(ei_d, g)
                name = f"{app}_{kind}_s{s}_seed{seed}"
                np.savez(os.path.join(OUT, name + ".npz"),
                         **{k: v for k, v in feat.items() if isinstance(v, np.ndarray)})
                manifest.append({"name": name, "app": app, "defense": kind, "strength": s, "seed": seed,
                                 "n_nodes": feat["n_nodes"], "n_chains": feat["n_chains"],
                                 "n_edges": int(len(feat["edge_label"])),
                                 "same_chain_frac": round(float(feat["edge_label"].mean()), 4), **base})
                print(f"  {name:42s} nodes={feat['n_nodes']:3d} chains={feat['n_chains']:2d} "
                      f"eff={base['effective']:.3f}", file=sys.stderr)
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    # summary: mean effective baseline per (app, defense)
    print(f"\nwrote {len(manifest)} instances -> {OUT}", file=sys.stderr)
    import statistics
    agg = {}
    for m in manifest:
        agg.setdefault((m["app"], m["defense"]), []).append(m["effective"])
    print("\nmean effective baseline ARI per (app, defense):", file=sys.stderr)
    for (app, d), vs in sorted(agg.items()):
        print(f"  {app:12s} {d:20s} {statistics.mean(vs):.3f}", file=sys.stderr)

if __name__ == "__main__":
    main()
