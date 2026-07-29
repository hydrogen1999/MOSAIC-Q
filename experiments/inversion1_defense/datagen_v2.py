from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

import dimod
import networkx as nx
import numpy as np

from mosaic_q.embedding.embed import embed_problem
from mosaic_q.problems import maxcut_ising, mis_ising
from experiments.image_seg.generator import image_seg_qubo
from experiments.image_seg.grid_model import grid_seg_qubo
from experiments.inversion1_defense.harness import baseline_channels, defended_ei, featurize
from experiments.portfolio.generator import dwave_portfolio

CHIP, M = "advantage_system4", 16
DEFENSES = [("none", 0.0)] + [
    (d, s) for d in ("D1_noise", "D2_intrachain_asym", "D3_varied_strength", "D4_weightpreserving",
                     "D5_h_redistribute")
    for s in (0.2, 0.4, 0.6, 0.8)] + [
    ("Dtopo_decoy_phys", s) for s in (0.5, 1.0, 2.0, 3.0)]     # physical-constrained decoys (higher density)

# ---------------------------------------------------------------- problem builders (app x size)
def mk_maxcut(topo: str, weights: str, n: int, seed: int) -> dimod.BinaryQuadraticModel:
    if topo == "reg3":
        g = nx.random_regular_graph(3, n, seed=seed)
    elif topo == "reg4":
        g = nx.random_regular_graph(4, n, seed=seed)
    elif topo == "er":
        g = nx.gnm_random_graph(n, 2 * n, seed=seed)      # avg degree ~4
    else:
        raise ValueError(topo)
    return maxcut_ising(g, weights=weights, seed=seed)     # h = 0; logunif = native hard case

def mk_mis(topo: str, n: int, seed: int) -> dimod.BinaryQuadraticModel:
    if topo == "reg3":
        g = nx.random_regular_graph(3, n, seed=seed)
    elif topo == "er":
        g = nx.gnm_random_graph(n, 2 * n, seed=seed)
    else:
        raise ValueError(topo)
    return mis_ising(g)                                    # graph app with h != 0 (penalty biases)

def embedding_tasks(imageseg_only_dims=None) -> list[dict]:

    tasks: list[dict] = []
    if imageseg_only_dims:                                  # graph-cut MRF grid (the paper's model), digit scale
        for dims in imageseg_only_dims:
            for k in (2, 3):
                for seed in range(6):
                    tasks.append({"app": "imageseg_grid", "size_key": f"d{dims}k{k}", "seed": seed,
                                  "mk": (lambda d=dims, kk=k, s=seed: grid_seg_qubo(d, d, k=kk, seed=s)[0])})
        return tasks
    # maxcut — the target regime (h=0); most diversity
    for topo in ("reg3", "reg4", "er"):
        for weights in ("unit", "logunif"):
            for n in (16, 24, 32, 48):
                for seed in range(8):
                    tasks.append({"app": "maxcut", "size_key": f"{topo}-{weights}-n{n}", "seed": seed,
                                  "mk": (lambda t=topo, w=weights, nn=n, s=seed: mk_maxcut(t, w, nn, s))})
    # MIS — the second graph problem (h != 0 from the penalty), completes the graph application
    for topo in ("reg3", "er"):
        for n in (16, 24, 32):
            for seed in range(8):
                tasks.append({"app": "mis", "size_key": f"{topo}-n{n}", "seed": seed,
                              "mk": (lambda t=topo, nn=n, s=seed: mk_mis(t, nn, s))})
    # imageseg complete-graph — uniform-h target regime
    for dims, k in ((3, 2), (3, 3), (4, 2), (4, 3), (5, 2), (5, 3)):
        for seed in range(8):
            tasks.append({"app": "imageseg_cg", "size_key": f"d{dims}k{k}", "seed": seed,
                          "mk": (lambda d=dims, kk=k, s=seed: image_seg_qubo(d, kk, seed=s)[0])})
    # portfolio — informative-h anchor
    for n in (6, 8, 10, 12):
        for seed in range(8):
            tasks.append({"app": "portfolio", "size_key": f"n{n}", "seed": seed,
                          "mk": (lambda nn=n, s=seed: dwave_portfolio(nn, seed=s)[0])})
    return tasks

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1", help="K/N: this host processes idx %% N == K")
    ap.add_argument("--out", default="data_v2")
    ap.add_argument("--defenses", default=None, help="comma-list to generate a SUBSET (e.g. D5_h_redistribute)")
    ap.add_argument("--imageseg-dims", default=None, help="comma-list e.g. 6,8,10: generate ONLY big imageseg_cg at these dims (fine-tune inv-1)")
    args = ap.parse_args()
    k, n_shards = (int(x) for x in args.shard.split("/"))
    defenses = DEFENSES if args.defenses is None else [
        (d, s) for (d, s) in DEFENSES if d in set(args.defenses.split(","))]
    out = os.path.join(os.path.dirname(__file__), args.out)
    os.makedirs(out, exist_ok=True)

    big_dims = [int(x) for x in args.imageseg_dims.split(",")] if args.imageseg_dims else None
    tasks = embedding_tasks(imageseg_only_dims=big_dims)
    mine = [(i, t) for i, t in enumerate(tasks) if i % n_shards == k]
    print(f"[shard {k}/{n_shards}] {len(mine)}/{len(tasks)} embeddings -> {out}", file=sys.stderr)

    manifest, n_inst, n_fail = [], 0, 0
    for idx, t in mine:
        embed_id = f"{t['app']}|{t['size_key']}|seed{t['seed']}"
        try:
            bqm = t["mk"]()
            ei, g = embed_problem(bqm, CHIP, M, None, t["seed"])
        except Exception as e:                              # skip a bad embedding, keep the shard alive
            n_fail += 1
            print(f"[skip idx={idx}] {embed_id}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        effs = []
        for kind, s in defenses:
            ei_d, _ = defended_ei(ei, g, kind, s, t["seed"])
            feat = featurize(ei_d, g)
            base = baseline_channels(ei_d, g)
            name = f"{t['app']}__{t['size_key']}__{kind}_s{s}__seed{t['seed']}"
            np.savez(os.path.join(out, name + ".npz"),
                     **{kk: vv for kk, vv in feat.items() if isinstance(vv, np.ndarray)})
            manifest.append({"name": name, "embed_id": embed_id, "app": t["app"],
                             "size_key": t["size_key"], "defense": kind, "strength": s, "seed": t["seed"],
                             "n_nodes": feat["n_nodes"], "n_chains": feat["n_chains"],
                             "n_edges": int(len(feat["edge_label"])),
                             "same_chain_frac": round(float(feat["edge_label"].mean()), 4), **base})
            effs.append(base["effective"])
            n_inst += 1
        print(f"[idx={idx:3d}] {embed_id:34s} nodes={feat['n_nodes']:4d} chains={feat['n_chains']:3d} "
              f"eff[{min(effs):.2f},{max(effs):.2f}]", file=sys.stderr)

    tag = "" if args.defenses is None else "_" + args.defenses.split(",")[0]
    with open(os.path.join(out, f"manifest_shard{k}{tag}.json"), "w") as f:
        json.dump(manifest, f)
    print(f"[shard {k}/{n_shards}] done: {n_inst} instances, {n_fail} embeddings skipped", file=sys.stderr)

if __name__ == "__main__":
    main()
