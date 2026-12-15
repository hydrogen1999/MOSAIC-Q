from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import dimod
import numpy as np
import torch

from mosaic_q.attack.coefficients import deaggregate
from mosaic_q.embedding.embed import embed_problem
from mosaic_q.metrics.recovery import match_chains
from experiments.inversion1_defense.dataset import collate as collate1
from experiments.inversion1_defense.dataset import instance_from_arrays
from experiments.inversion1_defense.eval import chain_ari, chains_from_scores
from experiments.inversion1_defense.harness import defended_ei, featurize
from experiments.inversion1_defense.model import EdgeStateGNN
from experiments.inversion2_neural.baselines import structural_grouping
from experiments.inversion2_neural.dataset import generate, labels_from
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.pair_model import PairDecoder, group_via_pairs
from experiments.inversion2_neural.tree_decoder import group_via_tree, load_tree

CHIP, M = "advantage_system4", 16
HERE = os.path.dirname(__file__)
V3_PATH = os.path.join(HERE, "..", "inversion1_defense", "models", "attack_v3_universal", "model.pt")
V2B_PATH = os.path.join(HERE, "models", "v2b_pairwise", "decoder_v2b.pt")
V2C_PATH = os.path.join(HERE, "models", "v2c_trees", "decoder_gbm.joblib")

def load_v3(path=V3_PATH):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = EdgeStateGNN(d=ck["dim"], n_edge_feat=ck["n_edge_feat"]).eval()
    m.load_state_dict(ck["state_dict"])
    return m, float(ck["best_thr"])

def load_v2b(path=V2B_PATH):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PairDecoder().eval()
    m.load_state_dict(ck["state_dict"])
    return m, float(ck["thr"])

def load_decoder(kind="v2c", path=None):

    if kind == "v2c":
        bundle = load_tree(path or V2C_PATH)
        return (lambda brec, cstar: group_via_tree(bundle, brec, cstar)), "v2c"
    if kind == "v2b":
        m, thr = load_v2b(path or V2B_PATH)
        return (lambda brec, cstar: group_via_pairs(m, brec, brec.num_variables, thr, cstar)), "v2b"
    raise ValueError(f"unknown decoder kind {kind!r} (use v2c or v2b)")

def inv1_chains(v3, thr, ei_d, g):

    feat = featurize(ei_d, g)
    qubits = sorted(ei_d.qubits())                                # node index i <-> qubit qubits[i]
    it = instance_from_arrays(feat["node_feat"], feat["edges"], feat["edge_feat"],
                              feat["edge_label"], feat["chain_id"])
    b = collate1([it])
    with torch.no_grad():
        lg = v3.masked_logits(v3(b, mask_value=False), b["refuted"])
    p = torch.sigmoid(lg).numpy()
    e, r = it["edges"].numpy(), it["refuted"].numpy()
    cl = e[r] if r.any() else None
    chains_idx = chains_from_scores(feat["n_nodes"], e, p, thr, cannot_link=cl)
    ari = chain_ari(feat["n_nodes"], e, p >= thr, feat["chain_id"], cannot_link=cl)
    chains = [frozenset(qubits[i] for i in c) for c in chains_idx]  # node idx -> qubit id
    owner = {q: k for k, c in enumerate(chains) for q in c}         # chain strength c* = median within-chain |J|
    within = [abs(float(w)) for (a, b), w in ei_d.J.items()
              if owner.get(a) is not None and owner.get(a) == owner.get(b)]
    cstar = float(np.median(within)) if within else None
    return chains, float(ari), cstar

def recovered_bqm(ei_d, chains, g, cstar=None, alpha=0.85):

    matched = match_chains(chains, g)
    h_rec, j_rec = deaggregate(ei_d, chains)
    bqm = dimod.BinaryQuadraticModel(dimod.SPIN)
    for ia, w in h_rec.items():
        la = matched.get(ia)
        if la is not None and la >= 0:
            bqm.add_linear(la, float(w))
    for (ia, ib), w in j_rec.items():
        la, lb = matched.get(ia), matched.get(ib)
        if la is not None and lb is not None and la >= 0 and lb >= 0 and la != lb:
            if cstar is not None and abs(float(w)) >= alpha * cstar:   # decoy tier -> drop
                continue
            bqm.add_quadratic(la, lb, float(w))
    return bqm

def run_one(app, params, seed, defense, s, v3, v3_thr, decode_fn):
    bqm, dm = generate(app, seed, **params)
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    ei_d, _ = defended_ei(ei, g, defense, s, seed)        # defense changes couplers, not the embedding g
    chains, inv1_ari, cstar = inv1_chains(v3, v3_thr, ei_d, g)
    brec = recovered_bqm(ei_d, chains, g)                 # cstar filter OFF: it conflates D1 noise-inflation
    # with D6 decoys (no single magnitude threshold works for both). Kept dormant for a future gap-detector.
    if brec.num_variables < 2:
        return {"app": app, "inv1_ari": inv1_ari, "inv2": 0.0, "inv2_v1": 0.0, "n_rec": brec.num_variables}
    ent, _ = labels_from(app, brec, dm)                       # true entity of each recovered logical var
    inv2_ari = grouping_ari(decode_fn(brec, cstar), ent)      # selected inv-2 decoder (default v2c trees)
    try:
        v1_ari = grouping_ari(structural_grouping(app, brec), ent)
    except Exception:
        v1_ari = float("nan")
    return {"app": app, "inv1_ari": inv1_ari, "inv2": inv2_ari, "inv2_v1": v1_ari, "n_rec": brec.num_variables}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--defenses", default="none", help="comma list: none,D1_noise,...,Dtopo_decoy_phys")
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--decoder", default="v2c", choices=("v2c", "v2b"), help="inv-2 decoder (default: v2c trees)")
    ap.add_argument("--decoder-path", default=None, help="override the decoder checkpoint path")
    ap.add_argument("--heldout", action="store_true",
                    help="evaluate on held-out sizes (portfolio n=12, image-seg dims=5) — leak-free, for the "
                         "report; default uses the in-distribution demo sizes")
    ap.add_argument("--out", default="runs/pipeline/results.json")
    ap.add_argument("--chip", default="advantage_system4",
                    help="target topology: advantage_system4 (real Pegasus) | zephyr | pegasus (ideal)")
    ap.add_argument("--m", type=int, default=16, help="lattice size for ideal topologies (e.g. zephyr m)")
    args = ap.parse_args()
    global CHIP, M
    CHIP, M = args.chip, args.m
    v3, v3_thr = load_v3()
    dpath = args.decoder_path
    if dpath and not os.path.isabs(dpath):
        dpath = os.path.join(HERE, dpath)
    decode_fn, dlabel = load_decoder(args.decoder, dpath)
    if args.heldout:                                          # leak-free: strictly larger than any training size
        specs = [("portfolio", {"n": 12}), ("imageseg", {"dims": 5, "k": 2})]
    else:
        specs = ([("portfolio", {"n": n}) for n in (6, 8, 10)]
                 + [("imageseg", {"dims": d, "k": 2}) for d in (3, 4)])
    rows = []
    for defense in args.defenses.split(","):
        s = 0.0 if defense == "none" else args.strength
        agg = defaultdict(lambda: defaultdict(list))
        for app, params in specs:
            for seed in range(args.seeds):
                r = run_one(app, params, seed, defense, s, v3, v3_thr, decode_fn)
                for k in ("inv1_ari", "inv2", "inv2_v1"):
                    agg[app][k].append(r[k])
        for app in {a for a, _ in specs}:
            row = {"defense": defense, "s": s, "app": app, "decoder": dlabel, "n_seeds": args.seeds,
                   **{k: round(float(np.nanmean(agg[app][k])), 3) for k in ("inv1_ari", "inv2", "inv2_v1")},
                   **{f"{k}_std": round(float(np.nanstd(agg[app][k])), 3) for k in ("inv1_ari", "inv2", "inv2_v1")}}
            rows.append(row)
            print(f"  {defense:18s} {app:10s} inv1={row['inv1_ari']:.3f} "
                  f"inv2({dlabel})={row['inv2']:.3f} inv2_v1={row['inv2_v1']:.3f}", flush=True)
    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
