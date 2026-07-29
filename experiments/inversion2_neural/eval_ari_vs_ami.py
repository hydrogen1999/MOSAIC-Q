from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score as AMI
from sklearn.metrics import adjusted_rand_score as ARI

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.dataset import generate, labels_from
from experiments.inversion2_neural.pipeline import (CHIP, HERE, M, inv1_chains, load_decoder, load_v3,
                                                    recovered_bqm)

DEFENSES = ("none", "D1_noise", "D2_intrachain_asym", "D3_varied_strength",
            "D4_weightpreserving", "D5_h_redistribute", "Dtopo_decoy_phys")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--out", default="runs/unencode/ari_vs_ami.json")
    args = ap.parse_args()

    v3, thr = load_v3()
    decode_fn, _ = load_decoder("v2c")
    specs = [("portfolio", {"n": 12}), ("imageseg", {"dims": 5, "k": 2})]
    rows = []
    for defense in DEFENSES:
        s = 0.0 if defense == "none" else args.strength
        agg = defaultdict(list)
        for app, params in specs:
            for seed in range(args.seeds):
                bqm, dm = generate(app, seed, **params)
                ei, g = embed_problem(bqm, CHIP, M, None, seed)
                ei_d, _ = defended_ei(ei, g, defense, s, seed)
                chains, _a, cstar = inv1_chains(v3, thr, ei_d, g)
                # chain partition (inversion-1): recovered chain id vs true chain id, over shared qubits
                true_ch = {q: li for li, qs in enumerate(g.embedding.values()) for q in qs}
                pred_ch = {q: ci for ci, c in enumerate(chains) for q in c}
                common = [q for q in true_ch if q in pred_ch]
                if len(common) >= 2:
                    tl = [true_ch[q] for q in common]; pl = [pred_ch[q] for q in common]
                    agg[("chain", app, "ari")].append(float(ARI(tl, pl)))
                    agg[("chain", app, "ami")].append(float(AMI(tl, pl)))
                # entity grouping (inversion-2)
                brec = recovered_bqm(ei_d, chains, g)
                if brec.num_variables < 2:
                    continue
                ent, _ = labels_from(app, brec, dm)
                pred = decode_fn(brec, cstar)
                agg[("group", app, "ari")].append(float(ARI(ent, pred)))
                agg[("group", app, "ami")].append(float(AMI(ent, pred)))
        for level in ("chain", "group"):
            for app, _ in specs:
                if not agg[(level, app, "ari")]:
                    continue
                ari = float(np.mean(agg[(level, app, "ari")]))
                ami = float(np.mean(agg[(level, app, "ami")]))
                row = {"defense": defense, "level": level, "app": app,
                       "ari": round(ari, 3), "ami": round(ami, 3), "delta": round(ami - ari, 3)}
                rows.append(row)
                print(f"  {defense:20s} {level:5s} {app:10s} ARI={ari:.3f} AMI={ami:.3f} "
                      f"delta={ami - ari:+.3f}", flush=True)

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("wrote " + out, flush=True)

if __name__ == "__main__":
    main()
