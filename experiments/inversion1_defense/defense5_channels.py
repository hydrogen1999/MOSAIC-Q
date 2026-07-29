import json, os
import numpy as np
from collections import defaultdict
from mosaic_q.embedding.embed import embed_problem
from mosaic_q.attack.structure import refine_with_h
from mosaic_q.metrics.partition import partition_scores
from experiments.inversion1_defense.datagen_v2 import embedding_tasks
from experiments.inversion1_defense.harness import defended_ei, baseline_channels

# h-informative apps where h-grouping is a real channel: portfolio, mis
tasks = [t for t in embedding_tasks() if t["app"] in ("portfolio", "mis")][::3]
emb = [embed_problem(t["mk"](), "advantage_system4", 16, None, t["seed"]) + (t["seed"],) for t in tasks]
STR = [0.0, 0.2, 0.4, 0.6, 1.0, 1.5, 2.0, 3.0]
rows = []
for s in STR:
    hg, eff = [], []
    for ei, g, seed in emb:
        ei_d, _ = defended_ei(ei, g, "D5_h_redistribute", s, seed)
        truth = [frozenset(c) for c in g.embedding.values()]
        qb = sorted(ei.qubits())
        hg.append(partition_scores(refine_with_h(ei_d), truth, qb)["ari"])   # h-grouping channel alone
        eff.append(baseline_channels(ei_d, g)["effective"])                  # best-of-all-channels
    rows.append({"strength": s, "h_grouping_channel": round(float(np.mean(hg)), 4),
                 "effective_attack": round(float(np.mean(eff)), 4)})
    print(f"s={s}: h-grouping channel={np.mean(hg):.3f}  effective attack={np.mean(eff):.3f}")
out = "experiments/inversion1_defense/runs/defense5_channels"
os.makedirs(out, exist_ok=True)
json.dump(rows, open(out + "/channels.json", "w"), indent=1)
print("wrote", out + "/channels.json")
