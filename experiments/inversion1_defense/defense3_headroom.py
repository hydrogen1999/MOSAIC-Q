import numpy as np
from collections import defaultdict
from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.datagen_v2 import embedding_tasks

tasks = embedding_tasks()[::8]
per_app = defaultdict(list)
for t in tasks:
    ei, g = embed_problem(t["mk"](), "advantage_system4", 16, None, t["seed"])
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    ext = defaultdict(float); cdeg = defaultdict(int)
    for (a, b), w in ei.J.items():
        if q2c.get(a) is not None and q2c.get(a) == q2c.get(b):
            cdeg[a] += 1; cdeg[b] += 1
        elif q2c.get(a) is not None and q2c.get(b) is not None:
            ext[a] += abs(float(w)); ext[b] += abs(float(w))
    chain_e = [e for e in ei.J if q2c.get(e[0]) is not None and q2c.get(e[0]) == q2c.get(e[1])]
    if not chain_e:
        continue
    cstar = float(np.median([abs(float(ei.J[e])) for e in chain_e]))
    by = defaultdict(list)
    for e in chain_e:
        by[q2c[e[0]]].append(e)
    heads = []
    for c, es in by.items():
        qs = set([e[0] for e in es] + [e[1] for e in es])
        cmin = max((ext[q] / cdeg[q] for q in qs if cdeg[q] > 0), default=0.0)   # break threshold
        if cmin > 0:
            heads.append(cstar / cmin)
    if heads:
        per_app[t["app"]].append(np.median(heads))

print(f"{'app':12s} {'headroom c*/c_min':>18s} {'% chains at cmin>c* (already marginal)':>40s}")
for a in ["maxcut", "mis", "imageseg_cg", "portfolio"]:
    if per_app[a]:
        h = float(np.median(per_app[a]))
        marg = 100.0 * np.mean([x < 1.0 for x in per_app[a]])
        print(f"{a:12s} {h:>18.2f} {marg:>40.0f}")
