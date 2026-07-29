import json, os
import numpy as np
from collections import defaultdict
from mosaic_q.embedding.embed import embed_problem, canonical_edge
from experiments.inversion1_defense.datagen_v2 import embedding_tasks
from experiments.inversion1_defense.harness import _hardware_edges

APPS = ["maxcut", "mis", "imageseg_cg", "portfolio"]
HW = list(_hardware_edges("advantage_system4", 16))
head = defaultdict(list); dens = defaultdict(list)
for t in embedding_tasks()[::8]:
    ei, g = embed_problem(t["mk"](), "advantage_system4", 16, None, t["seed"])
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    programmed = {canonical_edge(e) for e in ei.J}
    chain_e = [e for e in ei.J if q2c.get(e[0]) is not None and q2c.get(e[0]) == q2c.get(e[1])]
    if not chain_e: continue
    app = t["app"]
    cands = [e for e in HW if e not in programmed and q2c.get(e[0]) is not None and q2c.get(e[1]) is not None
             and q2c.get(e[0]) != q2c.get(e[1])]
    dens[app].append(len(cands) / len(chain_e))
    ext = defaultdict(float); cdeg = defaultdict(int)
    for (a, b), w in ei.J.items():
        if q2c.get(a) is not None and q2c.get(a) == q2c.get(b): cdeg[a] += 1; cdeg[b] += 1
        elif q2c.get(a) is not None and q2c.get(b) is not None: ext[a] += abs(float(w)); ext[b] += abs(float(w))
    cstar = float(np.median([abs(float(ei.J[e])) for e in chain_e]))
    by = defaultdict(list)
    for e in chain_e: by[q2c[e[0]]].append(e)
    for c, es in by.items():
        qs = set([e[0] for e in es] + [e[1] for e in es])
        cmin = max((ext[q] / cdeg[q] for q in qs if cdeg[q] > 0), default=0.0)
        if cmin > 0: head[app].append(cstar / cmin)
out = {"headroom": {a: head[a] for a in APPS}, "density": {a: dens[a] for a in APPS}}
p = os.path.join(os.path.dirname(__file__), "runs", "regen", "defense_distributions.json")
json.dump(out, open(p, "w"))
print("wrote", p, {a: (len(head[a]), len(dens[a])) for a in APPS})
