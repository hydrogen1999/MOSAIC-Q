import numpy as np
from collections import defaultdict
from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.datagen_v2 import embedding_tasks
from experiments.inversion1_defense.harness import _hardware_edges
from mosaic_q.embedding.embed import canonical_edge

tasks = embedding_tasks()[::8]
per_app = defaultdict(list)
for t in tasks:
    ei, g = embed_problem(t["mk"](), "advantage_system4", 16, None, t["seed"])
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    programmed = {canonical_edge(e) for e in ei.J}
    chain_e = [e for e in ei.J if q2c.get(e[0]) is not None and q2c.get(e[0]) == q2c.get(e[1])]
    cands = [e for e in _hardware_edges("advantage_system4", 16)
             if e not in programmed and q2c.get(e[0]) is not None and q2c.get(e[1]) is not None
             and q2c.get(e[0]) != q2c.get(e[1])]
    if chain_e:
        per_app[t["app"]].append(len(cands) / len(chain_e))     # max achievable decoy density s
print(f"{'app':12s} {'max phys decoy density (cands/chain_couplers)':>46s}")
for a in ["maxcut", "mis", "imageseg_cg", "portfolio"]:
    if per_app[a]:
        v = np.array(per_app[a])
        print(f"{a:12s} median={np.median(v):.2f}  range=[{v.min():.2f},{v.max():.2f}]")
