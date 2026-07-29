import numpy as np
from collections import defaultdict
from dwave.samplers import SimulatedAnnealingSampler
from mosaic_q.embedding.embed import embed_problem, canonical_edge
from experiments.inversion1_defense.datagen_v2 import embedding_tasks
from experiments.inversion1_defense.harness import defended_ei

SAMPLER = SimulatedAnnealingSampler()
READS = 2000

def solve(bqm, seed):
    ss = SAMPLER.sample(bqm, num_reads=READS, seed=seed)
    f = ss.first
    return dict(f.sample), float(f.energy)

def maxcut_value(bqm, s):
    return sum(w * (s[a] != s[b]) for (a, b), w in bqm.quadratic.items())

# representative larger instances: real chains + plentiful decoys
WANT = {"maxcut": ["reg3-unit-n32", "reg4-unit-n48", "er-unit-n48"],
        "mis": ["reg3-n32", "er-n32"],
        "imageseg_cg": ["d4k3", "d5k2"],
        "portfolio": ["n12"]}
picked = []
for t in embedding_tasks():
    if t["seed"] == 0 and t["app"] in WANT and t["size_key"] in WANT[t["app"]]:
        if not any(p["app"] == t["app"] and p["size_key"] == t["size_key"] for p in picked):
            picked.append(t)

print(f"SA reads={READS}")
print(f"{'app':>10} {'size':>13} {'n':>3} {'s':>4} {'ndec':>4} {'c*/maxJ':>7} {'ham%':>5} {'objloss%':>8} {'cut_ratio':>9}")
for t in picked:
    bqm = t["mk"]()
    varlist = list(bqm.variables); n = len(varlist)
    maxJ = max((abs(v) for v in bqm.quadratic.values()), default=1.0)
    try:
        ei, g = embed_problem(bqm, "advantage_system4", 16, None, t["seed"])
    except Exception as e:
        print(f"{t['app']:>10} {t['size_key']:>13}  embed fail {type(e).__name__}"); continue
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    ci2var = {ci: var for ci, var in enumerate(g.embedding.keys())}
    base = {canonical_edge(e) for e in ei.J}
    x0, E0 = solve(bqm, seed=1)
    cut0 = maxcut_value(bqm, x0) if t["app"] == "maxcut" else None
    for s in [0.5, 1.0, 2.0]:
        ei_d, _ = defended_ei(ei, g, "Dtopo_decoy_phys", s, t["seed"])
        decoy = defaultdict(float); cs = 0.0
        for e, w in ei_d.J.items():
            ce = canonical_edge(e)
            if ce in base:
                continue
            a, b = q2c.get(ce[0]), q2c.get(ce[1])
            if a is None or b is None or a == b:
                continue
            decoy[tuple(sorted((ci2var[a], ci2var[b])))] += float(w); cs = max(cs, abs(float(w)))
        if not decoy:
            print(f"{t['app']:>10} {t['size_key']:>13} {n:>3} {s:>4} {0:>4}   (no decoys)"); continue
        bqm_c = bqm.copy()
        for (a, b), w in decoy.items():
            bqm_c.add_interaction(a, b, w)
        xc, _ = solve(bqm_c, seed=1)                      # optimum of the corrupted problem
        Ec_on_orig = bqm.energy(xc)                       # ...scored on the client's TRUE objective
        d = sum(x0[v] != xc[v] for v in varlist)
        if t["app"] == "maxcut":                          # h=0 -> global Z2 symmetry; count up to a global flip
            d = min(d, n - d)
        ham = 100.0 * d / n
        # objective loss: cut-ratio for maxcut; for others, gap relative to the coupling scale (|E0| can be ~0)
        if t["app"] == "maxcut" and cut0:
            objtag = f"cut {maxcut_value(bqm, xc)/cut0:.3f}"
        else:
            scale = abs(E0) if abs(E0) > 0.05 * maxJ * len(bqm.quadratic) else maxJ * len(bqm.quadratic)
            objtag = f"gap {100.0*(Ec_on_orig-E0)/scale:5.1f}%"
        print(f"{t['app']:>10} {t['size_key']:>13} {n:>3} {s:>4} {len(decoy):>4} {cs/maxJ:>7.1f} "
              f"{ham:>5.1f} {objtag:>12}")
