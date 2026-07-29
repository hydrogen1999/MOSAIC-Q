import numpy as np
from mosaic_q.embedding.embed import embed_problem, canonical_edge
from experiments.inversion1_defense.datagen_v2 import embedding_tasks
from experiments.inversion1_defense.harness import defended_ei

def brute_min(hL, JL, varlist):
    n = len(varlist); idx = {v: i for i, v in enumerate(varlist)}
    Jm = np.zeros((n, n)); hv = np.zeros(n)
    for (a, b), w in JL.items():
        Jm[idx[a], idx[b]] += w; Jm[idx[b], idx[a]] += w
    for v, w in hL.items():
        hv[idx[v]] += w
    bestE, bestS = None, None
    for bits in range(1 << n):
        s = np.array([1 - 2 * ((bits >> i) & 1) for i in range(n)], dtype=np.float64)
        E = 0.5 * s @ Jm @ s + hv @ s
        if bestE is None or E < bestE:
            bestE, bestS = E, s.copy()
    return bestE, bestS

def energy(hL, JL, s, varlist):
    idx = {v: i for i, v in enumerate(varlist)}
    return (sum(w * s[idx[a]] * s[idx[b]] for (a, b), w in JL.items())
            + sum(w * s[idx[v]] for v, w in hL.items()))

tasks = [t for t in embedding_tasks() if t["app"] in ("imageseg_cg", "mis")][:80]
print(f"{'app':>10} {'size':>7} {'seed':>4} {'n':>3} {'s':>4} {'ndec':>4} {'cs/mxJ':>6} {'ham':>6} {'dObj%':>6}")
done = 0
for t in tasks:
    if done >= 8:
        break
    bqm = t["mk"]()
    varlist = list(bqm.variables); n = len(varlist)
    if n > 18 or len(bqm.quadratic) == 0:
        continue
    hL = dict(bqm.linear); JL = {tuple(sorted(k)): float(v) for k, v in bqm.quadratic.items()}
    maxJL = max(abs(v) for v in JL.values())
    try:
        ei, g = embed_problem(bqm, "advantage_system4", 16, None, t["seed"])
    except Exception:
        continue
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    ci2var = {ci: var for ci, var in enumerate(g.embedding.keys())}
    base = {canonical_edge(e) for e in ei.J}
    E0, s0 = brute_min(hL, JL, varlist)
    shown = False
    for s in [0.5, 1.0]:
        ei_d, _ = defended_ei(ei, g, "Dtopo_decoy_phys", s, t["seed"])
        JLc = dict(JL); ndec = 0; cs = 0.0
        for e, w in ei_d.J.items():
            ce = canonical_edge(e)
            if ce in base:
                continue
            a, b = q2c.get(ce[0]), q2c.get(ce[1])
            if a is None or b is None or a == b:
                continue
            key = tuple(sorted((ci2var[a], ci2var[b])))
            JLc[key] = JLc.get(key, 0.0) + float(w); ndec += 1; cs = max(cs, abs(float(w)))
        if ndec == 0:
            continue
        Ec, sc = brute_min(hL, JLc, varlist)
        ham = int(np.sum(s0 != sc))
        dobj = 100.0 * (energy(hL, JL, sc, varlist) - E0) / abs(E0) if E0 != 0 else float("nan")
        print(f"{t['app']:>10} {t['size_key']:>7} {t['seed']:>4} {n:>3} {s:>4} {ndec:>4} "
              f"{cs/maxJL:>6.1f} {ham:>3}/{n:<2} {dobj:>6.1f}")
        shown = True
    if shown:
        done += 1
