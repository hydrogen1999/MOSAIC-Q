import sys
from dataclasses import replace
import numpy as np
import networkx as nx
from mosaic_q.embedding.embed import embed_problem
from mosaic_q.attack.structure import refine_with_h, support_components
from mosaic_q.attack.support import refuted_chain_edges
from mosaic_q.metrics.partition import partition_scores
from experiments.image_seg.chain_recovery import refine_structure_aware
from experiments.image_seg.generator import image_seg_qubo
from experiments.portfolio.generator import dwave_portfolio

CHIP, M = "advantage_system4", 16

def refine_threshold(ei, target=None, frac=0.5):

    refuted = refuted_chain_edges(ei, target)
    comps = support_components(ei, target, refuted)
    absj = {e: abs(float(w)) for e, w in ei.J.items()}
    thr = frac * max(absj.values())
    cg = nx.Graph(); cg.add_nodes_from(ei.qubits())
    cg.add_edges_from(e for e, v in absj.items() if v > thr)
    out = []
    for comp in comps:
        out.extend(frozenset(cc) for cc in nx.connected_components(cg.subgraph(comp)))
    return out

def defended_J(ei, q2chain, kind, s, rng):

    J = dict(ei.J)
    chain_e = [e for e in J if q2chain.get(e[0]) == q2chain.get(e[1]) and q2chain.get(e[0]) is not None]
    cs = float(np.median([abs(J[e]) for e in chain_e])) if chain_e else 1.0
    out = dict(J)
    if kind == "D1_noise":                          # add ±s*cs to ALL couplers (logical problem changes)
        for e in J:
            out[e] = J[e] + float(rng.uniform(-s, s)) * cs
    elif kind == "D2_intrachain_asym":              # chain couplers vary WITHIN a chain (logical exact)
        for e in chain_e:
            out[e] = J[e] * (1.0 + float(rng.uniform(-s, s)))
    elif kind == "D3_varied_strength":              # per-CHAIN uniform factor (across chains varied)
        fac = {}
        for e in chain_e:
            c = q2chain[e[0]]
            if c not in fac:
                fac[c] = 1.0 + float(rng.uniform(-s, s))
            out[e] = J[e] * fac[c]
    return out

def ari_both(ei, truth, qubits):
    ah = partition_scores(refine_with_h(ei), truth, qubits).get("ari", float("nan"))
    ax = partition_scores(refine_structure_aware(ei), truth, qubits).get("ari", float("nan"))
    at = partition_scores(refine_threshold(ei), truth, qubits).get("ari", float("nan"))
    return ah, ax, at, max(ah, ax, at)

APPS = {
    "imageseg_cg(uniform-h)": lambda: image_seg_qubo(4, 3, seed=0)[0],
    "portfolio(informative-h)": lambda: dwave_portfolio(8, seed=0)[0],
}

for name, mk in APPS.items():
    bqm = mk()
    ei, g = embed_problem(bqm, CHIP, M, None, 0)
    truth = [frozenset(c) for c in g.embedding.values()]
    qubits = sorted(ei.qubits())
    q2chain = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    ah0, ax0, at0, ef0 = ari_both(ei, truth, qubits)
    print(f"\n=== {name} ({bqm.num_variables} vars) ===", file=sys.stderr)
    print(f"  baseline:  h-group={ah0:.3f}  chain-edge(exact)={ax0:.3f}  chain-edge(thresh)={at0:.3f}"
          f"  effective={ef0:.3f}", file=sys.stderr)
    for kind in ("D1_noise", "D2_intrachain_asym", "D3_varied_strength"):
        for s in (0.1, 0.3, 0.5, 0.9):
            rng = np.random.default_rng(1)
            ei_d = replace(ei, J=defended_J(ei, q2chain, kind, s, rng))
            ah, ax, at, ef = ari_both(ei_d, truth, qubits)
            print(f"  {kind:20s} s={s:.1f}:  h={ah:.3f}  exact={ax:.3f}  thresh={at:.3f}  eff={ef:.3f}",
                  file=sys.stderr)
