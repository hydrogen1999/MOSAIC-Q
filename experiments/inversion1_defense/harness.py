from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Any

import networkx as nx
import numpy as np

from mosaic_q.attack.structure import refine_with_h, support_components
from mosaic_q.attack.support import refuted_chain_edges
from mosaic_q.embedding.embed import canonical_edge
from mosaic_q.metrics.partition import partition_scores
from experiments.image_seg.chain_recovery import refine_structure_aware

import functools

@functools.lru_cache(maxsize=2)
def _hardware_edges(hardware: str, m: int) -> frozenset:

    from mosaic_q.embedding.embed import target_graph
    t = target_graph(hardware, m)
    return frozenset(canonical_edge((int(a), int(b))) for a, b in t.edges())

# ---------------------------------------------------------------- defenses
def apply_defense(ei, q2chain: dict, kind: str, s: float, rng) -> dict:

    J = dict(ei.J)
    chain_e = [e for e in J if q2chain.get(e[0]) is not None and q2chain.get(e[0]) == q2chain.get(e[1])]
    cs = float(np.median([abs(J[e]) for e in chain_e])) if chain_e else 1.0
    out = dict(J)
    if kind == "none":
        return out
    if kind == "D1_noise":                                   # ±s*cs on ALL couplers
        for e in J:
            out[e] = J[e] + float(rng.uniform(-s, s)) * cs
    elif kind == "D2_intrachain_asym":                       # vary chain couplers WITHIN a chain
        for e in chain_e:
            out[e] = J[e] * (1.0 + float(rng.uniform(-s, s)))
    elif kind == "D3_varied_strength":                       # per-chain uniform factor
        fac: dict[Any, float] = {}
        for e in chain_e:
            c = q2chain[e[0]]
            fac.setdefault(c, 1.0 + float(rng.uniform(-s, s)))
            out[e] = J[e] * fac[c]
    elif kind == "D4_weightpreserving":                      # scramble intra-chain |J| but keep the
        by_chain: dict[Any, list] = defaultdict(list)        # per-chain SUM exact (zero utility cost;
        for e in chain_e:                                    # defeats c* AND mean-value recovery)
            by_chain[q2chain[e[0]]].append(e)
        for es in by_chain.values():
            if len(es) < 2:
                continue
            old = np.array([J[e] for e in es])               # all same sign (ferromagnetic)
            f = 1.0 + rng.uniform(-s, s, len(es))
            denom = float(np.sum(np.abs(old * f)))
            f = f * (float(np.sum(np.abs(old))) / denom) if denom else f
            for e, fe in zip(es, f):
                out[e] = float(J[e] * fe)
    elif kind == "Dtopo_decoy":                              # StructureCamouflage (idealized upper bound):
        # DORMANT: NOT used for any reported number. All D6 results use Dtopo_decoy_phys (below), which
        # restricts decoys to real unused chip couplers; this arbitrary-edge version is kept only to
        # document the idealized bound and must not feed any figure/table.
        chains: dict[Any, list] = defaultdict(list)          # add cross-chain DECOY couplers at chain scale
        for q, c in q2chain.items():                         # (indistinguishable from real chain couplers
            chains[c].append(q)                              # by magnitude) -> tries to induce false merges
        clist = [c for c in chains if chains[c]]
        if len(clist) >= 2 and chain_e:
            existing = {canonical_edge(e) for e in J}
            sign = float(np.sign(J[chain_e[0]]))
            target, added, tries = int(s * len(chain_e)), 0, 0
            while added < target and tries < 30 * target + 30:
                tries += 1
                i, j = rng.choice(len(clist), 2, replace=False)
                q1 = chains[clist[i]][rng.integers(len(chains[clist[i]]))]
                q2 = chains[clist[j]][rng.integers(len(chains[clist[j]]))]
                e = canonical_edge((int(q1), int(q2)))
                if e in existing:
                    continue
                out[e] = sign * cs                           # decoy mimics a chain coupler
                existing.add(e); added += 1
    elif kind == "Dtopo_decoy_phys":                         # StructureCamouflage constrained to the REAL
        programmed = {canonical_edge(e) for e in J}          # chip: decoys only on available-but-unused
        cands = [e for e in _hardware_edges(ei.hardware, ei.m)  # hardware couplers between two chains
                 if e not in programmed and q2chain.get(e[0]) is not None
                 and q2chain.get(e[1]) is not None and q2chain.get(e[0]) != q2chain.get(e[1])]
        if cands and chain_e:
            sign = float(np.sign(J[chain_e[0]]))
            k = min(int(s * len(chain_e)), len(cands))       # capped by what the hardware physically allows
            for i in rng.choice(len(cands), size=k, replace=False) if k > 0 else []:
                out[cands[i]] = sign * cs
    elif kind == "D3_constrained":                           # realistic D3: predict per-chain c_min (the
        extpull: dict[Any, float] = defaultdict(float)       # break threshold) and lower each chain toward
        cdeg: dict[Any, int] = defaultdict(int)              # it, staying in the valid window [c_min, c*]
        for (a, b), w in J.items():
            ca, cb = q2chain.get(a), q2chain.get(b)
            if ca is not None and ca == cb:
                cdeg[a] += 1; cdeg[b] += 1
            elif ca is not None and cb is not None:
                extpull[a] += abs(float(w)); extpull[b] += abs(float(w))
        bychain: dict[Any, list] = defaultdict(list)
        for e in chain_e:
            bychain[q2chain[e[0]]].append(e)
        for es in bychain.values():
            cd = float(np.median([abs(J[e]) for e in es]))   # this chain's current strength (~c*)
            qs = {e[0] for e in es} | {e[1] for e in es}
            cmin = min(cd, max((extpull[q] / cdeg[q] for q in qs if cdeg[q] > 0), default=0.0))
            target = cd - s * (cd - cmin)                    # s=0: keep c*; s=1: down to predicted c_min
            fac = target / cd if cd else 1.0
            for e in es:
                out[e] = float(J[e] * fac)
    elif kind == "D5_h_redistribute":
        pass                                                 # couplings unchanged; h defended separately
    else:
        raise ValueError(kind)
    return out

def apply_h_defense(ei, q2chain: dict, kind: str, s: float, rng) -> dict:

    h = {q: float(ei.h.get(q, 0.0)) for q in ei.qubits()}
    if kind != "D5_h_redistribute":
        return h
    by_chain: dict[Any, list] = defaultdict(list)
    for q, c in q2chain.items():
        by_chain[c].append(q)
    out = dict(h)
    for qs in by_chain.values():
        if len(qs) < 2:
            continue
        old = np.array([h[q] for q in qs])
        scale = s * (float(np.abs(old).mean()) + 1e-12)      # no effect when h == 0 (e.g. maxcut)
        noise = rng.uniform(-scale, scale, len(qs))
        noise -= noise.mean()                                # zero-sum -> chain's total h preserved
        for q, v in zip(qs, old + noise):
            out[q] = float(v)
    return out

def defended_ei(ei, g, kind: str, s: float, seed: int):

    q2chain = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    k_j, _, k_h = kind.partition("+")
    if not k_h:
        k_h = k_j                                            # single kind -> apply_h_defense is identity unless D5
    j = apply_defense(ei, q2chain, k_j, s, np.random.default_rng(seed + 777))
    h = apply_h_defense(ei, q2chain, k_h, s, np.random.default_rng(seed + 888))
    return replace(ei, J=j, h=h), q2chain

# ---------------------------------------------------------------- baselines
def refine_threshold(ei, target=None, frac: float = 0.5):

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

def baseline_channels(ei, g, target=None) -> dict:
    truth = [frozenset(c) for c in g.embedding.values()]
    qb = sorted(ei.qubits())
    ah = partition_scores(refine_with_h(ei), truth, qb).get("ari", float("nan"))
    ax = partition_scores(refine_structure_aware(ei, target), truth, qb).get("ari", float("nan"))
    at = partition_scores(refine_threshold(ei, target), truth, qb).get("ari", float("nan"))
    return {"h_group": float(ah), "chain_edge_exact": float(ax), "chain_edge_thresh": float(at),
            "effective": float(max(ah, ax, at))}

# ---------------------------------------------------------------- features + labels
def _vote_map(partition) -> dict:

    return {q: ci for ci, chain in enumerate(partition) for q in chain}

def featurize(ei, g, target=None, with_votes: bool = True, with_motifs: bool = True) -> dict:

    qubits = sorted(ei.qubits())
    idx = {q: i for i, q in enumerate(qubits)}
    graph = nx.Graph(); graph.add_nodes_from(qubits)
    absj = {}
    for e, w in ei.J.items():
        graph.add_edge(e[0], e[1]); absj[canonical_edge(e)] = abs(float(w))
    maxj = max(absj.values(), default=1.0)
    h = {q: abs(float(ei.h.get(q, 0.0))) for q in qubits}
    maxh = max(h.values(), default=1.0) or 1.0
    deg = dict(graph.degree()); maxdeg = max(deg.values(), default=1) or 1
    refuted = refuted_chain_edges(ei, target)
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    max_inc = {q: max((absj[canonical_edge((q, nb))] for nb in graph.neighbors(q)), default=1.0)
               for q in qubits}
    if with_votes:                                           # hardcoded channels' opinions (ensemble)
        v_hg = _vote_map(refine_with_h(ei))
        v_cx = _vote_map(refine_structure_aware(ei, target))
        v_ct = _vote_map(refine_threshold(ei, target))
    if with_motifs:                                          # walk counts of length 2/3/4 through an edge
        n = len(qubits)                                      # (short cycles); pure topology, size-invariant
        A = np.zeros((n, n), dtype=np.float64)
        for a, b in graph.edges():
            A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1.0
        A2 = A @ A; A3 = A2 @ A; A4 = A3 @ A

    def vote(vm, a, b):
        return 1.0 if vm.get(a) is not None and vm.get(a) == vm.get(b) else 0.0

    node_feat = np.array([[h[q] / maxh, deg[q] / maxdeg] for q in qubits], dtype=np.float32)
    edges, efeat, elab = [], [], []
    for a, b in graph.edges():
        ce = canonical_edge((a, b)); j = absj[ce]; i, k = idx[a], idx[b]
        common = len(list(nx.common_neighbors(graph, a, b)))
        edges.append((i, k))
        row = [j / maxj, j / max_inc[a], j / max_inc[b],
               1.0 if ce in refuted else 0.0, common / maxdeg, abs(h[a] - h[b]) / maxh]
        if with_votes:
            row += [vote(v_hg, a, b), vote(v_cx, a, b), vote(v_ct, a, b)]
        if with_motifs:                                      # log1p tames scale; deg-bounded -> size-stable
            row += [float(np.log1p(A2[i, k])), float(np.log1p(A3[i, k])), float(np.log1p(A4[i, k]))]
        efeat.append(row)
        elab.append(1 if q2c.get(a) == q2c.get(b) else 0)
    return {"node_feat": node_feat, "edges": np.array(edges, dtype=np.int64),
            "edge_feat": np.array(efeat, dtype=np.float32), "edge_label": np.array(elab, dtype=np.int64),
            "chain_id": np.array([q2c[q] for q in qubits], dtype=np.int64),
            "n_nodes": len(qubits), "n_chains": len(g.embedding)}

FEATURE_NAMES = {
    "node": ["|h|/max", "degree/max"],
    "edge": ["|J|/maxJ", "|J|/max_inc_a", "|J|/max_inc_b", "support_refuted", "common_nbrs/max", "|dh|/max",
             "vote_hgroup", "vote_chainedge_exact", "vote_chainedge_thresh",
             "log1p_walk2", "log1p_walk3", "log1p_walk4"],
}
