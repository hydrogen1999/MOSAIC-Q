from collections import defaultdict

import numpy as np

from mosaic_q.embedding.embed import embed_problem
from experiments.image_seg.generator import image_seg_qubo
from experiments.inversion1_defense.harness import apply_defense, defended_ei, featurize

def _setup():
    bqm, _, _ = image_seg_qubo(3, 3, seed=0)
    ei, g = embed_problem(bqm, "advantage_system4", 16, None, 0)
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    return ei, g, q2c

def _logical_coupls(J, q2c) -> dict:

    inter: dict = {}
    for (a, b), w in J.items():
        ca, cb = q2c.get(a), q2c.get(b)
        if ca is not None and cb is not None and ca != cb:
            inter[(min(ca, cb), max(ca, cb))] = inter.get((min(ca, cb), max(ca, cb)), 0.0) + float(w)
    return inter

def _chain_edges(ei, q2c):
    return [e for e in ei.J if q2c.get(e[0]) is not None and q2c.get(e[0]) == q2c.get(e[1])]

def test_D2_D3_D4_preserve_the_logical_problem_exactly():
    ei, _, q2c = _setup()
    base = _logical_coupls(ei.J, q2c)
    for kind in ("D2_intrachain_asym", "D3_varied_strength", "D4_weightpreserving"):
        Jd = apply_defense(ei, q2c, kind, 0.6, np.random.default_rng(1))
        sig = _logical_coupls(Jd, q2c)
        assert set(sig) == set(base)
        assert all(abs(sig[k] - base[k]) < 1e-9 for k in base), kind    # zero utility cost

def test_D1_changes_the_logical_problem():
    ei, _, q2c = _setup()
    base = _logical_coupls(ei.J, q2c)
    Jd = apply_defense(ei, q2c, "D1_noise", 0.6, np.random.default_rng(1))
    sig = _logical_coupls(Jd, q2c)
    assert any(abs(sig[k] - base[k]) > 1e-6 for k in base)              # D1 has a utility cost

def test_zero_cost_defenses_keep_chains_ferromagnetic():
    ei, _, q2c = _setup()
    ce = _chain_edges(ei, q2c)
    sign0 = {e: np.sign(ei.J[e]) for e in ce}
    for kind in ("D2_intrachain_asym", "D3_varied_strength", "D4_weightpreserving"):
        Jd = apply_defense(ei, q2c, kind, 0.8, np.random.default_rng(2))
        assert all(Jd[e] != 0 and np.sign(Jd[e]) == sign0[e] for e in ce), kind   # no chain-break

def test_D4_preserves_per_chain_total_coupling():
    ei, _, q2c = _setup()
    by = defaultdict(list)
    for e in _chain_edges(ei, q2c):
        by[q2c[e[0]]].append(e)
    Jd = apply_defense(ei, q2c, "D4_weightpreserving", 0.6, np.random.default_rng(3))
    for es in by.values():
        if len(es) < 2:
            continue
        assert abs(sum(abs(ei.J[e]) for e in es) - sum(abs(Jd[e]) for e in es)) < 1e-6

def test_D3_constrained_only_reduces_uniform_within_no_flip():
    from collections import defaultdict as dd
    bqm, _, _ = image_seg_qubo(3, 3, seed=0)
    ei, g = embed_problem(bqm, "advantage_system4", 16, None, 0)
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    ei_d, _ = defended_ei(ei, g, "D3_constrained", 1.0, 0)
    ce = _chain_edges(ei, q2c)
    assert all(abs(ei_d.J[e]) <= abs(ei.J[e]) + 1e-6 for e in ce)          # only lowers chain strength
    assert all(np.sign(ei_d.J[e]) == np.sign(ei.J[e]) for e in ce)         # never flips sign
    by = dd(list)
    for e in ce:
        by[q2c[e[0]]].append(e)
    for es in by.values():                                                 # uniform within a chain
        if len(es) > 1:
            v = [abs(float(ei_d.J[e])) for e in es]
            assert max(v) - min(v) < 1e-3 * max(v)
    prob = [e for e in ei.J if q2c.get(e[0]) != q2c.get(e[1])]
    assert all(ei_d.J[e] == ei.J[e] for e in prob)                         # logical objective preserved

def test_D5_breaks_h_grouping_and_preserves_logical_bias():
    from collections import defaultdict as dd

    from mosaic_q.attack.structure import refine_with_h
    from mosaic_q.metrics.partition import partition_scores
    from experiments.inversion1_defense.harness import defended_ei
    from experiments.portfolio.generator import dwave_portfolio
    bqm, _, _ = dwave_portfolio(8, seed=0)                  # informative h -> h-grouping is the channel
    ei, g = embed_problem(bqm, "advantage_system4", 16, None, 0)
    q2c = {q: ci for ci, qs in enumerate(g.embedding.values()) for q in qs}
    ei_d, _ = defended_ei(ei, g, "D5_h_redistribute", 0.6, 0)
    assert dict(ei_d.J) == dict(ei.J)                       # couplings untouched
    by = dd(list)
    for q, c in q2c.items():
        by[c].append(q)
    import math
    for qs in by.values():                                 # per-chain h sum preserved (zero utility cost)
        assert math.isclose(sum(ei.h.get(q, 0.0) for q in qs), sum(ei_d.h.get(q, 0.0) for q in qs),
                            rel_tol=1e-9, abs_tol=1e-6)      # portfolio biases are ~1e10; relative tol
    truth = [frozenset(c) for c in g.embedding.values()]
    qb = sorted(ei.qubits())
    a0 = partition_scores(refine_with_h(ei), truth, qb)["ari"]
    a1 = partition_scores(refine_with_h(ei_d), truth, qb)["ari"]
    assert a1 < a0                                          # h-grouping degraded

def test_featurize_votes_and_motifs_present_and_informative():
    ei, g, _ = _setup()                                    # undefended -> chain-edge vote should be good
    feat = featurize(ei, g)
    assert feat["edge_feat"].shape[1] == 12                 # 6 base + 3 votes + 3 motif walk-counts
    votes = feat["edge_feat"][:, 6:9]
    assert set(np.unique(votes)).issubset({0.0, 1.0})
    motifs = feat["edge_feat"][:, 9:12]                     # log1p walk counts: finite, non-negative
    assert np.all(np.isfinite(motifs)) and np.all(motifs >= 0.0)
    # on an undefended instance the chain-edge-exact vote (col 8) agrees strongly with the true label
    label = feat["edge_label"]
    agree = float(np.mean((feat["edge_feat"][:, 8] > 0.5) == (label > 0.5)))
    assert agree > 0.9
