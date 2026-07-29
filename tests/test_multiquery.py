import numpy as np

from mosaic_q.eval.decoy_id import FEATURES, batch_features
from mosaic_q.eval.multiquery import multiquery_attack

def test_batch_mean_recovers_biases_exactly() -> None:
    r = multiquery_attack(problem="mis", family="er", n=10, o=2, use_value_guard=False, seed=0)
    assert r["n_submissions"] == 4
    assert r["median_h_rel_err"] < 1e-9
    assert r["gram_max_rel_err"] < 1e-9

def test_value_guard_does_not_perturb_recovery() -> None:

    plain = multiquery_attack(problem="mis", family="er", n=10, o=2, use_value_guard=False, seed=0)
    guarded = multiquery_attack(problem="mis", family="er", n=10, o=2, use_value_guard=True, seed=0)
    assert guarded["median_h_rel_err"] == plain["median_h_rel_err"]
    assert guarded["gram_max_rel_err"] == plain["gram_max_rel_err"]

def test_maxcut_needs_spike_not_adaptive() -> None:

    spike = multiquery_attack(
        problem="uniform", family="er", n=10, o=2, use_value_guard=False, method="spike", seed=0
    )
    assert spike["gram_max_rel_err"] < 1e-9

def test_decoys_survive_the_batch_attack() -> None:

    r = multiquery_attack(
        problem="mis", family="er", n=10, o=2, use_value_guard=True, n_decoy=4, seed=0
    )
    assert r["n_decoy"] == 4
    assert r["median_h_rel_err"] < 1e-9  # real variables still recovered exactly
    assert r["ident_from_h"] < 0.9  # but the decoys are not thereby exposed

def test_batch_features_shape_and_labels() -> None:
    x, y = batch_features(problem="mis", family="er", n=10, n_decoy=4, o=2, seed=0)
    assert x.shape[0] == y.shape[0]
    assert x.shape[1] == len(FEATURES)
    assert y.dtype == np.bool_
    assert 0 < y.sum() < len(y)  # both classes present, else AUC is undefined

def test_batch_recovers_trimmed_couplings_exactly_when_identifiable() -> None:

    for problem, method in (("logunif", "spike"), ("uniform", "spike"), ("mis", "adaptive")):
        for seed in range(4):
            r = multiquery_attack(
                problem=problem,
                family="er",
                n=12,
                o=4,
                m=6,
                use_value_guard=True,
                method=method,
                seed=seed,
            )
            if r["coupling_rank_deficit"] == 0:  # exact IFF J_{R,T} is full column rank
                assert r["coupling_ica_relerr"] < 1e-6, f"{problem} seed{seed}: full rank => exact"

def test_complete_mis_is_the_rank_deficient_exception() -> None:

    r = multiquery_attack(
        problem="mis",
        family="complete",
        n=12,
        o=4,
        m=6,
        use_value_guard=True,
        method="adaptive",
        seed=0,
    )
    assert r["gram_max_rel_err"] < 1e-9  # Gram still exact
    assert r["coupling_ica_relerr"] > 0.5  # couplings not identifiable (rank deficient)
