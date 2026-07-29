import pytest

from mosaic_q.eval.decoy_id import decoy_id

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

def test_er_with_matched_density_is_the_degenerate_case() -> None:

    r = decoy_id(problem="mis", family="er", n=14, n_decoy=6, o=4, p_decoy=0.3, seeds=6)
    assert r["auc_logistic"] < 0.75

def test_structured_host_exposes_decoys() -> None:

    r = decoy_id(problem="mis", family="complete", n=12, n_decoy=5, o=3, p_decoy=0.3, seeds=6)
    assert r["auc_logistic"] > 0.9

def test_matching_degree_is_not_enough_structure_still_leaks() -> None:

    r = decoy_id(problem="mis", family="geometric", n=14, n_decoy=6, o=4, p_decoy=0.3, seeds=6)
    assert r["auc_rec_clust"] > 0.65

def test_density_mismatch_in_either_direction_exposes_decoys() -> None:
    for p_decoy in (0.1, 0.6):
        r = decoy_id(problem="mis", family="er", n=14, n_decoy=6, o=4, p_decoy=p_decoy, seeds=6)
        assert r["auc_logistic"] > 0.6, f"p_decoy={p_decoy} should leak"

def test_the_auc_chance_floor_is_reported_and_is_not_half() -> None:

    from mosaic_q.eval.decoy_id import chance_floor

    # one small instance: the floor is high
    assert chance_floor(10, 10) > 0.58
    # decoy_id POOLS across instances, which shrinks it -- but not to 0.5
    pooled = chance_floor(100, 220)
    assert 0.50 < pooled < 0.56
    assert chance_floor(10, 10) > pooled, "pooling must shrink the floor"

def test_decoy_id_returns_its_own_floor() -> None:
    r = decoy_id(problem="mis", family="er", n=14, n_decoy=6, o=4, p_decoy=0.3, seeds=6)
    assert "chance_floor" in r
    assert r["chance_floor"] > 0.5, "the floor is never 0.5"
