import pytest

from mosaic_q.attack.dequadratize import dequadratize, expand, infer_ancillas, infer_penalty
from mosaic_q.quadratize import quadratize, random_hubo

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

@pytest.mark.parametrize("strength", [5.0, 12.7])
def test_penalty_is_self_identifying(strength: float) -> None:

    poly = random_hubo(n=12, n_terms=8, order=3, seed=0)
    bqm, key = quadratize(poly, strength=strength)
    assert infer_penalty(bqm) == pytest.approx(key.strength)

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_cubic_hubo_is_recovered_exactly_and_keylessly(seed: int) -> None:
    poly = random_hubo(n=14, n_terms=10, order=3, seed=seed)
    bqm, key = quadratize(poly, strength=5.0)

    lam = infer_penalty(bqm)
    ancillas = infer_ancillas(bqm)  # no key
    recovered = dequadratize(bqm, ancillas, lam)

    assert set(ancillas) == set(key.ancillas)
    for a, pair in ancillas.items():
        assert frozenset(pair) == frozenset(key.ancillas[a])

    cubic = {t: w for t, w in recovered.items() if len(t) == 3}
    assert set(cubic) == set(key.poly)
    for term, weight in key.poly.items():
        assert cubic[term] == pytest.approx(weight)

def test_attack_never_reads_ancilla_names() -> None:

    poly = random_hubo(n=12, n_terms=8, order=3, seed=0)
    bqm, key = quadratize(poly, strength=5.0)
    relabel = {v: i for i, v in enumerate(sorted(bqm.variables, key=str))}
    opaque = bqm.relabel_variables(relabel, inplace=False)

    lam = infer_penalty(opaque)
    ancillas = infer_ancillas(opaque)
    assert lam == pytest.approx(key.strength)
    assert {relabel[a] for a in key.ancillas} == set(ancillas)

def test_expand_resolves_nested_ancillas() -> None:
    ancillas = {"w1": (0, 1), "w2": ("w1", 2)}
    assert expand(ancillas, "w2") == frozenset((0, 1, 2))
    assert expand(ancillas, 5) == frozenset((5,))

def test_quartic_is_only_partially_recovered() -> None:

    poly = random_hubo(n=14, n_terms=8, order=4, seed=0)
    bqm, key = quadratize(poly, strength=5.0)
    ancillas = infer_ancillas(bqm)
    recall = len(set(ancillas) & set(key.ancillas)) / len(key.ancillas)
    assert 0.4 < recall < 1.0, "order-4 recall should be partial, not perfect or zero"
