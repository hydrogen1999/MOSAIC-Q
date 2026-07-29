import pytest

from mosaic_q.embedding.embed import EmbeddedIsing
from mosaic_q.hardware import (
    EXTENDED_J_RANGE,
    H_RANGE,
    PER_QUBIT_COUPLING_RANGE,
    scale_factor,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

def _ei(h: dict[int, float], j: dict[tuple[int, int], float]) -> EmbeddedIsing:
    return EmbeddedIsing(h=h, J=j, hardware="pegasus", m=3)

def test_published_ranges_are_the_advantage_values() -> None:

    assert H_RANGE == (-4.0, 4.0)
    assert EXTENDED_J_RANGE == (-2.0, 1.0)
    assert PER_QUBIT_COUPLING_RANGE == (-18.0, 15.0)

def test_ferromagnetic_couplers_get_twice_the_headroom() -> None:

    ferro = scale_factor(
        _ei({0: 0.0}, {(0, 1): -2.0}), per_qubit_coupling_range=None, _explicit=True
    )
    anti = scale_factor(_ei({0: 0.0}, {(0, 1): 2.0}), per_qubit_coupling_range=None, _explicit=True)
    assert ferro == pytest.approx(1.0)
    assert anti == pytest.approx(2.0)

def test_gauge_is_not_free_under_an_asymmetric_range() -> None:

    negative = scale_factor(
        _ei({0: 0.0}, {(0, 1): -1.6}), per_qubit_coupling_range=None, _explicit=True
    )
    positive = scale_factor(
        _ei({0: 0.0}, {(0, 1): 1.6}), per_qubit_coupling_range=None, _explicit=True
    )
    assert negative != positive
    assert negative == pytest.approx(0.8)  # -1.6 / -2.0
    assert positive == pytest.approx(1.6)  # +1.6 / +1.0

def test_per_qubit_aggregate_limit_binds_on_strong_chains() -> None:

    # one qubit joined by five chain couplers of -2.0 each: total -10.0, within [-18, 15]
    ok = {(0, i): -2.0 for i in range(1, 6)}
    assert scale_factor(_ei({0: 0.0}, ok)) == pytest.approx(1.0)

    # ten such couplers: total -20.0, now the aggregate term dominates
    heavy = {(0, i): -2.0 for i in range(1, 11)}
    assert scale_factor(_ei({0: 0.0}, heavy)) == pytest.approx(20.0 / 18.0)

def test_terms_are_floored_at_zero() -> None:

    assert (
        scale_factor(
            _ei({0: 2.0, 1: 1.0}, {(0, 1): 0.5}), per_qubit_coupling_range=None, _explicit=True
        )
        > 0
    )

def test_normalization_scales_small_problems_up_not_only_down() -> None:

    assert scale_factor(_ei({0: 0.01}, {(0, 1): 0.02})) < 1.0

def test_value_guard_tau_is_exactly_neutral_after_auto_scale() -> None:

    h = {0: 1.0, 1: -2.0}
    j = {(0, 1): -6.163}
    base = scale_factor(_ei(h, j))
    for tau in (0.01, 0.5, 1.0, 7.3, 100.0):
        scaled = scale_factor(
            _ei({k: v * tau for k, v in h.items()}, {k: v * tau for k, v in j.items()})
        )
        # the divisor tracks tau exactly, so coefficient/alpha is invariant
        assert scaled == pytest.approx(base * tau, rel=1e-9)

def test_zephyr_h_range_differs_from_pegasus() -> None:

    from mosaic_q.hardware import ranges_for

    assert ranges_for("pegasus")["h_range"] == (-4.0, 4.0)
    assert ranges_for("advantage_system4")["h_range"] == (-4.0, 4.0)
    assert ranges_for("zephyr")["h_range"] == (-6.0, 6.0)
    assert ranges_for("advantage2_system1")["h_range"] == (-6.0, 6.0)

    # only one aggregate limit exists per generation
    assert ranges_for("pegasus")["per_qubit_coupling_range"] == (-18.0, 15.0)
    assert ranges_for("pegasus")["per_group_coupling_range"] is None
    assert ranges_for("zephyr")["per_qubit_coupling_range"] is None
    assert ranges_for("zephyr")["per_group_coupling_range"] == (-13.0, 10.0)

def test_alpha_uses_the_generations_h_range() -> None:

    h = {0: 6.0, 1: -6.0}
    j = {(0, 1): -0.5}
    peg = scale_factor(EmbeddedIsing(h=h, J=j, hardware="pegasus", m=3))
    zep = scale_factor(EmbeddedIsing(h=h, J=j, hardware="zephyr", m=3))
    assert peg == pytest.approx(6.0 / 4.0)  # h saturates Pegasus's [-4, 4]
    assert zep == pytest.approx(6.0 / 6.0)  # ...but exactly fills Zephyr's [-6, 6]
    assert zep < peg
