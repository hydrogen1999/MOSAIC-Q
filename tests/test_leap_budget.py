import json

import dimod
import pytest

from mosaic_q.leap.budget import BudgetExceeded, QpuBudget, estimate_access_us
from mosaic_q.leap.guarded import GuardedSampler

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

BQM = dimod.BinaryQuadraticModel.from_ising({0: 1.0}, {(0, 1): -1.0})

class MockQPU:

    def __init__(self, access_us: float = 100_000.0) -> None:
        self.access_us = access_us
        self.calls = 0

    def sample(self, bqm, **kwargs):
        self.calls += 1
        return dimod.SampleSet.from_samples(
            [{0: 1, 1: -1}],
            dimod.SPIN,
            energy=[0.0],
            info={"timing": {"qpu_access_time": self.access_us}},
        )

class SilentQPU(MockQPU):

    def sample(self, bqm, **kwargs):
        self.calls += 1
        return dimod.SampleSet.from_samples([{0: 1, 1: -1}], dimod.SPIN, energy=[0.0], info={})

def _budget(tmp_path, limit=1.0) -> QpuBudget:
    return QpuBudget(limit_seconds=limit, ledger_path=tmp_path / "ledger.json", label="test")

def test_refuses_before_submitting_when_over_budget(tmp_path) -> None:

    qpu = MockQPU()
    guard = GuardedSampler(qpu, _budget(tmp_path, limit=0.001))
    with pytest.raises(BudgetExceeded):
        guard.sample(BQM, num_reads=1000)
    assert qpu.calls == 0, "nothing may be submitted once the budget refuses"

def test_stops_a_runaway_loop_at_the_cap(tmp_path) -> None:

    qpu = MockQPU(access_us=100_000.0)  # 0.1 s per call
    guard = GuardedSampler(qpu, _budget(tmp_path, limit=0.35))
    completed = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(1000):
            guard.sample(BQM, num_reads=100)
            completed += 1
    assert completed < 1000
    assert guard.budget.spent_seconds() <= guard.budget.limit_seconds

def test_spend_survives_a_restart(tmp_path) -> None:

    ledger = tmp_path / "ledger.json"
    first = GuardedSampler(MockQPU(access_us=200_000.0), QpuBudget(1.0, ledger, "a"))
    first.sample(BQM, num_reads=10)
    reborn = QpuBudget(limit_seconds=1.0, ledger_path=ledger, label="b")
    assert reborn.spent_seconds() == pytest.approx(0.2)

def test_a_second_process_sees_the_same_spend(tmp_path) -> None:
    ledger = tmp_path / "ledger.json"
    one = GuardedSampler(MockQPU(access_us=200_000.0), QpuBudget(1.0, ledger, "one"))
    two = GuardedSampler(MockQPU(access_us=200_000.0), QpuBudget(1.0, ledger, "two"))
    one.sample(BQM, num_reads=10)
    two.sample(BQM, num_reads=10)
    assert QpuBudget(1.0, ledger, "audit").spent_seconds() == pytest.approx(0.4)

def test_missing_timing_is_charged_not_ignored(tmp_path) -> None:

    guard = GuardedSampler(SilentQPU(), _budget(tmp_path, limit=10.0))
    guard.sample(BQM, num_reads=100)
    assert guard.budget.spent_seconds() == pytest.approx(estimate_access_us(100) / 1e6)
    entry = json.loads((tmp_path / "ledger.json").read_text())[0]
    assert entry["charged_estimate"] is True

def test_corrupt_ledger_fails_closed(tmp_path) -> None:

    ledger = tmp_path / "ledger.json"
    ledger.write_text("{not json")
    qpu = MockQPU()
    guard = GuardedSampler(qpu, QpuBudget(10.0, ledger, "corrupt"))
    with pytest.raises(BudgetExceeded):
        guard.sample(BQM, num_reads=10)
    assert qpu.calls == 0

def test_estimate_never_undercharges_a_real_response(tmp_path) -> None:

    # a realistic small-problem response: 15.8 ms programming + 1000 * ~91 us
    realistic_us = 15_800 + 1000 * (20 + 50 + 21)
    assert estimate_access_us(1000) > realistic_us

def test_dry_run_touches_no_qpu(tmp_path) -> None:

    qpu = MockQPU()
    guard = GuardedSampler(qpu, _budget(tmp_path, limit=100.0), dry_run=True)
    for _ in range(5):
        guard.sample(BQM, num_reads=1000)
    assert qpu.calls == 0
    assert guard.budget.spent_seconds() == 0.0
    assert guard.dry_run_estimate_s == pytest.approx(5 * estimate_access_us(1000) / 1e6)

def test_plan_reports_whether_an_experiment_fits(tmp_path) -> None:
    guard = GuardedSampler(MockQPU(), _budget(tmp_path, limit=12.0))
    assert guard.plan(submissions=40, num_reads=1000)["fits"] is True
    assert guard.plan(submissions=10_000, num_reads=1000)["fits"] is False

def test_limit_must_be_stated_explicitly(tmp_path) -> None:

    with pytest.raises(TypeError):
        QpuBudget(ledger_path=tmp_path / "l.json")  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        QpuBudget(limit_seconds=0.0, ledger_path=tmp_path / "l.json")
