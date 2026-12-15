"""No-network regression tests for paid-job admission and crash recovery."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dimod

from .common import atomic_json, digest, serialize_bqm
from . import qpu_driver as driver


class FakeFuture:
    def __init__(self, sampler, problem_id):
        self.sampler = sampler
        self.problem_id = problem_id

    def wait_id(self, timeout=None):
        return self.problem_id

    @property
    def sampleset(self):
        if self.sampler.disconnect:
            raise ConnectionError("simulated disconnect after provider accepted the job")
        info = {"problem_id": self.problem_id}
        if self.sampler.actual_us is not None:
            info["timing"] = {"qpu_access_time": self.sampler.actual_us}
        return dimod.SampleSet.from_samples(
            {10: 1, 11: 1}, dimod.SPIN, energy=0.0, num_occurrences=[10], info=info
        )


class FakeSampler:
    def __init__(self, estimate_us=10000.0, actual_us=10000.0):
        self.solver = SimpleNamespace(
            estimate_qpu_access_time=self.estimate_qpu_access_time, sample_ising=self.submit
        )
        self.client = self
        self.estimate_us = estimate_us
        self.actual_us = actual_us
        self.submissions = 0
        self.retrievals = 0
        self.disconnect = False

    def estimate_qpu_access_time(self, **kwargs):
        return self.estimate_us

    def submit(self, *args, **kwargs):
        self.submissions += 1
        return FakeFuture(self, f"provider-{self.submissions}")

    def sample_ising(self, *args, **kwargs):
        return self.submit(*args, **kwargs).sampleset

    def retrieve_answer(self, problem_id):
        self.retrievals += 1
        return FakeFuture(self, problem_id)


class PaidRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = SimpleNamespace(
            backend="qpu",
            max_jobs=3,
            max_total_reads=30,
            max_qpu_seconds=1.0,
            max_quota_seconds=1.0,
            max_job_qpu_seconds=0.2,
            max_usd=None,
            usd_per_second=None,
            price_basis="qpu",
            estimate_multiplier=1.5,
            reserve_extra_us=5000.0,
            stop_after_jobs=None,
        )
        self.snapshot = {
            "solver_id": "FAKE-NOT-A-QPU",
            "nodes": [10, 11],
            "edges": [[10, 11]],
            "properties": {
                "num_reads_range": [1, 1000],
                "annealing_time_range": [1.0, 2000.0],
                "quota_conversion_rate": 1.0,
            },
        }
        logical = dimod.BinaryQuadraticModel({0: -1.0}, {}, 0.0, dimod.SPIN)
        self.order = ["a", "b", "c"]
        for cid in self.order:
            job = {
                "job_id": cid,
                "instance_id": "same-logical-instance",
                "backend": "qpu",
                "solver_id": self.snapshot["solver_id"],
                "family": "maxcut",
                "size": 1,
                "seed": 8400,
                "defense": "none",
                "strength": 0.0,
                "added_couplers": 0,
                "parameters": {
                    "num_reads": 10,
                    "annealing_time": 20.0,
                    "auto_scale": True,
                    "answer_mode": "histogram",
                },
                "physical": {"h": [[10, -0.5], [11, -0.5]], "J": [[10, 11, -2.0]]},
                "embedding": {"0": [10, 11]},
                "logical_bqm": serialize_bqm(logical),
                "topology_sha256": digest(
                    {"nodes": self.snapshot["nodes"], "edges": self.snapshot["edges"]}
                ),
            }
            atomic_json(self.root / "jobs" / f"{cid}.json", job)
        atomic_json(self.root / "job_order.json", self.order)
        self.sampler = FakeSampler()

    def run_panel(self):
        return driver.run_jobs(self.root, self.args, self.snapshot, self.sampler)

    def test_job_budget_survives_restart(self):
        self.args.max_jobs = 1
        self.run_panel()
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)

    def test_read_budget_survives_restart(self):
        self.args.max_total_reads = 10
        self.run_panel()
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)

    def test_quota_uses_division_and_stops_before_first_submit(self):
        self.snapshot["properties"]["quota_conversion_rate"] = 0.1
        self.args.max_quota_seconds = 0.15  # 20ms reserve / .1 = .2s quota
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 0)

    def test_usd_limit_stops_before_first_submit(self):
        self.args.max_usd = 0.01
        self.args.usd_per_second = 1.0
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 0)

    def test_nonfinite_budget_is_rejected_before_submission(self):
        self.args.max_qpu_seconds = float("nan")
        with self.assertRaises(ValueError):
            self.run_panel()
        self.assertEqual(self.sampler.submissions, 0)

    def test_missing_quota_conversion_rate_cannot_be_assumed_free(self):
        del self.snapshot["properties"]["quota_conversion_rate"]
        with self.assertRaises((KeyError, ValueError)):
            self.run_panel()
        self.assertEqual(self.sampler.submissions, 0)

    def test_resume_cannot_raise_persisted_budget(self):
        self.args.max_jobs = 1
        self.run_panel()
        self.args.max_jobs = 3
        with self.assertRaises(ValueError):
            self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)

    def test_resume_retrieves_known_id_without_resubmitting(self):
        self.args.max_jobs = 1
        self.sampler.disconnect = True
        with self.assertRaises(ConnectionError):
            self.run_panel()
        self.sampler.disconnect = False
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)
        self.assertEqual(self.sampler.retrievals, 1)
        self.assertTrue((self.root / "results/a.json").exists())

    def test_unknown_submission_is_never_automatically_retried(self):
        with patch.object(FakeFuture, "wait_id", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                self.run_panel()
        with self.assertRaises(RuntimeError):
            self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)

    def test_missing_timing_preserves_raw_but_halts_all_further_spend(self):
        self.sampler.actual_us = None
        with self.assertRaises((ValueError, RuntimeError)):
            self.run_panel()
        self.assertTrue((self.root / "raw_samples/a.json").exists())
        with self.assertRaises((ValueError, RuntimeError)):
            self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)

    def test_reservation_overrun_halts_after_saving_completed_result(self):
        self.sampler.actual_us = 40000.0  # exceeds 1.5 * 10ms + 5ms
        self.run_panel()
        self.assertTrue((self.root / "results/a.json").exists())
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)

    def test_raw_checkpoint_survives_scoring_failure(self):
        self.args.max_jobs = 1
        with patch.object(driver, "evaluate_samples", side_effect=RuntimeError("scorer crashed")):
            with self.assertRaises(RuntimeError):
                self.run_panel()
        self.assertTrue((self.root / "raw_samples/a.json").exists())
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)
        self.assertEqual(self.sampler.retrievals, 0)
        self.assertTrue((self.root / "results/a.json").exists())

    def test_failed_reservation_write_prevents_submission(self):
        # Initialize the ledger without spending, then fail at the reservation.
        (self.root / "STOP").touch()
        self.run_panel()
        (self.root / "STOP").unlink()
        with patch("experiments.evaluation.common.os.fsync", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                self.run_panel()
        self.assertEqual(self.sampler.submissions, 0)

    def test_nonfinite_estimate_does_not_submit(self):
        self.sampler.estimate_us = float("inf")
        with self.assertRaises(ValueError):
            self.run_panel()
        self.assertEqual(self.sampler.submissions, 0)

    def test_actual_quota_and_dollars_are_reconciled(self):
        self.args.max_jobs = 1
        self.args.usd_per_second = 2.0
        self.args.price_basis = "quota"
        self.snapshot["properties"]["quota_conversion_rate"] = 0.5
        self.run_panel()
        totals = json.loads((self.root / "run_status.json").read_text())["totals"]
        self.assertAlmostEqual(totals["qpu_seconds"], 0.01)
        self.assertAlmostEqual(totals["quota_seconds"], 0.02)
        self.assertAlmostEqual(totals["usd"], 0.04)

    def test_estimate_action_never_submits_or_creates_spend_ledger(self):
        report = driver.estimate_jobs(self.root, self.args, self.snapshot, self.sampler)
        self.assertEqual(report["jobs"], 3)
        self.assertAlmostEqual(report["estimated"]["qpu_seconds"], 0.03)
        self.assertAlmostEqual(report["reserved"]["qpu_seconds"], 0.06)
        self.assertEqual(self.sampler.submissions, 0)
        self.assertFalse((self.root / "submission_ledger.json").exists())

    def test_stop_file_prevents_new_submissions(self):
        (self.root / "STOP").touch()
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 0)

    def test_pilot_checkpoint_is_cumulative_and_part_of_total(self):
        self.args.stop_after_jobs = 1
        self.run_panel()
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)
        self.args.stop_after_jobs = None
        self.run_panel()
        self.assertEqual(self.sampler.submissions, 3)

    def test_missing_ledger_with_existing_results_is_not_a_fresh_budget(self):
        self.args.max_jobs = 1
        self.run_panel()
        (self.root / "submission_ledger.json").unlink()
        with self.assertRaises(ValueError):
            self.run_panel()
        self.assertEqual(self.sampler.submissions, 1)


if __name__ == "__main__":
    unittest.main()
