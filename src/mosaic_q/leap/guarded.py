from __future__ import annotations

from typing import Any

from mosaic_q.leap.budget import BudgetExceeded, QpuBudget, estimate_access_us

class GuardedSampler:

    def __init__(
        self,
        sampler: Any,
        budget: QpuBudget,
        dry_run: bool = False,
        default_num_reads: int = 1000,
    ) -> None:
        self.sampler = sampler
        self.budget = budget
        self.dry_run = dry_run
        self.default_num_reads = default_num_reads
        self.dry_run_estimate_s = 0.0
        self.calls = 0

    def sample(self, bqm: Any, note: str = "", **kwargs: Any) -> Any:

        num_reads = int(kwargs.get("num_reads", self.default_num_reads))
        estimate_s = self.budget.check(num_reads, note=note)
        self.calls += 1
        if self.dry_run:
            self.dry_run_estimate_s += estimate_s
            return None
        sampleset = self.sampler.sample(bqm, **kwargs)
        # Force the response to resolve before recording: a lazily-fetched sampleset has no
        # timing yet, and recording a missing field would charge the estimate needlessly.
        if hasattr(sampleset, "resolve"):
            sampleset.resolve()
        self.budget.record(sampleset, fallback_reads=num_reads, note=note)
        return sampleset

    def plan(self, submissions: int, num_reads: int | None = None) -> dict[str, Any]:

        reads = self.default_num_reads if num_reads is None else num_reads
        total_s = submissions * estimate_access_us(reads) / 1e6
        return {
            "submissions": submissions,
            "num_reads": reads,
            "estimated_seconds": round(total_s, 3),
            "budget_seconds": self.budget.limit_seconds,
            "remaining_seconds": round(self.budget.remaining_seconds(), 3),
            "fits": total_s <= self.budget.remaining_seconds(),
        }

__all__ = ["BudgetExceeded", "GuardedSampler", "QpuBudget", "estimate_access_us"]
