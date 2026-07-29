from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Upper ends of the published ranges. Deliberately pessimistic: the guard must never
# under-estimate, because an under-estimate is money the user did not agree to spend.
PROGRAMMING_US = 20_000.0
OVERHEAD_US = 20_000.0
ANNEAL_US = 20.0
READOUT_US_MAX = 150.0
DELAY_US = 21.0

class BudgetExceeded(RuntimeError):
    pass

def estimate_access_us(num_reads: int, anneal_us: float = ANNEAL_US) -> float:

    per_read = anneal_us + READOUT_US_MAX + DELAY_US
    return PROGRAMMING_US + OVERHEAD_US + num_reads * per_read

@dataclass
class QpuBudget:

    limit_seconds: float
    ledger_path: Path
    label: str = "unnamed"

    def __post_init__(self) -> None:
        if self.limit_seconds <= 0:
            raise ValueError("limit_seconds must be positive")
        self.ledger_path = Path(self.ledger_path)

    def _entries(self) -> list[dict[str, Any]]:

        if not self.ledger_path.exists():
            return []
        try:
            data = json.loads(self.ledger_path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            raise BudgetExceeded(
                f"ledger {self.ledger_path} is unreadable ({exc}); refusing to submit. "
                "A budget that cannot be read cannot be trusted to be unspent."
            ) from exc
        if not isinstance(data, list):
            raise BudgetExceeded(f"ledger {self.ledger_path} is malformed; refusing to submit")
        return data

    def spent_seconds(self) -> float:
        return sum(float(e.get("access_us", 0.0)) for e in self._entries()) / 1e6

    def remaining_seconds(self) -> float:
        return self.limit_seconds - self.spent_seconds()

    def check(self, num_reads: int, note: str = "") -> float:

        estimate_s = estimate_access_us(num_reads) / 1e6
        remaining = self.remaining_seconds()
        if estimate_s > remaining:
            raise BudgetExceeded(
                f"[{self.label}] refusing to submit {note or 'a problem'}: estimated "
                f"{estimate_s:.3f}s > remaining {remaining:.3f}s "
                f"(limit {self.limit_seconds:.3f}s, spent {self.spent_seconds():.3f}s). "
                "Nothing was sent."
            )
        return estimate_s

    def record(self, sampleset: Any, fallback_reads: int, note: str = "") -> float:

        access_us: float | None = None
        info = getattr(sampleset, "info", None)
        if isinstance(info, dict):
            timing = info.get("timing")
            if isinstance(timing, dict) and "qpu_access_time" in timing:
                access_us = float(timing["qpu_access_time"])
        charged_estimate = access_us is None
        if access_us is None:
            access_us = estimate_access_us(fallback_reads)

        entries = self._entries()
        entries.append(
            {
                "label": self.label,
                "note": note,
                "access_us": access_us,
                "charged_estimate": charged_estimate,
            }
        )
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.write_text(json.dumps(entries, indent=2))
        return access_us / 1e6

    def summary(self) -> str:
        entries = self._entries()
        estimated = sum(1 for e in entries if e.get("charged_estimate"))
        return (
            f"[{self.label}] {len(entries)} submissions, spent {self.spent_seconds():.3f}s "
            f"of {self.limit_seconds:.3f}s ({self.remaining_seconds():.3f}s left)"
            + (f"; {estimated} charged at estimate (QPU reported no timing)" if estimated else "")
        )
