"""Persistent admission limits, not a provider-enforced billing guarantee.

SDK estimates can be wrong. Run one job at a time, reserve before submitting,
charge actual timing immediately, and halt on unknown or unexpected charges.
"""

import json
import math
from .common import atomic_json, digest


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def positive_int(value, name):
    positive(value, name)
    if int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return int(value)


def policy_from_args(args, snapshot):
    policy = {
        name: getattr(args, name)
        for name in [
            "backend",
            "max_jobs",
            "max_total_reads",
            "max_qpu_seconds",
            "max_quota_seconds",
            "max_job_qpu_seconds",
            "max_usd",
            "usd_per_second",
            "price_basis",
            "estimate_multiplier",
            "reserve_extra_us",
        ]
    }
    for name in ["max_jobs", "max_total_reads"]:
        positive_int(policy[name], name)
    for name in ["max_qpu_seconds", "max_quota_seconds", "max_usd", "usd_per_second"]:
        if policy[name] is not None:
            positive(policy[name], name)
    positive(policy["max_job_qpu_seconds"], "max_job_qpu_seconds")
    if positive(policy["estimate_multiplier"], "estimate_multiplier") < 1:
        raise ValueError("estimate_multiplier must be >= 1")
    extra = policy["reserve_extra_us"]
    if not math.isfinite(extra) or extra < 0:
        raise ValueError("reserve_extra_us must be finite and nonnegative")
    if policy["price_basis"] not in ["qpu", "quota"]:
        raise ValueError("price_basis must be qpu or quota")
    if policy["max_usd"] is not None and policy["usd_per_second"] is None:
        raise ValueError("A USD limit requires a verified usd_per_second and price_basis")
    if args.backend == "qpu" and policy["max_quota_seconds"] is None:
        raise ValueError("Set max_quota_seconds explicitly for real-QPU execution")
    policy["quota_conversion_rate"] = positive(
        snapshot["properties"]["quota_conversion_rate"], "quota_conversion_rate"
    )
    policy["solver_id"] = snapshot["solver_id"]
    return policy


def reservation_us(estimate_us, multiplier, extra_us):
    estimate_us = positive(estimate_us, "SDK estimate")
    return positive(estimate_us * multiplier + extra_us, "reserved access time")


def charge(access_us, rate, usd_per_second=None, price_basis="qpu"):
    seconds = access_us / 1e6
    quota = seconds / positive(rate, "quota_conversion_rate")
    usd = (
        None
        if usd_per_second is None
        else (seconds if price_basis == "qpu" else quota) * usd_per_second
    )
    return {"qpu_seconds": seconds, "quota_seconds": quota, "usd": usd}


class Budget:
    def __init__(self, root, policy, jobs):
        self.root = root
        self.path = root / "submission_ledger.json"
        manifest_path = root / "budget_manifest.json"
        manifest = {"schema": 1, "policy": policy, "panel_sha256": digest(jobs)}
        if self.path.exists():
            if not manifest_path.exists():
                raise ValueError(
                    "Missing budget manifest or legacy ledger; reconcile before any submission"
                )
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError(
                    "Persisted budget/solver/panel changed; resume cannot reset or raise limits"
                )
            self.state = json.loads(self.path.read_text())
            if not isinstance(self.state, dict) or self.state.get("manifest") != manifest:
                raise ValueError("Invalid submission ledger; reconcile before any submission")
        else:
            if (
                manifest_path.exists()
                or any((root / "raw_samples").glob("*.json"))
                or any((root / "results").glob("*.json"))
            ):
                raise ValueError(
                    "Missing submission ledger for an existing run; never reset spent budget"
                )
            # This independent marker prevents a deleted ledger becoming a fresh budget.
            atomic_json(manifest_path, manifest)
            self.state = {"manifest": manifest, "entries": []}
            atomic_json(self.path, self.state)
        self.policy = policy
        self.entries = self.state["entries"]
        by_id = {j["job_id"]: j for j in jobs}
        seen = set()
        for entry in self.entries:
            cid = entry["job_id"]
            if cid in seen or cid not in by_id or entry["job_sha256"] != digest(by_id[cid]):
                raise ValueError("Duplicate, unknown or changed job in submission ledger")
            seen.add(cid)
            if entry["num_reads"] != by_id[cid]["parameters"]["num_reads"]:
                raise ValueError("Read count changed in ledger")
            if entry["status"] not in ["reserved", "submitted", "sampled", "complete"]:
                raise ValueError("Unknown submission status")
            if policy["backend"] == "qpu":
                positive(entry["estimated_access_us"], "estimated_access_us")
                positive(entry["reserved_access_us"], "reserved_access_us")
                if entry["status"] != "reserved" and not entry.get("problem_id"):
                    raise ValueError("Missing provider problem ID")
                if entry["status"] in ["sampled", "complete"]:
                    positive(entry.get("actual_access_us"), "actual_access_us")

    def save(self):
        atomic_json(self.path, self.state)

    def find(self, job_id):
        return next((e for e in self.entries if e["job_id"] == job_id), None)

    def totals(self):
        access = sum(e.get("actual_access_us", e["reserved_access_us"]) for e in self.entries)
        return dict(
            jobs=len(self.entries),
            reads=sum(e["num_reads"] for e in self.entries),
            **charge(
                access,
                self.policy["quota_conversion_rate"],
                self.policy["usd_per_second"],
                self.policy["price_basis"],
            ),
        )

    def admission_stop(self, reads, reserved_us):
        p = self.policy
        if any(e["status"] != "complete" for e in self.entries):
            raise RuntimeError("Unresolved submission must be recovered before further spending")
        if any(e.get("actual_access_us", 0) > e["reserved_access_us"] for e in self.entries):
            return "actual_time_exceeded_reservation"
        totals = self.totals()
        extra = charge(
            reserved_us, p["quota_conversion_rate"], p["usd_per_second"], p["price_basis"]
        )
        checks = [
            ("max_jobs", totals["jobs"] + 1),
            ("max_total_reads", totals["reads"] + reads),
            ("max_job_qpu_seconds", reserved_us / 1e6),
            ("max_qpu_seconds", totals["qpu_seconds"] + extra["qpu_seconds"]),
            ("max_quota_seconds", totals["quota_seconds"] + extra["quota_seconds"]),
            ("max_usd", None if extra["usd"] is None else totals["usd"] + extra["usd"]),
        ]
        return next((name for name, used in checks if p[name] is not None and used > p[name]), None)

    def reserve(self, job, estimate_us, reserved_us):
        if self.find(job["job_id"]) is not None:
            raise RuntimeError("Job already reserved; it must not be submitted again")
        entry = {
            "job_id": job["job_id"],
            "job_sha256": digest(job),
            "status": "reserved",
            "num_reads": job["parameters"]["num_reads"],
            "estimated_access_us": estimate_us,
            "reserved_access_us": reserved_us,
        }
        self.entries.append(entry)
        self.save()  # must complete durably BEFORE calling the provider
        return entry

    def record_actual(self, entry, raw):
        if self.policy["backend"] == "qpu":
            access = raw.get("info", {}).get("timing", {}).get("qpu_access_time")
            access = positive(access, "returned qpu_access_time; missing timing halts spending")
            if "actual_access_us" in entry and entry["actual_access_us"] != access:
                raise ValueError("Saved raw timing and ledger disagree")
            entry["actual_access_us"] = access
        else:
            entry["actual_access_us"] = 0.0
        entry["status"] = "sampled"
        self.save()
