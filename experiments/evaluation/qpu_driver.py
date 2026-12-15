"""Prepare/run/resume paired utility jobs; default plan never contacts a QPU."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import signal
import time
import dimod
import networkx as nx
import numpy as np
from mosaic_q.embedding.embed import target_graph
from mosaic_q.problems import maxcut_ising, mis_ising
from .common import (
    atomic_json,
    compile_on_graph,
    defend,
    digest,
    observation,
    serialize_bqm,
    deserialize_bqm,
)
from .qpu_metrics import evaluate_samples, validate_parameters
from .qpu_budget import Budget, charge, policy_from_args, positive, positive_int, reservation_us

PANELS = {
    "small": [("none", 0.0), ("D1_noise", 0.6), ("D1_noise", 5.0), ("Dtopo_decoy_phys", 1.0)],
    "extended": [
        ("none", 0.0),
        ("D1_noise", 0.2),
        ("D1_noise", 0.6),
        ("D1_noise", 1.0),
        ("D1_noise", 5.0),
        ("Dtopo_decoy_phys", 1.0),
    ],
}
CONFIG = {"timeout": 30, "tries": 10, "max_no_improvement": 10, "chainlength_patience": 10}


def now():
    return datetime.now(timezone.utc).isoformat()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def topology_snapshot(sampler):
    properties = jsonable(sampler.properties)
    # Solver properties are public; no client/configuration object or token is saved.
    return {
        "solver_id": sampler.solver.id,
        "captured_at": now(),
        "nodes": sorted(map(int, sampler.nodelist)),
        "edges": sorted([list(map(int, sorted(e))) for e in sampler.edgelist]),
        "properties": properties,
        "accepted_parameters": sorted(sampler.parameters),
    }


def plan(args):
    conditions = PANELS[args.panel]
    n = 2 * len(args.sizes) * args.seeds * len(conditions)
    return {
        "backend": args.backend,
        "jobs": n,
        "reads_per_job": args.reads,
        "planned_total_reads": n * args.reads,
        "sizes": args.sizes,
        "independent_instances": 2 * len(args.sizes) * args.seeds,
        "paired_conditions": conditions,
        "parameters": {
            "num_reads": args.reads,
            "annealing_time": args.anneal_us,
            "auto_scale": True,
            "answer_mode": "histogram",
            "programming_thermalization": 1000.0,
            "readout_thermalization": 0.0,
            "reduce_intersample_correlation": False,
        },
        "ground_truth_role": "Client-side embedding for solution decoding; not attacker inference.",
        "qpu_submissions_made": 0,
        "status": "plan_only" if args.action == "plan" else "configured",
    }


def build_jobs(root, args, snapshot):
    graph = nx.Graph()
    graph.add_nodes_from(snapshot["nodes"])
    graph.add_edges_from(snapshot["edges"])
    topology = snapshot["properties"].get("topology", {"type": "pegasus", "shape": [16]})
    hardware = topology["type"]
    m = int(topology["shape"][0])
    params = plan(args)["parameters"]
    validate_parameters(snapshot["properties"], params)
    jobs = []
    rng = np.random.default_rng(27102026)
    conditions = PANELS[args.panel]
    for family in ["maxcut", "mis"]:
        for n in args.sizes:
            for seed in range(8400, 8400 + args.seeds):
                graph_l = nx.gnp_random_graph(n, 0.3, seed=seed)
                logical = (
                    maxcut_ising(graph_l, weights="uniform", seed=seed)
                    if family == "maxcut"
                    else mis_ising(graph_l)
                )
                for v in graph_l:
                    logical.add_variable(v, 0.0)
                ei, gt = compile_on_graph(logical, graph, seed, CONFIG, hardware, m)
                instance_id = digest([family, n, seed])[:16]
                for condition_index in rng.permutation(len(conditions)):
                    defense, strength = conditions[condition_index]
                    physical, added = defend(ei, gt, graph, defense, strength, seed)
                    physical = replace(physical, hardware="advantage_meeting_utility")
                    cid = digest([snapshot["solver_id"], instance_id, defense, strength, params])[
                        :20
                    ]
                    job = {
                        "job_id": cid,
                        "instance_id": instance_id,
                        "family": family,
                        "size": n,
                        "seed": seed,
                        "defense": defense,
                        "strength": strength,
                        "added_couplers": added,
                        "solver_id": snapshot["solver_id"],
                        "parameters": params,
                        "logical_bqm": serialize_bqm(logical),
                        "embedding": {str(v): q for v, q in gt.embedding.items()},
                        "chain_strength": gt.chain_strength,
                        "physical": observation(physical, cid, "graph"),
                        "topology_sha256": digest(
                            {"nodes": snapshot["nodes"], "edges": snapshot["edges"]}
                        ),
                        "backend": args.backend,
                        "created_at": now(),
                    }
                    atomic_json(root / "jobs" / f"{cid}.json", job)
                    jobs.append(cid)
                    atomic_json(root / "observations" / "utility" / f"{cid}.json", job["physical"])
    atomic_json(
        root / "public_hardware.json",
        {
            "hardware": "advantage_meeting_utility",
            "nodes": snapshot["nodes"],
            "edges": snapshot["edges"],
        },
    )
    atomic_json(root / "job_order.json", jobs)
    return jobs


def raw_samples(ss):
    ss.resolve()
    return {
        "variables": list(map(int, ss.variables)),
        "samples": ss.record.sample.tolist(),
        "reported_physical_energy": ss.record.energy.tolist(),
        "num_occurrences": ss.record.num_occurrences.tolist(),
        "info": jsonable(ss.info),
        "vartype": "SPIN",
    }


def from_raw(raw):
    return dimod.SampleSet.from_samples(
        (raw["samples"], raw["variables"]),
        dimod.SPIN,
        energy=raw["reported_physical_energy"],
        num_occurrences=raw["num_occurrences"],
        info=raw["info"],
    )


def load_jobs(root, args, snapshot):
    order = json.loads((root / "job_order.json").read_text())
    if not order or len(order) != len(set(order)):
        raise ValueError("Empty or duplicate job order")
    graph = nx.Graph()
    graph.add_nodes_from(snapshot["nodes"])
    graph.add_edges_from(snapshot["edges"])
    topology_hash = digest({"nodes": snapshot["nodes"], "edges": snapshot["edges"]})
    jobs = []
    for cid in order:
        if not isinstance(cid, str) or not cid.isalnum():
            raise ValueError("Invalid job ID")
        job = json.loads((root / "jobs" / f"{cid}.json").read_text())
        if (
            job["job_id"] != cid
            or job["backend"] != args.backend
            or job["solver_id"] != snapshot["solver_id"]
        ):
            raise ValueError("Backend/solver does not match prepared jobs")
        if job["topology_sha256"] != topology_hash:
            raise ValueError("Working graph changed; do not submit this panel")
        validate_parameters(snapshot["properties"], job["parameters"])
        obs = job["physical"]
        h = dict(obs["h"])
        J = {(u, v): w for u, v, w in obs["J"]}
        if not set(h) <= set(graph) or any(not graph.has_edge(u, v) for u, v in J):
            raise ValueError("Prepared problem uses unavailable hardware")
        jobs.append(job)
    return jobs


def estimate_jobs(root, args, snapshot, sampler):
    """Read-only preflight: the SDK estimator does not submit a problem."""
    jobs = load_jobs(root, args, snapshot)
    rate = positive(snapshot["properties"]["quota_conversion_rate"], "quota_conversion_rate")
    if args.usd_per_second is not None:
        positive(args.usd_per_second, "usd_per_second")
    positive(args.estimate_multiplier, "estimate_multiplier")
    if (
        args.estimate_multiplier < 1
        or not np.isfinite(args.reserve_extra_us)
        or args.reserve_extra_us < 0
    ):
        raise ValueError("Invalid reservation margin")
    rows = []
    for job in jobs:
        estimate = positive(
            sampler.solver.estimate_qpu_access_time(
                num_qubits=len(job["physical"]["h"]), **job["parameters"]
            ),
            "SDK estimate",
        )
        reserve = reservation_us(estimate, args.estimate_multiplier, args.reserve_extra_us)
        rows.append(
            {
                "job_id": job["job_id"],
                "physical_qubits": len(job["physical"]["h"]),
                "estimated_access_us": estimate,
                "reserved_access_us": reserve,
            }
        )
    report = {
        "qpu_submissions_made": 0,
        "solver_id": snapshot["solver_id"],
        "panel_sha256": digest(jobs),
        "quota_conversion_rate": rate,
        "jobs": len(jobs),
        "total_reads": sum(j["parameters"]["num_reads"] for j in jobs),
        "usd_per_second": args.usd_per_second,
        "price_basis": args.price_basis,
        "margin": {
            "multiplier": args.estimate_multiplier,
            "extra_us_per_job": args.reserve_extra_us,
        },
        "estimated": charge(
            sum(r["estimated_access_us"] for r in rows), rate, args.usd_per_second, args.price_basis
        ),
        "reserved": charge(
            sum(r["reserved_access_us"] for r in rows), rate, args.usd_per_second, args.price_basis
        ),
        "pilot_first_four_reserved": charge(
            sum(r["reserved_access_us"] for r in rows[:4]),
            rate,
            args.usd_per_second,
            args.price_basis,
        ),
        "rows": rows,
        "scope": "SDK estimate plus admission margin, not a provider-enforced billing ceiling",
    }
    atomic_json(root / "cost_preflight.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    return report


def run_jobs(root, args, snapshot, sampler, should_stop=lambda: False):
    jobs = load_jobs(root, args, snapshot)
    budget = Budget(root, policy_from_args(args, snapshot), jobs)
    if args.stop_after_jobs is not None:
        positive_int(args.stop_after_jobs, "stop_after_jobs")
    reason = "panel_complete"
    complete = 0
    try:
        for job in jobs:
            cid = job["job_id"]
            output = root / "results" / f"{cid}.json"
            raw_path = root / "raw_samples" / f"{cid}.json"
            entry = budget.find(cid)
            if entry is None and (raw_path.exists() or output.exists()):
                raise ValueError("Saved result has no spend reservation; reconcile ledger")
            if not raw_path.exists():
                started = time.perf_counter()
                if entry is None:
                    if should_stop() or (root / "STOP").exists():
                        reason = "stop_requested"
                        break
                    if (
                        args.stop_after_jobs is not None
                        and len(budget.entries) >= args.stop_after_jobs
                    ):
                        reason = "pilot_checkpoint"
                        break
                    estimate = reserve = 0.0
                    if args.backend == "qpu":
                        estimate = positive(
                            sampler.solver.estimate_qpu_access_time(
                                num_qubits=len(job["physical"]["h"]), **job["parameters"]
                            ),
                            "SDK estimate",
                        )
                        reserve = reservation_us(
                            estimate, args.estimate_multiplier, args.reserve_extra_us
                        )
                    reason = budget.admission_stop(job["parameters"]["num_reads"], reserve)
                    if reason:
                        break
                    entry = budget.reserve(job, estimate, reserve)
                    entry["reserved_at"] = now()
                    budget.save()
                    obs = job["physical"]
                    h = dict(obs["h"])
                    J = {(u, v): w for u, v, w in obs["J"]}
                    if args.backend == "qpu":
                        future = sampler.solver.sample_ising(
                            h, J, **job["parameters"], label=f"MOSAIC-Q utility {cid}"
                        )
                        problem_id = future.wait_id(timeout=60.0)
                        if not isinstance(problem_id, str) or not problem_id:
                            raise RuntimeError(
                                "Provider problem ID unavailable; never resubmit blindly"
                            )
                        entry.update(problem_id=problem_id, status="submitted", submitted_at=now())
                        budget.save()  # recover via GET if the connection subsequently fails
                        ss = future.sampleset
                    else:
                        ss = sampler.sample_ising(
                            h,
                            J,
                            num_reads=job["parameters"]["num_reads"],
                            num_sweeps=100,
                            seed=job["seed"],
                        )
                else:
                    if args.backend != "qpu" or not entry.get("problem_id"):
                        raise RuntimeError(
                            "Unresolved reservation without provider ID; inspect Leap by job label before resuming"
                        )
                    # Retrieving an existing answer is not a new QPU submission.
                    ss = sampler.client.retrieve_answer(entry["problem_id"]).sampleset
                    entry["recovered_from_provider"] = True
                raw = raw_samples(ss)
                raw.update(
                    backend=args.backend,
                    job_sha256=digest(job),
                    sampling_wall_seconds=time.perf_counter() - started,
                    recovered_from_provider=bool(entry.get("recovered_from_provider", False)),
                )
                if args.backend == "qpu" and raw["info"].get("problem_id") != entry["problem_id"]:
                    raise ValueError("Returned provider problem ID does not match reservation")
                atomic_json(raw_path, raw)  # persist full samples BEFORE charging/scoring
            raw = json.loads(raw_path.read_text())
            if raw.get("backend") != args.backend or raw.get("job_sha256") != digest(job):
                raise ValueError("Raw sample provenance does not match prepared job")
            if args.backend == "qpu" and raw["info"].get("problem_id") != entry.get("problem_id"):
                raise ValueError("Saved provider ID does not match reservation")
            was_complete = entry["status"] == "complete"
            budget.record_actual(entry, raw)  # missing timing stops all subsequent spend
            if was_complete and output.exists():
                saved = json.loads(output.read_text())
                if saved.get("raw_sha256") != digest(raw):
                    raise ValueError("Result/raw digest mismatch")
                entry["status"] = "complete"
                budget.save()
                continue
            ss = from_raw(raw)
            logical = deserialize_bqm(job["logical_bqm"])
            embedding = {int(v): qs for v, qs in job["embedding"].items()}
            quality = evaluate_samples(ss, embedding, logical, job["family"])
            if quality["num_reads"] != job["parameters"]["num_reads"]:
                raise ValueError("Returned read count differs from request")
            result = {
                k: job[k]
                for k in [
                    "job_id",
                    "instance_id",
                    "backend",
                    "family",
                    "size",
                    "seed",
                    "defense",
                    "strength",
                    "added_couplers",
                    "parameters",
                    "solver_id",
                ]
            }
            result.update(
                is_qpu_data=args.backend == "qpu",
                raw_sha256=digest(raw),
                sampling_wall_seconds=raw.get("sampling_wall_seconds"),
                applied_sampler_parameters=job["parameters"]
                if args.backend == "qpu"
                else {
                    "num_reads": job["parameters"]["num_reads"],
                    "num_sweeps": 100,
                    "seed": job["seed"],
                },
                timing=raw["info"].get("timing", {}),
                quality=quality,
                completed_at=now(),
            )
            atomic_json(output, result)
            entry.update(status="complete", completed_at=now())
            budget.save()
            complete += 1
            print(
                "UTILITY",
                args.backend,
                cid,
                "breaks",
                round(quality["mean_chain_break_fraction"], 4),
                "best_original_energy",
                round(quality["best_original_energy"], 5),
                flush=True,
            )
            if entry.get("actual_access_us", 0) > entry["reserved_access_us"]:
                reason = "actual_time_exceeded_reservation"
                break
        else:
            reason = "panel_complete"
    except BaseException as error:
        reason = f"halted_{type(error).__name__}"
        raise
    finally:
        summary = {
            "stop_reason": reason,
            "totals": budget.totals(),
            "new_results": complete,
            "completed_results": sum(e["status"] == "complete" for e in budget.entries),
            "updated_at": now(),
            "is_qpu_data": args.backend == "qpu",
        }
        atomic_json(root / "run_status.json", summary)
        print("UTILITY_STATUS", json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["plan", "prepare", "estimate", "run"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["mock", "qpu"], default="mock")
    ap.add_argument("--solver")
    ap.add_argument("--reads", type=int, default=400)
    ap.add_argument("--sizes", type=int, nargs="+", default=[16])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--panel", choices=sorted(PANELS), default="small")
    ap.add_argument("--anneal-us", type=float, default=20.0)
    ap.add_argument("--max-jobs", type=int, default=40)
    ap.add_argument("--max-total-reads", type=int, default=16000)
    ap.add_argument("--max-qpu-seconds", type=float)
    ap.add_argument("--max-quota-seconds", type=float)
    ap.add_argument("--max-job-qpu-seconds", type=float, default=0.2)
    ap.add_argument("--max-usd", type=float)
    ap.add_argument("--usd-per-second", type=float)
    ap.add_argument("--price-basis", choices=["qpu", "quota"], default="qpu")
    ap.add_argument("--estimate-multiplier", type=float, default=1.5)
    ap.add_argument("--reserve-extra-us", type=float, default=5000.0)
    ap.add_argument(
        "--stop-after-jobs", type=int, help="Cumulative pilot checkpoint; does not reset budget"
    )
    args = ap.parse_args()
    for key in ["reads", "seeds", "max_jobs", "max_total_reads"]:
        positive_int(getattr(args, key), key)
    positive(args.anneal_us, "anneal_us")
    if len(args.sizes) != len(set(args.sizes)) or any(n < 2 or n > 20 for n in args.sizes):
        raise ValueError("Use distinct sizes from 2 to 20 for exact logical reference solutions")
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "plan":
        atomic_json(root / "plan.json", plan(args))
        print(json.dumps(plan(args), indent=2))
        return
    sampler = None
    if args.backend == "qpu":
        if not args.solver:
            raise ValueError("An explicit solver ID is required")
        if args.action == "run":
            positive(args.max_quota_seconds, "max_quota_seconds")
        token = os.environ.get("DWAVE_API_TOKEN")
        if not token:
            raise RuntimeError(
                "Set DWAVE_API_TOKEN in the environment; never place it in source/results"
            )
        from dwave.system import DWaveSampler

        sampler = DWaveSampler(
            token=token,
            solver={"name": args.solver},
            failover=False,
            http_retry_total=0,
            polling_timeout=300.0,
        )
        snapshot = topology_snapshot(sampler)
    else:
        from dwave.samplers import SimulatedAnnealingSampler

        sampler = SimulatedAnnealingSampler()
        graph = target_graph("advantage_system4", 16)
        snapshot = {
            "solver_id": "MOCK_CLASSICAL_SA_NOT_QPU",
            "captured_at": now(),
            "nodes": sorted(map(int, graph)),
            "edges": sorted([list(sorted(map(int, e))) for e in graph.edges]),
            "properties": {
                "topology": {"type": "pegasus", "shape": [16]},
                "num_reads_range": [1, 1000000],
                "annealing_time_range": [1.0, 2000.0],
                "quota_conversion_rate": 1.0,
            },
            "mock_sampler_parameters": {"num_sweeps": 100},
            "is_qpu_data": False,
        }
    try:
        with (root / "driver.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "prepare":
                if (root / "job_order.json").exists():
                    raise FileExistsError("Prepared panel exists; use a new output directory")
                atomic_json(root / "solver_snapshot.json", snapshot)
                ids = build_jobs(root, args, snapshot)
                print("PREPARED", args.backend, len(ids), "jobs; no sampling", flush=True)
            elif args.action == "estimate":
                if args.backend != "qpu":
                    raise ValueError("Live SDK estimate requires the selected QPU metadata")
                estimate_jobs(root, args, snapshot, sampler)
            else:
                atomic_json(root / "solver_snapshot_at_run.json", snapshot)
                stopped = []

                def stop_requested(signum, frame):
                    stopped.append(signum)

                for signum in [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]:
                    signal.signal(signum, stop_requested)
                run_jobs(root, args, snapshot, sampler, should_stop=lambda: bool(stopped))
    finally:
        if hasattr(sampler, "close"):
            sampler.close()


if __name__ == "__main__":
    main()
