#!/usr/bin/env python3
"""Audit the archived QPU run offline. Public IDs refer to local sample records.

Only numpy and the Python standard library are required. Raw observations are
read-only. The logical reference enumeration and decoding below are independent
of the original qpu_metrics.py implementation.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def energy(samples, variables, bqm):
    ix = {v: i for i, v in enumerate(variables)}
    e = np.full(len(samples), bqm.get("offset", 0.0), dtype=float)
    for v, h in bqm["h"]:
        e += h * samples[:, ix[v]]
    for u, v, j in bqm["J"]:
        e += j * samples[:, ix[u]] * samples[:, ix[v]]
    return e


def check_close(a, b, label, atol=1e-8):
    if not np.allclose(a, b, rtol=1e-9, atol=atol):
        raise ValueError(f"Mismatch in {label}: {a} versus {b}")


def stats(values):
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root, out = args.run.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    supplement = root / "topup_600"
    extension = read(supplement / "extension_authorization.json")
    mapping = {r["parent_job_id"]: r["supplement_job_id"] for r in extension["mapping"]}
    rows = read(root / "pooled_1000/per_configuration.json")["rows"]
    original_summary = read(root / "pooled_1000/summary.json")
    snapshot = read(root / "solver_snapshot_at_run.json")
    hw_nodes = set(snapshot["nodes"])
    hw_edges = {tuple(sorted(e)) for e in snapshot["edges"]}
    reference, metadata, batch_rows, result_rows = {}, [], [], []
    provenance, predicted_partitions, instance_jobs = {}, {}, {}
    all_ids, observed_params, observed_thresholds = set(), [], set()
    audit_counts = Counter()

    def tracked_read(path):
        provenance[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return read(path)

    ledgers = [tracked_read(p / "submission_ledger.json") for p in (root, supplement)]
    ledger_by_id = [{e["job_id"]: e for e in ledger["entries"]} for ledger in ledgers]
    assert all(e["status"] == "complete" for ledger in ledgers for e in ledger["entries"])
    for manifest_root in (root, supplement):
        m = tracked_read(manifest_root / "predictions/utility/manifest.json")
        assert m["private_read_attempts"] == 0 and m["private_data_supplied"] is False

    for saved in rows:
        cid = saved["job_id"]
        job = tracked_read(root / "jobs" / f"{cid}.json")
        sjob = tracked_read(supplement / "jobs" / f"{mapping[cid]}.json")
        assert job["logical_bqm"] == sjob["logical_bqm"]
        assert job["embedding"] == sjob["embedding"]
        for key in ("h", "J"):
            assert job["physical"][key] == sjob["physical"][key]
        assert {k: v for k, v in job["parameters"].items() if k != "num_reads"} == {
            k: v for k, v in sjob["parameters"].items() if k != "num_reads"
        }
        audit_counts["identical_400_600_configuration_pairs"] += 1
        family, seed = job["family"], job["seed"]
        key = (family, seed)
        instance_jobs.setdefault(key, []).append(job)
        embedding = {int(v): qs for v, qs in job["embedding"].items()}
        variables = sorted(embedding)
        assert len(variables) == 16
        qubits = [q for qs in embedding.values() for q in qs]
        assert len(set(qubits)) == len(qubits)
        assert set(qubits) <= hw_nodes
        assert all(tuple(sorted((u, v))) in hw_edges for u, v, _ in job["physical"]["J"])
        owner = {q: v for v, qs in embedding.items() for q in qs}
        if key not in reference:
            states = (
                2
                * (
                    (np.arange(1 << 16, dtype=np.uint32)[:, None] >> np.arange(16, dtype=np.uint32))
                    & 1
                ).astype(np.int8)
                - 1
            )
            energies = energy(states, variables, job["logical_bqm"])
            emin, emax = float(energies.min()), float(energies.max())
            reference[key] = (emin, emax)
            ref_saved = read(root / "results" / f"{cid}.json")["quality"]["exact_reference"]
            check_close([emin, emax], [ref_saved["minimum"], ref_saved["maximum"]], "exact bounds")
            m = dict(
                family=family,
                seed=seed,
                logical_variables=16,
                logical_edges=len(job["logical_bqm"]["J"]),
                physical_qubits=len(qubits),
                singleton_chains=sum(len(qs) == 1 for qs in embedding.values()),
                two_qubit_chains=sum(len(qs) == 2 for qs in embedding.values()),
                max_chain_length=max(map(len, embedding.values())),
                chain_strength=job["chain_strength"],
                logical_offset=job["logical_bqm"]["offset"],
                exact_minimum=emin,
                exact_maximum=emax,
                n_optimal_logical_states=int(
                    np.isclose(energies, emin, rtol=1e-9, atol=1e-8).sum()
                ),
                optimal_cut_weight=None,
                independence_number=None,
            )
            if family == "maxcut":
                m["optimal_cut_weight"] = (sum(e[2] for e in job["logical_bqm"]["J"]) - emin) / 2
            else:
                m["independence_number"] = round(-emin)
            metadata.append(m)
            audit_counts["logical_instances_enumerated"] += 1

        emin, emax = reference[key]
        weights_all, energy_all, broken_all, decoded_all = [], [], [], []
        pids = []
        for phase, (base, jid, this_job, nreads) in enumerate(
            [(root, cid, job, 400), (supplement, mapping[cid], sjob, 600)]
        ):
            raw = tracked_read(base / "raw_samples" / f"{jid}.json")
            result = tracked_read(base / "results" / f"{jid}.json")
            pred = tracked_read(base / "predictions/utility" / f"{jid}.json")
            observed_thresholds.add(pred["chain_threshold"])
            partition = sorted(tuple(sorted(qs)) for qs in pred["chains"])
            if phase == 0:
                predicted_partitions[cid] = partition
            else:
                assert partition == predicted_partitions[cid]
            assert raw["backend"] == "qpu" and raw["vartype"] == "SPIN"
            assert raw["job_sha256"] == digest(this_job)
            assert result["raw_sha256"] == digest(raw)
            pid = raw["info"]["problem_id"]
            assert pid == ledger_by_id[phase][jid]["problem_id"] and pid not in all_ids
            all_ids.add(pid)
            pids.append(pid)
            samples = np.asarray(raw["samples"], dtype=np.int8)
            weights = np.asarray(raw["num_occurrences"], dtype=np.int64)
            assert np.isin(samples, [-1, 1]).all() and (weights > 0).all()
            assert int(weights.sum()) == nreads
            ix = {q: i for i, q in enumerate(raw["variables"])}
            cols = [samples[:, [ix[q] for q in embedding[v]]] for v in variables]
            decoded = np.stack([np.where(c.sum(axis=1) >= 0, 1, -1) for c in cols], axis=1)
            broken = np.stack([(c != c[:, :1]).any(axis=1) for c in cols], axis=1)
            energies = energy(decoded, variables, job["logical_bqm"])
            # Provider energy is in submitted physical coefficient units, offset zero.
            check_close(
                energy(samples, raw["variables"], job["physical"]),
                raw["reported_physical_energy"],
                "reported physical energies",
                atol=1e-5,
            )
            check_close(decoded, result["quality"]["decoded_samples"], "decoded samples")
            check_close(
                energies, result["quality"]["decoded_original_energies"], "logical energies"
            )
            weights_all.append(weights)
            energy_all.append(energies)
            broken_all.append(broken)
            decoded_all.append(decoded)
            timing = raw["info"]["timing"]
            check_close(
                timing["qpu_access_time"],
                ledger_by_id[phase][jid]["actual_access_us"],
                "ledger timing",
            )
            check_close(
                timing["qpu_access_time"],
                timing["qpu_sampling_time"] + timing["qpu_programming_time"],
                "access accounting",
            )
            br = dict(
                job_id=jid,
                parent_job_id=cid,
                provider_problem_id=pid,
                phase_reads=nreads,
                family=family,
                seed=seed,
                defense=job["defense"],
                strength=job["strength"],
                optimal_read_pct=float(
                    np.average(np.isclose(energies, emin, rtol=1e-9, atol=1e-8), weights=weights)
                )
                * 100,
                mean_original_energy=float(np.average(energies, weights=weights)),
                submitted_at=ledger_by_id[phase][jid]["submitted_at"],
                completed_at=ledger_by_id[phase][jid]["completed_at"],
                sampling_wall_seconds=raw["sampling_wall_seconds"],
            )
            br.update(timing)
            batch_rows.append(br)
            observed_params.append(this_job["parameters"])
            audit_counts["raw_sample_files_checked"] += 1

        weights, energies = np.concatenate(weights_all), np.concatenate(energy_all)
        broken, decoded = np.concatenate(broken_all), np.concatenate(decoded_all)
        avg = lambda a: float(np.average(a, weights=weights))
        r = dict(saved)
        calculated = dict(
            best_original_energy=float(energies.min()),
            mean_original_energy=avg(energies),
            chain_break_pct=100 * avg(broken.mean(axis=1)),
            any_break_pct=100 * avg(broken.any(axis=1)),
            optimal_read_pct=100 * avg(np.isclose(energies, emin, rtol=1e-9, atol=1e-8)),
            mean_regret_pct=100 * (avg(energies) - emin) / (emax - emin),
            best_regret_pct=100 * (float(energies.min()) - emin) / (emax - emin),
        )
        for k, v in calculated.items():
            check_close(v, saved[k], k)
        r.update(calculated)
        r["provider_problem_id_400"], r["provider_problem_id_600"] = pids
        r["exact_maximum"] = emax
        r["mean_cut_ratio_pct"] = r["best_cut_ratio_pct"] = None
        r["best_feasible_size"] = r["best_feasible_ratio_pct"] = None
        r["nontrivial_chain_break_pct"] = 100 * avg(
            broken.sum(axis=1) / sum(len(qs) > 1 for qs in embedding.values())
        )
        r["has_optimal_read"] = int(r["optimal_read_pct"] > 0)
        r["has_feasible_read"] = None
        r["max_abs_h_requested"] = max(abs(h) for _, h in job["physical"]["h"])
        r["max_abs_J_requested"] = max(abs(j) for _, _, j in job["physical"]["J"])
        r["physical_couplers"] = len(job["physical"]["J"])
        r["antiferromagnetic_chain_couplers"] = sum(
            owner[u] == owner[v] and j > 0 for u, v, j in job["physical"]["J"]
        )
        if family == "maxcut":
            total_weight = sum(j for _, _, j in job["logical_bqm"]["J"])
            cut = (total_weight - energies) / 2
            optimum = (total_weight - emin) / 2
            r["mean_cut_ratio_pct"] = 100 * avg(cut) / optimum
            r["best_cut_ratio_pct"] = 100 * float(cut.max()) / optimum
        else:
            x = (decoded + 1) // 2
            vi = {v: i for i, v in enumerate(variables)}
            violations = sum(x[:, vi[u]] * x[:, vi[v]] for u, v, _ in job["logical_bqm"]["J"])
            feasible = violations == 0
            check_close(100 * avg(feasible), saved["feasible_read_pct"], "MIS feasibility")
            check_close(-x.sum(axis=1) + 2 * violations, energies, "MIS QUBO/Ising equality")
            r["has_feasible_read"] = int(feasible.any())
            if feasible.any():
                r["best_feasible_size"] = int(x[feasible].sum(axis=1).max())
                r["best_feasible_ratio_pct"] = 100 * r["best_feasible_size"] / (-emin)
        result_rows.append(r)

    # Paired design: objective and embedding fixed across all four conditions.
    for key, jobs in instance_jobs.items():
        assert len(jobs) == 4
        assert all(
            j["embedding"] == jobs[0]["embedding"] and j["logical_bqm"] == jobs[0]["logical_bqm"]
            for j in jobs
        )
        base = next(j for j in jobs if j["defense"] == "none")
        for j in jobs:
            assert j["physical"]["h"] == base["physical"]["h"]
        audit_counts["four_condition_paired_instances"] += 1
    matching_family_embeddings = []
    for seed in range(8400, 8405):
        j1, j2 = instance_jobs[("maxcut", seed)][0], instance_jobs[("mis", seed)][0]
        assert {tuple(sorted((u, v))) for u, v, _ in j1["logical_bqm"]["J"]} == {
            tuple(sorted((u, v))) for u, v, _ in j2["logical_bqm"]["J"]
        }
        matching_family_embeddings.append(j1["embedding"] == j2["embedding"])

    for group in original_summary["groups"]:
        selected = [
            r
            for r in result_rows
            if (r["family"], r["defense"], r["strength"])
            == (group["family"], group["defense"], group["strength"])
        ]
        for key, value in group.items():
            if isinstance(value, dict) and "mean" in value:
                derived = stats([r[key] for r in selected])
                check_close(
                    [derived["mean"], derived["sd"]], [value["mean"], value["sd"]], "group " + key
                )
    timing = {}
    for phase in (400, 600, "combined"):
        selected = [r for r in batch_rows if phase == "combined" or r["phase_reads"] == phase]
        timing[str(phase)] = {
            k + "_seconds": sum(r[k] for r in selected) / 1e6
            for k in (
                "qpu_sampling_time",
                "qpu_programming_time",
                "qpu_access_time",
                "qpu_access_overhead_time",
            )
        }
        for field in ("anneal", "readout", "delay"):
            timing[str(phase)][field + "_seconds"] = (
                sum(r["phase_reads"] * r[f"qpu_{field}_time_per_sample"] for r in selected) / 1e6
            )
    check_close(
        timing["combined"]["qpu_access_time_seconds"],
        original_summary["usage"]["qpu_seconds"],
        "total access",
    )
    groups = []
    for group in original_summary["groups"]:
        selected = [
            r
            for r in result_rows
            if (r["family"], r["defense"], r["strength"])
            == (group["family"], group["defense"], group["strength"])
        ]
        extra = {
            k: stats([r[k] for r in selected if r[k] is not None])
            for k in (
                "mean_cut_ratio_pct",
                "best_cut_ratio_pct",
                "best_feasible_ratio_pct",
                "nontrivial_chain_break_pct",
            )
            if sum(r[k] is not None for r in selected) >= 2
        }
        extra["instances_with_optimal_read"] = sum(r["has_optimal_read"] for r in selected)
        extra["instances_with_feasible_read"] = (
            sum(r["has_feasible_read"] for r in selected) if group["family"] == "mis" else None
        )
        groups.append(dict(group, additional_metrics=extra))

    audit = dict(
        status="PASS",
        source_run_label="qpu_20261029",
        new_qpu_submissions=0,
        audit_counts=dict(audit_counts),
        configurations=len(result_rows),
        provider_submissions=len(all_ids),
        total_reads=sum(r["phase_reads"] for r in batch_rows),
        cross_family_graph_topologies="same five seeded graphs",
        cross_family_embeddings_identical=all(matching_family_embeddings),
        all_chain_lengths=[1, 2],
        chain_thresholds=sorted(observed_thresholds),
        exact_reference_states_per_instance=65536,
        logical_energy_check="Independent numpy recomputation and logical-state enumeration",
        all_saved_pooled_quality_metrics_match=True,
        all_saved_group_means_and_sample_sds_match=True,
        timing=timing,
        working_qubits=len(hw_nodes),
        working_couplers=len(hw_edges),
        quota_conversion_rate=snapshot["properties"]["quota_conversion_rate"],
        software_versions=read(root / "software_versions.json"),
    )
    write(out / "audit.json", audit)
    write(out / "summary.json", dict(original_summary, groups=groups))
    write(out / "per_configuration.json", {"rows": result_rows})
    write(out / "instance_metadata.json", {"rows": metadata})
    write(out / "source_sha256.json", provenance)
    write_csv(out / "per_configuration.csv", result_rows)
    write_csv(out / "instance_metadata.csv", metadata)
    write_csv(out / "per_submission.csv", batch_rows)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
