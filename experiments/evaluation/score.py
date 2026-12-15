"""Score saved public-input predictions; only this stage reads private references."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from experiments.strict_inference.score import metrics, majority_first, align_entities
from .common import atomic_json, deserialize_bqm


def entity_alignment(pred, truth):
    owner = {q: i for i, chain in enumerate(pred["chains"]) for q in chain}
    groups = {int(v): int(g) for v, g in pred["groups"].items()}
    actual = []
    predicted = []
    for v, qs in sorted(truth["embedding"].items(), key=lambda x: int(x[0])):
        actual.append(truth["semantics"][v]["entity"])
        predicted.append(majority_first([groups[owner[q]] for q in sorted(qs)]))
    return align_entities(actual, predicted)[0]


def unary_metrics(pred, truth):
    signature = pred.get("unary_signatures")
    if signature is None:
        return {}
    b = deserialize_bqm(truth["logical_bqm"]).binary
    gamma = truth["params"]["gamma"]
    reference = defaultdict(list)
    for v in b.variables:
        reference[truth["semantics"][str(v)]["entity"]].append(float(b.get_linear(v)) + gamma)
    mapping = entity_alignment(pred, truth)
    errors = []
    for g, values in signature["sorted_unary_costs"].items():
        entity = mapping.get(int(g))
        if entity is not None and len(values) == len(reference[entity]):
            errors.append(float(np.mean(np.abs(np.array(values) - np.sort(reference[entity])))))
    return {
        "unary_signature_coverage": len(errors) / len(reference),
        "unary_signature_mae_conditional": float(np.mean(errors)) if errors else None,
        "unary_signature_metric_scope": "Sorted unary costs, not RGB values; errors conditional on equal label counts.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--suites", default="scaling,embedder,raw_image,raw_image_holdout")
    args = ap.parse_args()
    root = Path(args.data)
    rows = []
    generation = []
    checks = []
    for suite in args.suites.split(","):
        pdir = root / "predictions" / suite
        if not (pdir / "manifest.json").exists():
            continue
        manifest = json.loads((pdir / "manifest.json").read_text())
        if manifest["private_read_attempts"] != 0:
            raise RuntimeError("Private data accessed by inference")
        generation.extend(json.loads((root / f"generation_{suite}.json").read_text()))
        for case in manifest["cases"]:
            cid = case["case_id"]
            path = pdir / f"{cid}.json"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == case["sha256"]
            pred = json.loads(path.read_text())
            truth = json.loads((root / "truth" / suite / f"{cid}.json").read_text())
            arms = {"two_gnn": pred}
            if "structural_pixel_decoder" in pred:
                arms["chain_gnn_structural_pixels"] = pred["structural_pixel_decoder"]
            if "structural_corner_decoder" in pred:
                arms["chain_gnn_structural_corners"] = pred["structural_corner_decoder"]
            for arm, result in arms.items():
                row = {
                    k: truth[k]
                    for k in [
                        "case_id",
                        "job_id",
                        "family",
                        "seed",
                        "size",
                        "size_level",
                        "config",
                        "defense",
                        "strength",
                        "added_couplers",
                        "n_logical",
                        "n_physical",
                        "max_chain_length",
                        "mean_chain_length",
                        "embedding_seconds",
                    ]
                }
                row.update(suite=suite, arm=arm, **metrics(result, truth))
                if arm == "two_gnn":
                    row.update(pred["median_timings"])
                    row["rename_pair_disagreements"] = pred.get("rename_pair_disagreements", 0)
                if suite.startswith("raw_image"):
                    row["photo_name"] = truth["photo_name"]
                    row["layout_seconds"] = result["layout_seconds"]
                    row.update(unary_metrics(result, truth))
                rows.append(row)
            checks.append(
                {
                    "case_id": cid,
                    "suite": suite,
                    "private_read_attempts": 0,
                    "prediction_sha256_valid": True,
                    "all_chains_retained": pred["retained_predicted_chains"]
                    == pred["total_predicted_chains"],
                }
            )
    buckets = defaultdict(list)
    group_keys = ["suite", "family", "size_level", "config", "defense", "strength", "arm"]
    for row in rows:
        buckets[tuple(row[k] for k in group_keys)].append(row)
    summaries = []
    for key, values in buckets.items():
        summary = dict(zip(group_keys, key))
        summary.update(n=len(values), size=values[0]["size"])
        for metric in values[0]:
            if metric in group_keys or metric in ["seed", "size", "size_level"]:
                continue
            numbers = [r[metric] for r in values if isinstance(r.get(metric), (int, float))]
            if numbers:
                summary[metric] = {
                    "mean": float(np.mean(numbers)),
                    "sd": float(np.std(numbers, ddof=1)) if len(numbers) > 1 else 0.0,
                    "n": len(numbers),
                }
        summaries.append(summary)
    result = {
        "rows": rows,
        "summary": summaries,
        "generation": generation,
        "verification": checks,
        "uncertainty": "Sample SD across independent generated instances within each size/condition. "
        "Raw images are paired across sizes; multiple defenses are not independent replications.",
        "model_scope": "Additional fixed semantic checkpoints trained with anonymous IDs.",
        "qpu_status": "Hardware results are reported separately.",
    }
    atomic_json(root / "evaluation_results.json", result)
    fields = sorted({k for row in rows for k in row})
    with (root / "evaluation_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(
        "SCORED",
        len(checks),
        "public predictions;",
        len(rows),
        "arm rows;",
        sum(x["status"] == "failed" for x in generation),
        "embedding failures retained in generation log",
        flush=True,
    )
    for row in summaries:
        if row["suite"].startswith("raw_image") and row["defense"] == "none":
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in [
                            "suite",
                            "size",
                            "arm",
                            "n",
                            "grouping_ami_logical_majority",
                            "layout_adjacency_preservation",
                            "layout_position_accuracy",
                            "layout_shape_correct",
                            "exact_entity_recall",
                        ]
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
