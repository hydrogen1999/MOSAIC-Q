"""All ground-truth alignment lives here, after predictions have been saved."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_mutual_info_score, f1_score
from mosaic_q.metrics.recovery import match_chains
from .controls import truth_object


def majority(values):
    c = Counter(values)
    return min(c, key=lambda v: (-c[v], v))


def majority_first(values):
    """Resolve a tied vote by the first physical qubit, not the cluster name."""
    counts = Counter(values)
    largest = max(counts.values())
    return next(value for value in values if counts[value] == largest)


def align_entities(actual, predicted):
    xs, ys = sorted(set(actual)), sorted(set(predicted))
    xi, yi = {v: i for i, v in enumerate(xs)}, {v: i for i, v in enumerate(ys)}
    counts = np.zeros((len(xs), len(ys)), dtype=int)
    for x, y in zip(actual, predicted):
        counts[xi[x], yi[y]] += 1
    r, c = linear_sum_assignment(-counts)
    return {ys[j]: xs[i] for i, j in zip(r, c)}, int(counts[r, c].sum())


def layout_metrics(layout, entity_map, truth):
    R, C = truth["params"]["rows"], truth["params"]["cols"]
    positions = {int(g): tuple(pos) for g, pos in layout["positions"].items()}
    matched = {entity_map[g]: pos for g, pos in positions.items() if g in entity_map}
    edges = [(r * C + c, r * C + c + 1) for r in range(R) for c in range(C - 1)]
    edges += [(r * C + c, (r + 1) * C + c) for r in range(R - 1) for c in range(C)]
    adjacent = sum(
        a in matched
        and b in matched
        and sum(abs(x - y) for x, y in zip(matched[a], matched[b])) == 1
        for a, b in edges
    )
    pR, pC = layout["shape"]
    best = 0
    for swap in [False, True]:
        H, W = (pC, pR) if swap else (pR, pC)
        if [H, W] != [R, C]:
            continue
        for flip_r in [False, True]:
            for flip_c in [False, True]:
                hits = 0
                for pixel, (r, c) in matched.items():
                    if swap:
                        r, c = c, r
                    if flip_r:
                        r = H - 1 - r
                    if flip_c:
                        c = W - 1 - c
                    hits += (r, c) == (pixel // C, pixel % C)
                best = max(best, hits)
    return {
        "layout_adjacency_preservation": adjacent / len(edges),
        "layout_position_accuracy": best / (R * C),
        "layout_pixel_matching_coverage": len(matched) / (R * C),
        "layout_shape_correct": int(sorted([pR, pC]) == sorted([R, C])),
        "layout_method": layout["method"],
    }


def metrics(pred, truth):
    cs = [frozenset(c) for c in pred["chains"]]
    groups = {int(i): int(g) for i, g in pred["groups"].items()}
    roles = {int(i): v for i, v in pred.get("roles", {}).items()}
    owner = {q: i for i, chain in enumerate(cs) for q in chain}
    gt = truth_object(truth)
    q2v = gt.qubit_to_logical()
    qs = sorted(q2v)
    assert set(owner) == set(qs) and sum(map(len, cs)) == len(qs)
    semantics = truth["semantics"]
    kept = [q for q in qs if owner[q] in groups]
    yt = [semantics[str(q2v[q])]["entity"] for q in kept]
    yp = [groups[owner[q]] for q in kept]
    matched = match_chains(cs, gt)
    exact_chains = len(set(cs) & {frozenset(c) for c in gt.embedding.values()})
    true_sets, pred_sets = defaultdict(set), defaultdict(set)
    for q in qs:
        true_sets[semantics[str(q2v[q])]["entity"]].add(q)
        if owner[q] in groups:
            pred_sets[groups[owner[q]]].add(q)
    exact_entities = len(
        {frozenset(x) for x in true_sets.values()} & {frozenset(x) for x in pred_sets.values()}
    )
    row = {
        "chain_ami": float(
            adjusted_mutual_info_score([q2v[q] for q in qs], [owner[q] for q in qs])
        ),
        "grouping_ami_retained_physical": float(adjusted_mutual_info_score(yt, yp))
        if kept
        else None,
        "grouping_ami_all_physical": float(adjusted_mutual_info_score(yt, yp))
        if len(kept) == len(qs)
        else None,
        "physical_output_coverage": len(kept) / len(qs),
        "semantic_input_retention": len(groups) / len(cs),
        "matched_logical_coverage": sum(v >= 0 for v in matched.values()) / len(gt.embedding),
        "exact_chain_recall": exact_chains / len(gt.embedding),
        "exact_entity_recall": exact_entities / len(true_sets),
        "n_true_variables": len(gt.embedding),
        "n_predicted_chains": len(cs),
        "n_true_entities": len(true_sets),
        "n_predicted_entities": len(pred_sets),
    }
    logical_true, logical_pred, variables = [], [], []
    for v in sorted(gt.embedding):
        votes = [groups[owner[q]] for q in sorted(gt.embedding[v]) if owner[q] in groups]
        if not votes:
            continue
        variables.append(v)
        logical_true.append(semantics[str(v)]["entity"])
        logical_pred.append(majority_first(votes))
    row["logical_output_coverage"] = len(variables) / len(gt.embedding)
    row["grouping_ami_logical_majority"] = (
        float(adjusted_mutual_info_score(logical_true, logical_pred))
        if len(kept) == len(qs)
        else None
    )
    entity_map, ncorrect = align_entities(logical_true, logical_pred)
    row["logical_entity_assignment_accuracy"] = ncorrect / len(gt.embedding)
    if truth["family"] == "portfolio" and len(roles) == len(cs):
        sl, slp, pv, pvp = [], [], [], []
        for v in sorted(gt.embedding):
            sl.append(semantics[str(v)]["slack"])
            pv.append(semantics[str(v)]["pv"])
            slp.append(majority([int(roles[owner[q]]["slack"] > 0.5) for q in gt.embedding[v]]))
            pvp.append(majority([roles[owner[q]]["pv"] for q in gt.embedding[v]]))
        row["slack_f1"] = float(f1_score(sl, slp, zero_division=0))
        row["place_value_accuracy"] = float(np.mean(np.array(pv) == pvp))
    if truth["family"] == "image_grid" and "layout" in pred:
        row.update(layout_metrics(pred["layout"], entity_map, truth))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    root = Path(args.data)
    results = []
    verification = []
    for model_set in ["frozen", "repaired"]:
        pdir = root / "predictions" / model_set / "test"
        if not (pdir / "manifest.json").exists():
            continue
        manifest = json.loads((pdir / "manifest.json").read_text())
        assert manifest["truth_read_attempts"] == 0
        for item in manifest["cases"]:
            cid = item["case_id"]
            path = pdir / f"{cid}.json"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["prediction_sha256"]
            pred = json.loads(path.read_text())
            truth = json.loads((root / "truth/test" / f"{cid}.json").read_text())
            control = json.loads((root / "controls" / model_set / f"{cid}.json").read_text())
            arms = {
                "strict": pred,
                "legacy": control["legacy"],
                "oracle_chains": control["oracle_chains"],
            }
            renamed = dict(pred, groups=pred["renamed_groups"], roles=pred["renamed_roles"])
            if "renamed_layout" in pred:
                renamed["layout"] = pred["renamed_layout"]
            arms["strict_renamed"] = renamed
            if "legacy_true_index_layout" in control:
                arms["legacy_true_index_layout"] = control["legacy_true_index_layout"]
            sg = {int(k): v for k, v in pred["groups"].items()}
            lg = {int(k): v for k, v in control["legacy"]["groups"].items()}
            common = sorted(lg)
            sx = np.array([sg[i] for i in common])
            lx = np.array([lg[i] for i in common])
            disagreements = int(np.triu((sx[:, None] == sx) != (lx[:, None] == lx), k=1).sum())
            owners = {q: i for i, chain in enumerate(pred["chains"]) for q in chain}
            q2v = truth_object(truth).qubit_to_logical()
            kept = [q for q in sorted(owners) if owners[q] in lg]
            actual = [truth["semantics"][str(q2v[q])]["entity"] for q in kept]
            common_ami = float(adjusted_mutual_info_score(actual, [sg[owners[q]] for q in kept]))
            for arm, result in arms.items():
                row = {
                    "case_id": cid,
                    "model_set": model_set,
                    "family": truth["family"],
                    "seed": truth["seed"],
                    "defense": truth["defense"],
                    "strength": truth["strength"],
                    "arm": arm,
                    "added_couplers": truth["added_couplers"],
                    **metrics(result, truth),
                }
                if arm == "strict":
                    row["legacy_common_pair_disagreements"] = disagreements
                    row["strict_ami_on_legacy_retained_support"] = common_ami
                results.append(row)
            verification.append(
                {
                    "case_id": cid,
                    "model_set": model_set,
                    "rename_pair_disagreements": pred["rename_pair_disagreements"],
                    "prediction_saved_before_scoring": path.stat().st_mtime < time.time(),
                }
            )
    buckets = defaultdict(list)
    for row in results:
        key = tuple(row[k] for k in ["model_set", "family", "defense", "strength", "arm"])
        buckets[key].append(row)
    summaries = []
    metric_names = [
        "chain_ami",
        "grouping_ami_all_physical",
        "grouping_ami_retained_physical",
        "grouping_ami_logical_majority",
        "physical_output_coverage",
        "semantic_input_retention",
        "matched_logical_coverage",
        "exact_chain_recall",
        "exact_entity_recall",
        "logical_entity_assignment_accuracy",
        "slack_f1",
        "place_value_accuracy",
        "strict_ami_on_legacy_retained_support",
        "legacy_common_pair_disagreements",
        "layout_adjacency_preservation",
        "layout_position_accuracy",
        "layout_shape_correct",
    ]
    for key, rows in buckets.items():
        summary = dict(zip(["model_set", "family", "defense", "strength", "arm"], key))
        summary["n"] = len(rows)
        summary["effective_decoy_instances"] = sum(r["added_couplers"] > 0 for r in rows)
        for metric in metric_names:
            vals = [r[metric] for r in rows if r.get(metric) is not None]
            if vals:
                summary[metric] = {
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "n": len(vals),
                }
        summaries.append(summary)
    report = {
        "description": "Paired diagnostic study of inference without ground-truth inputs.",
        "rows": results,
        "summary": summaries,
        "verification": verification,
        "scoring_time_unix": time.time(),
        "layout_inputs": "Predicted groups and observed couplings only; no supplied image dimensions or pixel values.",
    }
    (root / "paired_results.json").write_text(json.dumps(report, indent=2))
    fields = sorted({k for r in results for k in r})
    with (root / "paired_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    for row in summaries:
        if row["arm"] in ["strict", "legacy", "oracle_chains"]:
            keep = {k: row[k] for k in ["model_set", "family", "defense", "arm"]}
            for k in [
                "grouping_ami_all_physical",
                "grouping_ami_retained_physical",
                "physical_output_coverage",
                "layout_adjacency_preservation",
            ]:
                if k in row:
                    keep[k] = row[k]["mean"]
            print(json.dumps(keep), flush=True)
    print("SCORING_DONE", len(results), flush=True)


if __name__ == "__main__":
    main()
