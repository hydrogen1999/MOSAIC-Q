from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mosaic_q.attack import ChainInferConfig, infer_chains
from mosaic_q.data import load_graph
from mosaic_q.embedding import embed_problem
from mosaic_q.eval.rq1 import METHODS, REGIMES, apply_regime
from mosaic_q.metrics import (
    chain_accuracy,
    coefficient_error,
    edge_prf,
    recovered_logical_edges,
)
from mosaic_q.problems import maxcut_ising, mis_ising

def sweep(
    families: list[str],
    sizes: list[int],
    topologies: list[dict[str, Any]],
    seeds: list[int],
    weights: list[str] | None = None,
    regimes: tuple[str, ...] = REGIMES,
    methods: tuple[str, ...] = METHODS,
    sigma: float = 0.5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:

    weights = weights or ["unit"]
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for weight_model in weights:
        for family in families:
            for n in sizes:
                for topo in topologies:
                    for seed in seeds:
                        tag = {
                            "weights": weight_model,
                            "family": family,
                            "n": n,
                            "hardware": topo["hardware"],
                            "m": topo["m"],
                            "seed": seed,
                        }
                        try:
                            graph = load_graph(family, seed=seed, n=n)
                            logical = (
                                mis_ising(graph)
                                if weight_model == "mis"
                                else maxcut_ising(graph, weights=weight_model, seed=seed)
                            )
                            base, gt = embed_problem(
                                logical, topo["hardware"], topo["m"], None, seed
                            )
                        except Exception as exc:  # noqa: BLE001 - record and keep sweeping
                            failures.append({**tag, "error": f"{type(exc).__name__}: {exc}"})
                            continue

                        phys_to_logical = gt.qubit_to_logical()
                        n_chain_couplers = sum(
                            1
                            for a, b in base.J
                            if phys_to_logical.get(a) is not None
                            and phys_to_logical.get(a) == phys_to_logical.get(b)
                        )
                        max_logical_J = max((abs(w) for w in gt.logical_J.values()), default=1.0)
                        structure = {
                            "max_chain_len": max(len(c) for c in gt.embedding.values()),
                            "n_chain_couplers": n_chain_couplers,
                            "chain_strength": round(gt.chain_strength, 3),
                            "max_logical_J": round(max_logical_J, 3),
                            "chain_over_maxJ": round(gt.chain_strength / max_logical_J, 2),
                            "n_logical_edges": len(gt.logical_J),
                        }
                        truth = set(gt.logical_J)
                        for regime in regimes:
                            ei = apply_regime(base, gt, regime, sigma, seed)
                            for method in methods:
                                chains = infer_chains(ei, ChainInferConfig(method=method))
                                edges = recovered_logical_edges(ei, chains, gt)
                                precision, recall, f1 = edge_prf(edges, truth)
                                coef = coefficient_error(ei, chains, gt)
                                rows.append(
                                    {
                                        **tag,
                                        **structure,
                                        "regime": regime,
                                        "method": method,
                                        "precision": round(precision, 4),
                                        "recall": round(recall, 4),
                                        "edge_f1": round(f1, 4),
                                        "chain_acc": round(chain_accuracy(chains, gt), 4),
                                        "coef_median_rel_err": round(coef["median_rel_err"], 4),
                                        "coef_coverage": round(coef["coverage"], 4),
                                        "n_chains": len(chains),
                                    }
                                )
    return rows, failures

def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["weights"],
            row["family"],
            row["n"],
            row["hardware"],
            row["regime"],
            row["method"],
        )
        groups.setdefault(key, []).append(row)

    out: list[dict[str, Any]] = []
    for (weight_model, family, n, hardware, regime, method), items in sorted(groups.items()):
        values = np.array([r["edge_f1"] for r in items], dtype=float)
        mean = float(values.mean())
        sem = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
        out.append(
            {
                "weights": weight_model,
                "family": family,
                "n": n,
                "hardware": hardware,
                "regime": regime,
                "method": method,
                "mean_f1": round(mean, 3),
                "ci95": round(1.96 * sem, 3),
                "n_seeds": len(values),
                "mean_coef_rel_err": round(
                    float(np.mean([r["coef_median_rel_err"] for r in items])), 4
                ),
                "mean_coef_coverage": round(float(np.mean([r["coef_coverage"] for r in items])), 3),
                "mean_max_chain_len": round(float(np.mean([r["max_chain_len"] for r in items])), 2),
                "mean_chain_couplers": round(
                    float(np.mean([r["n_chain_couplers"] for r in items])), 1
                ),
                "mean_chain_over_maxJ": round(
                    float(np.mean([r["chain_over_maxJ"] for r in items])), 2
                ),
            }
        )
    return out

def run_sweep_from_config(config: dict[str, Any], out_dir: Path) -> dict[str, Any]:

    rows, failures = sweep(
        families=config["families"],
        sizes=config["sizes"],
        topologies=config["topologies"],
        seeds=config["seeds"],
        weights=config.get("weights"),
        sigma=float(config.get("sigma", 0.5)),
    )
    summary = aggregate(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.json").write_text(json.dumps(rows, indent=2))
    (out_dir / "aggregate.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "failures.json").write_text(json.dumps(failures, indent=2))
    return {"n_rows": len(rows), "n_failures": len(failures), "n_groups": len(summary)}
