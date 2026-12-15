"""Fixed-checkpoint inference. Private truth and photo files are inaccessible."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import numpy as np
import networkx as nx
import torch
from experiments.inversion2_neural.pipeline import load_v3
from experiments.strict_inference.core import (
    CHAIN_PATH,
    attack_from_chains,
    chain_predict,
    contract,
    decode_layout,
    load_semantic,
    read_observation,
    pixel_graph,
)
from .common import atomic_json
from .image_decoder import structural_pixel_groups, unary_signatures
from .layout import robust_grid_layout


def infer(ei, app, chain_model, threshold, spec):
    start = time.perf_counter()
    chains = chain_predict(ei, chain_model, threshold)
    t1 = time.perf_counter()
    if app == "graph":
        groups = {i: i for i in range(len(chains))}
        roles = {}
        bqm = contract(ei, chains)
    else:
        groups, roles, bqm = attack_from_chains(ei, chains, spec)
    end = time.perf_counter()
    return (
        chains,
        groups,
        roles,
        bqm,
        {
            "chain_seconds": t1 - start,
            "semantic_seconds": end - t1,
            "two_stage_seconds": end - start,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    root = Path(args.data).resolve()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    forbidden = [
        str(root / p) + os.sep for p in ["truth", "photos", "jobs", "raw_samples", "results"]
    ]
    audit = {"private_read_attempts": 0}

    def guard(event, values):
        if event == "open" and isinstance(values[0], (str, bytes, os.PathLike)):
            path = str(Path(os.fsdecode(values[0])).resolve())
            if any(path.startswith(prefix) for prefix in forbidden):
                audit["private_read_attempts"] += 1
                raise RuntimeError("Inference attempted a private-file read")

    sys.addaudithook(guard)
    hardware_path = root / "public_hardware.json"
    if hardware_path.exists():
        from mosaic_q.embedding.embed import _CHIP_CACHE

        hardware = json.loads(hardware_path.read_text())
        graph = nx.Graph()
        graph.add_nodes_from(hardware["nodes"])
        graph.add_edges_from(hardware["edges"])
        _CHIP_CACHE[hardware["hardware"]] = graph
    chain_model, threshold = load_v3(CHAIN_PATH)
    observed_apps = {
        json.loads(p.read_text())["app"]
        for p in (root / "observations" / args.suite).glob("*.json")
    }
    specs = {
        app: load_semantic(app, "repaired", root)
        for app in ["portfolio", "imageseg"]
        if app in observed_apps
    }
    paths = [CHAIN_PATH] + [spec[-1] for spec in specs.values()]
    hashes = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    out = root / "predictions" / args.suite
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for path in sorted((root / "observations" / args.suite).glob("*.json")):
        obs, ei = read_observation(path)
        target = out / path.name
        if target.exists():
            prior = json.loads(target.read_text())
            # Compare named artifacts by digest; moving the project directory
            # must not invalidate an otherwise identical saved prediction.
            old_hashes = {Path(k).name: v for k, v in prior.get("checkpoint_hashes", {}).items()}
            new_hashes = {Path(k).name: v for k, v in hashes.items()}
            if old_hashes != new_hashes:
                raise RuntimeError("Resume checkpoint mismatch")
        else:
            app = obs["app"]
            spec = specs.get(app)
            infer(ei, app, chain_model, threshold, spec)  # unmeasured warm-up
            timings = []
            for _ in range(args.repeats):
                chains, groups, roles, bqm, timing = infer(ei, app, chain_model, threshold, spec)
                timings.append(timing)
            pred = {
                "case_id": obs["case_id"],
                "app": app,
                "chains": [sorted(c) for c in chains],
                "groups": groups,
                "roles": roles,
                "checkpoint_hashes": hashes,
                "chain_threshold": threshold,
                "semantic_threshold": 0.5,
                "timing_repetitions": timings,
                "median_timings": {k: statistics.median(t[k] for t in timings) for k in timings[0]},
                "retained_predicted_chains": len(groups),
                "total_predicted_chains": len(chains),
            }
            if app != "graph":
                renamed, _, _ = attack_from_chains(ei, chains, spec, rename_seed=27102026)
                x, y = np.array(list(groups.values())), np.array([renamed[i] for i in groups])
                pred["rename_pair_disagreements"] = int(
                    np.triu((x[:, None] == x) != (y[:, None] == y), k=1).sum()
                )
            if args.suite.startswith("raw_image"):
                started = time.perf_counter()
                pred["layout"] = decode_layout(bqm, groups)
                pred["layout_seconds"] = time.perf_counter() - started
                sg = structural_pixel_groups(bqm)
                started = time.perf_counter()
                layout = decode_layout(bqm, sg)
                pred["structural_pixel_decoder"] = {
                    "chains": pred["chains"],
                    "groups": sg,
                    "roles": {},
                    "layout": layout,
                    "layout_seconds": time.perf_counter() - started,
                    "unary_signatures": unary_signatures(bqm, sg),
                    "assumption": "Known ungauged grid-MRF one-hot encoding; distinct from neural grouping.",
                }
                if args.suite == "raw_image_holdout":
                    started = time.perf_counter()
                    gids, graph = pixel_graph(bqm, sg)
                    robust = robust_grid_layout(graph)
                    if robust is None:
                        robust = dict(layout, method="fallback_" + layout["method"])
                    else:
                        robust["positions"] = {
                            str(gids[int(i)]): p for i, p in robust["positions"].items()
                        }
                    pred["structural_corner_decoder"] = dict(
                        pred["structural_pixel_decoder"],
                        layout=robust,
                        layout_seconds=time.perf_counter() - started,
                    )
            atomic_json(target, pred)
            print(
                "PREDICT",
                args.suite,
                obs["case_id"],
                app,
                "chains",
                len(chains),
                "seconds",
                round(pred["median_timings"]["two_stage_seconds"], 4),
                flush=True,
            )
        cases.append(
            {"case_id": obs["case_id"], "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        )
    manifest = {
        "suite": args.suite,
        "cases": cases,
        "checkpoint_hashes": hashes,
        **audit,
        "inputs": ["physical_h", "physical_J", "hardware", "application_identity"],
        "private_data_supplied": False,
        "repeats": args.repeats,
        "timing_boundary": "CPU, one thread, batch=1; warm-up excluded; includes feature construction; "
        "excludes checkpoint loading, embedding, file IO, layout and scoring.",
        "models": "Fixed chain GNN and fixed additional anonymous-ID semantic GNNs from 27 October.",
    }
    atomic_json(out / "manifest.json", manifest)
    print("PREDICTIONS_DONE", args.suite, len(cases), audit, flush=True)


if __name__ == "__main__":
    main()
