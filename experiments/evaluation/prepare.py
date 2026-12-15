"""Paired, seeded client instances; failures stay in the recorded denominator."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import networkx as nx
import numpy as np
from PIL import Image
from mosaic_q.embedding.embed import target_graph
from mosaic_q.problems import maxcut_ising, mis_ising
from experiments.image_seg.grid_model import grid_seg_qubo
from experiments.image_seg.generator import image_seg_qubo
from experiments.portfolio.generator import dwave_portfolio
from experiments.inversion2_neural.dataset import labels_from
from .common import atomic_json, compile_on_graph, defend, digest, observation, serialize_bqm

BASE = {"timeout": 30, "tries": 10, "max_no_improvement": 10, "chainlength_patience": 10}
CONFIGS = {
    "baseline": BASE,
    "fast": {"timeout": 2, "tries": 1, "max_no_improvement": 2, "chainlength_patience": 2},
    "restarts": dict(BASE, tries=30),
    "refinement": dict(BASE, max_no_improvement=30, chainlength_patience=30),
}
DEFENSES = [("none", 0.0), ("D1_noise", 0.6), ("Dtopo_decoy_phys", 1.0)]
SIZES = {
    "maxcut": [16, 32, 64, 96, 128, 192],
    "mis": [16, 32, 64, 96, 128, 192],
    "portfolio": [6, 12, 18, 24, 32, 48],
    "image_cg": [2, 3, 4, 5, 6, 7],
    "image_grid": [(4, 5), (6, 8), (8, 10), (10, 12), (12, 16), (16, 20)],
}
PHOTOS = ["apple.jpg", "baboon.jpg", "butterfly.jpg", "fruits.jpg", "home.jpg", "starry_night.jpg"]
HOLDOUT_PHOTOS = [
    "aero3.jpg",
    "basketball1.png",
    "board.jpg",
    "building.jpg",
    "messi5.jpg",
    "orange.jpg",
]


def make_logical(spec):
    f, seed, size = spec["family"], spec["seed"], spec["size"]
    params = {}
    extra = {}
    if f in ["maxcut", "mis"]:
        probability = min(0.25, 6 / (size - 1))
        graph = nx.gnp_random_graph(size, probability, seed=seed)
        b = maxcut_ising(graph, weights="uniform", seed=seed) if f == "maxcut" else mis_ising(graph)
        for v in graph:
            b.add_variable(v, 0.0)
        ent = np.arange(size)
        slack = pv = np.zeros(size, int)
        params = {"n": size, "edge_probability": probability}
    elif f == "portfolio":
        b, dm, _ = dwave_portfolio(size, seed=seed)
        ent, slack = labels_from("portfolio", b, dm)
        pv = []
        for v in sorted(b.variables):
            place = (
                dm.share_bits[v][1]
                if v in dm.share_bits
                else dm.slack_bits[v] / dm.slack_granularity
            )
            pv.append(int(np.clip(round(np.log2(max(place, 1e-9))), 0, 7)))
        params = {"assets": size}
    elif f == "image_cg":
        b, dm, _ = image_seg_qubo(size, 2, seed=seed)
        ent, slack = labels_from("imageseg", b, dm)
        pv = np.zeros(len(ent), int)
        params = {"rows": size, "cols": size, "k": 2}
    else:
        rows, cols = size
        img = None
        if "photo" in spec:
            path = Path(spec["photo"])
            img = np.array(
                Image.open(path).convert("RGB").resize((cols, rows), Image.Resampling.BOX)
            ).astype(float)
            extra = {
                "photo_name": path.name,
                "source_image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rgb_for_evaluator_only": img.tolist(),
            }
        b, dm, truth = grid_seg_qubo(rows, cols, k=3, seed=seed, image=img)
        ent = np.array([dm["bit_to_px_label"][v][0] for v in sorted(b.variables)])
        slack = pv = np.zeros(len(ent), int)
        params = {"rows": rows, "cols": cols, "k": 3, "sigma": 40.0, "gamma": 5.0}
        if img is None and spec["suite"] == "raw_image":
            extra["rgb_for_evaluator_only"] = truth.image.tolist()
    semantics = {
        str(v): {"entity": int(e), "slack": int(s), "pv": int(p)}
        for v, e, s, p in zip(sorted(b.variables), ent, slack, pv)
    }
    return b, semantics, params, extra


def specifications(suite, photos):
    result = []
    if suite == "scaling":
        for family, sizes in SIZES.items():
            for level, size in enumerate(sizes):
                for seed in range(8100, 8105):
                    result.append(
                        dict(
                            suite=suite,
                            family=family,
                            size=size,
                            size_level=level,
                            seed=seed,
                            config="baseline",
                        )
                    )
    elif suite == "embedder":
        sizes = {"maxcut": 64, "mis": 64, "portfolio": 18, "image_cg": 5, "image_grid": (8, 10)}
        for family, size in sizes.items():
            for seed in range(8200, 8205):
                for config in CONFIGS:
                    result.append(
                        dict(
                            suite=suite,
                            family=family,
                            size=size,
                            size_level=0,
                            seed=seed,
                            config=config,
                        )
                    )
    elif suite in ["raw_image", "raw_image_holdout"]:
        photos_list = PHOTOS if suite == "raw_image" else HOLDOUT_PHOTOS
        seed_start = 8300 if suite == "raw_image" else 8500
        for image_id, name in enumerate(photos_list):
            for level, size in enumerate([(6, 8), (10, 12), (16, 20)]):
                result.append(
                    dict(
                        suite=suite,
                        family="image_grid",
                        size=size,
                        size_level=level,
                        seed=seed_start + image_id,
                        config="baseline",
                        photo=str(Path(photos) / name),
                    )
                )
    else:
        raise ValueError(suite)
    return result


def generate_one(spec, root):
    root = Path(root)
    job_id = digest(spec)[:20]
    outcome = root / "generation" / spec["suite"] / f"{job_id}.json"
    if outcome.exists():
        return json.loads(outcome.read_text())
    started = time.monotonic()
    record = {"job_id": job_id, **spec, "config_values": CONFIGS[spec["config"]]}
    try:
        b, sem, params, extra = make_logical(spec)
        target = target_graph("advantage_system4", 16)
        embed_started = time.monotonic()
        ei, gt = compile_on_graph(
            b,
            target,
            seed=spec["seed"],
            config=CONFIGS[spec["config"]],
            hardware="advantage_system4",
            m=16,
        )
        record.update(
            embedding_seconds=time.monotonic() - embed_started,
            n_logical=len(b.variables),
            n_physical=len(ei.qubits()),
            n_logical_edges=len(b.quadratic),
            n_physical_edges=len(ei.J),
            max_chain_length=max(map(len, gt.embedding.values())),
            mean_chain_length=float(np.mean(list(map(len, gt.embedding.values())))),
        )
        ids = []
        for defense, strength in DEFENSES:
            cid = digest([job_id, defense, strength])[:20]
            defended, added = defend(ei, gt, target, defense, strength, spec["seed"])
            app = (
                "portfolio"
                if spec["family"] == "portfolio"
                else "imageseg"
                if spec["family"].startswith("image")
                else "graph"
            )
            truth = {
                **record,
                "case_id": cid,
                "params": params,
                "defense": defense,
                "strength": strength,
                "family": spec["family"],
                "embedding": {str(v): qs for v, qs in gt.embedding.items()},
                "semantics": sem,
                "logical_bqm": serialize_bqm(b),
                "chain_strength": gt.chain_strength,
                "added_couplers": added,
                **extra,
            }
            atomic_json(
                root / "observations" / spec["suite"] / f"{cid}.json",
                observation(defended, cid, app),
            )
            atomic_json(root / "truth" / spec["suite"] / f"{cid}.json", truth)
            ids.append(cid)
        record.update(status="ok", case_ids=ids)
    except Exception as exc:
        record.update(status="failed", error=repr(exc))
    record["generation_seconds"] = time.monotonic() - started
    atomic_json(outcome, record)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--suite", choices=["scaling", "embedder", "raw_image", "raw_image_holdout"], required=True
    )
    ap.add_argument("--photos", default="results/evaluation/photos")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    specs = specifications(args.suite, args.photos)
    atomic_json(root / f"specifications_{args.suite}.json", specs)
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(generate_one, spec, str(root)) for spec in specs]
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            print(
                json.dumps(
                    {
                        k: record.get(k)
                        for k in [
                            "family",
                            "size",
                            "seed",
                            "config",
                            "status",
                            "n_physical",
                            "generation_seconds",
                            "error",
                        ]
                    }
                ),
                flush=True,
            )
    atomic_json(root / f"generation_{args.suite}.json", records)
    print(
        "GENERATION_DONE",
        args.suite,
        len(records),
        "failures",
        sum(r["status"] != "ok" for r in records),
        flush=True,
    )


if __name__ == "__main__":
    main()
