"""Additional three-initialization architecture comparison on one fixed split."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from experiments.inversion1_defense.ablation_arch import ARCHS
from experiments.inversion1_defense.dataset import (
    load_manifest,
    split_names,
    load_instance,
    collate,
)
from experiments.inversion1_defense.eval import chain_ari
from experiments.inversion1_defense.train import graph_balanced_loss, THRESHOLDS
from .common import atomic_json, digest


def select_split(manifest):
    meta = {r["name"]: r for r in manifest}
    original = split_names(manifest, mode="embedding", seed=314159)
    selected = {}
    embedding_ids = {}
    for split, cap in [("train", 6), ("val", 2), ("test", 6)]:
        by = defaultdict(set)
        for name in original[split]:
            by[meta[name]["app"]].add(meta[name]["embed_id"])
        keep = set()
        for app, ids in sorted(by.items()):
            keep.update(sorted(ids, key=lambda x: digest([app, x, 314159]))[:cap])
        selected[split] = [n for n in original[split] if meta[n]["embed_id"] in keep]
        embedding_ids[split] = sorted(keep)
    assert not (set(embedding_ids["train"]) & set(embedding_ids["test"]))
    assert not (set(embedding_ids["train"]) & set(embedding_ids["val"]))
    assert not (set(embedding_ids["val"]) & set(embedding_ids["test"]))
    return selected, embedding_ids, meta


def device_batch(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, names, cache, device, thresholds):
    model.eval()
    results = []
    for start in range(0, len(names), 24):
        chunk = names[start : start + 24]
        batch = collate([cache[n] for n in chunk])
        gpu = device_batch(batch, device)
        gpu.pop("edge_label", None)
        gpu.pop("chain_id", None)
        prob = torch.sigmoid(model.masked_logits(model(gpu), gpu["refuted"])).cpu().numpy()
        for name, (e0, e1, _, _) in zip(chunk, batch["edge_slices"]):
            inst = cache[name]
            edges = inst["edges"].numpy()
            ref = inst["refuted"].numpy()
            cl = edges[ref] if ref.any() else None
            scores = {
                float(t): chain_ari(
                    inst["n_nodes"],
                    edges,
                    prob[e0:e1] >= t,
                    inst["chain_id"].numpy(),
                    cannot_link=cl,
                )
                for t in thresholds
            }
            results.append({"name": name, "scores": scores})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="experiments/inversion1_defense/data_v4")
    args = ap.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    split, ids, meta = select_split(load_manifest(args.data))
    protocol = {
        "split_seed": 314159,
        "initialization_seeds": [0, 1, 2],
        "epochs": 20,
        "batch": 24,
        "dim": 96,
        "learning_rate": 0.002,
        "negative_weight": 2.0,
        "weight_decay": 1e-4,
        "thresholds": list(map(float, THRESHOLDS)),
        "validation_epochs": [0, 4, 9, 14, 19],
        "selected_cases": split,
        "embedding_ids": ids,
        "scope": "Additional controlled comparison; not a rerun of the original full training protocol.",
    }
    atomic_json(root / "protocol.json", protocol)
    started = time.perf_counter()
    cache = {
        name: load_instance(str(Path(args.data) / (name + ".npz")))
        for names in split.values()
        for name in names
    }
    atomic_json(
        root / "cache_timing.json",
        {"load_seconds": time.perf_counter() - started, "graphs": len(cache)},
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    width = next(iter(cache.values()))["edge_feat"].shape[1]
    print("ABLATION_START", device, {k: len(v) for k, v in split.items()}, flush=True)
    all_results = []
    for architecture, cls in ARCHS.items():
        slug = architecture.split()[0]
        for seed in [0, 1, 2]:
            target = root / f"{slug}_seed{seed}.json"
            if target.exists():
                all_results.append(json.loads(target.read_text()))
                continue
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = cls(d=96, n_edge_feat=width).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
            best = -1.0
            best_state = None
            best_thr = None
            best_epoch = None
            training_seconds = validation_seconds = 0.0
            total_start = time.perf_counter()
            epochs = []
            for epoch in range(20):
                if device == "cuda":
                    torch.cuda.synchronize()
                tick = time.perf_counter()
                model.train()
                losses = []
                names = np.array(split["train"])[rng.permutation(len(split["train"]))]
                for start in range(0, len(names), 24):
                    batch = device_batch(
                        collate([cache[n] for n in names[start : start + 24]]), device
                    )
                    opt.zero_grad()
                    full = graph_balanced_loss(
                        model(batch),
                        batch["edge_label"],
                        batch["refuted"],
                        batch["edge_graph"],
                        batch["n_graphs"],
                        2.0,
                    )
                    masked = graph_balanced_loss(
                        model(batch, mask_value=True),
                        batch["edge_label"],
                        batch["refuted"],
                        batch["edge_graph"],
                        batch["n_graphs"],
                        2.0,
                    )
                    loss = full + 0.5 * masked
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite ablation loss")
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.detach()))
                sched.step()
                if device == "cuda":
                    torch.cuda.synchronize()
                training_seconds += time.perf_counter() - tick
                if epoch in protocol["validation_epochs"]:
                    tick = time.perf_counter()
                    val = evaluate(model, split["val"], cache, device, THRESHOLDS)
                    means = {
                        float(t): float(np.mean([r["scores"][float(t)] for r in val]))
                        for t in THRESHOLDS
                    }
                    threshold = max(means, key=means.get)
                    score = means[threshold]
                    validation_seconds += time.perf_counter() - tick
                    epochs.append(
                        {
                            "epoch": epoch,
                            "loss": float(np.mean(losses)),
                            "validation_ami": score,
                            "threshold": threshold,
                        }
                    )
                    if score > best:
                        best, best_thr, best_epoch = score, threshold, epoch
                        best_state = {
                            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                        }
                    print("ABL", slug, seed, epoch, round(score, 4), flush=True)
            model.load_state_dict(best_state)
            torch.save(
                {
                    "state_dict": best_state,
                    "threshold": best_thr,
                    "seed": seed,
                    "dim": 96,
                    "n_edge_feat": width,
                    "architecture": architecture,
                    "protocol_sha256": digest(protocol),
                },
                root / f"{slug}_seed{seed}.pt",
            )
            tick = time.perf_counter()
            test = evaluate(model, split["test"], cache, device, [best_thr])
            test_seconds = time.perf_counter() - tick
            rows = [
                {
                    "name": r["name"],
                    "ami": r["scores"][best_thr],
                    **{k: meta[r["name"]][k] for k in ["app", "defense", "strength", "embed_id"]},
                }
                for r in test
            ]
            result = {
                "architecture": architecture,
                "seed": seed,
                "best_epoch": best_epoch,
                "threshold": best_thr,
                "validation_ami": best,
                "n_parameters": sum(p.numel() for p in model.parameters()),
                "training_seconds": training_seconds,
                "validation_seconds": validation_seconds,
                "test_seconds": test_seconds,
                "total_seconds": time.perf_counter() - total_start,
                "epochs": epochs,
                "test_rows": rows,
                "device": device,
                "protocol_sha256": digest(protocol),
            }
            atomic_json(target, result)
            all_results.append(result)
            print(
                "ABL_DONE",
                slug,
                seed,
                "test",
                round(float(np.mean([r["ami"] for r in rows])), 4),
                "seconds",
                round(result["total_seconds"], 1),
                flush=True,
            )
    atomic_json(root / "all_results.json", all_results)
    print("ABLATION_DONE", len(all_results), "trained models", flush=True)


if __name__ == "__main__":
    main()
