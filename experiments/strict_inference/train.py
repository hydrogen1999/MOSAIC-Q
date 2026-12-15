"""New semantic checkpoints with consistent GT-free feature preprocessing."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_mutual_info_score
from experiments.inversion2_neural.model import NodeGroupGNN, pair_loss, group_from_embeddings
from experiments.inversion2_neural.unencode_gnn import PortfolioUnencodeGNN
from experiments.inversion2_neural.pipeline import load_v3
from .core import CHAIN_PATH, chain_predict, contract, features, read_observation


def majority(values):
    counts = Counter(values)
    return min(counts, key=lambda v: (-counts[v], v))


def make_cache(root):
    path = root / "training_cache.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    chain_model, threshold = load_v3(CHAIN_PATH)
    samples = {"train": [], "val": []}
    for split in samples:
        for i, path in enumerate(sorted((root / "observations" / split).glob("*.json"))):
            obs, ei = read_observation(path)
            chains = chain_predict(ei, chain_model, threshold)
            bqm = contract(ei, chains)
            _, batch = features(bqm, 4 if obs["app"] == "portfolio" else 3, True)
            # Labels are attached only AFTER the inference-only feature function.
            truth = json.loads((root / "truth" / split / path.name).read_text())
            q2v = {q: v for v, qs in truth["embedding"].items() for q in qs}
            sem = truth["semantics"]
            targets = {key: [] for key in ["entity", "slack", "pv"]}
            for chain in chains:
                for key in targets:
                    targets[key].append(majority([sem[q2v[q]][key] for q in chain]))
            owner = {q: i for i, c in enumerate(chains) for q in c}
            qubits = sorted(owner)
            sample = {
                "case_id": obs["case_id"],
                "app": obs["app"],
                "batch": batch,
                "targets": {k: torch.tensor(v) for k, v in targets.items()},
                "physical_owner": np.array([owner[q] for q in qubits]),
                "physical_truth": np.array([sem[q2v[q]]["entity"] for q in qubits]),
            }
            samples[split].append(sample)
            if i % 20 == 0:
                print("CACHE", split, i, obs["app"], "nodes", len(chains), flush=True)
    torch.save(samples, root / "training_cache.pt")
    return samples


def pack(samples, device):
    nodes, edges, feats, graph_ids = [], [], [], []
    labels = {k: [] for k in ["entity", "slack", "pv"]}
    offset = 0
    for gi, s in enumerate(samples):
        b = s["batch"]
        n = b["n_nodes"]
        nodes.append(b["node_feat"])
        edges.append(b["edge_index"] + offset)
        feats.append(b["edge_feat"])
        graph_ids.append(torch.full((n,), gi, dtype=torch.long))
        for k in labels:
            labels[k].append(s["targets"][k])
        offset += n
    b = {
        "node_feat": torch.cat(nodes).to(device),
        "edge_index": torch.cat(edges).to(device),
        "edge_feat": torch.cat(feats).to(device),
        "batch": torch.cat(graph_ids).to(device),
        "n_nodes": offset,
    }
    return b, {k: torch.cat(v).to(device) for k, v in labels.items()}


def validate(model, samples, device):
    model.eval()
    vals = []
    with torch.no_grad():
        for sample in samples:
            b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in sample["batch"].items()}
            emb = model.forward_all(b)[0] if hasattr(model, "forward_all") else model(b)[0]
            groups = group_from_embeddings(emb.cpu(), sim_threshold=0.5)
            vals.append(
                adjusted_mutual_info_score(
                    sample["physical_truth"], groups[sample["physical_owner"]]
                )
            )
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path(args.data)
    (root / "models").mkdir(exist_ok=True)
    cache = make_cache(root)
    protocol = Path(__file__).with_name("PROTOCOL.txt").read_bytes()
    summaries = []
    for app in ["portfolio", "imageseg"]:
        torch.manual_seed(27102026)
        rng = np.random.default_rng(27102026)
        train = [s for s in cache["train"] if s["app"] == app]
        val = [s for s in cache["val"] if s["app"] == app]
        model = (
            PortfolioUnencodeGNN() if app == "portfolio" else NodeGroupGNN(d=96, n_blocks=4)
        ).to(args.device)
        opt = torch.optim.Adam(model.parameters(), lr=0.002)
        best, best_epoch = -1.0, 0
        started = time.monotonic()
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(train))
            losses = []
            for start in range(0, len(order), 8):
                chunk = [train[j] for j in order[start : start + 8]]
                b, y = pack(chunk, args.device)
                opt.zero_grad()
                if app == "portfolio":
                    emb, slk, pv = model.forward_all(b)
                    sw = ((1 - y["slack"]).sum() / y["slack"].sum().clamp(min=1)).detach()
                    aux = F.binary_cross_entropy_with_logits(slk, y["slack"].float(), pos_weight=sw)
                    aux = aux + F.cross_entropy(pv, y["pv"].long())
                else:
                    emb, anc = model(b)
                    aux = 0.2 * F.binary_cross_entropy_with_logits(anc, y["slack"].float())
                loss = pair_loss(emb, y["entity"], b["batch"]) + aux
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss: {app}, epoch {epoch}")
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            if epoch % 10 == 0 or epoch == 1:
                score = validate(model, val, args.device)
                row = {
                    "app": app,
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "validation_physical_grouping_ami": score,
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                }
                print(json.dumps(row), flush=True)
                with (root / "training_metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if score > best:
                    best, best_epoch = score, epoch
                    ck = {
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "app": app,
                        "threshold": 0.5,
                        "edge_width": 4 if app == "portfolio" else 3,
                        "endpoint_corrected": True,
                        "epoch": epoch,
                        "validation_ami": score,
                        "training_seed": 27102026,
                        "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
                        "training_cases": [s["case_id"] for s in train],
                        "validation_cases": [s["case_id"] for s in val],
                    }
                    torch.save(ck, root / "models" / f"{app}.pt")
        summaries.append(
            {
                "app": app,
                "best_epoch": best_epoch,
                "validation_ami": best,
                "seconds": time.monotonic() - started,
                "n_train": len(train),
                "n_val": len(val),
            }
        )
    (root / "training_summary.json").write_text(json.dumps(summaries, indent=2))
    print("TRAINING_DONE", json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
