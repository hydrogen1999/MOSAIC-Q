from __future__ import annotations

import glob
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch

N_NODE_FEAT = 2
REFUTED_COL = 3

def _triangles(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    eid = {(min(int(a), int(b)), max(int(a), int(b))): i for i, (a, b) in enumerate(edges)}
    adj: dict[int, set] = defaultdict(set)
    for a, b in edges:
        adj[int(a)].add(int(b)); adj[int(b)].add(int(a))
    host, e1, e2 = [], [], []
    for i, (a, b) in enumerate(edges):
        a, b = int(a), int(b)
        for w in adj[a] & adj[b]:
            host.append(i)
            e1.append(eid[(min(a, w), max(a, w))])
            e2.append(eid[(min(b, w), max(b, w))])
    return (np.array(host, np.int64), np.array(e1, np.int64), np.array(e2, np.int64))

def load_manifest(data_dir: str) -> list[dict]:
    return json.load(open(os.path.join(data_dir, "manifest.json")))

def _incidence(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    a, b = edges[:, 0], edges[:, 1]
    eid = np.arange(len(edges))
    center = np.concatenate([a, b])
    other = np.concatenate([b, a])
    edge_of = np.concatenate([eid, eid])
    return center, other, edge_of

def instance_from_arrays(node_feat: np.ndarray, edges: np.ndarray, edge_feat: np.ndarray,
                         edge_label: np.ndarray, chain_id: np.ndarray) -> dict:

    edges = np.asarray(edges, np.int64)
    efeat = np.asarray(edge_feat, np.float32)
    center, other, edge_of = _incidence(edges)
    th, t1, t2 = _triangles(edges)
    return {
        "x": torch.from_numpy(np.asarray(node_feat, np.float32)),
        "edges": torch.from_numpy(edges),                      # (E,2) undirected
        "edge_feat": torch.from_numpy(efeat),                  # (E,F)
        "edge_label": torch.from_numpy(np.asarray(edge_label, np.float32)),
        "refuted": torch.from_numpy((efeat[:, REFUTED_COL] > 0.5)),
        "chain_id": torch.from_numpy(np.asarray(chain_id, np.int64)),
        "inc_center": torch.from_numpy(center),
        "inc_other": torch.from_numpy(other),
        "inc_edge": torch.from_numpy(edge_of),
        "tri_host": torch.from_numpy(th), "tri_e1": torch.from_numpy(t1), "tri_e2": torch.from_numpy(t2),
        "n_nodes": int(np.asarray(node_feat).shape[0]),
    }

def load_instance(npz_path: str) -> dict:
    d = np.load(npz_path)
    return instance_from_arrays(d["node_feat"], d["edges"], d["edge_feat"], d["edge_label"],
                                d["chain_id"])

class InversionDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str, names: list[str]):
        self.dir = data_dir
        self.names = names

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> dict:
        return load_instance(os.path.join(self.dir, self.names[i] + ".npz"))

def collate(batch: list[dict]) -> dict:

    xs, efeats, elabels, refs, chains = [], [], [], [], []
    edges, inc_center, inc_other, inc_edge = [], [], [], []
    tri_host, tri_e1, tri_e2 = [], [], []
    edge_graph, node_off, edge_off = [], 0, 0
    edge_slices, graph_of_node = [], []
    for gi, b in enumerate(batch):
        n, e = b["n_nodes"], b["edges"].shape[0]
        xs.append(b["x"])
        efeats.append(b["edge_feat"]); elabels.append(b["edge_label"]); refs.append(b["refuted"])
        chains.append(b["chain_id"])
        edges.append(b["edges"] + node_off)
        inc_center.append(b["inc_center"] + node_off)
        inc_other.append(b["inc_other"] + node_off)
        inc_edge.append(b["inc_edge"] + edge_off)
        tri_host.append(b["tri_host"] + edge_off)
        tri_e1.append(b["tri_e1"] + edge_off); tri_e2.append(b["tri_e2"] + edge_off)
        edge_graph.append(torch.full((e,), gi, dtype=torch.long))
        graph_of_node.append(torch.full((n,), gi, dtype=torch.long))
        edge_slices.append((edge_off, edge_off + e, node_off, node_off + n))
        node_off += n; edge_off += e
    return {
        "x": torch.cat(xs), "edge_feat": torch.cat(efeats), "edge_label": torch.cat(elabels),
        "refuted": torch.cat(refs), "chain_id": torch.cat(chains),
        "edges": torch.cat(edges), "inc_center": torch.cat(inc_center),
        "inc_other": torch.cat(inc_other), "inc_edge": torch.cat(inc_edge),
        "tri_host": torch.cat(tri_host), "tri_e1": torch.cat(tri_e1), "tri_e2": torch.cat(tri_e2),
        "edge_graph": torch.cat(edge_graph), "graph_of_node": torch.cat(graph_of_node),
        "edge_slices": edge_slices, "n_nodes": node_off, "n_graphs": len(batch),
    }

def _largest_size_per_app(manifest: list[dict]) -> dict[str, str]:

    best: dict[str, tuple[int, str]] = {}
    for r in manifest:
        cur = best.get(r["app"])
        if cur is None or r["n_chains"] > cur[0]:
            best[r["app"]] = (r["n_chains"], r["size_key"])
    return {a: sk for a, (_, sk) in best.items()}

def split_names(manifest: list[dict], *, mode: str = "embedding", seed: int = 0,
                val_frac: float = 0.15, test_frac: float = 0.15,
                holdout_app: str | None = None) -> dict[str, list[str]]:

    by_embed: dict[str, list[str]] = {}
    embed_meta: dict[str, dict] = {}
    for r in manifest:
        by_embed.setdefault(r["embed_id"], []).append(r["name"])
        embed_meta[r["embed_id"]] = r
    embeds = sorted(by_embed)

    test_ids: set[str] = set()
    if mode == "leave_app_out":
        assert holdout_app, "leave_app_out needs holdout_app"
        test_ids = {e for e in embeds if embed_meta[e]["app"] == holdout_app}
    elif mode == "leave_large_out":
        big = _largest_size_per_app(manifest)
        test_ids = {e for e in embeds if embed_meta[e]["size_key"] == big[embed_meta[e]["app"]]}

    rng = random.Random(seed)
    pool = [e for e in embeds if e not in test_ids]
    rng.shuffle(pool)
    if mode == "embedding":                                    # carve test from the pool too
        n_test = max(1, int(round(test_frac * len(pool))))
        test_ids = set(pool[:n_test]); pool = pool[n_test:]
    n_val = max(1, int(round(val_frac * len(embeds))))
    val_ids, train_ids = set(pool[:n_val]), set(pool[n_val:])

    out = {"train": [], "val": [], "test": []}
    for e in embeds:
        split = "test" if e in test_ids else "val" if e in val_ids else "train"
        out[split].extend(by_embed[e])
    return out
