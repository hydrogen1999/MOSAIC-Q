"""Per-application figure for GRAPH problems: keyless graph recovery, the intuitive parallel to the image
montage. For one MaxCut and one MIS instance we (1) build the private logical graph, (2) minor-embed it to the
submitted physical Ising on Advantage_system4 (no key), (3) run the DEPLOYED adaptive attacker
(attack_v3_universal = paper model A), contract predicted same-chain edges, and draw the keyless-recovered
logical graph. Recovery is genuine (chain-AMI annotated), not assumed. 2 rows x 3 cols.

Local render (classical embedding + CPU inference; no QPU, no training). Rendered via plot_utils
(fonttype=42, no Type-3). Usage: python -m experiments.inversion1_defense.plot_graph_recovery
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))


import numpy as np  # noqa: E402
import networkx as nx  # noqa: E402
import torch  # noqa: E402
from collections import Counter  # noqa: E402
from sklearn.metrics import adjusted_mutual_info_score  # noqa: E402

from scripts import plot_utils  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from mosaic_q.embedding.embed import embed_problem  # noqa: E402
from experiments.inversion1_defense.datagen_v2 import mk_maxcut, mk_mis, CHIP, M  # noqa: E402
from experiments.inversion1_defense.harness import featurize  # noqa: E402
from experiments.inversion1_defense.dataset import instance_from_arrays, collate  # noqa: E402
from experiments.inversion1_defense.model import EdgeStateGNN  # noqa: E402

# repo-relative so the script resolves the checkpoint from both its source dir and the vendor/plots copy
MODEL = os.path.join(
    _ROOT, "experiments", "inversion1_defense", "models", "attack_v3_universal", "model.pt"
)


def _union_find(n, same_edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in same_edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def _logical_graph(chain_of_node, edges):
    """Contract physical nodes by their chain label; connect two chains that share a physical coupler."""
    g = nx.Graph()
    g.add_nodes_from(sorted(set(int(c) for c in chain_of_node)))
    for a, b in edges:
        ca, cb = int(chain_of_node[a]), int(chain_of_node[b])
        if ca != cb:
            g.add_edge(ca, cb)
    return g


def recover(feat, model, thr=0.5):
    inst = instance_from_arrays(
        feat["node_feat"], feat["edges"], feat["edge_feat"], feat["edge_label"], feat["chain_id"]
    )
    batch = collate([inst])
    with torch.no_grad():
        logits = EdgeStateGNN.masked_logits(model(batch), batch["refuted"])
        prob = torch.sigmoid(logits).numpy()
    edges = feat["edges"]
    same = [(int(a), int(b)) for (a, b), p in zip(edges, prob) if p > thr]
    rec = _union_find(feat["n_nodes"], same)
    ari = adjusted_mutual_info_score(feat["chain_id"], rec)
    return rec, ari


def build(kind, seed):
    bqm = mk_maxcut("er", "logunif", 24, seed) if kind == "maxcut" else mk_mis("er", 24, seed)
    ei, g = embed_problem(bqm, CHIP, M, None, seed)
    feat = featurize(ei, g)
    return feat


def main():
    dev = "cpu"
    ck = torch.load(MODEL, map_location="cpu", weights_only=False)
    model = EdgeStateGNN(d=ck["dim"], n_edge_feat=ck["n_edge_feat"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"])

    rows = [("maxcut", "MaxCut", 1), ("mis", "MIS", 0)]
    data = []
    for kind, label, seed in rows:
        feat = build(kind, seed)
        rec, ari = recover(feat, model)
        data.append((kind, label, feat, rec, ari))
        print(
            f"{label}: n_chains={feat['n_chains']} n_qubits={feat['n_nodes']} "
            f"n_couplers={len(feat['edges'])} chain-AMI={ari:.3f}",
            flush=True,
        )

    width = plot_utils.use_venue("aaai", "single")
    fig, axes = plt.subplots(2, 3, figsize=(width, width * 0.72))
    cmap = plt.cm.tab20

    for r, (kind, label, feat, rec, ari) in enumerate(data):
        gt = feat["chain_id"]
        C = feat["n_chains"]
        colors = {c: cmap(c % 20) for c in range(C)}
        Lg = _logical_graph(gt, feat["edges"])
        pos_L = nx.spring_layout(Lg, seed=7, k=1.4 / np.sqrt(max(C, 1)))

        # (1) private logical graph
        ax = axes[r, 0]
        nx.draw_networkx_edges(Lg, pos_L, ax=ax, edge_color="0.55", width=1.1)
        nx.draw_networkx_nodes(
            Lg,
            pos_L,
            ax=ax,
            node_size=95,
            node_color=[colors[c] for c in Lg.nodes()],
            edgecolors="white",
            linewidths=0.7,
        )

        # (2) submitted physical Ising, coloured by ground-truth chain
        ax = axes[r, 1]
        Pg = nx.Graph()
        Pg.add_nodes_from(range(feat["n_nodes"]))
        intra, inter = [], []
        for a, b in feat["edges"]:
            Pg.add_edge(int(a), int(b))
            (intra if gt[a] == gt[b] else inter).append((int(a), int(b)))
        pos_P = nx.spring_layout(
            Pg, seed=3, k=0.9 / np.sqrt(max(feat["n_nodes"], 1)), iterations=60
        )
        nx.draw_networkx_edges(Pg, pos_P, edgelist=inter, ax=ax, edge_color="0.75", width=0.5)
        nx.draw_networkx_edges(Pg, pos_P, edgelist=intra, ax=ax, edge_color="0.25", width=1.3)
        nx.draw_networkx_nodes(
            Pg,
            pos_P,
            ax=ax,
            node_size=26,
            node_color=[colors[int(gt[q])] for q in range(feat["n_nodes"])],
            linewidths=0.0,
        )

        # (3) keyless-recovered logical graph (recovered chains placed at their majority true-chain slot)
        ax = axes[r, 2]
        Rg = _logical_graph(rec, feat["edges"])
        maj = {}
        for rc in Rg.nodes():
            members = [int(gt[i]) for i in range(len(rec)) if rec[i] == rc]
            maj[rc] = Counter(members).most_common(1)[0][0]
        pos_R = {rc: pos_L.get(maj[rc], (0.0, 0.0)) for rc in Rg.nodes()}
        nx.draw_networkx_edges(Rg, pos_R, ax=ax, edge_color="0.55", width=1.1)
        nx.draw_networkx_nodes(
            Rg,
            pos_R,
            ax=ax,
            node_size=95,
            node_color=[colors[maj[rc]] for rc in Rg.nodes()],
            edgecolors="white",
            linewidths=0.7,
        )
        ax.text(
            0.5,
            -0.06,
            f"chain-AMI $=\\,${ari:.2f}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            color=("#1a7f37" if ari > 0.95 else "#b2182b"),
            fontweight="bold",
        )

        axes[r, 0].set_ylabel(label, fontsize=9.5, fontweight="bold", labelpad=5)

    titles = ["Private\ngraph", "Physical\nIsing", "Recovered\n($\\mathcal{A}$)"]
    for c, t in enumerate(titles):
        axes[0, c].set_title(t, fontsize=8, linespacing=0.95)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.margins(0.08)

    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    plot_utils.save(
        fig, os.path.join(os.path.dirname(__file__), "..", "..", "figures", "graph_recovery")
    )
    print("wrote figures/graph_recovery.{pdf,png}")


if __name__ == "__main__":
    main()
