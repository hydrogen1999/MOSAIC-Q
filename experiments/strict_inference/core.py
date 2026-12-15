"""Public-input-only attack primitives. No truth files or decoder maps are read."""

from pathlib import Path
from types import SimpleNamespace
import json
import dimod
import networkx as nx
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from mosaic_q.attack.coefficients import deaggregate
from mosaic_q.embedding.embed import EmbeddedIsing
from experiments.inversion1_defense.dataset import collate, instance_from_arrays
from experiments.inversion1_defense.eval import chains_from_scores
from experiments.inversion1_defense.harness import featurize
from experiments.inversion2_neural.dataset import _graph_arrays
from experiments.inversion2_neural.model import NodeGroupGNN, group_from_embeddings
from experiments.inversion2_neural.unencode_gnn import PortfolioUnencodeGNN
from experiments.image_seg.grid_model import recover_positions

CHAIN_PATH = "experiments/inversion1_defense/models/attack_v3_universal/model.pt"
FROZEN_PORT = "experiments/inversion2_neural/models/diagnostic/unencode_gnn_portfolio.pt"
FROZEN_IMAGE = "experiments/inversion2_neural/models/diagnostic/decoder_v2.pt"


def read_observation(path):
    obj = json.loads(Path(path).read_text())
    assert set(obj) == {"case_id", "app", "h", "J", "hardware", "m"}
    ei = EmbeddedIsing(
        h={int(q): float(h) for q, h in obj["h"]},
        J={(int(u), int(v)): float(w) for u, v, w in obj["J"]},
        hardware=obj["hardware"],
        m=obj["m"],
    )
    return obj, ei


def chain_predict(ei, model, threshold):
    qubits = sorted(ei.qubits())
    # featurize needs an annotation object only to construct unused supervision.
    # This fabricated single group depends exclusively on observed qubit IDs.
    f = featurize(ei, SimpleNamespace(embedding={0: qubits}))
    it = instance_from_arrays(
        f["node_feat"],
        f["edges"],
        f["edge_feat"],
        np.zeros_like(f["edge_label"]),
        np.zeros_like(f["chain_id"]),
    )
    batch = collate([it])
    # Supervision fields are removed even though the forward method ignores them.
    for key in ["edge_label", "chain_id"]:
        batch.pop(key, None)
    with torch.no_grad():
        prob = torch.sigmoid(
            model.masked_logits(model(batch, mask_value=False), batch["refuted"])
        ).numpy()
    edges, refuted = it["edges"].numpy(), it["refuted"].numpy()
    parts = chains_from_scores(
        len(qubits), edges, prob, threshold, cannot_link=edges[refuted] if refuted.any() else None
    )
    chains = sorted([frozenset(qubits[i] for i in c) for c in parts], key=lambda c: min(c))
    flat = [q for c in chains for q in c]
    assert len(flat) == len(set(flat)) == len(qubits) and set(flat) == set(qubits)
    return chains


def contract(ei, chains):
    h, j = deaggregate(ei, chains)
    return dimod.BinaryQuadraticModel(
        {i: float(h.get(i, 0.0)) for i in range(len(chains))}, j, 0.0, dimod.SPIN
    )


def features(bqm, edge_width, corrected):
    variables, nf, (e, ef) = _graph_arrays(bqm)
    e = np.asarray(e, dtype=np.int64).reshape(-1, 2)
    ef = np.asarray(ef, dtype=np.float32).reshape(-1, 3)
    if edge_width == 4:
        h = np.array([abs(float(bqm.get_linear(v))) for v in variables])
        ratios = []
        for a, b in e:
            if h[a] <= 1e-12 or h[b] <= 1e-12:
                ratios.append(0.0)
            else:
                r = float(np.log2(h[a] / h[b]))
                ratios.append(float(np.exp(-4 * abs(r - round(r)))))
        ef = np.concatenate([ef, np.array(ratios, dtype=np.float32).reshape(-1, 1)], axis=1)
    rev = ef.copy()
    if corrected:
        rev[:, [1, 2]] = ef[:, [2, 1]]
    b = {
        "node_feat": torch.tensor(nf, dtype=torch.float32),
        "edge_index": torch.tensor(np.concatenate([e, e[:, ::-1]], axis=0), dtype=torch.long),
        "edge_feat": torch.tensor(np.concatenate([ef, rev], axis=0), dtype=torch.float32),
        "n_nodes": len(variables),
        "batch": torch.zeros(len(variables), dtype=torch.long),
    }
    assert set(b) == {"node_feat", "edge_index", "edge_feat", "n_nodes", "batch"}
    return variables, b


def load_semantic(app, model_set, run_dir):
    if model_set == "frozen":
        path = Path(FROZEN_PORT if app == "portfolio" else FROZEN_IMAGE)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if app == "portfolio":
            model = PortfolioUnencodeGNN(n_pv=ck["n_pv"])
            width, threshold = 4, 0.5
        else:
            model = NodeGroupGNN(d=ck["dim"], n_blocks=ck["blocks"])
            width, threshold = 3, ck["thr"]
        corrected = False
    else:
        path = Path(run_dir) / "models" / f"{app}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        width, threshold, corrected = ck["edge_width"], ck["threshold"], True
        model = PortfolioUnencodeGNN() if app == "portfolio" else NodeGroupGNN(d=96, n_blocks=4)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, width, float(threshold), corrected, str(path)


def semantic_predict(bqm, spec):
    model, width, threshold, corrected, _ = spec
    variables, batch = features(bqm, width, corrected)
    with torch.no_grad():
        if hasattr(model, "forward_all"):
            emb, slack, pv = model.forward_all(batch)
            roles = {
                int(v): {"slack": float(torch.sigmoid(slack[i])), "pv": int(pv[i].argmax())}
                for i, v in enumerate(variables)
            }
        else:
            emb, _ = model(batch)
            roles = {}
    groups = group_from_embeddings(emb, sim_threshold=threshold)
    return {int(v): int(g) for v, g in zip(variables, groups)}, roles


def pixel_graph(bqm, groups):
    gids = sorted(set(groups.values()))
    index = {g: i for i, g in enumerate(gids)}
    graph = nx.Graph()
    graph.add_nodes_from(range(len(gids)))
    for u, v in bqm.quadratic:
        if u in groups and v in groups and groups[u] != groups[v]:
            graph.add_edge(index[groups[u]], index[groups[v]])
    return gids, graph


def canonical_groups(groups):
    """Name clusters by their smallest attacker-assigned chain ID.

    Clustering label integers are arbitrary. Canonical names keep the numerical
    layout routine independent of those names; no logical ground truth is used.
    """
    first = {}
    for variable, group in groups.items():
        first[group] = min(first.get(group, variable), variable)
    names = {group: i for i, group in enumerate(sorted(first, key=first.get))}
    return {variable: names[group] for variable, group in groups.items()}


def exact_grid(graph):
    """Recover a rectangular lattice from graph distances, without shape/IDs."""
    n = len(graph)
    if n < 4 or not nx.is_connected(graph):
        return None
    corners = [v for v, degree in graph.degree if degree == 2]
    if len(corners) != 4:
        return None
    a = min(corners)
    da = dict(nx.single_source_shortest_path_length(graph, a))
    b = min((v for v in corners if v != a), key=lambda v: (da[v], v))
    height = da[b] + 1
    if n % height:
        return None
    width = n // height
    db = dict(nx.single_source_shortest_path_length(graph, b))
    pos = {}
    for v in graph:
        r2 = da[v] - db[v] + height - 1
        if r2 % 2:
            return None
        r, c = r2 // 2, da[v] - r2 // 2
        if not (0 <= r < height and 0 <= c < width):
            return None
        pos[v] = (r, c)
    if len(set(pos.values())) != n:
        return None
    expected = {
        (u, v)
        for u in graph
        for v in graph
        if u < v and sum(abs(x - y) for x, y in zip(pos[u], pos[v])) == 1
    }
    if expected != {tuple(sorted(e)) for e in graph.edges}:
        return None
    return pos, [height, width], "exact_grid_distances"


def decode_layout(bqm, groups):
    gids, graph = pixel_graph(bqm, groups)
    n = len(gids)
    exact = exact_grid(graph)
    if exact is not None:
        pos, shape, method = exact
    elif n == 0:
        return {"positions": {}, "shape": [0, 0], "method": "empty"}
    elif n == 1:
        pos, shape, method = {0: (0, 0)}, [1, 1], "singleton"
    else:
        adj = nx.to_numpy_array(graph, nodelist=list(range(n)))
        factors = [(r, n // r) for r in range(1, int(np.sqrt(n)) + 1) if n % r == 0]
        observed = {tuple(sorted(e)) for e in graph.edges}
        best = None
        for rows, cols in factors:
            if rows == 1:
                lap = np.diag(adj.sum(1)) - adj
                _, vec = np.linalg.eigh(lap)
                order = np.argsort(np.argsort(vec[:, 1]))
            else:
                order = recover_positions(adj, rows, cols)
            candidate = {i: (int(order[i]) // cols, int(order[i]) % cols) for i in range(n)}
            if len(set(candidate.values())) != n:
                cells = np.array([(r, c) for r in range(rows) for c in range(cols)])
                coarse = np.array([candidate[i] for i in range(n)])
                cost = np.square(coarse[:, None, :] - cells[None, :, :]).sum(axis=2)
                ii, jj = linear_sum_assignment(cost)
                candidate = {int(i): tuple(map(int, cells[j])) for i, j in zip(ii, jj)}
            expected = {
                (i, j)
                for i in range(n)
                for j in range(i + 1, n)
                if sum(abs(x - y) for x, y in zip(candidate[i], candidate[j])) == 1
            }
            fit = 2 * len(expected & observed) / max(len(expected) + len(observed), 1)
            key = (fit, rows)
            if best is None or key > best[0]:
                best = (key, candidate, [rows, cols])
        _, pos, shape = best
        method = "spectral_shape_selected_from_predicted_graph"
    assert len(set(pos.values())) == n
    return {
        "positions": {str(gids[i]): list(pos[i]) for i in range(n)},
        "shape": shape,
        "method": method,
    }


def attack_from_chains(ei, chains, spec, rename_seed=None):
    bqm = contract(ei, chains)
    if rename_seed is None:
        groups, roles = semantic_predict(bqm, spec)
    else:
        rng = np.random.default_rng(rename_seed)
        labels = 10007 + 17 * rng.permutation(len(chains))
        mapping = {i: int(v) for i, v in enumerate(labels)}
        renamed = bqm.relabel_variables(mapping, inplace=False)
        rg, rr = semantic_predict(renamed, spec)
        groups = {i: rg[v] for i, v in mapping.items()}
        roles = {i: rr[v] for i, v in mapping.items()} if rr else {}
    assert set(groups) == set(range(len(chains)))
    return canonical_groups(groups), roles, bqm
