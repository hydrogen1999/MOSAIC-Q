"""Scientific checks for coverage, relabeling, spatial decoding, and scoring."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import unittest
import dimod
import networkx as nx
import numpy as np
import torch
from mosaic_q.embedding.embed import EmbeddedIsing
from .core import canonical_groups, contract, decode_layout, exact_grid, features, load_semantic
from .score import metrics


class Invariants(unittest.TestCase):
    def test_zero_bias_singletons_are_retained(self):
        ei = EmbeddedIsing(
            h={3: 0.0, 8: 0.0, 9: 1.0}, J={(8, 9): 0.2}, hardware="advantage_system4", m=16
        )
        b = contract(ei, [frozenset([3]), frozenset([8]), frozenset([9])])
        self.assertEqual(set(b.variables), {0, 1, 2})

    def test_corrected_features_commute_with_renaming(self):
        b = dimod.BinaryQuadraticModel(
            {0: 0.2, 1: -0.6, 2: 0.7, 3: 1.4, 4: 0.9},
            {(0, 1): 0.7, (1, 2): 0.2, (0, 2): 0.4, (2, 3): 1.3, (3, 4): 0.8},
            0,
            dimod.SPIN,
        )
        mp = {0: 44, 1: 19, 2: 5, 3: 28, 4: 3}
        renamed = b.relabel_variables(mp, inplace=False)
        for app in ["portfolio", "imageseg"]:
            model, width, _, _, _ = load_semantic(app, "frozen", ".")
            vs, ba = features(b, width, True)
            wr, bb = features(renamed, width, True)
            self.assertFalse({"entity", "slack", "pv", "embedding", "decode_map"} & set(ba))
            with torch.no_grad():
                a = model.forward_all(ba)[0] if hasattr(model, "forward_all") else model(ba)[0]
                z = model.forward_all(bb)[0] if hasattr(model, "forward_all") else model(bb)[0]
            aligned = torch.stack([z[wr.index(mp[v])] for v in vs])
            self.assertLess((a - aligned).abs().max().item(), 1e-5)

    def test_layout_uses_no_true_indices_or_shape(self):
        rng = np.random.default_rng(27)
        for R, C in [(3, 3), (3, 4), (4, 5), (5, 6), (6, 7)]:
            original = nx.convert_node_labels_to_integers(nx.grid_2d_graph(R, C))
            labels = rng.permutation(len(original))
            graph = nx.relabel_nodes(original, {i: int(labels[i]) for i in original})
            result = exact_grid(graph)
            self.assertIsNotNone(result)
            pos, shape, _ = result
            self.assertEqual(sorted(shape), sorted([R, C]))
            self.assertEqual(len(set(pos.values())), R * C)
            for a, b in graph.edges:
                self.assertEqual(sum(abs(x - y) for x, y in zip(pos[a], pos[b])), 1)

    def test_noisy_layout_remains_bijective(self):
        graph = nx.gnp_random_graph(30, 0.15, seed=17)
        b = dimod.BinaryQuadraticModel(
            {i: 0.0 for i in graph}, {e: -1.0 for e in graph.edges}, 0, dimod.SPIN
        )
        layout = decode_layout(b, {i: i for i in graph})
        self.assertEqual(len({tuple(v) for v in layout["positions"].values()}), 30)

    def test_scoring_penalizes_missing_outputs(self):
        truth = {
            "family": "portfolio",
            "embedding": {"0": [10, 11], "1": [12], "2": [20]},
            "semantics": {"0": {"entity": 0}, "1": {"entity": 0}, "2": {"entity": 1}},
        }
        pred = {"chains": [[10, 11], [12], [20]], "groups": {0: 7, 1: 7, 2: 8}, "roles": {}}
        perfect = metrics(pred, truth)
        self.assertAlmostEqual(perfect["grouping_ami_all_physical"], 1.0)
        self.assertAlmostEqual(perfect["exact_entity_recall"], 1.0)
        dropped = metrics(dict(pred, groups={0: 7, 2: 8}), truth)
        self.assertEqual(dropped["physical_output_coverage"], 0.75)
        self.assertIsNone(dropped["grouping_ami_all_physical"])
        self.assertLess(dropped["exact_entity_recall"], 1.0)

    def test_cluster_names_do_not_change_layout_input(self):
        a = {0: 7, 1: 7, 2: 2, 3: 9, 4: 2}
        b = {v: {7: 31, 2: 87, 9: 0}[g] for v, g in a.items()}
        self.assertEqual(canonical_groups(a), canonical_groups(b))

    def test_tied_logical_votes_ignore_cluster_names(self):
        truth = {
            "family": "portfolio",
            "embedding": {"0": [10, 11], "1": [20, 21]},
            "semantics": {"0": {"entity": 0}, "1": {"entity": 1}},
        }
        pred = {"chains": [[10], [11], [20], [21]], "groups": {0: 7, 1: 8, 2: 8, 3: 8}, "roles": {}}
        renamed = dict(pred, groups={i: {7: 99, 8: 1}[g] for i, g in pred["groups"].items()})
        a, b = metrics(pred, truth), metrics(renamed, truth)
        self.assertEqual(a["grouping_ami_logical_majority"], b["grouping_ami_logical_majority"])
        self.assertEqual(
            a["logical_entity_assignment_accuracy"], b["logical_entity_assignment_accuracy"]
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
