import unittest
import dimod
import networkx as nx
from .common import compile_on_graph, validate_embedding, serialize_bqm, deserialize_bqm


class CompilationTests(unittest.TestCase):
    def test_isolated_variable_is_not_lost(self):
        b = dimod.BinaryQuadraticModel(
            {7: 0.0, 11: 1.0, 15: -0.5}, {(11, 15): 0.7}, 2.0, dimod.SPIN
        )
        target = nx.path_graph(8)
        ei, gt = compile_on_graph(
            b, target, seed=14, config={"timeout": 2, "tries": 2}, hardware="fixture", m=0
        )
        self.assertEqual(set(gt.embedding), {7, 11, 15})
        validate_embedding(b, target, gt.embedding)
        self.assertTrue(set(gt.embedding[7]).issubset(ei.qubits()))

    def test_invalid_embedding_is_rejected(self):
        b = dimod.BinaryQuadraticModel({0: 0.0, 1: 0.0}, {(0, 1): 1.0}, 0.0, dimod.SPIN)
        with self.assertRaises(ValueError):
            validate_embedding(b, nx.path_graph(5), {0: [0, 2], 1: [3]})
        with self.assertRaises(ValueError):
            validate_embedding(b, nx.path_graph(5), {0: [0], 1: [4]})

    def test_serialization_preserves_original_objective_offset(self):
        b = dimod.BinaryQuadraticModel({2: -0.25, 9: 0.5}, {(2, 9): -1.3}, 7.2, dimod.SPIN)
        restored = deserialize_bqm(serialize_bqm(b))
        for s in [{2: -1, 9: -1}, {2: -1, 9: 1}, {2: 1, 9: -1}, {2: 1, 9: 1}]:
            self.assertAlmostEqual(b.energy(s), restored.energy(s))


if __name__ == "__main__":
    unittest.main()
