import unittest
import dimod
import numpy as np
from .qpu_metrics import evaluate_samples, validate_parameters


class UtilityTests(unittest.TestCase):
    def fixture(self):
        logical = dimod.BinaryQuadraticModel({0: 0.0, 1: 0.0}, {(0, 1): -1.0}, 4.0, dimod.SPIN)
        embedding = {0: [10, 11], 1: [20, 21, 22]}
        samples = np.array([[-1, -1, -1, -1, -1], [1, -1, 1, 1, -1], [1, 1, -1, -1, -1]])
        # Intentionally bogus physical energies: the scorer must ignore them.
        ss = dimod.SampleSet.from_samples(
            (samples, [10, 11, 20, 21, 22]),
            dimod.SPIN,
            energy=[-900.0, -800.0, -700.0],
            num_occurrences=[2, 3, 5],
        )
        return logical, embedding, ss

    def test_occurrence_weighted_breaks_and_original_energy(self):
        logical, embedding, ss = self.fixture()
        r = evaluate_samples(ss, embedding, logical)
        self.assertEqual(r["num_reads"], 10)
        self.assertAlmostEqual(r["mean_chain_break_fraction"], 0.3)
        self.assertAlmostEqual(r["any_chain_break_fraction"], 0.3)
        self.assertAlmostEqual(r["best_original_energy"], 3.0)
        self.assertAlmostEqual(r["mean_original_energy"], 4.0)
        self.assertAlmostEqual(r["optimal_read_fraction"], 0.5)
        self.assertAlmostEqual(r["mean_normalized_regret"], 0.5)
        self.assertAlmostEqual(r["intact_read_fraction"], 0.7)
        self.assertAlmostEqual(r["intact_mean_original_energy"], 31 / 7)

    def test_majority_ties_use_plus_one(self):
        logical, embedding, ss = self.fixture()
        r = evaluate_samples(ss, embedding, logical)
        self.assertEqual(r["decoded_variables"], [0, 1])
        self.assertEqual(r["decoded_samples"][1], [1, 1])

    def test_all_broken_has_no_silent_intact_subset(self):
        logical, embedding, ss = self.fixture()
        one = dimod.SampleSet.from_samples(
            ({10: 1, 11: -1, 20: 1, 21: 1, 22: -1}), dimod.SPIN, energy=0.0
        )
        r = evaluate_samples(one, embedding, logical)
        self.assertEqual(r["intact_read_fraction"], 0.0)
        self.assertIsNone(r["intact_mean_original_energy"])
        self.assertEqual(r["num_reads"], 1)

    def test_missing_chain_qubit_is_rejected(self):
        logical, embedding, _ = self.fixture()
        ss = dimod.SampleSet.from_samples({10: 1, 11: 1, 20: 1, 21: 1}, dimod.SPIN, energy=0.0)
        with self.assertRaises(ValueError):
            evaluate_samples(ss, embedding, logical)

    def test_device_read_and_anneal_ranges_are_checked(self):
        props = {"num_reads_range": [1, 10000], "annealing_time_range": [1.0, 2000.0]}
        validate_parameters(props, {"num_reads": 1000, "annealing_time": 20.0})
        with self.assertRaises(ValueError):
            validate_parameters(props, {"num_reads": 20000, "annealing_time": 20.0})
        with self.assertRaises(ValueError):
            validate_parameters(props, {"num_reads": 1000, "annealing_time": 0.1})


if __name__ == "__main__":
    unittest.main()
