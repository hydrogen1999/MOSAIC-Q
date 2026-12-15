import unittest
import numpy as np
from experiments.image_seg.grid_model import grid_seg_qubo
from experiments.strict_inference.core import decode_layout
from .image_decoder import structural_pixel_groups


class PixelRecoveryTests(unittest.TestCase):
    def test_pixels_and_shape_from_permuted_coefficients(self):
        b, dm, _ = grid_seg_qubo(3, 4, k=3, seed=8711)
        rng = np.random.default_rng(8711)
        mapping = {
            v: int(x)
            for v, x in zip(sorted(b.variables), 100 + 11 * rng.permutation(len(b.variables)))
        }
        shuffled = b.relabel_variables(mapping, inplace=False)
        groups = structural_pixel_groups(shuffled)
        for a in b.variables:
            for c in b.variables:
                self.assertEqual(groups[mapping[a]] == groups[mapping[c]], a // 3 == c // 3)
        layout = decode_layout(shuffled, groups)
        self.assertEqual(sorted(layout["shape"]), [3, 4])
        self.assertEqual(layout["method"], "exact_grid_distances")

    def test_chain_fragment_stays_with_its_pixel(self):
        b, _, _ = grid_seg_qubo(3, 4, k=3, seed=8712)
        b.add_variable(9001, 0.0)
        b.add_quadratic(0, 9001, -20.0)
        groups = structural_pixel_groups(b)
        self.assertEqual(groups[9001], groups[0])
        self.assertEqual(len(set(groups.values())), 12)
        self.assertEqual(set(groups), set(b.variables))


if __name__ == "__main__":
    unittest.main()
