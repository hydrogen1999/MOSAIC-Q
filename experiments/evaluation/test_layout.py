import unittest
import networkx as nx
import numpy as np
from .layout import robust_grid_layout


class LayoutTests(unittest.TestCase):
    def check(self, rows, cols, damage):
        g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(rows, cols))
        if damage:
            g.remove_node(cols + 2)
            g.add_edge(2 * cols + 3, 9999)
        rng = np.random.default_rng(27)
        labels = rng.permutation(len(g)) * 13 + 77
        rename = {v: int(label) for v, label in zip(sorted(g), labels)}
        graph = nx.relabel_nodes(g, rename)
        out = robust_grid_layout(graph)
        self.assertEqual(sorted(out["shape"]), sorted([rows, cols]))
        positions = {
            v: out["positions"].get(str(rename[v])) for v in range(rows * cols) if v in rename
        }
        best = 0
        for swap in [False, True]:
            h, w = out["shape"][::-1] if swap else out["shape"]
            if (h, w) != (rows, cols):
                continue
            for fr in [False, True]:
                for fc in [False, True]:
                    count = 0
                    for v, p in positions.items():
                        if p is None:
                            continue
                        r, c = p[::-1] if swap else p
                        if fr:
                            r = h - 1 - r
                        if fc:
                            c = w - 1 - c
                        count += (r, c) == (v // cols, v % cols)
                    best = max(best, count)
        self.assertGreaterEqual(best / (rows * cols), 0.9)

    def test_exact_square_without_indices(self):
        self.check(6, 6, False)

    def test_exact_rectangle_without_dimensions(self):
        self.check(6, 8, False)

    def test_missing_pixel_and_spurious_group(self):
        self.check(6, 8, True)


if __name__ == "__main__":
    unittest.main()
