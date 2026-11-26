"""
Touching (region-adjacency) edges and portals (src/graph/touching.py; Way 2 B1, R7, D021).

Run from project root:
    python -m unittest tests.test_touching -v
"""

import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph.touching import portals, to_edge_index, touching_edges


class TestTouchingEdges(unittest.TestCase):
    def test_known_adjacency_and_boundary_length(self):
        pm = np.array([[0, 0, 1], [0, 2, 1], [3, 3, 1]], np.int16)
        pairs, blen = touching_edges(pm, 4)
        got = {tuple(p): int(c) for p, c in zip(pairs, blen)}
        self.assertEqual(got, {(0, 1): 1, (0, 2): 2, (0, 3): 1, (1, 2): 1, (1, 3): 1, (2, 3): 1})
        self.assertEqual(pairs.dtype, np.int64)

    def test_8_connectivity_adds_diagonal_only_pairs(self):
        pm = np.array([[0, 1], [2, 0]])
        p4 = {tuple(p) for p in touching_edges(pm, 4)[0]}
        p8 = {tuple(p) for p in touching_edges(pm, 8)[0]}
        self.assertEqual(p4, {(0, 1), (0, 2)})
        self.assertEqual(p8, {(0, 1), (0, 2), (1, 2)})

    def test_single_label_has_no_edges(self):
        pairs, blen = touching_edges(np.zeros((5, 5), np.int64), 4)
        self.assertEqual(pairs.shape, (0, 2))
        self.assertEqual(blen.size, 0)

    def test_full_labelling_of_grid_is_connected(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            pm = rng.integers(0, 50, size=(20, 20))
            labels = np.unique(pm)
            ei = to_edge_index(touching_edges(pm, 4)[0])
            adj = {int(l): set() for l in labels}
            for a, b in ei.T:
                adj[int(a)].add(int(b))
            seen, q = {int(labels[0])}, deque([int(labels[0])])
            while q:
                for v in adj[q.popleft()]:
                    if v not in seen:
                        seen.add(v); q.append(v)
            self.assertEqual(seen, set(int(l) for l in labels))

    def test_edge_index_has_both_directions(self):
        ei = to_edge_index(np.array([[0, 3], [1, 2]]))
        self.assertEqual({tuple(e) for e in ei.T}, {(0, 3), (3, 0), (1, 2), (2, 1)})


class TestPortals(unittest.TestCase):
    def test_portal_is_central_boundary_pair_with_tie_rule(self):
        pm = np.zeros((4, 4), np.int64)
        pm[:, 2:] = 1
        pr = portals(pm, np.array([[0, 1]]))
        # boundary pairs (r,1)-(r,2), r = 0..3; mean row 1.5 → rows 1 and 2 tie → lowest flat index
        self.assertEqual(pr[0].tolist(), [[1, 1], [1, 2]])

    def test_portal_pixels_lie_in_their_labels_and_are_adjacent(self):
        rng = np.random.default_rng(1)
        pm = np.repeat(np.repeat(rng.integers(0, 6, size=(6, 6)), 4, 0), 4, 1)
        pairs, _ = touching_edges(pm, 4)
        pr = portals(pm, pairs)
        for (i, j), ((ri, ci), (rj, cj)) in zip(pairs, pr):
            self.assertEqual(pm[ri, ci], i)
            self.assertEqual(pm[rj, cj], j)
            self.assertEqual(abs(ri - rj) + abs(ci - cj), 1)

    def test_non_touching_pair_raises(self):
        pm = np.array([[0, 1, 2]])
        with self.assertRaises(ValueError):
            portals(pm, np.array([[0, 2]]))


if __name__ == "__main__":
    unittest.main()
