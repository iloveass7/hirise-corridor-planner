"""
Theta* on a pixel cost grid (src/planning/theta_star.py; Way 2 W0 (vi), D021).

Run from project root:
    python -m unittest tests.test_theta_star -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.path_scoring import path_cost, rasterize_polyline
from src.planning.grid_astar import grid_mcp
from src.planning.theta_star import segment_cost, theta_star


class TestThetaStar(unittest.TestCase):
    def test_uniform_grid_ties_with_oracle(self):
        cost = np.ones((40, 40))
        poly, c = theta_star(cost, (2, 3), (30, 17))
        self.assertEqual((poly[0], poly[-1]), ((2, 3), (30, 17)))
        self.assertAlmostEqual(c, segment_cost(cost, 2, 3, 30, 17), places=9)
        _, c_grid = grid_mcp(cost, (2, 3), (30, 17))
        self.assertAlmostEqual(c, c_grid, places=9)       # Bresenham chain cost = octile

    def test_returned_cost_equals_scorer_cost_of_polyline(self):
        rng = np.random.default_rng(0)
        cost = np.exp(3 * rng.random((48, 48))) * 0.1
        cost[10:38, 20:23] = 50.0                         # expensive wall
        poly, c = theta_star(cost, (24, 5), (24, 44))
        rr, cc = rasterize_polyline(poly)
        self.assertAlmostEqual(c, path_cost(cost, rr, cc), places=9)

    def test_oracle_is_a_lower_bound(self):
        rng = np.random.default_rng(1)
        base = rng.random((8, 8))
        cost = np.kron(base, np.ones((6, 6))) + 0.2       # piecewise-constant blocks
        for s, g in [((1, 1), (46, 40)), ((40, 2), (3, 45))]:
            _, c_t = theta_star(cost, s, g)
            _, c_o = grid_mcp(cost, s, g)
            self.assertGreaterEqual(c_t, c_o * (1 - 1e-9))
            self.assertLessEqual(c_t, c_o * 1.10)          # close to it on smooth costs

    def test_start_equals_goal(self):
        poly, c = theta_star(np.ones((5, 5)), (2, 2), (2, 2))
        self.assertEqual(poly, [(2, 2)])
        self.assertEqual(c, 0.0)

    def test_rejects_infinite_cells(self):
        cost = np.ones((5, 5)); cost[2, 2] = math.inf
        with self.assertRaises(ValueError):
            theta_star(cost, (0, 0), (4, 4))


if __name__ == "__main__":
    unittest.main()
