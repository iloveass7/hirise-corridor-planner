"""
Pixel-grid oracle planner and path scoring (fix plan 2.1, 2.2).

Run from project root:
    python -m unittest tests.test_grid_astar -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.path_scoring import (
    path_cost,
    pixel_cost_grid,
    rasterize_polyline,
    score_path,
)
from src.planning.grid_astar import grid_astar, grid_mcp

SQ2 = math.sqrt(2.0)


def _csgraph_cost(cost, s, g):
    """Reference: Dijkstra on the explicit 8-connected graph, step = l*(c_p+c_q)/2."""
    H, W = cost.shape
    rows, cols, w = [], [], []
    for r in range(H):
        for c in range(W):
            if not np.isfinite(cost[r, c]):
                continue
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and np.isfinite(cost[rr, cc]):
                        rows.append(r * W + c)
                        cols.append(rr * W + cc)
                        w.append((SQ2 if dr and dc else 1.0) * 0.5 * (cost[r, c] + cost[rr, cc]))
    A = coo_matrix((w, (rows, cols)), shape=(H * W, H * W)).tocsr()
    return float(dijkstra(A, indices=s[0] * W + s[1])[g[0] * W + g[1]])


def _random_cost(seed, H=18, W=22, p_wall=0.15):
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.1, 5.0, (H, W))
    c[rng.uniform(size=(H, W)) < p_wall] = np.inf
    c[0, 0] = c[-1, -1] = 1.0
    return c


class TestGridPlanners(unittest.TestCase):
    def test_uniform_diagonal(self):
        cost = np.ones((3, 3))
        for f in (grid_astar, grid_mcp):
            (rr, cc), total = f(cost, (0, 0), (2, 2))
            self.assertAlmostEqual(total, 2 * SQ2, places=9)
            self.assertEqual(len(rr), 3)

    def test_random_grids_match_csgraph_dijkstra(self):
        for seed in range(15):
            cost = _random_cost(seed)
            s, g = (0, 0), (cost.shape[0] - 1, cost.shape[1] - 1)
            ref = _csgraph_cost(cost, s, g)
            for f in (grid_astar, grid_mcp):
                path, total = f(cost, s, g)
                if not np.isfinite(ref):
                    self.assertIsNone(path)
                    continue
                self.assertAlmostEqual(total, ref, places=9, msg=f"{f.__name__} seed {seed}")
                rr, cc = path
                self.assertEqual((rr[0], cc[0]), s)
                self.assertEqual((rr[-1], cc[-1]), g)
                steps = np.maximum(np.abs(np.diff(rr)), np.abs(np.diff(cc)))
                self.assertTrue(np.all(steps == 1))
                self.assertAlmostEqual(path_cost(cost, rr, cc), total, places=9)

    def test_wall_with_gap(self):
        cost = np.ones((7, 7))
        cost[3, :] = np.inf
        cost[3, 6] = 1.0                     # only gap at the right edge
        for f in (grid_astar, grid_mcp):
            (rr, cc), _ = f(cost, (0, 0), (6, 0))
            self.assertIn((3, 6), list(zip(rr.tolist(), cc.tolist())))

    def test_unreachable(self):
        cost = np.ones((5, 5))
        cost[2, :] = np.inf
        for f in (grid_astar, grid_mcp):
            path, total = f(cost, (0, 0), (4, 4))
            self.assertIsNone(path)
            self.assertTrue(math.isinf(total))


class TestPathScoring(unittest.TestCase):
    def setUp(self):
        self.risk = np.zeros((64, 64), dtype=np.float32)
        self.risk[:, 30:34] = 1.0                       # hazard band
        self.hazard = (self.risk >= 1.0).astype(np.uint8)
        self.valid = np.ones((64, 64), dtype=bool)
        self.params = {"risk_weight": 0.6, "dist_weight": 0.25, "risk_exp_scale": 3.0}

    def test_cost_grid_formula(self):
        v = self.valid.copy()
        v[0, 0] = False
        c = pixel_cost_grid(self.risk, v, self.params, tile_diag_px=100.0)
        self.assertAlmostEqual(c[1, 1], 0.25 / 100.0)                              # r = 0
        self.assertAlmostEqual(c[1, 31], math.exp(3.0) * (0.25 + 0.6) / 100.0)    # r = 1
        self.assertAlmostEqual(c[0, 0], c[1, 31])                                  # invalid = worst

    def test_straight_score(self):
        c = pixel_cost_grid(self.risk, self.valid, self.params, tile_diag_px=100.0)
        s = score_path([(10, 0), (10, 63)], c, self.hazard, self.valid, pixel_size_m=2.0)
        self.assertEqual(s["hazard_px"], 4)
        self.assertAlmostEqual(s["length_px"], 63.0)
        self.assertAlmostEqual(s["hazard_len_m"], 4 * 2.0)   # 3 inner steps + 2 half steps, 1 px each
        self.assertEqual(s["success"], 0.0)

    def test_oracle_is_lower_bound_for_any_rasterised_path(self):
        rng = np.random.default_rng(0)
        risk = rng.uniform(0, 1, (40, 40)).astype(np.float32)
        c = pixel_cost_grid(risk, np.ones_like(risk, bool), self.params, tile_diag_px=56.6)
        _, opt = grid_mcp(c, (0, 0), (39, 39))
        for _ in range(20):
            mids = [tuple(rng.integers(0, 40, 2)) for _ in range(3)]
            rr, cc = rasterize_polyline([(0, 0), *mids, (39, 39)])
            self.assertGreaterEqual(path_cost(c, rr, cc), opt - 1e-12)


if __name__ == "__main__":
    unittest.main()
