"""
Exact A* expansion counts and instrumented A* (src/planning/astar_effort.py; A* baseline plan Task 2).

Run from project root:
    python -m unittest tests.test_astar_effort -v
"""

import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.planning.astar_effort import astar_count, effort, octile_h


def _random_cases(n: int = 20, size: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        cost = rng.uniform(0.1, 2.0, (size, size))
        s = (int(rng.integers(size)), int(rng.integers(size)))
        g = (int(rng.integers(size)), int(rng.integers(size)))
        if s == g:
            g = ((g[0] + 7) % size, (g[1] + 11) % size)
        yield cost, s, g


class TestAstarEffort(unittest.TestCase):
    def test_counts_bracket_real_astar(self):
        for cost, s, g in _random_cases():
            e = effort(cost, s, g)
            c, n, _ = astar_count(cost, s, g)
            self.assertAlmostEqual(e["C"], c, delta=1e-9 * c)
            self.assertLessEqual(e["astar_lo"], n)
            self.assertLessEqual(n, e["astar_hi"])

    def test_dijkstra_count_matches_engine(self):
        for cost, s, g in _random_cases(seed=1):
            e = effort(cost, s, g)
            _, n, _ = astar_count(cost, s, g, use_h=False)
            self.assertLessEqual(abs(e["dij"] - n), 2)

    def test_uniform_grid_astar_much_smaller(self):
        cost = np.ones((64, 64))
        e = effort(cost, (0, 0), (63, 63))
        self.assertLess(e["astar_hi"], 0.2 * e["dij"])
        h = octile_h(cost.shape, (63, 63), e["c_lo"])
        self.assertEqual(h.shape, cost.shape)
        self.assertAlmostEqual(h[0, 0], 63 * math.sqrt(2.0), delta=1e-9)
        self.assertEqual(h[63, 63], 0.0)

    def test_mask_excluded_and_unreachable(self):
        rng = np.random.default_rng(2)
        cost = rng.uniform(0.1, 2.0, (40, 40))
        mask = np.zeros((40, 40), bool)
        mask[5:30, 3:25] = True
        e = effort(cost, (6, 4), (28, 23), mask)
        self.assertTrue(math.isfinite(e["C"]))
        self.assertLessEqual(e["dij"], int(mask.sum()))
        self.assertLessEqual(e["astar_hi"], int(mask.sum()))
        c, n, _ = astar_count(cost, (6, 4), (28, 23), mask)
        self.assertAlmostEqual(e["C"], c, delta=1e-9 * c)
        self.assertLessEqual(e["astar_lo"], n)
        self.assertLessEqual(n, e["astar_hi"])
        # goal outside the mask -> unreachable, zero counts
        e2 = effort(cost, (6, 4), (35, 35), mask)
        self.assertTrue(math.isinf(e2["C"]))
        self.assertEqual((e2["dij"], e2["astar_lo"], e2["astar_hi"]), (0, 0, 0))
        c2, n2, _ = astar_count(cost, (6, 4), (35, 35), mask)
        self.assertTrue(math.isinf(c2))
        self.assertEqual(n2, 0)

    def test_astar_count_seconds_excludes_setup(self):
        # large grid, goal next to start: the search is a handful of pops, the setup (heuristic table,
        # tolist conversions, state arrays) is tens of ms; `seconds` must cover the search only
        cost = np.ones((400, 400))
        w0 = time.perf_counter()
        c, n, secs = astar_count(cost, (200, 200), (200, 201))
        wall = time.perf_counter() - w0
        self.assertAlmostEqual(c, 1.0, delta=1e-12)
        self.assertLess(n, 10)
        self.assertGreaterEqual(secs, 0.0)
        self.assertLess(secs, 0.25 * wall)
        # tiny grid: seconds still bounded by the wall time of the whole call
        w0 = time.perf_counter()
        _, _, secs3 = astar_count(np.ones((3, 3)), (0, 0), (2, 2))
        self.assertLessEqual(secs3, time.perf_counter() - w0)


if __name__ == "__main__":
    unittest.main()
