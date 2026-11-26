"""Compiled A* / Dijkstra (D050) against the exact MCP bracket and the pure-Python engine."""
import math
import unittest

import numpy as np

from src.planning.astar_c import csearch
from src.planning.astar_effort import astar_count, effort
from src.planning.corridor import mcp_search


def grids():
    rng = np.random.default_rng(0)
    for shape in ((40, 40), (37, 61)):
        yield rng.random(shape) + 0.05                                   # rough
        yield np.exp(3 * rng.random(shape)) * (0.25 + 0.6 * rng.random(shape)) / 724.0   # planner scale
        yield np.full(shape, 0.3)                                        # constant (many ties)


class TestCSearch(unittest.TestCase):
    def test_cost_and_bracket_full(self):
        for c in grids():
            H, W = c.shape
            for s, g in (((0, 0), (H - 1, W - 1)), ((5, W - 3), (H - 4, 2))):
                e = effort(c, s, g)
                a, d = csearch(c, s, g), csearch(c, s, g, use_h=False)
                for r in (a, d):
                    self.assertAlmostEqual(r.cost / e["C"], 1.0, places=9)
                self.assertTrue(e["astar_lo"] <= a.expansions <= e["astar_hi"])
                self.assertLessEqual(d.expansions, e["dij"])
                self.assertLessEqual(a.expansions, d.expansions)
                self.assertAlmostEqual(astar_count(c, s, g)[0] / a.cost, 1.0, places=9)

    def test_mask_matches_masked_mcp(self):
        rng = np.random.default_rng(1)
        c = rng.random((50, 60)) + 0.1
        m = np.zeros((50, 60), bool)
        m[10:20, 5:55] = True
        m[15:45, 40:55] = True
        s, g = (12, 6), (44, 50)
        r, e, a = mcp_search(c, s, g, m), effort(c, s, g, m), csearch(c, s, g, m)
        self.assertAlmostEqual(r.cost / a.cost, 1.0, places=9)
        self.assertTrue(e["astar_lo"] <= a.expansions <= e["astar_hi"])
        self.assertGreaterEqual(a.cost, csearch(c, s, g).cost - 1e-12)

    def test_unreachable_and_outside_mask(self):
        c = np.ones((20, 20))
        c[:, 10] = np.inf
        self.assertEqual(csearch(c, (5, 5), (5, 15)).cost, math.inf)
        self.assertEqual(csearch(np.ones((20, 20)), (0, 0), (9, 9), np.zeros((20, 20), bool)).cost, math.inf)

    def test_start_is_goal(self):
        r = csearch(np.ones((9, 9)), (4, 4), (4, 4))
        self.assertEqual((r.cost, r.expansions), (0.0, 1))


if __name__ == "__main__":
    unittest.main()
