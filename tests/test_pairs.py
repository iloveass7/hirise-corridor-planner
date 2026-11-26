"""
Start–goal pair sampling and line rasterisation (fix plan 1.5, 2.2).

Run from project root:
    python -m unittest tests.test_pairs -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.pairs import sample_pairs
from src.evaluation.path_scoring import rasterize_polyline


class TestRasterize(unittest.TestCase):
    def test_horizontal_segment_is_contiguous_and_inclusive(self):
        r, c = rasterize_polyline([(5, 2), (5, 9)])
        self.assertEqual(list(c), list(range(2, 10)))
        self.assertTrue(np.all(r == 5))

    def test_polyline_has_no_duplicate_joints_and_is_8_connected(self):
        pts = [(0, 0), (10, 10), (10, 30), (40, 5)]
        r, c = rasterize_polyline(pts)
        steps = np.maximum(np.abs(np.diff(r)), np.abs(np.diff(c)))
        self.assertTrue(np.all(steps == 1))                  # 8-connected, no repeats
        self.assertEqual((r[0], c[0]), (0, 0))
        self.assertEqual((r[-1], c[-1]), (40, 5))

    def test_single_point(self):
        r, c = rasterize_polyline([(3, 4)])
        self.assertEqual((list(r), list(c)), ([3], [4]))


class TestSamplePairs(unittest.TestCase):
    def setUp(self):
        H = W = 128
        self.valid = np.ones((H, W), dtype=bool)
        self.valid[:, :10] = False
        self.hazard = np.zeros((H, W), dtype=np.uint8)
        self.hazard[60:68, 20:110] = 1                        # horizontal hazard band

    def test_endpoints_valid_safe_and_far_apart(self):
        pairs = sample_pairs(self.valid, self.hazard, np.random.default_rng(0), n=20, min_dist=50)
        self.assertEqual(len(pairs), 20)
        for p in pairs:
            for r, c in ((p["start_r"], p["start_c"]), (p["goal_r"], p["goal_c"])):
                self.assertTrue(self.valid[r, c])
                self.assertEqual(self.hazard[r, c], 0)
            self.assertGreaterEqual(p["dist_px"], 50)

    def test_difficulty_matches_straight_line(self):
        pairs = sample_pairs(self.valid, self.hazard, np.random.default_rng(1), n=40, min_dist=50)
        for p in pairs:
            r, c = rasterize_polyline([(p["start_r"], p["start_c"]), (p["goal_r"], p["goal_c"])])
            n_haz = int(self.hazard[r, c].sum())
            self.assertEqual(p["straight_hazard_px"], n_haz)
            self.assertEqual(p["difficulty"], "easy" if n_haz == 0 else "hard")
        self.assertEqual({p["difficulty"] for p in pairs}, {"easy", "hard"})

    def test_deterministic_for_seed(self):
        a = sample_pairs(self.valid, self.hazard, np.random.default_rng(0), n=5, min_dist=50)
        b = sample_pairs(self.valid, self.hazard, np.random.default_rng(0), n=5, min_dist=50)
        self.assertEqual(a, b)

    def test_reject_callback(self):
        # e.g. reject pairs whose endpoints share a superpixel
        pairs = sample_pairs(self.valid, self.hazard, np.random.default_rng(0), n=5, min_dist=50,
                             reject=lambda s, g: s[1] < 64)
        self.assertTrue(all(p["start_c"] >= 64 for p in pairs))

    def test_impossible_returns_fewer(self):
        pairs = sample_pairs(self.valid, self.hazard, np.random.default_rng(0), n=5, min_dist=10_000,
                             max_tries=200)
        self.assertEqual(pairs, [])


if __name__ == "__main__":
    unittest.main()
