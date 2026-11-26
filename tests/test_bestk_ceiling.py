"""Tests for scripts/bestk_ceiling.py (D031/D032). Run: python -m unittest tests.test_bestk_ceiling"""
import math
import unittest

import numpy as np

from scripts.bestk_ceiling import best_of, candidate_keys, decide, success_or_fail


class TestBestK(unittest.TestCase):
    def test_candidate_keys_cover_21_variants_per_planner(self):
        k1 = candidate_keys(("k1",))
        self.assertEqual(len(k1), 21)
        for k in ("base|1|k1", "ucb_mc|8|k1", "scale|1.5|k1"):
            self.assertIn(k, k1)
        self.assertEqual(len(candidate_keys(("k1", "px"))), 42)

    def test_not_found_counts_as_failure(self):
        row = {"a|success": "nan", "a|found": "0.0", "b|success": "1.0", "b|found": "1.0",
               "c|success": "", "c|found": "1.0"}
        self.assertEqual(success_or_fail(row, "a"), 0.0)
        self.assertEqual(success_or_fail(row, "b"), 1.0)
        self.assertEqual(success_or_fail(row, "c"), 0.0)

    def test_best_of_takes_max_over_candidates(self):
        rows = [{"a|success": "0.0", "a|found": "1.0", "b|success": "1.0", "b|found": "1.0"},
                {"a|success": "0.0", "a|found": "1.0", "b|success": "nan", "b|found": "0.0"}]
        self.assertEqual(best_of(rows, ["a", "b"]).tolist(), [1.0, 0.0])
        self.assertEqual(best_of(rows, ["a"]).tolist(), [0.0, 0.0])

    def test_best_of_is_never_below_any_single_candidate(self):
        rng = np.random.default_rng(0)
        rows = [{"x|success": str(float(rng.integers(0, 2))), "x|found": "1.0",
                 "y|success": str(float(rng.integers(0, 2))), "y|found": "1.0"} for _ in range(50)]
        best = best_of(rows, ["x", "y"])
        for k in ("x", "y"):
            self.assertTrue(np.all(best >= best_of(rows, [k])))
        self.assertFalse(any(math.isnan(v) for v in best))

    def test_px_columns_ignored_in_primary(self):
        row = {"base|1|px|success": "1.0", "base|1|px|found": "1.0", "base|1|k1|success": "0.0",
               "base|1|k1|found": "1.0"}
        for k in candidate_keys(("k1",)):
            row.setdefault(f"{k}|success", "0.0")
            row.setdefault(f"{k}|found", "1.0")
        self.assertEqual(best_of([row], candidate_keys(("k1",)))[0], 0.0)

    def test_primary_candidates_are_21_k1(self):
        k1 = candidate_keys(("k1",))
        self.assertEqual(len(k1), 21)
        self.assertTrue(all(k.endswith("|k1") for k in k1))
        self.assertIn("base|1|k1", k1)

    def test_decide_boundaries(self):
        self.assertEqual(decide(0.031, 0.001), "continue_step1")
        self.assertEqual(decide(0.031, -0.001), "stop_design_b")
        self.assertEqual(decide(0.029, 0.01), "stop_design_b")
        self.assertEqual(decide(0.03, 0.0), "stop_design_b")
        self.assertEqual(decide(0.03, 1e-9), "continue_step1")


if __name__ == "__main__":
    unittest.main()
