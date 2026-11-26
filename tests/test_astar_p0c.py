"""
Aggregate helpers of scripts/astar_p0c.py (A* baseline plan Task 5; rule D034).

Run from project root:
    python -m unittest tests.test_astar_p0c -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.astar_p0c import (LABEL_CLAIM, LABEL_NO_CLAIM, a1_label, break_even_A3, exclusion_counts,  # noqa: E402
                               location_bootstrap_median, location_medians, pair_ratio,
                               weighted_median_sorted)


class PairRatio(unittest.TestCase):
    def test_ratio_value_and_validity(self):
        r, v = pair_ratio([100, 90, 6], [50, 30, 3])
        np.testing.assert_allclose(r, [2.0, 3.0, 2.0])
        self.assertTrue(v.all())

    def test_nan_inf_zero_negative_are_invalid_not_dropped(self):
        num = np.array([10.0, np.nan, 10.0, np.inf, 10.0, 0.0, -1.0, 10.0])
        den = np.array([5.0, 5.0, np.nan, 5.0, 0.0, 5.0, 5.0, np.inf])
        r, v = pair_ratio(num, den)
        self.assertEqual(r.shape, num.shape)                      # shape kept: nothing silently removed
        self.assertEqual(v.tolist(), [True] + [False] * 7)
        self.assertTrue(np.isnan(r[1:]).all())
        self.assertEqual(r[0], 2.0)


class LabelRule(unittest.TestCase):
    def test_boundary_six_of_seven_passes_five_fails(self):
        six = [2.5, 2.4, 2.3, 2.2, 2.1, 2.0, 1.2]                 # 6 at or above (exactly 2.0 counts)
        five = [2.5, 2.4, 2.3, 2.2, 2.1, 1.999999, 1.2]
        self.assertEqual(a1_label(2.05, six), (LABEL_CLAIM, 6))
        self.assertEqual(a1_label(2.05, five), (LABEL_NO_CLAIM, 5))
        self.assertEqual(a1_label(2.05, [2.0] * 7), (LABEL_CLAIM, 7))

    def test_pooled_median_is_also_required(self):
        self.assertEqual(a1_label(1.999, [3.0] * 7), (LABEL_NO_CLAIM, 7))
        self.assertEqual(a1_label(2.0, [3.0] * 7), (LABEL_CLAIM, 7))

    def test_nan_location_does_not_pass(self):
        lm = [3.0, 3.0, 3.0, 3.0, 3.0, np.nan, np.nan]
        self.assertEqual(a1_label(2.5, lm), (LABEL_NO_CLAIM, 5))
        self.assertEqual(a1_label(np.nan, [3.0] * 7), (LABEL_NO_CLAIM, 7))

    def test_needs_seven_locations(self):
        with self.assertRaises(ValueError):
            a1_label(3.0, [3.0] * 6)

    def test_current_peek_shape_is_no_claim(self):
        self.assertEqual(a1_label(1.66, [2.36, 1.8, 1.5, 1.4, 1.3, 1.29, 1.3])[0], LABEL_NO_CLAIM)


class Accounting(unittest.TestCase):
    def test_location_medians_ignore_nan_and_keep_empty_locations(self):
        v = np.array([1.0, 3.0, np.nan, 5.0, np.nan])
        loc = np.array([0, 0, 0, 1, 2])
        m = location_medians(v, loc, 4)
        self.assertEqual(m[0], 2.0)
        self.assertEqual(m[1], 5.0)
        self.assertTrue(np.isnan(m[2]) and np.isnan(m[3]))

    def test_exclusion_counts_per_location(self):
        full = [10, 10, np.nan, 10, 0, np.inf]
        k1 = [5, np.nan, 5, 0, 5, 5]
        loc = [0, 0, 0, 1, 1, 1]
        e = exclusion_counts(full, k1, loc, 2)
        self.assertEqual((e[0]["n_pairs"], e[0]["n_valid"], e[0]["n_excluded"]), (3, 1, 2))
        self.assertEqual((e[0]["n_k1_nan"], e[0]["n_full_nan"]), (1, 1))
        self.assertEqual((e[1]["n_pairs"], e[1]["n_valid"], e[1]["n_excluded"]), (3, 0, 3))
        self.assertEqual((e[1]["n_zero_or_neg"], e[1]["n_inf"]), (2, 1))
        for r in e:
            self.assertEqual(r["n_valid"] + r["n_excluded"], r["n_pairs"])


class Bootstrap(unittest.TestCase):
    def test_weighted_median_matches_repetition(self):
        sv = np.array([1.0, 2.0, 3.0, 4.0])
        w = np.array([[1, 1, 1, 1], [0, 0, 5, 1], [4, 0, 0, 1]], float)
        np.testing.assert_array_equal(weighted_median_sorted(sv, w), [2.0, 3.0, 1.0])

    def test_constant_values_give_degenerate_ci(self):
        v = np.full(70, 1.7)
        loc = np.repeat(np.arange(7), 10)
        b = location_bootstrap_median(v, loc, 7, n_boot=200)
        self.assertTrue(np.all(b == 1.7))

    def test_bootstrap_is_reproducible_and_brackets_the_pooled_median(self):
        rng = np.random.default_rng(1)
        v = rng.uniform(1, 3, 700)
        loc = np.repeat(np.arange(7), 100)
        a = location_bootstrap_median(v, loc, 7, n_boot=300)
        b = location_bootstrap_median(v, loc, 7, n_boot=300)
        np.testing.assert_array_equal(a, b)
        self.assertLess(np.percentile(a, 2.5), np.median(v))
        self.assertGreater(np.percentile(a, 97.5), np.median(v))


class BreakEven(unittest.TestCase):
    def test_formula_and_no_break_even(self):
        n, s = break_even_A3(t_build=0.24, t_coarse=0.0001, t_mask=0.0004, astar_full=60000, astar_k1=30000, tau=2e-7)
        self.assertAlmostEqual(s, 2e-7 * 30000 - 0.0005)
        self.assertAlmostEqual(n, 0.24 / s)
        n2, s2 = break_even_A3(0.24, 0.01, 0.01, 60000, 59000, tau=2e-7)
        self.assertLess(s2, 0)
        self.assertEqual(n2, float("inf"))


if __name__ == "__main__":
    unittest.main()
