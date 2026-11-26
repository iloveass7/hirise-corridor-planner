"""
Histogram AUROC / PR-AUC accumulators and the path-band mask (D036, Task 6).

Run from project root:
    python -m unittest tests.test_map_metrics -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.map_metrics import N_BINS, HistAUROC, path_band_mask


def _random(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < 0.3
    scores = np.clip(0.35 * labels + rng.normal(0.4, 0.2, n), 0, 1)
    return scores, labels


class TestHistAUROC(unittest.TestCase):
    def test_hist_auroc_matches_sklearn(self):
        s, y = _random()
        h = HistAUROC()
        h.add(0, s, y)
        self.assertLess(abs(h.auroc(0) - roc_auc_score(y, s)), 1e-3)

    def test_prauc_matches_sklearn(self):
        s, y = _random(seed=1)
        h = HistAUROC()
        h.add(3, s, y)
        self.assertLess(abs(h.prauc(3) - average_precision_score(y, s)), 1e-3)

    def test_perfect_and_constant(self):
        y = np.array([0, 0, 0, 1, 1, 1], bool)
        h = HistAUROC()
        h.add(0, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]), y)
        h.add(1, np.full(6, 0.4), y)
        self.assertEqual(h.auroc(0), 1.0)
        self.assertEqual(h.auroc(1), 0.5)

    def test_ties_count_half(self):
        h = HistAUROC()
        h.add(0, np.array([0.5, 0.5]), np.array([True, False]))
        self.assertEqual(h.auroc(0), 0.5)

    def test_clipping_out_of_range(self):
        h = HistAUROC()
        h.add(0, np.array([-3.0, 7.0]), np.array([False, True]))
        self.assertEqual(h.auroc(0), 1.0)

    def test_single_class_group_is_nan(self):
        h = HistAUROC()
        h.add(0, np.array([0.2, 0.9]), np.array([True, True]))
        h.add(1, np.array([0.2, 0.9]), np.array([False, False]))
        for g in (0, 1):
            self.assertTrue(np.isnan(h.auroc(g)))
            self.assertTrue(np.isnan(h.prauc(g)))
        self.assertTrue(np.isnan(h.auroc(99)))      # never-added group

    def test_add_rejects_non_finite_scores(self):
        h = HistAUROC()
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                h.add(0, np.array([0.2, bad]), np.array([True, False]))
        self.assertEqual(h.groups(), [])            # nothing was accumulated

    def test_add_rejects_length_mismatch(self):
        h = HistAUROC()
        with self.assertRaises(ValueError):
            h.add(0, np.array([0.2, 0.4, 0.6]), np.array([True, False]))
        self.assertEqual(h.groups(), [])

    def test_merge_equals_joint(self):
        s, y = _random(seed=2)
        a, b, joint = HistAUROC(), HistAUROC(), HistAUROC()
        a.add(0, s[:2500], y[:2500])
        b.add(0, s[2500:], y[2500:])
        b.add(1, s[:100], y[:100])
        a.merge(b)
        joint.add(0, s, y)
        joint.add(1, s[:100], y[:100])
        self.assertEqual(a.auroc(0), joint.auroc(0))
        self.assertEqual(a.auroc(1), joint.auroc(1))
        self.assertEqual(a.prauc(0), joint.prauc(0))

    def test_array_round_trip(self):
        s, y = _random(n=500, seed=3)
        h = HistAUROC()
        h.add(5, s, y)
        h.add(2, s[:50], y[:50])
        groups, pos, neg = h.to_arrays()
        self.assertEqual(pos.shape, (2, N_BINS))
        self.assertEqual(neg.shape, (2, N_BINS))
        self.assertEqual(list(groups), [2, 5])
        h2 = HistAUROC.from_arrays(groups, pos, neg)
        for g in (2, 5):
            self.assertEqual(h2.auroc(g), h.auroc(g))
            self.assertEqual(h2.prauc(g), h.prauc(g))
        empty = HistAUROC().to_arrays()
        self.assertEqual(empty[1].shape, (0, N_BINS))


class TestPathBandMask(unittest.TestCase):
    def test_band_mask_width(self):
        path = [(25, c) for c in range(50)]
        m = path_band_mask([path], (50, 50), d=3)
        self.assertEqual(m.dtype, bool)
        self.assertEqual(sorted(set(np.nonzero(m)[0])), list(range(22, 29)))
        self.assertTrue(m[22:29].all() and not m[:22].any() and not m[29:].any())

    def test_band_mask_is_euclidean(self):
        m = path_band_mask([[(20, 20)]], (41, 41), d=3)
        yy, xx = np.mgrid[:41, :41]
        np.testing.assert_array_equal(m, (yy - 20) ** 2 + (xx - 20) ** 2 <= 9)

    def test_union_of_paths(self):
        m = path_band_mask([[(5, 5)], [(30, 30)]], (40, 40), d=2)
        self.assertTrue(m[5, 5] and m[30, 30] and m[5, 7] and not m[5, 8])
        self.assertFalse(m[18, 18])

    def test_empty_paths_all_false(self):
        m = path_band_mask([], (10, 12), d=8)
        self.assertEqual(m.shape, (10, 12))
        self.assertFalse(m.any())

    def test_edge_touching_and_out_of_image_points(self):
        m = path_band_mask([[(0, 0), (0, 9), (9, 9)]], (10, 10), d=2)
        self.assertTrue(m[0, 0] and m[9, 9])
        m2 = path_band_mask([[(5, 5), (5, 14)]], (10, 10), d=1)   # runs off the image
        self.assertEqual(m2.shape, (10, 10))
        self.assertTrue(m2[5, 9] and not m2[2, 5])


if __name__ == "__main__":
    unittest.main()
