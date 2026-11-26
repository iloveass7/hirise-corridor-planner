"""
Uncertainty / calibration evaluation helpers (fix plan 4.2–4.4).

Run from project root:
    python -m unittest tests.test_uncertainty_eval -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.uncertainty.uncertainty_eval import (
    ece_equal_count,
    ensemble_mean_std,
    fit_temperature,
    loo_location_temperature,
    threshold_for_recall,
    sparsification,
    uncertainty_auroc,
)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class TestECE(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.p = rng.uniform(0, 1, 200_000)
        self.y = rng.uniform(size=self.p.size) < self.p

    def test_calibrated_is_small_and_miscalibrated_is_large(self):
        ece, bins = ece_equal_count(self.p, self.y, n_bins=15)
        self.assertLess(ece, 0.01)
        bad, _ = ece_equal_count(self.p ** 3, self.y, n_bins=15)
        self.assertGreater(bad, 0.1)

    def test_bins_have_equal_counts(self):
        _, bins = ece_equal_count(self.p, self.y, n_bins=10)
        counts = bins["count"]
        self.assertLessEqual(counts.max() - counts.min(), 1)
        self.assertEqual(counts.sum(), self.p.size)


class TestTemperature(unittest.TestCase):
    def test_recovers_known_temperature(self):
        rng = np.random.default_rng(1)
        z = rng.normal(0, 4, 100_000)
        y = rng.uniform(size=z.size) < _sigmoid(z / 2.0)
        self.assertAlmostEqual(fit_temperature(z, y), 2.0, delta=0.08)

    def test_loo_uses_only_other_locations(self):
        rng = np.random.default_rng(2)
        z = rng.normal(0, 3, 30_000)
        loc = np.repeat(np.arange(3), 10_000)
        y = rng.uniform(size=z.size) < _sigmoid(z)
        T1, p1 = loo_location_temperature(z, y, loc)
        y2 = y.copy()
        y2[loc == 0] = ~y2[loc == 0]                    # change location 0's labels only
        T2, p2 = loo_location_temperature(z, y2, loc)
        self.assertTrue(np.allclose(p1[loc == 0], p2[loc == 0]))
        self.assertFalse(np.allclose(p1[loc == 1], p2[loc == 1]))


class TestSparsification(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.err = rng.uniform(0, 1, 5000)

    def test_oracle_uncertainty_has_zero_ause(self):
        out = sparsification(self.err, self.err)
        self.assertAlmostEqual(out["ause"], 0.0, places=12)
        self.assertAlmostEqual(out["curve"][0], self.err.mean())

    def test_random_uncertainty_has_positive_ause(self):
        rng = np.random.default_rng(4)
        self.assertGreater(sparsification(self.err, rng.uniform(size=self.err.size))["ause"], 0.05)


class TestUncAurocAndEnsemble(unittest.TestCase):
    def test_uncertainty_auroc(self):
        wrong = np.array([0, 0, 1, 1, 0, 1], bool)
        self.assertEqual(uncertainty_auroc(wrong.astype(float), wrong), 1.0)

    def test_ensemble_mean_std(self):
        m, s = ensemble_mean_std([np.array([0.2, 0.5]), np.array([0.4, 0.5]), np.array([0.6, 0.5])])
        np.testing.assert_allclose(m, [0.4, 0.5])
        np.testing.assert_allclose(s, [np.std([0.2, 0.4, 0.6], ddof=1), 0.0])


class TestThresholdForRecall(unittest.TestCase):
    def test_highest_threshold_meeting_recall(self):
        s = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
        y = np.array([1, 1, 0, 1, 1, 0, 1, 0, 0, 1], bool)       # 6 positives
        t, rec = threshold_for_recall(s, y, 0.8)               # need >= 5 of 6
        self.assertEqual(t, 0.4)
        self.assertAlmostEqual(rec, 5 / 6)
        self.assertGreaterEqual(((s >= t) & y).sum() / y.sum(), 0.8)
        self.assertLess(((s >= 0.5) & y).sum() / y.sum(), 0.8)  # next higher threshold fails

    def test_full_recall(self):
        s = np.array([0.9, 0.2, 0.1])
        y = np.array([1, 0, 1], bool)
        self.assertEqual(threshold_for_recall(s, y, 1.0)[0], 0.1)


if __name__ == "__main__":
    unittest.main()
