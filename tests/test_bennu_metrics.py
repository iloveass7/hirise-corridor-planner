"""
Threshold metrics in the Bennu convention (scripts/bennu_threshold_metrics.py, D030).
Synthetic data only — no checkpoints or GPU needed.
"""
import unittest

import numpy as np

from scripts.bennu_threshold_metrics import confusion, metrics_from_confusion


class TestConfusion(unittest.TestCase):
    def test_counts_safe_positive(self):
        p = np.array([0.1, 0.2, 0.6, 0.9, 0.4, 0.5])
        haz = np.array([0, 1, 1, 0, 0, 1], bool)
        c = confusion(p, haz, 0.5)
        # pred hazard: 0.6, 0.9, 0.5 ; pred safe: 0.1, 0.2, 0.4
        self.assertEqual(c, {"ts": 2, "fs": 1, "tu": 2, "fu": 1})

    def test_threshold_is_inclusive(self):
        c = confusion(np.array([0.5]), np.array([True]), 0.5)
        self.assertEqual(c["tu"], 1)


class TestMetrics(unittest.TestCase):
    def test_bennu_formulas(self):
        c = {"ts": 40, "fs": 10, "tu": 30, "fu": 20}
        m = metrics_from_confusion(c)
        self.assertAlmostEqual(m["precision_safe"], 40 / 50)
        self.assertAlmostEqual(m["sensitivity_safe"], 40 / 60)
        self.assertAlmostEqual(m["accuracy"], 70 / 100)
        self.assertAlmostEqual(m["miou"], 0.5 * (40 / (100 - 30) + 30 / (100 - 40)))
        self.assertAlmostEqual(m["precision_hazard"], 30 / 50)
        self.assertAlmostEqual(m["recall_hazard"], 30 / 40)
        self.assertAlmostEqual(m["pred_hazard_share"], 50 / 100)
        self.assertEqual(m["n_px"], 100)

    def test_miou_equals_mean_class_iou(self):
        c = {"ts": 7, "fs": 3, "tu": 5, "fu": 2}
        m = metrics_from_confusion(c)
        iou_safe = c["ts"] / (c["ts"] + c["fs"] + c["fu"])
        iou_haz = c["tu"] / (c["tu"] + c["fs"] + c["fu"])
        self.assertAlmostEqual(m["miou"], 0.5 * (iou_safe + iou_haz))

    def test_empty_class_gives_nan_not_crash(self):
        m = metrics_from_confusion({"ts": 5, "fs": 0, "tu": 0, "fu": 0})
        self.assertTrue(np.isnan(m["precision_hazard"]))
        self.assertAlmostEqual(m["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
