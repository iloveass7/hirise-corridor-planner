"""
Histogram AP / AUC helpers of scripts/eval_nodes_val.py.

Run from project root:
    python -m unittest tests.test_node_eval -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_nodes_val import ap_from_hist, score_hist
from scripts.evaluate_dem_v2 import auc_from_hist


class TestHistMetrics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = rng.uniform(size=20000) < 0.2
        self.s = np.clip(rng.normal(0.35 + 0.3 * self.y, 0.15), 0, 1)

    def test_ap_matches_sklearn(self):
        pos, neg = score_hist(self.s, self.y, 4096)
        self.assertAlmostEqual(float(ap_from_hist(pos, neg)), average_precision_score(self.y, self.s), places=3)

    def test_auc_matches_sklearn(self):
        pos, neg = score_hist(self.s, self.y, 4096)
        self.assertAlmostEqual(float(auc_from_hist(pos, neg)), roc_auc_score(self.y, self.s), places=3)

    def test_ap_batched_over_resamples(self):
        pos, neg = score_hist(self.s, self.y, 512)
        both = ap_from_hist(np.stack([pos, 2 * pos]), np.stack([neg, 2 * neg]))
        self.assertEqual(both.shape, (2,))
        self.assertAlmostEqual(float(both[0]), float(both[1]), places=12)

    def test_prevalence_floor_for_constant_score(self):
        pos, neg = score_hist(np.full(1000, 0.5), np.arange(1000) < 100, 64)
        self.assertAlmostEqual(float(ap_from_hist(pos, neg)), 0.1, places=9)


if __name__ == "__main__":
    unittest.main()
