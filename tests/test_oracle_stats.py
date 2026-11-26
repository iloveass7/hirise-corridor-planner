"""
Location-bootstrap quantile helper of scripts/eval_paths_oracle.py.

Run from project root:
    python -m unittest tests.test_oracle_stats -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_paths_oracle import weighted_quantile_boot


class TestWeightedQuantileBoot(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.v = rng.normal(size=101)
        self.loc = rng.integers(0, 4, 101)

    def test_identity_resample_equals_inverted_cdf_quantile(self):
        W = np.ones((1, 4))
        for q in (0.1, 0.5, 0.9):
            self.assertEqual(weighted_quantile_boot(self.v, self.loc, W, q)[0],
                             np.quantile(self.v, q, method="inverted_cdf"))

    def test_resample_with_duplicated_location(self):
        W = np.array([[2.0, 0.0, 1.0, 1.0]])
        pooled = np.concatenate([self.v[self.loc == 0]] * 2 + [self.v[self.loc == 2], self.v[self.loc == 3]])
        self.assertEqual(weighted_quantile_boot(self.v, self.loc, W, 0.5)[0],
                         np.quantile(pooled, 0.5, method="inverted_cdf"))

    def test_nan_values_ignored(self):
        v = self.v.copy()
        v[:10] = np.nan
        W = np.ones((1, 4))
        self.assertEqual(weighted_quantile_boot(v, self.loc, W, 0.5)[0],
                         np.quantile(v[10:], 0.5, method="inverted_cdf"))


if __name__ == "__main__":
    unittest.main()
