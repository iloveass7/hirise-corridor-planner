"""
Risk maps and cautious costs (src/planning/risk_costs.py; risk-averse plan Task 2, D028).

Run from project root:
    python -m unittest tests.test_risk_costs -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.path_scoring import pixel_cost_grid
from src.planning.risk_costs import FAMILIES, cautious_cost, risk_map, scale_mult

PARAMS = {"risk_exp_scale": 3.0, "risk_weight": 0.6, "dist_weight": 0.25}


def maps(std=None):
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, (16, 16)).astype(np.float32)
    s = rng.uniform(0, 0.2, (16, 16)).astype(np.float32) if std is None else std
    return {"p_full": p, "p_mean": np.clip(p + 0.05, 0, 1), "p_std": s,
            "p_mc": np.clip(p - 0.05, 0, 1), "s_mc": s}


class TestRiskCosts(unittest.TestCase):
    def test_base_matches_pipeline_cost(self):
        m = maps()
        got = cautious_cost(risk_map("base", m, 1.0), PARAMS, scale_mult("base", 1.0))
        ref = pixel_cost_grid(m["p_full"], np.isfinite(m["p_full"]), PARAMS)
        np.testing.assert_array_equal(got, ref)
        self.assertEqual(FAMILIES["base"], [1.0])

    def test_ucb_zero_std_equals_mean(self):
        m = maps(std=np.zeros((16, 16), np.float32))
        np.testing.assert_array_equal(risk_map("ucb", m, 4.0), risk_map("mean", m, 1.0))
        self.assertEqual(scale_mult("ucb", 4.0), 1.0)

    def test_ucb_clipped_and_monotone(self):
        m = maps()
        prev = None
        for k in FAMILIES["ucb"]:
            r = risk_map("ucb", m, k)
            self.assertTrue((r >= 0).all() and (r <= 1).all())
            if prev is not None:
                self.assertTrue((r >= prev).all())
            prev = r
        self.assertEqual(FAMILIES["ucb_mc"], FAMILIES["ucb"])

    def test_scale_monotone_cost(self):
        r = np.array([[0.0, 0.3, 1.0]])
        c1 = cautious_cost(r, PARAMS, 1.5)
        c2 = cautious_cost(r, PARAMS, 3.0)
        self.assertEqual(c1[0, 0], c2[0, 0])
        self.assertTrue((c1[0, 1:] < c2[0, 1:]).all())
        self.assertEqual(scale_mult("scale", 3.0), 3.0)
        self.assertEqual(scale_mult("mean", 2.0), 2.0)

    def test_unknown_family_raises(self):
        with self.assertRaises(KeyError):
            risk_map("foo", maps(), 1.0)


if __name__ == "__main__":
    unittest.main()
