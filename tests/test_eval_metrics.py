"""
Unit tests for DEM-based HCR and validity masking in evaluation.

Run from project root:
    python -m unittest tests.test_eval_metrics -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.evaluate_dem import evaluate_dem_split, evaluate_tile
from src.evaluation.metrics import (
    hazard_crossing_rate_dem,
    tier_stratified_hcr_dem,
)

H = W = 512


def _synthetic_tile():
    """Risk map with a hazard block, a NaN NoData block and a 0.05-filled NoData block."""
    risk = np.full((H, W), 0.1, dtype=np.float32)
    valid = np.ones((H, W), dtype=np.float32)
    risk[0:100, 0:100] = 0.9                      # hazard block
    risk[200:250, 200:250] = np.nan               # NoData as NaN
    valid[200:250, 200:250] = 0
    risk[300:350, 300:350] = 0.05                 # NoData as fill value (as in stored tiles)
    valid[300:350, 300:350] = 0
    return risk, valid


# (row, col), tier, model risk
WAYPOINTS = [
    ((10, 10), 2, 0.9), ((50, 50), 2, 0.9), ((90, 90), 2, 0.9),   # hazard
    ((210, 210), 1, 0.2), ((240, 240), 1, 0.2),                    # NaN NoData
    ((320, 320), 0, 0.2),                                          # fill NoData
    ((400, 400), 0, 0.1), ((450, 100), 0, 0.1),                    # safe
    ((150, 450), 1, 0.8), ((500, 500), 1, 0.1),                    # safe
]
COORDS = [c for c, _, _ in WAYPOINTS]


def _pred_map():
    """Model map: 0.95 on the hazard block and both NoData blocks, 0.05 elsewhere."""
    h = np.full((H, W), 0.05, dtype=np.float32)
    h[0:100, 0:100] = 0.95
    h[200:250, 200:250] = 0.95
    h[300:350, 300:350] = 0.95
    return h


def _stub_pipeline(h):
    def fn(image, risk_target=None):
        return {
            "h_final": torch.from_numpy(h),
            "path_waypoints": [{"row": r, "col": c} for (r, c) in COORDS],
            "path_waypoint_nodes": [{"tier": t, "risk": p, "coords": rc}
                                    for rc, t, p in WAYPOINTS],
        }
    return fn


class TestHCRDem(unittest.TestCase):
    def setUp(self):
        self.risk, self.valid = _synthetic_tile()

    def test_hcr_excludes_invalid(self):
        out = hazard_crossing_rate_dem(COORDS, self.risk, self.valid, 0.7)
        self.assertAlmostEqual(out["hcr"], 3 / 7)
        self.assertEqual(out["hcr_n_valid"], 7)
        self.assertEqual(out["hcr_n_invalid"], 3)

    def test_hcr_nan_masked_without_validity(self):
        # Without a validity mask only the NaN pixels are dropped; the fill pixel counts as safe.
        out = hazard_crossing_rate_dem(COORDS, self.risk, None, 0.7)
        self.assertAlmostEqual(out["hcr"], 3 / 8)
        self.assertEqual(out["hcr_n_invalid"], 2)

    def test_hcr_out_of_bounds_and_empty(self):
        out = hazard_crossing_rate_dem([(-1, 5), (5, 600)], self.risk, self.valid)
        self.assertTrue(math.isnan(out["hcr"]))
        self.assertEqual(out["hcr_n_invalid"], 2)

    def test_tier_stratified_dem(self):
        nodes = [{"tier": t, "risk": p, "coords": rc} for rc, t, p in WAYPOINTS]
        out = tier_stratified_hcr_dem(nodes, self.risk, self.valid, 0.7)
        self.assertAlmostEqual(out["hazard"], 1.0)
        self.assertAlmostEqual(out["flat"], 0.0)       # 2 valid safe (fill excluded)
        self.assertAlmostEqual(out["complex"], 0.0)    # 2 valid safe (NaN excluded)
        self.assertAlmostEqual(out["overall"], 3 / 7)


class TestEvaluateTileMasking(unittest.TestCase):
    def setUp(self):
        self.risk, self.valid = _synthetic_tile()
        self.h = _pred_map()
        self.image = torch.zeros(1, 1, H, W)

    def _run(self, validity):
        return evaluate_tile(
            self.image,
            torch.from_numpy(self.risk).unsqueeze(0),
            validity,
            _stub_pipeline(self.h),
            hazard_threshold=0.7,
        )

    def test_masked_metrics(self):
        m = self._run(torch.from_numpy(self.valid).unsqueeze(0))
        # Predicted-hazard NoData pixels must not count as false positives
        self.assertGreater(m["hazard_precision"], 0.999)
        self.assertGreater(m["hazard_recall"], 0.999)
        # On valid pixels |0.95 - 1| and |0.05 - 0| are both 0.05
        self.assertAlmostEqual(m["ece"], 0.05, places=5)
        self.assertEqual(m["n_invalid_px"], 2 * 50 * 50)
        self.assertAlmostEqual(m["hcr"], 3 / 7)
        self.assertEqual(m["hcr_n_invalid"], 3)
        # Circular diagnostic: model map says 3 hazard + 3 NoData-predicted-hazard out of 10
        self.assertAlmostEqual(m["hcr_vs_pred"], 6 / 10)
        self.assertNotAlmostEqual(m["hcr"], m["hcr_vs_pred"])
        self.assertAlmostEqual(m["tier_hcr_dem_hazard"], 1.0)
        self.assertIn("tier_hcr_model_overall", m)
        self.assertNotIn("overall_hcr", m)

    def test_nan_target_masked_even_without_validity(self):
        m = self._run(None)
        # Only the fill block (target 0.05, pred 0.95) leaks in as false positives
        self.assertAlmostEqual(m["hazard_precision"], 10000 / 12500, places=4)
        self.assertEqual(m["n_invalid_px"], 50 * 50)
        self.assertTrue(np.isfinite(m["ece"]))


class TestSplitUsesValidKey(unittest.TestCase):
    def test_valid_key_is_read(self):
        risk, valid = _synthetic_tile()
        sample = {
            "image": torch.zeros(1, H, W),
            "risk": torch.from_numpy(risk),
            "valid": torch.from_numpy(valid),   # key used by TilePair
        }
        agg = evaluate_dem_split("test", _stub_pipeline(_pred_map()), [sample],
                                 torch.device("cpu"), hazard_threshold=0.7)
        self.assertGreater(agg["hazard_precision"], 0.999)
        self.assertAlmostEqual(agg["hcr"], 3 / 7)
        self.assertEqual(agg["n_invalid_px"], 2 * 50 * 50)


if __name__ == "__main__":
    unittest.main()
