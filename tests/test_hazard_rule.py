"""
Unit tests for the single hazard rule (fix plan Phase 0).

Run from project root:
    python -m unittest tests.test_hazard_rule -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.hazard_rule import (
    HazardRule,
    compute_hazard_mask,
    compute_risk_label,
    load_hazard_rule,
    node_hazard_truth,
    node_label_stats,
)

EPS = 1e-3


def _rule(x=20.0, y=2.0):
    return HazardRule(name="physical_v3", slope_limit_deg=x, roughness_limit_m=y,
                      roughness_window_px=7, risk_clamp=(0.0, 1.0),
                      mask_slope_deg=x, mask_roughness_m=y, inclusive=True,
                      target_threshold=1.0, node_hazard_fraction=0.5)


class TestConfig(unittest.TestCase):
    def test_active_rule_loaded_from_base_yaml(self):
        r = load_hazard_rule()
        self.assertEqual(r.name, "physical_v3")
        # label limits and mask limits are the same numbers (one rule)
        self.assertEqual(r.slope_limit_deg, r.mask_slope_deg)
        self.assertEqual(r.roughness_limit_m, r.mask_roughness_m)
        self.assertEqual(r.roughness_window_px, 7)

    def test_legacy_rule_still_available(self):
        r = load_hazard_rule("legacy_v2")
        self.assertEqual((r.slope_limit_deg, r.roughness_limit_m), (30.0, 3.0))
        self.assertEqual((r.mask_slope_deg, r.mask_roughness_m), (15.0, 1.0))
        self.assertEqual(r.risk_clamp, (0.05, 0.95))
        self.assertFalse(r.inclusive)


class TestLabelMaskAgreeAtLimits(unittest.TestCase):
    """label (risk >= 1 before clamping) and mask must agree at X-eps, X, X+eps; Y-eps, Y, Y+eps."""

    def setUp(self):
        self.rule = _rule()
        X, Y = self.rule.slope_limit_deg, self.rule.roughness_limit_m
        slopes = np.array([X - EPS, X, X + EPS, 0.0, 0.0, 0.0, 5.0], dtype=np.float32)
        roughs = np.array([0.0, 0.0, 0.0, Y - EPS, Y, Y + EPS, 0.1], dtype=np.float32)
        self.slope = slopes[None, :]
        self.rough = roughs[None, :]
        self.valid = np.ones_like(self.slope, dtype=bool)
        self.expected = np.array([[0, 1, 1, 0, 1, 1, 0]], dtype=np.uint8)

    def test_mask_at_limits(self):
        m = compute_hazard_mask(self.slope, self.rough, self.valid, self.rule)
        np.testing.assert_array_equal(m, self.expected)

    def test_label_at_limits(self):
        r = compute_risk_label(self.slope, self.rough, self.valid, self.rule)
        np.testing.assert_array_equal((r >= 1.0).astype(np.uint8), self.expected)
        self.assertTrue(np.all((r >= 0.0) & (r <= 1.0)))

    def test_label_value_is_max_of_normalised_terms(self):
        r = compute_risk_label(self.slope, self.rough, self.valid, self.rule)
        self.assertAlmostEqual(float(r[0, 6]), max(5.0 / 20.0, 0.1 / 2.0), places=6)
        self.assertLess(float(r[0, 0]), 1.0)

    def test_label_and_mask_agree_on_random_field(self):
        rng = np.random.default_rng(0)
        s = rng.uniform(0, 40, (64, 64)).astype(np.float32)
        q = rng.uniform(0, 4, (64, 64)).astype(np.float32)
        v = rng.uniform(size=(64, 64)) > 0.1
        r = compute_risk_label(s, q, v, self.rule)
        m = compute_hazard_mask(s, q, v, self.rule)
        np.testing.assert_array_equal((r[v] >= 1.0), m[v].astype(bool))


class TestInvalidPixels(unittest.TestCase):
    def setUp(self):
        self.rule = _rule()
        self.slope = np.full((4, 4), 30.0, dtype=np.float32)   # all hazardous where valid
        self.rough = np.zeros((4, 4), dtype=np.float32)
        self.valid = np.ones((4, 4), dtype=bool)
        self.valid[0, :] = False

    def test_invalid_label_is_nan(self):
        r = compute_risk_label(self.slope, self.rough, self.valid, self.rule)
        self.assertTrue(np.isnan(r[0]).all())
        self.assertTrue(np.isfinite(r[1:]).all())

    def test_invalid_mask_is_zero(self):
        m = compute_hazard_mask(self.slope, self.rough, self.valid, self.rule)
        self.assertTrue((m[0] == 0).all())
        self.assertTrue((m[1:] == 1).all())

    def test_node_labels_exclude_invalid_pixels(self):
        # one node covers the whole 4x4 tile; invalid row carries a 0.05 fill value
        risk = compute_risk_label(self.slope, self.rough, self.valid, self.rule)
        risk_filled = np.where(np.isnan(risk), 0.05, risk).astype(np.float32)
        haz = compute_hazard_mask(self.slope, self.rough, self.valid, self.rule)
        pm = np.zeros((4, 4), dtype=np.int64)
        st = node_label_stats(pm, risk_filled, haz, self.valid, n_nodes=1)
        self.assertAlmostEqual(float(st["y"][0]), 1.0, places=6)          # fill value excluded
        self.assertAlmostEqual(float(st["y_haz_frac"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(st["valid_frac"][0]), 0.75, places=6)

    def test_node_with_no_valid_pixels_is_nan(self):
        pm = np.zeros((4, 4), dtype=np.int64)
        pm[0, :] = 1                                   # node 1 = only the invalid row
        risk = np.where(self.valid, 1.0, 0.05).astype(np.float32)
        haz = self.valid.astype(np.uint8)
        st = node_label_stats(pm, risk, haz, self.valid, n_nodes=2)
        self.assertTrue(np.isnan(st["y"][1]))
        self.assertTrue(np.isnan(st["y_haz_frac"][1]))
        self.assertEqual(float(st["valid_frac"][1]), 0.0)


class TestDemProcessingUsesTheRule(unittest.TestCase):
    """src/data/dem_processing.py must read limits from the rule, not its own constants."""

    def setUp(self):
        rng = np.random.default_rng(1)
        self.s = rng.uniform(0, 40, (32, 32)).astype(np.float32)
        self.q = rng.uniform(0, 4, (32, 32)).astype(np.float32)
        self.v = rng.uniform(size=(32, 32)) > 0.1

    def test_legacy_reproduces_old_formula(self):
        from src.data import dem_processing as dp
        legacy = load_hazard_rule("legacy_v2")
        old_risk = np.clip(np.maximum(np.clip(self.s / 30.0, 0, 1), np.clip(self.q / 3.0, 0, 1)),
                           0.05, 0.95).astype(np.float32)
        old_risk[~self.v] = np.nan
        old_mask = ((self.s > 15.0) | (self.q > 1.0)).astype(np.uint8)
        old_mask[~self.v] = 0
        np.testing.assert_array_equal(dp.compute_risk_label(self.s, self.q, self.v, rule=legacy), old_risk)
        np.testing.assert_array_equal(dp.compute_hazard_mask(self.s, self.q, self.v, rule=legacy), old_mask)

    def test_default_is_active_rule(self):
        from src.data import dem_processing as dp
        np.testing.assert_array_equal(dp.compute_risk_label(self.s, self.q, self.v),
                                      compute_risk_label(self.s, self.q, self.v))
        np.testing.assert_array_equal(dp.compute_hazard_mask(self.s, self.q, self.v),
                                      compute_hazard_mask(self.s, self.q, self.v))

    def test_no_hardcoded_limits_left(self):
        from src.data import dem_processing as dp
        for name in ("SLOPE_LIMIT_DEG", "ROUGHNESS_SCALE_M", "HAZARD_SLOPE_THRESH_DEG",
                     "HAZARD_ROUGHNESS_THRESH_M"):
            self.assertFalse(hasattr(dp, name), name)


class TestGraphLabels(unittest.TestCase):
    def _graph(self):
        import torch
        from torch_geometric.data import Data
        pm = np.zeros((4, 4), dtype=np.int16)
        pm[:, 2:] = 1
        d = Data(x=torch.zeros(2, 11), edge_index=torch.tensor([[0, 1], [1, 0]]),
                 y=torch.tensor([0.5, 0.5]), pixel_membership=torch.from_numpy(pm))
        d.graph_stats = {"num_nodes": 2}
        return d

    def test_rule_for_graph_defaults_to_legacy(self):
        from src.data.hazard_rule import rule_for_graph
        self.assertEqual(rule_for_graph(self._graph()).name, "legacy_v2")

    def test_attach_node_labels_valid_only(self):
        from src.data.hazard_rule import rule_for_graph
        from src.graph.graph_builder import attach_node_labels
        rule = _rule()
        d = self._graph()
        risk = np.full((4, 4), 0.2, dtype=np.float32)
        risk[:, 2:] = 1.0
        haz = (risk >= 1.0).astype(np.uint8)
        valid = np.ones((4, 4), dtype=bool)
        valid[0, :] = False
        risk[0, :] = 0.05                                    # tile fill value at NoData
        haz[0, :] = 0
        attach_node_labels(d, risk, haz, valid, rule)
        np.testing.assert_allclose(d.y.numpy(), [0.2, 1.0], rtol=1e-6)
        np.testing.assert_allclose(d.y_haz_frac.numpy(), [0.0, 1.0])
        np.testing.assert_allclose(d.valid_frac.numpy(), [0.75, 0.75])
        self.assertEqual(d.graph_stats["hazard_rule"], "physical_v3")
        self.assertEqual(d.graph_stats["label_mode"], "valid_only")
        self.assertEqual(rule_for_graph(d).name, "physical_v3")

    def test_validate_graph_accepts_nan_label_for_no_valid_node(self):
        import torch
        from src.graph.graph_builder import validate_graph
        d = self._graph()
        d.y = torch.tensor([0.3, float("nan")])
        self.assertTrue(validate_graph(d)["labels_bounded"])
        d.y = torch.tensor([0.3, 1.5])
        self.assertFalse(validate_graph(d)["labels_bounded"])


class TestTorchNodeTarget(unittest.TestCase):
    def test_legacy_target_matches_old_training_code(self):
        import torch
        from torch_geometric.data import Data
        from src.data.hazard_rule import node_hazard_target
        b = Data(y=torch.tensor([0.71, 0.7, 0.05]))
        t, m = node_hazard_target(b, load_hazard_rule("legacy_v2"))
        self.assertTrue(torch.equal(t, (b.y > 0.7).float()))
        self.assertTrue(bool(m.all()))

    def test_v3_target_masks_nodes_without_valid_pixels(self):
        import torch
        from torch_geometric.data import Data
        from src.data.hazard_rule import node_hazard_target
        b = Data(y=torch.tensor([0.9, float("nan"), 0.2]),
                 y_haz_frac=torch.tensor([0.6, float("nan"), 0.1]))
        t, m = node_hazard_target(b, _rule())
        self.assertEqual(m.tolist(), [True, False, True])
        self.assertEqual(t[m].tolist(), [1.0, 0.0])


class TestWithLimits(unittest.TestCase):
    def test_override_changes_label_and_mask_together(self):
        from src.data.hazard_rule import with_limits
        r = with_limits(load_hazard_rule("physical_v3"), 15.0, 1.5)
        self.assertEqual((r.slope_limit_deg, r.mask_slope_deg, r.roughness_limit_m, r.mask_roughness_m),
                         (15.0, 15.0, 1.5, 1.5))
        s = np.array([[14.9, 15.0]], dtype=np.float32)
        q = np.zeros_like(s)
        v = np.ones_like(s, bool)
        np.testing.assert_array_equal(compute_hazard_mask(s, q, v, r), [[0, 1]])
        self.assertEqual(load_hazard_rule().slope_limit_deg, 20.0)        # config untouched

    def test_legacy_cannot_be_overridden(self):
        from src.data.hazard_rule import with_limits
        with self.assertRaises(ValueError):
            with_limits(load_hazard_rule("legacy_v2"), 15.0, 1.0)


class TestNodeTruth(unittest.TestCase):
    def test_v3_uses_hazard_fraction(self):
        rule = _rule()
        y = np.array([0.9, 0.9, 0.2])
        frac = np.array([0.6, 0.4, 0.5])
        np.testing.assert_array_equal(node_hazard_truth(y, frac, rule), [True, False, True])

    def test_legacy_uses_strict_mean_risk_threshold(self):
        rule = load_hazard_rule("legacy_v2")
        y = np.array([0.71, 0.7, 0.2])
        np.testing.assert_array_equal(node_hazard_truth(y, None, rule), [True, False, False])


if __name__ == "__main__":
    unittest.main()
