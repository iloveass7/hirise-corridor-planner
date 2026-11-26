"""
Pure helpers of scripts/map_quality_b.py (idea B readouts, D036; Task 7).

Run from project root:
    conda run -n research python -m unittest tests.test_map_quality_b -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.map_quality_b import (CNN_KEYS, CORRUPTION_FAMILIES, MAP_KEYS, b1_readout, b2_readout, b3_readout,
                                   cost_mask, d014_compare, d037_labels, equal_weight, family_curves,
                                   hist_completeness, interp_at, n_nonfinite_curve_points)


def _xy(true=(1.0, 0.70), **fam):
    """map_xy with the `true` anchor and the given family points {family: [(x, y), ...]}."""
    out = {"true": true}
    for f, pts in fam.items():
        for i, p in enumerate(pts):
            out[f"{f}|{i}"] = p
    return out


class TestMapIndex(unittest.TestCase):
    def test_d036_map_idx_table(self):
        self.assertEqual(len(MAP_KEYS), 26)
        self.assertEqual(MAP_KEYS[0], "true")
        self.assertEqual(MAP_KEYS[1:4], ["noise|0.1", "noise|0.2", "noise|0.4"])
        self.assertEqual(MAP_KEYS[4:7], ["blur|2", "blur|4", "blur|8"])
        self.assertEqual(MAP_KEYS[7:10], ["shift|5", "shift|10", "shift|15"])
        self.assertEqual(MAP_KEYS[10:13], ["miss_small|16", "miss_small|64", "miss_small|256"])
        self.assertEqual(MAP_KEYS[13:15], ["miss_large|0.25", "miss_large|0.5"])
        self.assertEqual(MAP_KEYS[15:17], ["erode|2", "erode|4"])
        self.assertEqual(MAP_KEYS[17:19], ["dilate|2", "dilate|4"])
        self.assertEqual(MAP_KEYS[19:], ["cnn_july", "cnn_full", "cnn_f0", "cnn_f1", "cnn_f2", "cnn_f3", "cnn_ens"])

    def test_cost_mask_ruling4(self):
        m = np.array([[0.1, np.nan], [0.5, 0.9]], np.float32)
        valid = np.array([[True, True], [False, True]])
        np.testing.assert_array_equal(cost_mask("cnn_full", m, valid), [[True, False], [True, True]])
        np.testing.assert_array_equal(cost_mask("true", m, valid), [[True, False], [False, True]])
        np.testing.assert_array_equal(cost_mask("blur|2", m, valid), [[True, False], [False, True]])


class TestInterp(unittest.TestCase):
    def test_linear_between_bracketing_points(self):
        pts = [(0.7, 0.2), (0.9, 0.6), (1.0, 0.7)]
        self.assertAlmostEqual(interp_at(pts, 0.8), 0.4)
        self.assertAlmostEqual(interp_at(pts, 0.95), 0.65)

    def test_unsorted_input_is_sorted_by_x(self):
        self.assertAlmostEqual(interp_at([(1.0, 0.7), (0.7, 0.2), (0.9, 0.6)], 0.8), 0.4)

    def test_no_extrapolation(self):
        pts = [(0.85, 0.5), (1.0, 0.7)]
        self.assertTrue(math.isnan(interp_at(pts, 0.80)))
        self.assertTrue(math.isnan(interp_at(pts, 1.01)))

    def test_endpoint_counts_as_bracketed(self):
        self.assertAlmostEqual(interp_at([(0.8, 0.3), (1.0, 0.7)], 0.8), 0.3)

    def test_non_monotone_used_as_is(self):
        pts = [(0.7, 0.5), (0.8, 0.2), (0.9, 0.6)]
        self.assertAlmostEqual(interp_at(pts, 0.75), 0.35)
        self.assertAlmostEqual(interp_at(pts, 0.85), 0.4)

    def test_nan_points_ignored(self):
        self.assertAlmostEqual(interp_at([(0.7, 0.2), (float("nan"), 0.9), (0.9, 0.6)], 0.8), 0.4)
        self.assertTrue(math.isnan(interp_at([], 0.8)))


class TestB1(unittest.TestCase):
    def test_true_anchor_enters_every_family(self):
        cur = family_curves(_xy(true=(1.0, 0.7), noise=[(0.75, 0.3), (0.85, 0.5)]))
        self.assertIn((1.0, 0.7), cur["noise"])
        self.assertEqual(cur["noise"], sorted(cur["noise"]))
        # the anchor makes 0.90 bracketed (0.85 .. 1.0) although no corrupted level is above 0.85
        self.assertAlmostEqual(interp_at(cur["noise"], 0.90), 0.5 + 0.2 / 3)
        for f in CORRUPTION_FAMILIES:
            self.assertIn((1.0, 0.7), cur[f])

    def test_error_type_matters(self):
        cur = family_curves(_xy(noise=[(0.7, 0.2)], blur=[(0.7, 0.4)]))
        b1 = b1_readout(cur)
        # at 0.80: noise 0.2 + (0.5/3)... compute: noise between (0.7,0.2) and (1.0,0.7) -> 0.3667; blur -> 0.5
        self.assertAlmostEqual(b1["levels"]["0.80"]["success_at_L"]["noise"], 0.2 + 0.5 / 3)
        self.assertAlmostEqual(b1["levels"]["0.80"]["max_pairwise_diff"], 0.5 - (0.2 + 0.5 / 3))
        self.assertEqual(b1["levels"]["0.80"]["max_pair"], ["blur", "noise"])
        self.assertEqual(b1["label"], "error_type_matters")

    def test_matters_at_one_level_is_enough(self):
        # 0.90: both curves pass (0.9, ~equal); 0.80: differ by 0.1
        cur = family_curves(_xy(noise=[(0.8, 0.40), (0.9, 0.60)], blur=[(0.8, 0.50), (0.9, 0.61)]))
        b1 = b1_readout(cur)
        self.assertLess(b1["levels"]["0.90"]["max_pairwise_diff"], 0.05)
        self.assertAlmostEqual(b1["levels"]["0.80"]["max_pairwise_diff"], 0.10)
        self.assertEqual(b1["label"], "error_type_matters")

    def test_not_shown(self):
        cur = family_curves(_xy(noise=[(0.7, 0.30)], blur=[(0.7, 0.33)]))
        self.assertEqual(b1_readout(cur)["label"], "error_type_not_shown")

    def test_threshold_is_inclusive(self):
        cur = family_curves(_xy(noise=[(0.8, 0.25)], blur=[(0.8, 0.50)]))
        b1 = b1_readout(cur, min_diff=0.25)
        self.assertEqual(b1["label"], "error_type_matters")
        self.assertEqual(b1_readout(cur, min_diff=0.2500001)["label"], "error_type_not_shown")

    def test_undetermined_when_fewer_than_two_reach(self):
        # only noise goes below 0.90; the other families sit between 0.95 and the anchor
        fam = {f: [(0.95, 0.6)] for f in CORRUPTION_FAMILIES}
        fam["noise"] = [(0.7, 0.2)]
        b1 = b1_readout(family_curves(_xy(**fam)))
        self.assertEqual(b1["levels"]["0.80"]["n_reaching"], 1)
        self.assertEqual(b1["levels"]["0.90"]["n_reaching"], 1)
        self.assertEqual(b1["label"], "undetermined")

    def test_family_without_bracket_does_not_reach(self):
        cur = family_curves(_xy(noise=[(0.7, 0.2)], blur=[(0.85, 0.5)]))
        b1 = b1_readout(cur)
        self.assertNotIn("blur", b1["levels"]["0.80"]["families_reaching"])
        self.assertIn("blur", b1["levels"]["0.90"]["families_reaching"])


class TestB2(unittest.TestCase):
    def _data(self, seed=0, n_maps=26, n_loc=7):
        rng = np.random.default_rng(seed)
        succ = rng.random((n_maps, n_loc))
        corridor = succ + 0.01 * rng.random((n_maps, n_loc))       # near-perfect rank agreement
        glob = rng.random((n_maps, n_loc))                           # unrelated
        return succ, glob, corridor

    def test_point_estimate_matches_scipy(self):
        from scipy.stats import spearmanr
        s, a, b = self._data()
        out = b2_readout(s, a, b, n_boot=50)
        self.assertAlmostEqual(out["rho_global"], spearmanr(s.ravel(), a.ravel()).statistic)
        self.assertAlmostEqual(out["rho_corridor"], spearmanr(s.ravel(), b.ravel()).statistic)
        self.assertAlmostEqual(out["delta_rho"], out["rho_corridor"] - out["rho_global"])
        self.assertEqual(out["n_points"], 182)

    def test_corridor_better_label(self):
        s, a, b = self._data()
        out = b2_readout(s, a, b, n_boot=200)
        self.assertGreater(out["ci_lo"], 0)
        self.assertEqual(out["label"], "corridor_auroc_better")
        out = b2_readout(s, b, a, n_boot=200)                        # roles swapped
        self.assertLess(out["ci_hi"], 0)
        self.assertEqual(out["label"], "corridor_auroc_not_better")

    def test_bootstrap_resamples_whole_locations(self):
        # first resample by hand: columns drawn by default_rng(0).integers(0, 7, (n_boot, 7))
        from scipy.stats import spearmanr
        from scripts.evaluate_dem_v2 import boot_weights, ci
        s, a, b = self._data(seed=3)
        idx = np.random.default_rng(0).integers(0, 7, size=(30, 7))
        d = [spearmanr(s[:, r].ravel(), b[:, r].ravel()).statistic - spearmanr(s[:, r].ravel(), a[:, r].ravel()).statistic
             for r in idx]
        out = b2_readout(s, a, b, n_boot=30, seed=0)
        lo, hi = ci(np.array(d))
        self.assertAlmostEqual(out["ci_lo"], lo)
        self.assertAlmostEqual(out["ci_hi"], hi)
        # same draws as boot_weights (location multiplicities)
        W = boot_weights(7, 30, np.random.default_rng(0))
        np.testing.assert_array_equal(W, np.stack([np.bincount(r, minlength=7) for r in idx]))

    def test_nonfinite_points_dropped_and_counted(self):
        s, a, b = self._data()
        b = b.copy()
        b[0, 0] = np.nan
        out = b2_readout(s, a, b, n_boot=20)
        self.assertEqual(out["n_points"], 181)
        self.assertEqual(out["n_dropped_nonfinite"], 1)
        self.assertTrue(np.isfinite(out["delta_rho"]))


class TestB3(unittest.TestCase):
    def test_residual_and_nearest(self):
        cur = family_curves(_xy(true=(1.0, 0.8), noise=[(0.6, 0.2)], blur=[(0.6, 0.6)]))
        out = b3_readout({"cnn_x": (0.7, 0.45)}, cur)["cnn_x"]
        # noise at 0.7: 0.2 + 0.1/0.4*0.6 = 0.35; blur: 0.6 + 0.25*0.2 = 0.65
        self.assertAlmostEqual(out["residuals"]["noise"], 0.10)
        self.assertAlmostEqual(out["residuals"]["blur"], -0.20)
        self.assertEqual(out["nearest"], "noise")
        self.assertEqual(out["status"], "ok")
        self.assertNotIn("shift", out["residuals"])                  # shift = anchor only: no bracket at 0.7

    def test_no_family_brackets(self):
        cur = family_curves(_xy(noise=[(0.6, 0.2)]))
        out = b3_readout({"cnn_x": (0.5, 0.3)}, cur)["cnn_x"]
        self.assertEqual(out["status"], "no_family_brackets_x")
        self.assertIsNone(out["nearest"])

    def test_tie(self):
        cur = family_curves(_xy(true=(1.0, 0.8), noise=[(0.6, 0.2)], blur=[(0.6, 0.2)]))
        out = b3_readout({"cnn_x": (0.8, 0.6)}, cur)["cnn_x"]
        self.assertEqual(out["status"], "tie")
        self.assertEqual(out["tie"], ["blur", "noise"])
        self.assertIsNone(out["nearest"])


class TestD014Assertion(unittest.TestCase):
    REF = {"A": 0.62, "B": 0.88, "C": 0.55}

    def test_exact_reproduction_passes(self):
        out = d014_compare({"A": 0.62 + 5e-5, "B": 0.88 - 9e-5, "C": 0.55}, self.REF)
        self.assertTrue(out["pass"])
        self.assertAlmostEqual(out["max_abs_diff"], 9e-5)
        self.assertEqual(out["tol"], 1e-4)

    def test_above_tolerance_fails(self):
        out = d014_compare({"A": 0.62, "B": 0.88 + 1.1e-4, "C": 0.55}, self.REF)
        self.assertFalse(out["pass"])
        self.assertAlmostEqual(out["per_location"]["B"]["diff"], 1.1e-4)

    def test_missing_or_nan_location_fails(self):
        self.assertFalse(d014_compare({"A": 0.62, "B": 0.88}, self.REF)["pass"])
        self.assertFalse(d014_compare({"A": 0.62, "B": 0.88, "C": float("nan")}, self.REF)["pass"])
        self.assertFalse(d014_compare({}, {})["pass"])

    def test_old_smoke_tolerance_would_not_pass(self):
        # the superseded 0.02 smoke tolerance is gone: a 0.01 difference fails
        self.assertFalse(d014_compare({"A": 0.63, "B": 0.88, "C": 0.55}, self.REF)["pass"])

    def test_hist_completeness(self):
        from src.evaluation.map_metrics import HistAUROC
        hg = {k: HistAUROC() for k in MAP_KEYS}
        hc = {k: HistAUROC() for k in MAP_KEYS}
        for k in MAP_KEYS:
            hg[k].add(0, np.full(4, 0.3), np.array([1, 0, 0, 1], bool))
            hc[k].add(1, np.full(3, 0.3), np.array([1, 0, 0], bool))
        tiles = [{"n_e012_px": 4, "n_dropped_nonfinite_global": 0, "n_band_px": 3, "n_dropped_nonfinite_band": 0}]
        self.assertTrue(hist_completeness(hg, hc, tiles)["pass"])
        tiles[0]["n_band_px"] = 4                                    # one band pixel missing from every map
        out = hist_completeness(hg, hc, tiles)
        self.assertFalse(out["pass"])
        self.assertTrue(out["global"]["ok"])
        tiles[0]["n_dropped_nonfinite_band"] = 26                    # ...unless logged as dropped
        self.assertTrue(hist_completeness(hg, hc, tiles)["pass"])


class TestCurvesNonFinite(unittest.TestCase):
    def test_nonfinite_points_dropped_and_counted(self):
        xy = _xy(noise=[(float("nan"), 0.3), (0.8, 0.5)], blur=[(0.7, float("nan"))])
        cur = family_curves(xy)
        self.assertEqual(cur["noise"], [(0.8, 0.5), (1.0, 0.7)])
        self.assertEqual(cur["blur"], [(1.0, 0.7)])
        self.assertEqual(n_nonfinite_curve_points(xy), 2)
        self.assertEqual(n_nonfinite_curve_points({**xy, "cnn_full": (float("nan"), 0.1)}), 2)


class TestLabels(unittest.TestCase):
    def test_d037_labels(self):
        self.assertEqual(d037_labels({"label": "undetermined"}, {"label": "corridor_auroc_better"}),
                         {"B1": "undetermined", "B2": "corridor_auroc_better", "B3": "reported_only"})

    def test_equal_weight_mean(self):
        self.assertAlmostEqual(equal_weight([0.2, 0.4, 0.9]), 0.5)
        self.assertTrue(math.isnan(equal_weight([0.2, float("nan")])))

    def test_cnn_keys(self):
        self.assertEqual(len(CNN_KEYS), 7)


if __name__ == "__main__":
    unittest.main()
