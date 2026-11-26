"""
D045 Amendment 2 disagreement analysis (scripts/momo_disagreement.py; MOMO plan Task 10): d = |p_cnn - p_momo|
as a predictor of the CNN's own errors — synthetic arrays only.

Run from project root:
    conda run -n momo python -m unittest tests.test_momo_disagreement -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.momo_disagreement import (THRESHOLD_NOTE, bin_rows, cnn_errors, conf_bin_rows, confidence_uncertainty,
                                       d_adds_beyond_u, disagreement, error_auroc, finite_mask, location_rows)


class TestPieces(unittest.TestCase):
    def test_disagreement_and_errors(self):
        a = np.array([0.1, 0.6, 0.5, 0.49], np.float32)
        b = np.array([0.3, 0.1, 0.5, 0.9], np.float32)
        d = disagreement(a, b)
        self.assertEqual(d.dtype, np.float64)
        np.testing.assert_allclose(d, np.abs(a.astype(np.float64) - b), rtol=0, atol=0)
        y = np.array([0, 0, 1, 1], bool)
        # p >= 0.5 is a hazard prediction: [F, T, T, F] vs truth [F, F, T, T]
        np.testing.assert_array_equal(cnn_errors(a, y), [False, True, False, True])

    def test_finite_mask(self):
        np.testing.assert_array_equal(finite_mask(np.array([0.1, np.nan, 0.3]), np.array([0.2, 0.1, np.inf])),
                                      [True, False, False])

    def test_error_auroc(self):
        err = np.array([0, 0, 1, 1], bool)
        self.assertEqual(error_auroc(np.array([0.1, 0.2, 0.3, 0.4]), err), 1.0)
        self.assertEqual(error_auroc(np.array([0.4, 0.3, 0.2, 0.1]), err), 0.0)
        self.assertEqual(error_auroc(np.array([0.2, 0.2, 0.2, 0.2]), err), 0.5)
        self.assertTrue(math.isnan(error_auroc(np.array([0.1, 0.2]), np.array([True, True]))))


class TestBins(unittest.TestCase):
    def test_equal_count_deciles(self):
        d = np.arange(100, dtype=np.float64) / 100
        err = d >= 0.9                                      # only the top decile errs
        rows = bin_rows(d, err, n_bins=10)
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["n_px"] for r in rows], [10] * 10)
        self.assertEqual([r["error_rate"] for r in rows], [0.0] * 9 + [1.0])
        self.assertAlmostEqual(rows[0]["d_min"], 0.0)
        self.assertAlmostEqual(rows[9]["d_max"], 0.99)
        self.assertEqual([r["bin"] for r in rows], list(range(10)))

    def test_bins_cover_all_pixels_unequal_n(self):
        rng = np.random.default_rng(0)
        d = rng.random(103)
        err = rng.random(103) < 0.3
        rows = bin_rows(d, err, n_bins=10)
        self.assertEqual(sum(r["n_px"] for r in rows), 103)
        self.assertEqual(sum(r["n_err"] for r in rows), int(err.sum()))
        self.assertTrue(all(rows[i]["d_max"] <= rows[i + 1]["d_min"] for i in range(9)))


class TestLocationRows(unittest.TestCase):
    def test_per_location_and_summary_rows(self):
        d = np.array([0.1, 0.9, 0.2, 0.8, 0.5, 0.5, 0.1, 0.9])
        err = np.array([0, 1, 0, 1, 0, 1, 1, 0], bool)
        loc = np.array(["A", "A", "A", "A", "Canyon Walls_059382", "Canyon Walls_059382", "C", "C"])
        rows = {r["location"]: r for r in location_rows(d, err, loc)}
        self.assertEqual(rows["A"]["auroc_d_cnn_error"], 1.0)
        self.assertEqual(rows["Canyon Walls_059382"]["auroc_d_cnn_error"], 0.5)
        self.assertEqual(rows["C"]["auroc_d_cnn_error"], 0.0)
        self.assertEqual(rows["A"]["n_px"], 4)
        self.assertEqual(rows["A"]["n_err"], 2)
        self.assertAlmostEqual(rows["A"]["error_rate"], 0.5)
        self.assertAlmostEqual(rows["mean_of_locations"]["auroc_d_cnn_error"], 0.5)
        self.assertAlmostEqual(rows["mean_of_locations_without_Canyon Walls_059382"]["auroc_d_cnn_error"], 0.5)
        self.assertEqual(rows["pooled"]["n_px"], 8)


class TestConfidenceBaseline(unittest.TestCase):
    """D045 Amendment 3 item 3: u = 1 - |2 p - 1| next to d; d's AUROC within u-bins."""

    @staticmethod
    def _calibrated(n=40000, seed=0):
        rng = np.random.default_rng(seed)
        p = rng.random(n)
        truth = rng.random(n) < p                       # calibrated: P(error) = min(p, 1 - p) = u / 2
        return rng, p, truth, cnn_errors(p, truth)

    def test_u_values(self):
        np.testing.assert_allclose(confidence_uncertainty(np.array([0.0, 0.25, 0.5, 0.75, 1.0])),
                                   [0.0, 0.5, 1.0, 0.5, 0.0])

    def test_u_auroc_orientation(self):
        # hand case: the two least confident pixels are the two errors -> AUROC 1 (high u = error)
        p = np.array([0.95, 0.9, 0.6, 0.55])
        err = cnn_errors(p, np.array([1, 1, 0, 0], bool))
        np.testing.assert_array_equal(err, [False, False, True, True])
        u = confidence_uncertainty(p)
        self.assertEqual(error_auroc(u, err), 1.0)
        self.assertEqual(error_auroc(1.0 - u, err), 0.0)
        # calibrated predictions: errors concentrate at p near 0.5 -> clearly above 0.5
        _, p, _, err = self._calibrated()
        self.assertGreater(error_auroc(confidence_uncertainty(p), err), 0.65)

    def test_d_pure_noise_given_u_is_half_within_bins(self):
        rng, p, _, err = self._calibrated()
        u = confidence_uncertainty(p)
        d = rng.random(p.size)                           # independent of the error and of u
        rows = conf_bin_rows(u, d, err, 10)
        self.assertEqual(len(rows), 10)
        self.assertEqual(sum(r["n_px"] for r in rows), p.size)
        s = d_adds_beyond_u(rows)
        self.assertAlmostEqual(s["auroc_d_within_u_bins"], 0.5, delta=0.02)
        self.assertEqual((s["n_u_bins_used"], s["n_u_bins_skipped"]), (10, 0))

    def test_d_that_also_marks_u_is_not_extra(self):
        # d is a function of u only (so it predicts the error across bins, not within): within-bin ~0.5
        rng, p, _, err = self._calibrated(seed=1)
        u = confidence_uncertainty(p)
        d = u + 1e-9 * rng.random(p.size)
        self.assertGreater(error_auroc(d, err), 0.65)    # looks useful pooled ...
        self.assertAlmostEqual(d_adds_beyond_u(conf_bin_rows(u, d, err, 10))["auroc_d_within_u_bins"], 0.5, delta=0.05)

    def test_d_with_extra_signal_beats_half_within_bins(self):
        rng, p, _, err = self._calibrated(seed=2)
        u = confidence_uncertainty(p)
        d = 0.5 * err + rng.random(p.size)               # carries information about the error beyond u
        s = d_adds_beyond_u(conf_bin_rows(u, d, err, 10))
        self.assertGreater(s["auroc_d_within_u_bins"], 0.7)

    def test_single_class_bins_are_skipped_and_weighted_by_size(self):
        # u ascending 0..9 (10 bins of 1 px would all be single-class): use 2 bins of 4 px
        u = np.arange(8, dtype=float)
        err = np.array([0, 0, 0, 0, 0, 1, 0, 1], bool)    # bin 0: no errors (skipped); bin 1: 2 of 4
        d = np.array([0, 0, 0, 0, 0.1, 0.9, 0.2, 0.8])
        rows = conf_bin_rows(u, d, err, 2)
        self.assertTrue(rows[0]["skipped"] and np.isnan(rows[0]["auroc_d"]))
        self.assertFalse(rows[1]["skipped"])
        self.assertEqual(rows[1]["auroc_d"], 1.0)
        self.assertEqual((rows[0]["n_px"], rows[1]["n_px"]), (4, 4))
        s = d_adds_beyond_u(rows)
        self.assertEqual((s["auroc_d_within_u_bins"], s["n_u_bins_used"], s["n_u_bins_skipped"]), (1.0, 1, 1))
        # bin-size weighting: bins of 2 and 6 px with within-bin AUROC 0.0 and 1.0
        w = d_adds_beyond_u([{"n_px": 2, "auroc_d": 0.0, "skipped": False},
                             {"n_px": 6, "auroc_d": 1.0, "skipped": False},
                             {"n_px": 5, "auroc_d": float("nan"), "skipped": True}])
        self.assertAlmostEqual(w["auroc_d_within_u_bins"], 0.75)
        self.assertTrue(np.isnan(d_adds_beyond_u([{"n_px": 3, "auroc_d": float("nan"), "skipped": True}])["auroc_d_within_u_bins"]))

    def test_location_rows_with_u_keep_old_columns(self):
        rng, p, _, err = self._calibrated(n=4000, seed=3)
        d = rng.random(p.size)
        loc = np.where(np.arange(p.size) % 2 == 0, "A", "Canyon Walls_059382")
        u = confidence_uncertainty(p)
        old = {r["location"]: r for r in location_rows(d, err, loc)}
        new = {r["location"]: r for r in location_rows(d, err, loc, u)}
        for k, r in old.items():                         # existing columns unchanged, no u columns without u
            self.assertNotIn("auroc_u_cnn_error", r)
            for col, v in r.items():
                self.assertEqual(new[k][col], v)
        for k in ("A", "Canyon Walls_059382", "pooled"):
            self.assertGreater(new[k]["auroc_u_cnn_error"], 0.6)
            self.assertAlmostEqual(new[k]["auroc_d_within_u_bins"], 0.5, delta=0.1)
            self.assertEqual(new[k]["n_u_bins_used"] + new[k]["n_u_bins_skipped"], 10)
        self.assertAlmostEqual(new["mean_of_locations"]["auroc_u_cnn_error"],
                               np.mean([new["A"]["auroc_u_cnn_error"], new["Canyon Walls_059382"]["auroc_u_cnn_error"]]))
        self.assertAlmostEqual(new["mean_of_locations_without_Canyon Walls_059382"]["auroc_u_cnn_error"],
                               new["A"]["auroc_u_cnn_error"])

    def test_threshold_is_named_arbitrary(self):
        self.assertIn("arbitrary", THRESHOLD_NOTE)


class TestCnnCheckpointAsSecondMember(unittest.TestCase):
    """Amendment 3 item 1: --momo_ckpt may be a plain CNN checkpoint (the A + B control)."""

    def test_cnn_ckpt_loads_via_load_cnn_and_identity(self):
        import tempfile
        import torch
        from scripts.eval_cnn_compare import load_cnn
        from scripts.momo_paths import ckpt_identity
        from src.models.risk_model import build_risk_model
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "b.pt"
            torch.save({"model": build_risk_model().state_dict(), "epoch": 7, "best_metric": 0.5,
                        "monitor": "val_pr_auc", "run_meta": {"arch": "deeplab_mbv3"}}, p)
            ident = ckpt_identity(str(p))
            self.assertEqual((ident["epoch"], ident["best_metric"]), (7, 0.5))
            m, dev = load_cnn(str(p), "cpu", resolve=lambda q: Path(q))
            with torch.no_grad():
                out = m(torch.rand(1, 1, 64, 64))
            self.assertEqual(tuple(out.shape), (1, 1, 64, 64))
            self.assertTrue(bool(torch.isfinite(out).all()) and bool((out >= 0).all() and (out <= 1).all()))


if __name__ == "__main__":
    unittest.main()
