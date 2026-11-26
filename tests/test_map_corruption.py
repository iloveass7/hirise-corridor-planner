"""
Controlled corruption operators for the idea-B experiment (D036).

Run from project root:
    python -m unittest tests.test_map_corruption -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.map_corruption import FAMILIES, corrupt_risk, safe_fill_value


def _synthetic(n=64):
    """Risk 0.2 background, two hazards (risk 1.0), all pixels valid."""
    risk = np.full((n, n), 0.2, dtype=np.float32)
    hazard = np.zeros((n, n), dtype=bool)
    hazard[10:13, 10:13] = True        # 3x3 (area 9)
    hazard[30:50, 30:50] = True        # 20x20 (area 400)
    risk[hazard] = 1.0
    valid = np.ones((n, n), dtype=bool)
    return risk, hazard, valid


def _all_cases():
    for fam, levels in FAMILIES.items():
        for lv in levels:
            yield fam, lv


class TestFamilies(unittest.TestCase):
    def test_families_exact(self):
        self.assertEqual(FAMILIES["noise"], (0.1, 0.2, 0.4))
        self.assertEqual(FAMILIES["blur"], (2, 4, 8))
        self.assertEqual(FAMILIES["shift"], (5, 10, 15))
        self.assertEqual(FAMILIES["miss_small"], (16, 64, 256))
        self.assertEqual(FAMILIES["miss_large"], (0.25, 0.5))
        self.assertEqual(FAMILIES["erode"], (2, 4))
        self.assertEqual(FAMILIES["dilate"], (2, 4))
        self.assertEqual(len(FAMILIES["true"]), 1)
        self.assertEqual(set(FAMILIES), {"true", "noise", "blur", "shift", "miss_small",
                                         "miss_large", "erode", "dilate"})

    def test_unknown_family_raises(self):
        risk, hazard, valid = _synthetic()
        with self.assertRaises(ValueError):
            corrupt_risk(risk, hazard, valid, "bogus", 1.0, np.random.default_rng(0))


class TestCorruption(unittest.TestCase):
    def test_inputs_unchanged(self):
        risk, hazard, valid = _synthetic()
        valid[0:3, :] = False
        r0, h0, v0 = risk.copy(), hazard.copy(), valid.copy()
        for fam, lv in _all_cases():
            out = corrupt_risk(risk, hazard, valid, fam, lv, np.random.default_rng(1))
            self.assertEqual(out.dtype, np.float32)
            self.assertEqual(out.shape, risk.shape)
            self.assertFalse(np.shares_memory(out, risk))
            np.testing.assert_array_equal(risk, r0)
            np.testing.assert_array_equal(hazard, h0)
            np.testing.assert_array_equal(valid, v0)

    def test_true_identity(self):
        risk, hazard, valid = _synthetic()
        out = corrupt_risk(risk, hazard, valid, "true", FAMILIES["true"][0],
                           np.random.default_rng(0))
        np.testing.assert_array_equal(out, risk)
        self.assertIsNot(out, risk)

    def test_shift_no_wrap(self):
        risk = np.full((64, 64), 0.2, dtype=np.float32)
        hazard = np.zeros((64, 64), dtype=bool)
        hazard[20:30, 54:64] = True                     # block touching the right edge
        risk[hazard] = 1.0
        valid = np.ones_like(hazard)

        class _FixedTheta:                              # theta = 0 -> offset (0, d): +col
            def uniform(self, low, high):
                return 0.0

        out = corrupt_risk(risk, hazard, valid, "shift", 5, _FixedTheta())
        np.testing.assert_array_equal(out[:, :5], risk[:, :5])   # nothing wrapped in
        self.assertTrue(np.all(out[20:30, 59:64] == 1.0))        # block moved right

    def test_shift_seed_and_theta_first_draw(self):
        risk = np.random.default_rng(3).random((64, 64)).astype(np.float32)
        hazard = risk > 0.9
        valid = np.ones_like(hazard)
        a = corrupt_risk(risk, hazard, valid, "shift", 10, np.random.default_rng(7))
        b = corrupt_risk(risk, hazard, valid, "shift", 10, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)
        theta = np.random.default_rng(7).uniform(0, 2 * np.pi)   # first draw of a fresh rng
        expected = ndimage.shift(risk, (10 * np.sin(theta), 10 * np.cos(theta)),
                                 order=0, mode="nearest")
        np.testing.assert_array_equal(a, expected)

    def test_invalid_untouched(self):
        risk, hazard, valid = _synthetic()
        valid[:, 20:25] = False
        valid[30:35, 30:50] = False                     # also cuts into the big hazard
        risk[~valid] = 0.55                             # distinctive original values
        for fam, lv in _all_cases():
            out = corrupt_risk(risk, hazard, valid, fam, lv, np.random.default_rng(2))
            np.testing.assert_array_equal(out[~valid], risk[~valid], err_msg=f"{fam}|{lv}")

    def test_miss_small_removes_only_small(self):
        risk, hazard, valid = _synthetic()
        fill = safe_fill_value(risk, hazard, valid)
        self.assertAlmostEqual(fill, 0.2, places=6)
        out = corrupt_risk(risk, hazard, valid, "miss_small", 16, np.random.default_rng(0))
        self.assertTrue(np.all(out[10:13, 10:13] == np.float32(fill)))
        self.assertTrue(np.all(out[30:50, 30:50] == 1.0))

    def test_miss_large_fraction(self):
        risk = np.full((64, 64), 0.1, dtype=np.float32)
        hazard = np.zeros((64, 64), dtype=bool)
        for r0, c0 in ((0, 0), (0, 32), (32, 0), (32, 32)):
            hazard[r0:r0 + 20, c0:c0 + 20] = True       # four separated 400 px components
        risk[hazard] = 1.0
        valid = np.ones_like(hazard)
        out = corrupt_risk(risk, hazard, valid, "miss_large", 0.5, np.random.default_rng(4))
        blocks = [(0, 0), (0, 32), (32, 0), (32, 32)]
        removed = [bool(np.all(out[r:r + 20, c:c + 20] != 1.0)) for r, c in blocks]
        kept = [bool(np.all(out[r:r + 20, c:c + 20] == 1.0)) for r, c in blocks]
        self.assertEqual(sum(removed), 2)
        self.assertEqual(sum(kept), 2)

    def test_miss_large_rounds_half_up(self):
        risk = np.full((64, 64), 0.1, dtype=np.float32)
        hazard = np.zeros((64, 64), dtype=bool)
        hazard[0:20, 0:20] = True                       # two large components
        hazard[40:60, 40:60] = True
        risk[hazard] = 1.0
        valid = np.ones_like(hazard)
        out = corrupt_risk(risk, hazard, valid, "miss_large", 0.25, np.random.default_rng(0))
        n_removed = (int(bool(np.all(out[0:20, 0:20] != 1.0)))
                     + int(bool(np.all(out[40:60, 40:60] != 1.0))))
        self.assertEqual(n_removed, 1)                  # 2 x 0.25 = 0.5 -> 1

    def test_nan_invalid_does_not_leak(self):
        risk, hazard, valid = _synthetic()
        valid[:, 20:28] = False
        risk[~valid] = np.nan
        for fam, lv in (("blur", 2), ("shift", 5)):
            out = corrupt_risk(risk, hazard, valid, fam, lv, np.random.default_rng(3))
            self.assertTrue(np.all(np.isfinite(out[valid])), fam)
            np.testing.assert_array_equal(out[~valid], risk[~valid])  # NaN stays NaN
            self.assertTrue(np.array_equal(out[~valid], risk[~valid], equal_nan=True))

    def test_dilate_erode_direction(self):
        risk, hazard, valid = _synthetic()
        n_before = int((risk == 1.0).sum())
        dil = corrupt_risk(risk, hazard, valid, "dilate", 2, np.random.default_rng(0))
        ero = corrupt_risk(risk, hazard, valid, "erode", 2, np.random.default_rng(0))
        self.assertGreater(int((dil == 1.0).sum()), n_before)
        self.assertLess(int((ero == 1.0).sum()), n_before)

    def test_dilate_erode_exact_radius(self):
        risk = np.full((64, 64), 0.2, dtype=np.float32)
        hazard = np.zeros((64, 64), dtype=bool)
        hazard[14:30, 12:34] = True                     # interior blocks, no edge contact
        hazard[40:58, 40:58] = True
        hazard[36, 8] = True                            # isolated pixel
        risk[hazard] = 1.0
        valid = np.ones_like(hazard)
        d_out = ndimage.distance_transform_edt(~hazard)  # outside: distance to hazard
        d_in = ndimage.distance_transform_edt(hazard)    # inside: distance to background
        for k in (2, 4):
            dil = corrupt_risk(risk, hazard, valid, "dilate", k, np.random.default_rng(0))
            ero = corrupt_risk(risk, hazard, valid, "erode", k, np.random.default_rng(0))
            np.testing.assert_array_equal(dil == 1.0, d_out <= k, err_msg=f"dilate {k}")
            np.testing.assert_array_equal(ero == 1.0, hazard & (d_in > k), err_msg=f"erode {k}")

    def test_erode_keeps_edge_hazard(self):
        risk = np.full((64, 64), 0.2, dtype=np.float32)
        hazard = np.zeros((64, 64), dtype=bool)
        hazard[20:40, 0:20] = True                      # touches the left edge
        risk[hazard] = 1.0
        valid = np.ones_like(hazard)
        out = corrupt_risk(risk, hazard, valid, "erode", 2, np.random.default_rng(0))
        self.assertTrue(np.all(out[22:38, 0:2] == 1.0))   # tile edge is not a boundary
        self.assertTrue(np.all(out[20:22, 5:15] != 1.0))  # interior boundary is eroded

    def test_noise_bounds_and_seed(self):
        risk, hazard, valid = _synthetic()
        a = corrupt_risk(risk, hazard, valid, "noise", 0.4, np.random.default_rng(5))
        b = corrupt_risk(risk, hazard, valid, "noise", 0.4, np.random.default_rng(5))
        c = corrupt_risk(risk, hazard, valid, "noise", 0.4, np.random.default_rng(6))
        self.assertGreaterEqual(float(a.min()), 0.0)
        self.assertLessEqual(float(a.max()), 1.0)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_noise_pins_sigma_and_single_full_tile_draw(self):
        risk, hazard, valid = _synthetic()
        for sigma, seed in ((0.4, 5), (0.1, 9)):
            out = corrupt_risk(risk, hazard, valid, "noise", sigma, np.random.default_rng(seed))
            noise = np.random.default_rng(seed).normal(0, sigma, risk.shape)
            expected = np.clip(risk + noise, 0, 1).astype(np.float32)
            np.testing.assert_array_equal(out, expected)

    def test_noise_full_tile_draw_with_invalid_pixels(self):
        # The draw covers the whole tile even when some pixels are invalid.
        risk, hazard, valid = _synthetic()
        valid[:, :10] = False
        out = corrupt_risk(risk, hazard, valid, "noise", 0.2, np.random.default_rng(1))
        noise = np.random.default_rng(1).normal(0, 0.2, risk.shape)
        expected = np.clip(risk + noise, 0, 1).astype(np.float32)
        np.testing.assert_array_equal(out[valid], expected[valid])

    def test_blur_matches_gaussian_filter_nearest(self):
        risk = np.random.default_rng(11).random((64, 64)).astype(np.float32)
        hazard = risk > 0.9
        valid = np.ones_like(hazard)
        for level in (2, 4, 8):
            out = corrupt_risk(risk, hazard, valid, "blur", level, np.random.default_rng(0))
            expected = ndimage.gaussian_filter(risk, level, mode="nearest")
            np.testing.assert_array_equal(out, expected)
            self.assertFalse(np.array_equal(out, risk))

    def test_miss_large_ignores_small_and_pins_choice(self):
        risk = np.full((64, 64), 0.1, dtype=np.float32)
        hazard = np.zeros((64, 64), dtype=bool)
        blocks = [(0, 0, 16, 16),      # area 256: exactly at the boundary -> large
                  (0, 20, 16, 16),     # large
                  (20, 0, 15, 15),     # area 225 -> small, never counted
                  (20, 20, 20, 20),    # large
                  (45, 0, 19, 19),     # area 361 -> large
                  (45, 40, 5, 5),      # small
                  (0, 50, 10, 10)]     # area 100 -> small
        for r0, c0, h, w in blocks:
            hazard[r0:r0 + h, c0:c0 + w] = True
        risk[hazard] = 1.0
        valid = np.ones_like(hazard)
        lab, n = ndimage.label(hazard, structure=np.ones((3, 3)))
        area = np.bincount(lab.ravel(), minlength=n + 1)
        large = np.flatnonzero(area[1:] >= 256) + 1
        self.assertEqual(len(large), 4)
        for frac, seed in ((0.5, 3), (0.25, 8)):
            n_pick = int(np.floor(frac * len(large) + 0.5))
            pick = np.random.default_rng(seed).choice(len(large), size=n_pick, replace=False)
            removed_labels = set(large[pick].tolist())
            out = corrupt_risk(risk, hazard, valid, "miss_large", frac,
                               np.random.default_rng(seed))
            for lbl in range(1, n + 1):
                comp = lab == lbl
                if lbl in removed_labels:
                    self.assertTrue(np.all(out[comp] == np.float32(0.1)), (frac, lbl))
                else:
                    self.assertTrue(np.all(out[comp] == 1.0), (frac, lbl))

    def test_miss_small_boundary_and_connectivity(self):
        risk = np.full((64, 64), 0.1, dtype=np.float32)
        hazard = np.zeros((64, 64), dtype=bool)
        hazard[0:16, 0:16] = True                       # area 256
        hazard[20:35, 0:15] = True                      # area 225
        valid = np.ones_like(hazard)
        risk[hazard] = 1.0
        out = corrupt_risk(risk, hazard, valid, "miss_small", 256, np.random.default_rng(0))
        self.assertTrue(np.all(out[0:16, 0:16] == 1.0))           # 256 is not < 256
        self.assertTrue(np.all(out[20:35, 0:15] == np.float32(0.1)))  # 225 < 256
        # two 3x3 blocks touching only diagonally: one 8-connected component of area 18
        hazard = np.zeros((64, 64), dtype=bool)
        hazard[40:43, 40:43] = True
        hazard[43:46, 43:46] = True
        risk = np.full((64, 64), 0.1, dtype=np.float32)
        risk[hazard] = 1.0
        out = corrupt_risk(risk, hazard, valid, "miss_small", 16, np.random.default_rng(0))
        self.assertTrue(np.all(out[hazard] == 1.0))               # area 18 >= 16, kept

    def test_level_must_be_preregistered(self):
        risk, hazard, valid = _synthetic()
        with self.assertRaises(ValueError):
            corrupt_risk(risk, hazard, valid, "blur", 3, np.random.default_rng(0))

    def test_degenerate_tiles_smoke(self):
        n = 64
        tiles = {
            "no_hazard": (np.full((n, n), 0.3, np.float32), np.zeros((n, n), bool),
                          np.ones((n, n), bool)),
            "all_hazard": (np.ones((n, n), np.float32), np.ones((n, n), bool),
                           np.ones((n, n), bool)),
            "no_valid": (np.full((n, n), np.nan, np.float32), np.zeros((n, n), bool),
                         np.zeros((n, n), bool)),
        }
        for name, (risk, hazard, valid) in tiles.items():
            for fam, lv in _all_cases():
                out = corrupt_risk(risk, hazard, valid, fam, lv, np.random.default_rng(0))
                self.assertEqual(out.shape, risk.shape, f"{name} {fam}|{lv}")
                self.assertTrue(np.all(np.isfinite(out[valid])), f"{name} {fam}|{lv}")
                self.assertTrue(np.array_equal(out[~valid], risk[~valid], equal_nan=True))


class TestSafeFill(unittest.TestCase):
    def test_no_valid_nonhazard_gives_zero(self):
        risk = np.ones((8, 8), dtype=np.float32)
        hazard = np.ones((8, 8), dtype=bool)
        valid = np.ones((8, 8), dtype=bool)
        self.assertEqual(safe_fill_value(risk, hazard, valid), 0.0)

    def test_median_over_valid_nonhazard_only(self):
        risk = np.array([[0.1, 0.3, 0.9, 1.0]], dtype=np.float32)
        hazard = np.array([[False, False, False, True]])
        valid = np.array([[True, True, False, True]])
        self.assertAlmostEqual(safe_fill_value(risk, hazard, valid), 0.2, places=6)

    def test_accepts_non_bool_masks(self):
        risk = np.array([[0.1, 0.3, 0.9, 1.0]], dtype=np.float32)
        hazard = np.array([[0, 0, 0, 1]], dtype=np.uint8)
        valid = np.array([[1, 1, 0, 1]], dtype=np.uint8)
        self.assertAlmostEqual(safe_fill_value(risk, hazard, valid), 0.2, places=6)


if __name__ == "__main__":
    unittest.main()
