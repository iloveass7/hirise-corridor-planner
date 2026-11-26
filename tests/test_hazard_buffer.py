"""Tests for src/planning/hazard_buffer.py (idea A, D041)."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.map_corruption import _disk  # noqa: E402
from src.planning.hazard_buffer import (BUFFER_KEYS, NONE_KEY, RADII, VARIANT_KEYS, all_masks,  # noqa: E402
                                        buf_key, buffer_masks, buffered_map, conformal_k, coverage_counts,
                                        kth_smallest, pick_best, pick_calibrated)


class TestHazardBuffer(unittest.TestCase):
    def test_variant_order_and_count(self):
        self.assertEqual(len(VARIANT_KEYS), 13)
        self.assertEqual(VARIANT_KEYS[0], NONE_KEY)
        self.assertEqual(VARIANT_KEYS[1], "buf|0.3|0")
        self.assertEqual(VARIANT_KEYS[-1], "buf|0.5|16")
        self.assertEqual(BUFFER_KEYS, VARIANT_KEYS[1:])

    def test_edt_equals_disk_dilation(self):
        rng = np.random.default_rng(3)
        p = rng.random((64, 80)).astype(np.float32) ** 6
        for t in (0.3, 0.5):
            h = p >= t
            for r, g in buffer_masks(p, t).items():
                exp = h if r == 0 else ndimage.binary_dilation(h, structure=_disk(r))
                np.testing.assert_array_equal(g, exp, err_msg=f"t {t} r {r}")

    def test_masks_nested_and_nan_safe(self):
        p = np.zeros((40, 40), np.float32)
        p[20, 20] = 0.9
        p[0, :] = np.nan
        m = buffer_masks(p, 0.5)
        for a, b in zip(RADII, RADII[1:]):
            self.assertTrue(np.all(m[a] <= m[b]))              # larger radius never marks less
        self.assertFalse(m[16][0, :].any())                     # non-finite pixels are never marked
        self.assertEqual(int(m[0].sum()), 1)
        self.assertEqual(int(m[2].sum()), 13)                   # disk r=2: 13 pixels
        empty = buffer_masks(np.zeros((5, 5), np.float32), 0.5)
        self.assertTrue(all(not g.any() for g in empty.values()))

    def test_buffered_map_and_none(self):
        p = np.full((4, 4), 0.2, np.float32)
        g = np.zeros((4, 4), bool)
        g[1, 1] = True
        b = buffered_map(p, g)
        self.assertEqual(b[1, 1], 1.0)
        self.assertEqual(p[1, 1], np.float32(0.2))               # input untouched
        np.testing.assert_array_equal(buffered_map(p, None), p)
        self.assertEqual(set(all_masks(p)), set(VARIANT_KEYS))
        self.assertIsNone(all_masks(p)[NONE_KEY])

    def test_coverage_counts(self):
        haz = np.array([[1, 1, 0], [0, 1, 0]], np.uint8)
        valid = np.array([[1, 1, 1], [1, 0, 1]], bool)
        g = np.array([[1, 0, 0], [0, 1, 1]], bool)
        c = coverage_counts(g, haz, valid)
        self.assertEqual(c, {"n_cov": 1, "n_haz": 2, "n_marked": 2, "n_valid": 5})
        self.assertEqual(coverage_counts(None, haz, valid)["n_cov"], 0)

    def test_conformal_rank(self):
        self.assertEqual(conformal_k(26, 0.1), 2)
        self.assertEqual(conformal_k(7, 0.1), 0)
        self.assertEqual(conformal_k(9, 0.1), 1)
        self.assertEqual(kth_smallest(np.array([0.5, np.nan, 0.2, 0.9]), 2), 0.5)
        self.assertEqual(kth_smallest(np.array([0.5]), 0), -np.inf)
        self.assertTrue(np.isnan(kth_smallest(np.array([0.5]), 2)))

    def test_pick_best_ties(self):
        keys = (NONE_KEY, buf_key(0.3, 0), buf_key(0.3, 2))
        succ = {keys[0]: 0.4, keys[1]: 0.5, keys[2]: 0.5}
        marked = {keys[0]: 0.0, keys[1]: 0.2, keys[2]: 0.1}
        self.assertEqual(pick_best(succ, marked, keys), keys[2])  # tie on success -> smaller marked
        marked[keys[2]] = 0.2
        self.assertEqual(pick_best(succ, marked, keys), keys[1])  # full tie -> lower index

    def test_pick_calibrated(self):
        keys = (buf_key(0.3, 0), buf_key(0.3, 2), buf_key(0.5, 8))
        n = 26
        base = np.linspace(0.3, 1.0, n)
        cov = {keys[0]: base * 0.5, keys[1]: base, keys[2]: np.clip(base + 0.3, 0, 1)}
        cov[keys[0]][0] = np.nan                                  # a location without hazards: excluded
        marked = {keys[0]: 0.05, keys[1]: 0.10, keys[2]: 0.20}
        r = pick_calibrated(cov, marked, 0.5, 0.1, keys)
        self.assertEqual((r["n"], r["k"]), (25, 2))
        # kth (k=2) smallest: keys[1] base[1] = 0.328 < 0.5; keys[2] 0.628 >= 0.5
        self.assertEqual(r["pick"], keys[2])
        r = pick_calibrated(cov, marked, 0.99, 0.1, keys)
        self.assertIsNone(r["pick"])
        self.assertAlmostEqual(r["max_kth"], base[1] + 0.3)


if __name__ == "__main__":
    unittest.main()
