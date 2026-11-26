"""
Pixel-level baseline helpers (fix plan 5.4).

Run from project root:
    python -m unittest tests.test_pixel_baselines -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.pixel_baselines import (
    TEXTURE_FEATURES,
    recall_at_fpr,
    sample_pixels,
    texture_features,
)


class TestTextureFeatures(unittest.TestCase):
    def test_shape_and_finite(self):
        img = np.random.default_rng(0).uniform(size=(64, 64)).astype(np.float32)
        f = texture_features(img)
        self.assertEqual(f.shape, (64, 64, len(TEXTURE_FEATURES)))
        self.assertTrue(np.isfinite(f).all())

    def test_flat_image_has_zero_texture(self):
        f = texture_features(np.full((32, 32), 0.4, dtype=np.float32))
        means = [TEXTURE_FEATURES.index("intensity"), TEXTURE_FEATURES.index("mean15")]
        # atol: scipy gaussian_laplace kernel truncation leaves ~7e-5 on a constant image
        self.assertTrue(np.allclose(np.delete(f, means, axis=-1), 0, atol=1e-4))
        self.assertTrue(np.allclose(f[..., means], 0.4))


class TestSampling(unittest.TestCase):
    def test_only_valid_pixels_and_deterministic(self):
        valid = np.zeros((50, 50), bool)
        valid[10:20, 10:20] = True
        a = sample_pixels(valid, 30, np.random.default_rng(0))
        b = sample_pixels(valid, 30, np.random.default_rng(0))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(valid.ravel()[a].all())
        self.assertEqual(len(np.unique(a)), 30)

    def test_fewer_valid_than_requested(self):
        valid = np.zeros((10, 10), bool)
        valid[0, :5] = True
        self.assertEqual(len(sample_pixels(valid, 30, np.random.default_rng(0))), 5)


class TestRecallAtFpr(unittest.TestCase):
    def test_perfect_and_known(self):
        y = np.array([0, 0, 0, 0, 1, 1])
        self.assertEqual(recall_at_fpr(np.array([0, .1, .2, .3, .9, .8]), y, 0.0), 1.0)
        s = np.array([.9, .1, .2, .3, .8, .05])     # one negative scores highest
        self.assertEqual(recall_at_fpr(s, y, 0.25), 0.5)
        self.assertEqual(recall_at_fpr(s, y, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
