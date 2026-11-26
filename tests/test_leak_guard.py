"""
D017 / K029: build_graph must not use the DEM risk target to place superpixels by default.
Synthetic tiles only — no checkpoints or GPU needed.

Run from project root:
    python -m unittest tests.test_leak_guard -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph.graph_builder import build_graph


def _tile(seed=0, size=128):
    rng = np.random.default_rng(seed)
    image = rng.random((size, size)).astype(np.float32)
    h_learned = np.zeros((size, size), np.float32)
    h_learned[:, : size // 2] = 0.9                  # CNN says: left half hazardous
    risk = np.zeros((size, size), np.float32)
    risk[: size // 2, :] = 1.0                        # DEM says: top half hazardous
    return image, h_learned, risk


class TestLeakGuard(unittest.TestCase):
    def test_default_partition_ignores_risk_target(self):
        image, h, risk = _tile()
        with_target = build_graph(image, h, risk_target=risk)
        without = build_graph(image, h, risk_target=None)
        self.assertIs(with_target.graph_stats["use_target_for_slic"], False)
        self.assertTrue(np.array_equal(with_target.pixel_membership.numpy(),
                                       without.pixel_membership.numpy()))
        self.assertTrue(np.array_equal(with_target.x.numpy(), without.x.numpy()))

    def test_explicit_true_is_recorded_and_changes_partition(self):
        image, h, risk = _tile()
        leaky = build_graph(image, h, risk_target=risk, use_target_for_slic=True)
        clean = build_graph(image, h, risk_target=risk)
        self.assertIs(leaky.graph_stats["use_target_for_slic"], True)
        self.assertFalse(np.array_equal(leaky.pixel_membership.numpy(),
                                        clean.pixel_membership.numpy()))

    def test_true_without_target_records_false(self):
        image, h, _ = _tile()
        d = build_graph(image, h, risk_target=None, use_target_for_slic=True)
        self.assertIs(d.graph_stats["use_target_for_slic"], False)


if __name__ == "__main__":
    unittest.main()
