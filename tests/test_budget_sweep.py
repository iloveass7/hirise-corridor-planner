"""
Budget scale + size-matched uniform SLIC (final-pipeline plan, Task 1).

Run from project root:
    python -m unittest tests.test_budget_sweep -v
"""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import label as cc_label

from src.graph.adaptive_slic import (
    adaptive_slic_segmentation,
    continuous_node_budget,
)
from src.graph.graph_builder import build_graph


def _synthetic_tile(seed: int = 0, size: int = 512):
    rng = np.random.default_rng(seed)
    img = gaussian_filter(rng.random((size, size)), 4).astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min())
    h = gaussian_filter(rng.random((size, size)), 40).astype(np.float32)
    h = (h - h.min()) / (h.max() - h.min())
    return img, h


def _load_precompute():
    spec = importlib.util.spec_from_file_location(
        "precompute_graphs_under_test", ROOT / "scripts" / "precompute_graphs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBudget(unittest.TestCase):
    def test_scale_one_is_identical(self):
        c = np.random.default_rng(0).random((16, 16)).astype(np.float32)
        a = continuous_node_budget(c)
        b = continuous_node_budget(c, budget_scale=1.0)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(a.dtype, b.dtype)

    def test_budget_scale_min_one_per_block(self):
        b = continuous_node_budget(np.zeros((16, 16), np.float32), budget_scale=0.5)
        self.assertTrue((b == 1).all())

    def test_budget_scale_doubles(self):
        b = continuous_node_budget(np.ones((16, 16), np.float32), budget_scale=2.0)
        self.assertTrue((b == 8).all())


class TestUniformMatched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img, cls.h = _synthetic_tile(0)

    def test_uniform_matched_count(self):
        for s in (1.0, 2.0):
            _, _, st_ad = adaptive_slic_segmentation(
                self.h, self.img, budget_scale=s, allocation="adaptive")
            lab, _, st_un = adaptive_slic_segmentation(
                self.h, self.img, budget_scale=s, allocation="uniform_matched")
            n_ad = st_ad["total_nodes"]
            n_un = len(np.unique(lab))
            self.assertLessEqual(abs(n_un - n_ad) / n_ad, 0.10, (s, n_ad, n_un))
            self.assertEqual(st_un["n_nodes"], n_un)
            self.assertEqual(st_un["n_nodes_adaptive_matched"], n_ad)
            self.assertEqual(st_un["allocation"], "uniform_matched")
            self.assertEqual(st_un["budget_scale"], s)
            self.assertIn("uniform_attempts", st_un)

    def test_uniform_matched_is_connected(self):
        lab, _, _ = adaptive_slic_segmentation(
            self.h, self.img, budget_scale=2.0, allocation="uniform_matched")
        for sp in np.unique(lab):
            _, n = cc_label(lab == sp, return_num=True, connectivity=1)
            self.assertEqual(n, 1, f"label {sp} has {n} components")

    def test_uniform_slic_seconds(self):
        # uniform_matched: uniform-only SLIC time, > 0 and below the whole call's slic_seconds
        _, _, st_un = adaptive_slic_segmentation(
            self.h, self.img, budget_scale=1.0, allocation="uniform_matched")
        self.assertIn("uniform_slic_seconds", st_un)
        self.assertGreater(st_un["uniform_slic_seconds"], 0.0)
        self.assertLess(st_un["uniform_slic_seconds"], st_un["slic_seconds"])
        # adaptive: no such key, the other stats keys are unchanged
        _, _, st_ad = adaptive_slic_segmentation(self.h, self.img)
        self.assertNotIn("uniform_slic_seconds", st_ad)
        self.assertEqual(set(st_ad), {
            "total_nodes", "tier_counts", "budget_total", "n_refined", "n_segments_coarse",
            "allocation", "budget_scale", "n_nodes_adaptive_matched", "n_nodes", "slic_seconds"})

    def test_unknown_allocation_raises(self):
        with self.assertRaises(ValueError):
            adaptive_slic_segmentation(self.h, self.img, allocation="nope")


class TestGraphDefaults(unittest.TestCase):
    def test_default_graph_unchanged(self):
        img, h = _synthetic_tile(1)
        a = build_graph(img, h)
        b = build_graph(img, h, budget_scale=1.0, allocation="adaptive")
        self.assertTrue((a.pixel_membership == b.pixel_membership).all())
        self.assertTrue((a.x == b.x).all())


class TestPrecomputeFlags(unittest.TestCase):
    def test_precompute_flags_default(self):
        mod = _load_precompute()
        args = mod.parse_args(["--cnn_ckpt", "x.pt"])
        self.assertEqual(args.budget_scale, 1.0)
        self.assertEqual(args.allocation, "adaptive")

    def test_stats_csv_columns(self):
        mod = _load_precompute()
        ad = {"total_nodes": 5, "n_refined": 0, "stem": "s0", "split": "val", "allocation": "adaptive",
              "budget_scale": 1.0, "n_nodes_adaptive_matched": 5, "n_nodes": 5, "cnn_seconds": 0.1,
              "slic_seconds": 0.2, "graph_seconds": 0.3, "n_edges": 9}
        cols_ad = mod.stats_fieldnames([ad])
        self.assertEqual(cols_ad, ["total_nodes", "n_refined", "stem", "split", *mod.SWEEP_COLS])
        un = {**ad, "allocation": "uniform_matched", "uniform_attempts": 1, "uniform_slic_seconds": 0.05}
        cols_un = mod.stats_fieldnames([un])
        self.assertEqual(cols_un, cols_ad + ["uniform_slic_seconds"])     # appended, others keep their place
        # a real uniform_matched graph carries it in graph_stats, so it reaches the csv header
        img, h = _synthetic_tile(2)
        gs = build_graph(img, h, allocation="uniform_matched").graph_stats
        self.assertGreater(gs["uniform_slic_seconds"], 0.0)
        flat = {k: v for k, v in gs.items() if not isinstance(v, dict)}
        self.assertEqual(mod.stats_fieldnames([flat])[-1], "uniform_slic_seconds")
        self.assertNotIn("uniform_slic_seconds", build_graph(img, h).graph_stats)

    def test_budget_scale_must_be_positive(self):
        mod = _load_precompute()
        with self.assertRaises(SystemExit):
            mod.parse_args(["--cnn_ckpt", "x.pt", "--budget_scale", "0"])


if __name__ == "__main__":
    unittest.main()
