"""
Regression tests for the final-review fix pass (fix plan executor, 2026-10-11).

Run from project root:
    python -m unittest tests.test_review_fixes -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torch_geometric.data import Data


class TestGraphFlagThresholdIsSeparateKey(unittest.TestCase):
    """Review I3: graph feature 9 must not move when the decision threshold (6.2) changes."""

    def test_feature9_reads_its_own_frozen_key(self):
        import yaml
        from src.data.hazard_rule import BASE_CONFIG, load_graph_flag_threshold
        from src.graph import node_features
        h = yaml.safe_load(open(BASE_CONFIG))["hazard"]
        self.assertIn("graph_hazard_flag_threshold", h)
        self.assertEqual(load_graph_flag_threshold(), 0.7)
        self.assertEqual(node_features.HAZARD_THRESHOLD, load_graph_flag_threshold())


class TestPipelineUsesConfigHeuristic(unittest.TestCase):
    """Review I4: the end-to-end pipeline must not use the inadmissible legacy heuristic."""

    def test_pipeline_planner_is_admissible(self):
        from src.pipeline import make_planner
        p = make_planner()
        self.assertEqual(p.heuristic, "admissible")
        self.assertEqual(p.heuristic_weight, 1.0)


class TestPrecomputeNeedsExplicitCnn(unittest.TestCase):
    """Review I5: no silent default to the test-selected cnn_best.pt."""

    def test_missing_cnn_ckpt_raises(self):
        from scripts.precompute_graphs import precompute_graphs
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                precompute_graphs(cnn_ckpt=None, split_filter="val", limit=0, out_dir=d)


class TestStrictSuccess(unittest.TestCase):
    """Review minor 3 (upgraded): a path through NoData is not a verified safe path."""

    def test_invalid_pixels_break_strict_success(self):
        from src.evaluation.path_scoring import pixel_cost_grid, score_path
        risk = np.zeros((16, 16), dtype=np.float32)
        valid = np.ones((16, 16), bool)
        valid[5, 3:6] = False
        haz = np.zeros((16, 16), np.uint8)
        c = pixel_cost_grid(risk, valid, {"risk_weight": 0.6, "dist_weight": 0.25, "risk_exp_scale": 3.0})
        s = score_path([(5, 0), (5, 15)], c, haz, valid)
        self.assertEqual(s["success"], 1.0)
        self.assertEqual(s["success_strict"], 0.0)
        s2 = score_path([(10, 0), (10, 15)], c, haz, valid)
        self.assertEqual(s2["success_strict"], 1.0)


class TestTrueNodeInputs(unittest.TestCase):
    """Review I1: the planner reference must be available on the same scale as probability maps."""

    def test_mean_risk_and_hazard_fraction(self):
        from src.evaluation.path_scoring import true_node_inputs
        d = Data(y=torch.tensor([0.4, float("nan"), 0.9]),
                 y_haz_frac=torch.tensor([0.0, float("nan"), 0.75]))
        t = true_node_inputs(d)
        np.testing.assert_allclose(t["planner"], [0.4, 1.0, 0.9])
        np.testing.assert_allclose(t["planner_frac"], [0.0, 1.0, 0.75])
        self.assertEqual(t["planner"].dtype, np.float32)


class TestExcludeLocations(unittest.TestCase):
    """DTM-quality exclusions (K022): train_gnn can drop whole locations."""

    def test_load_graph_split_skips_excluded_aliases(self):
        from scripts.train_gnn import load_graph_split
        with tempfile.TemporaryDirectory() as d:
            sd = Path(d) / "train"
            sd.mkdir()
            for stem in ("Volcanic_006712_r0_c0", "Volcanic_0067120_r0_c0", "Craters_003125_r0_c0"):
                g = Data(x=torch.zeros(2, 11), edge_index=torch.tensor([[0], [1]]), y=torch.zeros(2))
                torch.save(g, str(sd / f"{stem}.pt"))
            gs = load_graph_split(Path(d), "train", exclude_locations=["Volcanic_006712"])
            self.assertEqual(len(gs), 2)          # exact alias match only, not prefix


if __name__ == "__main__":
    unittest.main()
