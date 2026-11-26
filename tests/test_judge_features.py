"""
Label-free judge features (src/planning/judge_features.py; corridor-judge plan Task 3, D038).

Synthetic arrays only: no tile, no CNN, no checkpoint is loaded.

Run from project root:
    python -m unittest tests.test_judge_features -v
"""

import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.planning.judge_candidates import JUDGE_VARIANTS, Cand, variant_key
from src.planning.judge_features import (CAND_FEATURES, FORBIDDEN, NODE_FEATURES, UNC_CAND, UNC_NODE,
                                         candidate_features, node_features, pair_node_inputs, pred_view)

KEYS = [variant_key(f, k) for f, k in JUDGE_VARIANTS]


def line(r, c0, c1):
    return [(r, c) for c in range(c0, c1 + 1)]


def synth_tile(seed=0, h=32, w=32):
    """A tile dict with every load_tile key (scripts/corridor_p0.py) + a graph label y; 4 quadrant regions."""
    rng = np.random.default_rng(seed)
    pm = np.zeros((h, w), np.int64)
    pm[:, w // 2:] += 1
    pm[h // 2:, :] += 2
    prob = rng.random((h, w)).astype(np.float32)
    return dict(pm=pm, n=4, prob=prob, hazard=(rng.random((h, w)) > 0.7).astype(np.uint8),
                valid=np.ones((h, w), bool), image=rng.random((h, w)).astype(np.float32),
                cost_true=rng.random((h, w)).astype(np.float32), cost_pred=rng.random((h, w)).astype(np.float32),
                px_m=1.0, node_mean_diff=0.0, y=rng.random(4).astype(np.float32),
                risk=rng.random((h, w)).astype(np.float32))


def maps_from(V):
    s_mc = (0.05 * V["image"]).astype(np.float32)
    return {"p_full": V["prob"], "p_mc": V["prob"], "s_mc": s_mc}


def cands_for(pm, found_idx):
    """11 candidates; those in found_idx get a straight path along row 5, the rest are not found."""
    out = []
    for i, key in enumerate(KEYS):
        if i in found_idx:
            nodes = np.array([0, 1] if i % 2 == 0 else [0, 1, 2], np.int64)
            out.append(Cand(key, line(5, 2, 2 + 6 + i), nodes, int(np.isin(pm, nodes).sum()), 1.0))
        else:
            out.append(Cand(key, None, np.empty(0, np.int64), 0, float("nan") if i % 2 else float("inf")))
    return out


class TestFeatures(unittest.TestCase):
    def test_feature_name_counts(self):
        self.assertEqual(len(NODE_FEATURES), 16)
        self.assertEqual(len(CAND_FEATURES), 24)
        for n in UNC_NODE:
            self.assertIn(n, NODE_FEATURES)
        for n in UNC_CAND:
            self.assertIn(n, CAND_FEATURES)
        self.assertEqual(len(set(NODE_FEATURES)), 16)
        self.assertEqual(len(set(CAND_FEATURES)), 24)
        self.assertEqual(list(NODE_FEATURES[:11]), [f"x{i}" for i in range(11)])
        self.assertEqual(list(CAND_FEATURES[13:]), [f"var:{k}" for k in KEYS])
        self.assertFalse(set(NODE_FEATURES) & FORBIDDEN)
        self.assertFalse(set(CAND_FEATURES) & FORBIDDEN)

    def test_node_features_values(self):
        pm = np.zeros((4, 4), np.int64)
        pm[:, 2:] = 1
        p = np.where(pm == 0, 0.2, 0.8).astype(np.float32)
        s = np.where(pm == 0, 0.01, 0.03).astype(np.float32)
        x = np.random.default_rng(0).random((2, 11)).astype(np.float32)
        out = node_features(x, pm, {"p_full": p, "p_mc": p, "s_mc": s})
        self.assertEqual(out.shape, (2, 16))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out[:, :11], x)
        col = {n: i for i, n in enumerate(NODE_FEATURES)}
        np.testing.assert_allclose(out[:, col["p_max"]], [0.2, 0.8], atol=1e-6)
        np.testing.assert_allclose(out[:, col["p_p90"]], [0.2, 0.8], atol=1e-6)
        np.testing.assert_allclose(out[:, col["s_mc_max"]], [0.01, 0.03], atol=1e-6)
        np.testing.assert_allclose(out[:, col["s_mc_mean"]], [0.01, 0.03], atol=1e-6)
        self.assertAlmostEqual(float(out[:, col["area_frac"]].sum()), 1.0, places=6)

    def test_node_p90_matches_numpy(self):
        rng = np.random.default_rng(3)
        pm = rng.integers(0, 5, (20, 20)).astype(np.int64)
        pm[0, :5] = np.arange(5)                         # every id present
        p = rng.random((20, 20)).astype(np.float32)
        s = rng.random((20, 20)).astype(np.float32)
        out = node_features(np.zeros((5, 11), np.float32), pm, {"p_full": p, "p_mc": p, "s_mc": s})
        col = {n: i for i, n in enumerate(NODE_FEATURES)}
        for r in range(5):
            v = p[pm == r]
            self.assertAlmostEqual(float(out[r, col["p_p90"]]), float(np.percentile(v, 90)), places=5)
            self.assertAlmostEqual(float(out[r, col["p_max"]]), float(v.max()), places=6)
            self.assertAlmostEqual(float(out[r, col["s_mc_mean"]]), float(s[pm == r].mean()), places=5)

    def test_candidate_features_path_stats(self):
        pm = np.zeros((16, 16), np.int64)
        p = np.full((16, 16), 0.6, np.float32)
        s = np.full((16, 16), 0.02, np.float32)
        maps = {"p_full": p, "p_mc": p, "s_mc": s}
        nodes = np.array([0], np.int64)
        base = Cand(KEYS[0], line(3, 1, 11), nodes, 256, 1.0)              # 10 steps of 1 px
        nf = Cand(KEYS[1], None, np.empty(0, np.int64), 0, float("nan"))
        f = candidate_features([base, nf], np.ones((16, 16), np.float32), maps, n_nodes=4, dist_px=10.0)
        self.assertEqual(f.shape, (2, 24))
        self.assertEqual(f.dtype, np.float32)
        col = {n: i for i, n in enumerate(CAND_FEATURES)}
        self.assertEqual(f[0, col["found"]], 1.0)
        self.assertAlmostEqual(float(f[0, col["cnn_haz_frac"]]), 1.0, places=6)
        self.assertAlmostEqual(float(f[0, col["p_mean_path"]]), 0.6, places=6)
        self.assertAlmostEqual(float(f[0, col["p_max_path"]]), 0.6, places=6)
        self.assertAlmostEqual(float(f[0, col["s_mc_mean_path"]]), 0.02, places=6)
        self.assertAlmostEqual(float(f[0, col["len_ratio"]]), 1.0, places=6)
        self.assertAlmostEqual(float(f[0, col["corr_area_frac"]]), 1.0, places=6)
        self.assertAlmostEqual(float(f[0, col["corr_node_frac"]]), 0.25, places=6)
        self.assertEqual(f[0, col["iou_base"]], 1.0)                       # base vs itself
        self.assertAlmostEqual(float(f[0, col["cnn_cost_rel"]]), 0.0, places=6)   # it is the min
        self.assertEqual(f[0, col[f"var:{KEYS[0]}"]], 1.0)
        # not found: all 13 numeric columns zero, one-hot kept
        self.assertEqual(f[1, col["found"]], 0.0)
        np.testing.assert_array_equal(f[1, :13], np.zeros(13, np.float32))
        self.assertEqual(f[1, col[f"var:{KEYS[1]}"]], 1.0)
        self.assertEqual(float(f[1, 13:].sum()), 1.0)

    def test_one_hot_order_literal(self):
        self.assertEqual(list(CAND_FEATURES[13:]), [
            "var:base|1|k1", "var:scale|1.5|k1", "var:scale|2|k1", "var:scale|3|k1", "var:scale|4|k1",
            "var:scale|6|k1", "var:ucb_mc|0.5|k1", "var:ucb_mc|1|k1", "var:ucb_mc|2|k1", "var:ucb_mc|4|k1",
            "var:ucb_mc|8|k1"])

    def test_node_features_checks_region_count(self):
        pm = np.zeros((4, 4), np.int64)
        pm[:, 2:] = 1
        maps = {k: np.zeros((4, 4), np.float32) for k in ("p_full", "p_mc", "s_mc")}
        with self.assertRaises(ValueError):
            node_features(np.zeros((3, 11), np.float32), pm, maps)      # pm.max() + 1 = 2 != 3
        with self.assertRaises(ValueError):
            node_features(np.zeros((1, 11), np.float32), pm, maps)      # pm.max() + 1 = 2 != 1
        self.assertEqual(node_features(np.zeros((2, 11), np.float32), pm, maps).shape, (2, 16))

    def test_path_percentile_cost_norm_smc_max_and_diagonal_len(self):
        col = {n: i for i, n in enumerate(CAND_FEATURES)}
        # ramp along a 21-px row: p = c / 20, s_mc = c / 100
        ramp = np.arange(21) / 20.0
        p = np.zeros((32, 32), np.float32)
        s = np.zeros((32, 32), np.float32)
        p[3, :21] = ramp
        s[3, :21] = np.arange(21) / 100.0
        maps = {"p_full": p, "p_mc": p, "s_mc": s}
        base_cost = np.full((32, 32), 2.0, np.float32)
        c = Cand(KEYS[0], line(3, 0, 20), np.array([0], np.int64), 10, 1.0)    # 20 steps of 1 px
        f = candidate_features([c], base_cost, maps, n_nodes=4, dist_px=20.0)
        self.assertAlmostEqual(float(f[0, col["p_p90_path"]]), float(np.percentile(ramp, 90)), places=6)
        self.assertAlmostEqual(float(f[0, col["p_max_path"]]), 1.0, places=6)
        self.assertAlmostEqual(float(f[0, col["p_mean_path"]]), float(ramp.mean()), places=6)
        self.assertAlmostEqual(float(f[0, col["s_mc_max_path"]]), 0.20, places=6)
        self.assertAlmostEqual(float(f[0, col["s_mc_mean_path"]]), float((np.arange(21) / 100.0).mean()), places=6)
        # cost 2 per px over 20 unit steps = 40; dist 20 -> cnn_cost_norm 2.0
        self.assertAlmostEqual(float(f[0, col["cnn_cost_norm"]]), 2.0, places=6)
        # diagonal path of 10 steps (sqrt 2 each) with dist = 10 px
        d = Cand(KEYS[0], [(i, i) for i in range(11)], np.array([0], np.int64), 10, 1.0)
        fd = candidate_features([d], np.ones((32, 32), np.float32), maps, n_nodes=4, dist_px=10.0)
        self.assertAlmostEqual(float(fd[0, col["len_ratio"]]), np.sqrt(2.0), places=5)
        self.assertAlmostEqual(float(fd[0, col["cnn_cost_norm"]]), 10 * np.sqrt(2.0) / 10.0, places=5)

    def test_candidate_cost_rel_iou_and_hazard_fraction(self):
        p = np.zeros((16, 16), np.float32)
        p[:, 6:] = 0.9                                                      # right part hazardous
        maps = {"p_full": p, "p_mc": p, "s_mc": np.zeros_like(p)}
        base_cost = np.ones((16, 16), np.float32)
        a = Cand(KEYS[0], line(3, 1, 11), np.array([0, 1], np.int64), 100, 1.0)    # 5 safe + 5 haz steps
        b = Cand(KEYS[1], line(3, 1, 21)[:15], np.array([1, 2], np.int64), 100, 1.0)  # 14 steps
        none = Cand(KEYS[2], None, np.empty(0, np.int64), 0, float("nan"))
        f = candidate_features([a, b, none], base_cost, maps, n_nodes=4, dist_px=10.0)
        col = {n: i for i, n in enumerate(CAND_FEATURES)}
        self.assertAlmostEqual(float(f[0, col["cnn_haz_frac"]]), 0.6, places=6)    # arrivals at cols 6..11 of 2..11
        self.assertAlmostEqual(float(f[0, col["cnn_cost_rel"]]), 0.0, places=6)
        self.assertGreater(float(f[1, col["cnn_cost_rel"]]), 0.0)
        self.assertAlmostEqual(float(f[1, col["iou_base"]]), 1.0 / 3.0, places=6)
        self.assertEqual(f[2, col["found"]], 0.0)

    def test_no_found_candidate_cost_rel_zero(self):
        pm = np.zeros((8, 8), np.int64)
        maps = {"p_full": np.zeros((8, 8), np.float32), "p_mc": np.zeros((8, 8), np.float32),
                "s_mc": np.zeros((8, 8), np.float32)}
        c = cands_for(pm, found_idx=set())
        f = candidate_features(c, np.ones((8, 8), np.float32), maps, n_nodes=4, dist_px=5.0)
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_array_equal(f[:, :13], 0.0)
        np.testing.assert_array_equal(f[:, 13:], np.eye(11, dtype=np.float32))

    def test_mixed_found_no_nan_inf(self):
        T = synth_tile()
        V = pred_view(T)
        maps = maps_from(V)
        c = cands_for(V["pm"], found_idx={0, 2, 3, 7, 10})          # nan and inf own_cost on the not-found ones
        base_cost = np.random.default_rng(1).random(V["pm"].shape).astype(np.float32) + 0.1
        f = candidate_features(c, base_cost, maps, n_nodes=V["n"], dist_px=0.0)   # dist guard
        self.assertEqual(f.dtype, np.float32)
        self.assertTrue(np.isfinite(f).all())
        f2 = candidate_features(c, base_cost, maps, n_nodes=V["n"], dist_px=12.0)
        self.assertTrue(np.isfinite(f2).all())
        col = {n: i for i, n in enumerate(CAND_FEATURES)}
        for i in range(11):
            self.assertEqual(f2[i, col["found"]], float(i in {0, 2, 3, 7, 10}))
            if i not in {0, 2, 3, 7, 10}:
                np.testing.assert_array_equal(f2[i, :13], 0.0)

    def test_pair_node_inputs(self):
        cen = np.array([[0, 0], [30, 40], [0, 100]], np.float32)           # (y, x)
        out = pair_node_inputs(cen, 0, 2, (0, 0), (0, 100))
        self.assertEqual(out.shape, (3, 4))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out[:, 0], [1, 0, 0])
        np.testing.assert_array_equal(out[:, 1], [0, 0, 1])
        np.testing.assert_allclose(out[:, 2], np.array([0, 50, 100]) / 512, atol=1e-6)
        np.testing.assert_allclose(out[:, 3], np.array([100, np.hypot(30, 60), 0]) / 512, atol=1e-6)

    def test_signatures_take_no_truth(self):
        for fn in (node_features, candidate_features, pair_node_inputs):
            names = set(inspect.signature(fn).parameters)
            self.assertFalse(names & FORBIDDEN, (fn.__name__, names & FORBIDDEN))

    def test_pred_view_drops_truth(self):
        T = synth_tile()
        T.update({k: np.zeros(1) for k in FORBIDDEN})
        V = pred_view(T)
        self.assertFalse(set(V) & FORBIDDEN)
        self.assertIn("pm", V)
        self.assertIn("prob", V)
        self.assertIn("hazard", T)                                          # the input was not mutated

    def test_features_invariant_to_truth(self):
        def compute(T):
            V = pred_view(T)
            maps = maps_from(V)
            x = np.random.default_rng(5).random((V["n"], 11)).astype(np.float32)
            nf = node_features(x, V["pm"], maps)
            cf = candidate_features(cands_for(V["pm"], {0, 1, 4, 9}), V["cost_pred"], maps, V["n"], 20.0)
            cen = np.array([[2, 2], [2, 20], [20, 2], [20, 20]], np.float32)
            pn = pair_node_inputs(cen, 0, 3, (2, 2), (20, 20))
            return nf, cf, pn

        T = synth_tile()
        ref = compute(T)
        T2 = synth_tile()
        T2["hazard"] = 1 - T2["hazard"]
        T2["valid"][:] = False
        T2["risk"][:] = 1
        T2["cost_true"][:] = 7.0
        T2["y"][:] = 1.0
        for a, b in zip(ref, compute(T2)):
            self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
