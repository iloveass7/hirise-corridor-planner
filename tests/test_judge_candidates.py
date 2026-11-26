"""
Judge candidates and leak-safe maps (src/planning/judge_candidates.py; corridor-judge plan Task 2, D038).

All tests use stub mappers: no CNN is loaded and no tile is read.

Run from project root:
    python -m unittest tests.test_judge_candidates -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.cnn_maps import FOLD_CKPT, FULL_CKPT
from src.evaluation.path_scoring import pixel_cost_grid
from src.planning.corridor import build_coarse_graph, corridor_mask, grid_partition
from src.planning.judge_candidates import (JUDGE_VARIANTS, MC_PASSES, MC_SEED, Cand, cnn_cost, corridor_nodes,
                                           judge_maps, plan_candidate, variant_key, variant_plans)
from src.planning.risk_costs import FAMILIES, cautious_cost, risk_map, scale_mult

PARAMS = {"risk_exp_scale": 3.0, "risk_weight": 0.6, "dist_weight": 0.25}
ALIAS = "Craters_003125"          # fold 0 of results/tables/oof_cnn_folds.csv


class StubMapper:
    """Records the ckpt of every prob / prob_mc call; prob_stack (the ensemble) is forbidden."""

    def __init__(self):
        self.prob_ckpts, self.mc_calls = [], []

    def prob(self, image, ckpt):
        self.prob_ckpts.append(ckpt)
        return np.full(image.shape, 0.3, np.float32)

    def prob_mc(self, image, ckpt, n=10, seed=0):
        self.mc_calls.append((ckpt, n, seed))
        rng = np.random.default_rng(seed)
        return rng.uniform(0, 1, (n,) + image.shape).astype(np.float32)

    def prob_stack(self, image, ckpts):
        raise AssertionError("prob_stack (ensemble) must never be called by the judge")


def edge_weights(cg):
    return {(a, b): d["w"] for a, b, d in cg.G.edges(data=True)}


class TestVariants(unittest.TestCase):
    def test_variants_are_the_11_single_cnn_variants(self):
        self.assertEqual(len(JUDGE_VARIANTS), 11)
        self.assertEqual({f for f, _ in JUDGE_VARIANTS}, {"base", "scale", "ucb_mc"})
        for f, k in JUDGE_VARIANTS:
            self.assertIn(k, FAMILIES[f])
        self.assertEqual(JUDGE_VARIANTS[0], ("base", 1.0))
        self.assertEqual([k for f, k in JUDGE_VARIANTS if f == "scale"], [1.5, 2.0, 3.0, 4.0, 6.0])
        self.assertEqual([k for f, k in JUDGE_VARIANTS if f == "ucb_mc"], [0.5, 1.0, 2.0, 4.0, 8.0])
        self.assertEqual(variant_key("ucb_mc", 0.5), "ucb_mc|0.5|k1")
        self.assertEqual(variant_key("base", 1.0), "base|1|k1")


class TestJudgeMaps(unittest.TestCase):
    img = np.zeros((16, 16), np.float32)

    def test_judge_maps_refuses_test_split(self):
        stub = StubMapper()
        with self.assertRaises(ValueError):
            judge_maps(self.img, ALIAS, "test", stub)
        self.assertEqual(stub.prob_ckpts + stub.mc_calls, [])

    def test_train_maps_use_fold_ckpt_only(self):
        stub = StubMapper()
        maps = judge_maps(self.img, ALIAS, "train", stub)
        fold0 = FOLD_CKPT.format(k=0)
        seen = stub.prob_ckpts + [c for c, _, _ in stub.mc_calls]
        self.assertTrue(seen)
        self.assertTrue(all(c == fold0 for c in seen), seen)
        self.assertNotIn(FULL_CKPT, seen)
        self.assertEqual(set(maps), {"p_full", "p_mc", "s_mc"})

    def test_val_maps_use_pipeline_ckpt(self):
        stub = StubMapper()
        judge_maps(self.img, "Whatever_000001", "val", stub)
        seen = stub.prob_ckpts + [c for c, _, _ in stub.mc_calls]
        self.assertTrue(seen)
        self.assertTrue(all(c == FULL_CKPT for c in seen), seen)
        self.assertEqual(stub.mc_calls, [(FULL_CKPT, 10, 0)])
        self.assertEqual((MC_PASSES, MC_SEED), (10, 0))

    def test_mc_maps_are_mean_and_std_of_passes(self):
        maps = judge_maps(self.img, "X", "val", StubMapper())
        mc = StubMapper().prob_mc(self.img, FULL_CKPT, 10, 0)
        np.testing.assert_array_equal(maps["p_mc"], mc.mean(0))
        np.testing.assert_array_equal(maps["s_mc"], mc.std(0))


class TestCorridorNodes(unittest.TestCase):
    def test_corridor_nodes_matches_mask(self):
        pm = grid_partition((64, 64), 16)
        cg = build_coarse_graph(pm, np.ones((64, 64)))
        nodes = corridor_nodes(cg.nbr, {5}, 1)
        self.assertEqual(nodes.dtype, np.int64)
        self.assertTrue(np.all(np.diff(nodes) > 0))
        self.assertTrue(np.array_equal(np.isin(pm, nodes), corridor_mask(pm, cg.nbr, {5}, 1)))
        self.assertTrue(np.array_equal(corridor_nodes(cg.nbr, {5}, 0), np.array([5])))


class TestPlans(unittest.TestCase):
    def _maps(self, shape=(32, 32)):
        rng = np.random.default_rng(1)
        return {"p_full": rng.uniform(0, 1, shape).astype(np.float32),
                "p_mc": rng.uniform(0, 1, shape).astype(np.float32),
                "s_mc": rng.uniform(0, 0.3, shape).astype(np.float32)}

    def test_base_cost_equals_e026_cost_pred(self):
        p = np.random.default_rng(0).uniform(0, 1, (32, 32)).astype(np.float32)
        pm = grid_partition((32, 32), 16)
        plans = variant_plans(pm, {"p_full": p, "p_mc": p, "s_mc": p}, PARAMS)
        self.assertEqual(list(plans), [variant_key(f, k) for f, k in JUDGE_VARIANTS])
        np.testing.assert_array_equal(plans["base|1|k1"][0], pixel_cost_grid(p, np.isfinite(p), PARAMS))

    def test_costs_match_riskaverse_p1_code_path(self):
        # scripts/riskaverse_p1.py lines 143-145 (inline in run_plan, so not importable):
        #   cost = cautious_cost(risk_map(f, maps, k), params, scale_mult(f, k))
        #   plans[(f, k)] = (cost, build_coarse_graph(pm, cost))
        m = self._maps()
        pm = grid_partition((32, 32), 16)
        plans = variant_plans(pm, m, PARAMS)
        for f, k in (("scale", 3.0), ("ucb_mc", 2.0)):
            ref = cautious_cost(risk_map(f, m, k), PARAMS, scale_mult(f, k))
            cost, cg = plans[variant_key(f, k)]
            np.testing.assert_array_equal(cost, ref)
            ref_cg = build_coarse_graph(pm, ref)       # coarse graph on the variant's OWN cost
            self.assertEqual(cg.nbr, ref_cg.nbr)
            self.assertEqual(edge_weights(cg), edge_weights(ref_cg))
        # and against the formulas written out by hand
        r = np.clip(m["p_mc"].astype(np.float64) + 2.0 * m["s_mc"], 0, 1)
        np.testing.assert_array_equal(plans["ucb_mc|2|k1"][0], pixel_cost_grid(r, np.isfinite(r), PARAMS))
        pf = m["p_full"].astype(np.float64)
        np.testing.assert_array_equal(plans["scale|3|k1"][0],
                                     pixel_cost_grid(pf, np.isfinite(pf), {**PARAMS, "risk_exp_scale": 9.0}))

    def test_plan_candidate_found_and_scored(self):
        cost = np.ones((32, 32))
        pm = grid_partition((32, 32), 16)
        cg = build_coarse_graph(pm, cost)
        c = plan_candidate(pm, cost, cg, (2, 2), (29, 29), "base|1|k1")
        self.assertIsInstance(c, Cand)
        self.assertEqual(c.path[0], (2, 2))
        self.assertEqual(c.path[-1], (29, 29))
        self.assertTrue(np.isin(pm[tuple(np.array(c.path).T)], c.nodes).all())
        self.assertEqual(c.area_px, int(np.isin(pm, c.nodes).sum()))
        self.assertTrue(np.isfinite(c.own_cost))
        self.assertTrue(np.isfinite(cnn_cost(c.path, cost)))

    def test_not_found_candidate(self):
        cost = np.ones((32, 32))
        cost[:, 16] = np.inf
        pm = grid_partition((32, 32), 16)
        cg = build_coarse_graph(pm, cost)
        c = plan_candidate(pm, cost, cg, (5, 2), (5, 29), "base|1|k1")
        self.assertIsNone(c.path)
        self.assertTrue(np.isnan(cnn_cost(None, cost)))


if __name__ == "__main__":
    unittest.main()
