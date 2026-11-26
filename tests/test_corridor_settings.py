"""
Corridor cost settings, --keys subsets and the clean timing mode (scripts/corridor_p0.py;
final-pipeline plan Task 2).

Run from project root (CPU):
    CUDA_VISIBLE_DEVICES=-1 python -m unittest tests.test_corridor_settings -v
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.corridor_p0 as cp
from src.evaluation.path_scoring import pixel_cost_grid
from src.planning.astar import load_planning_config
from src.planning.corridor import grid_partition


def _synthetic_T(seed=0, H=48, W=48):
    rng = np.random.default_rng(seed)
    prob = rng.uniform(0.0, 1.0, (H, W)).astype(np.float32)
    prob[:4, :4] = 0.0
    prob[-4:, -4:] = 0.9
    image = rng.uniform(0.0, 1.0, (H, W)).astype(np.float32)
    valid = np.ones((H, W), bool)
    return {"prob": prob, "image": image, "valid": valid}


class _FakeMcMapper:
    def __init__(self, stack):
        self.stack = stack
        self.calls = []

    def prob(self, image, ckpt):
        return self.stack[0]

    def prob_mc(self, image, ckpt, n=10, seed=0):
        self.calls.append((ckpt, n, seed))
        return self.stack


class TestCostSettings(unittest.TestCase):
    def setUp(self):
        self.params = load_planning_config()

    def test_cost_setting_base_is_default(self):
        T = _synthetic_T()
        got = cp.cost_pred_for(T, None, "ck.pt", "base", 1.0, self.params)
        want = pixel_cost_grid(T["prob"], np.isfinite(T["prob"]), self.params)
        self.assertEqual(got.dtype, want.dtype)
        self.assertTrue(np.array_equal(got, want))                     # bit for bit
        self.assertEqual(got.tobytes(), want.tobytes())

    def test_scale_half_lowers_risk_cost(self):
        T = _synthetic_T()
        c_half = cp.cost_pred_for(T, None, "ck.pt", "scale", 0.5, self.params)
        c_base = cp.cost_pred_for(T, None, "ck.pt", "base", 1.0, self.params)
        c_four = cp.cost_pred_for(T, None, "ck.pt", "scale", 4.0, self.params)
        risky, safe = (-1, -1), (0, 0)                                 # p = 0.9 and p = 0
        self.assertLess(c_half[risky], c_base[risky])
        self.assertLess(c_base[risky], c_four[risky])
        self.assertEqual(c_half[safe], c_base[safe])
        self.assertEqual(c_four[safe], c_base[safe])

    def test_ucb_mc_uses_mean_plus_kappa_std(self):
        rng = np.random.default_rng(3)
        stack = rng.uniform(0.0, 1.0, (10, 32, 32)).astype(np.float32)
        T = {"prob": stack[0], "image": np.zeros((32, 32), np.float32), "valid": np.ones((32, 32), bool)}
        m = _FakeMcMapper(stack)
        got = cp.cost_pred_for(T, m, "ck.pt", "ucb_mc", 1.0, self.params)
        self.assertEqual(m.calls, [("ck.pt", 10, 0)])
        r = np.clip(stack.mean(0).astype(np.float64) + 1.0 * stack.std(0), 0.0, 1.0)
        want = pixel_cost_grid(r, np.isfinite(r), self.params)
        np.testing.assert_allclose(got, want, rtol=0, atol=0)
        # a larger kappa raises the cost wherever the MC std is non-zero
        got2 = cp.cost_pred_for(T, _FakeMcMapper(stack), "ck.pt", "ucb_mc", 2.0, self.params)
        self.assertTrue(np.all(got2 >= got))

    def test_unknown_family_rejected(self):
        with self.assertRaises(ValueError):
            cp.cost_pred_for(_synthetic_T(), None, "ck.pt", "mean", 1.0, self.params)


class _StubGraph:
    def __init__(self, pm, x5, stats):
        import torch
        self.graph_stats = stats
        self.pixel_membership = torch.from_numpy(pm.astype(np.int16))
        x = np.zeros((x5.shape[0], 11), np.float32)
        x[:, 5] = x5
        self.x = torch.from_numpy(x)


class TestLoadTileSetting(unittest.TestCase):
    """The node-mean check uses the plain CNN map; only the planning cost changes."""

    def test_load_tile_applies_setting_after_node_mean_check(self):
        import torch
        params = load_planning_config()
        rng = np.random.default_rng(5)
        stack = rng.uniform(0.0, 1.0, (10, 16, 16)).astype(np.float32)
        p_full = stack[0]
        pm = grid_partition((16, 16), 4)
        n = int(pm.max()) + 1
        x5 = np.bincount(pm.ravel(), p_full.astype(np.float64).ravel(), n) / np.bincount(pm.ravel(), minlength=n)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "val").mkdir()
            for nm, a in (("risk", np.zeros((16, 16), np.float32)), ("valid", np.ones((16, 16), bool)),
                          ("haz", np.zeros((16, 16), np.uint8)), ("img", np.zeros((16, 16), np.float32))):
                np.save(td / f"{nm}.npy", a)
            rec = {"alias": "Craters_017719", "risk_npy": str(td / "risk.npy"), "valid_npy": str(td / "valid.npy"),
                   "hazard_npy": str(td / "haz.npy"), "image_npy": str(td / "img.npy")}
            torch.save(_StubGraph(pm, x5, {"use_target_for_slic": False}), str(td / "val" / "t0.pt"))
            cfg = dict(cp.SETS["val"], graph_dir=str(td))
            T0 = cp.load_tile(cfg, rec, "t0", _FakeMcMapper(stack), params)
            self.assertTrue(np.array_equal(T0["cost_pred"], pixel_cost_grid(p_full, np.isfinite(p_full), params)))
            m = _FakeMcMapper(stack)
            T1 = cp.load_tile(cfg, rec, "t0", m, params, "e019", "ucb_mc", 1.0)
            self.assertEqual(m.calls, [("checkpoints/cnn_v3clean_s42_best.pt", 10, 0)])   # tile_ckpt
            self.assertTrue(np.array_equal(T1["prob"], p_full))                          # map unchanged
            self.assertEqual(T1["node_mean_diff"], T0["node_mean_diff"])
            want = cp.cost_pred_for(T0, _FakeMcMapper(stack), "x", "ucb_mc", 1.0, params)
            self.assertTrue(np.array_equal(T1["cost_pred"], want))
            self.assertFalse(np.array_equal(T1["cost_pred"], T0["cost_pred"]))
            self.assertTrue(np.array_equal(T1["cost_true"], T0["cost_true"]))            # oracle cost kept


class TestKeys(unittest.TestCase):
    def _tile(self):
        params = load_planning_config()
        rng = np.random.default_rng(1)
        H = W = 48
        prob = rng.uniform(0.0, 1.0, (H, W)).astype(np.float32)
        risk = np.clip(prob + rng.normal(0, 0.1, (H, W)), 0, 1).astype(np.float32)
        valid = np.ones((H, W), bool)
        pm = grid_partition((H, W), 30)
        return {"pm": pm, "n": int(pm.max()) + 1, "prob": prob, "image": prob, "valid": valid,
                "hazard": (risk > 0.8).astype(np.uint8), "cost_true": pixel_cost_grid(risk, valid, params),
                "cost_pred": pixel_cost_grid(prob, np.isfinite(prob), params), "px_m": 0.25}

    def test_keys_subset(self):
        T = self._tile()
        cgs = [(name, cg, T["cost_true"] if name == "true" else T["cost_pred"]) for name, cg in cp.build_coarse(T)]
        s, g = (2, 3), (45, 44)
        row = cp.plan_pair(T, cgs, s, g, keys={"oracle", "sp_k1"})
        prefixes = {c.split("|")[0] for c in row}
        self.assertEqual(prefixes, {"oracle", "sp_k1", "sp"})
        self.assertEqual({c for c in row if c.startswith("sp|")}, {"sp|coarse_s", "sp|n_hops"})
        self.assertEqual([c for c in row if c.startswith("sp_k1|")], [f"sp_k1|{m}" for m in cp.METRICS])
        full = cp.plan_pair(T, cgs, s, g)
        for c in row:                                                   # same values as the full run
            if not c.endswith(("_s", "search_s")):
                self.assertEqual(row[c], full[c], c)
        self.assertEqual({c.split("|")[0] for c in full}, set(cp.KEYS) | {"true", "sp", "grid"})
        # only the coarse graphs a requested key needs are built / searched
        self.assertEqual(cp.coarse_needed(["oracle", "px", "sp_k1", "grid_k1"]), (("sp", "grid"), ("sp", "grid")))
        self.assertEqual(cp.coarse_needed(["oracle", "oc_k0"]), (("sp",), ()))
        self.assertEqual(cp.coarse_needed(None), (cp.COARSE, cp.COARSE))
        names = [n for n, _ in cp.build_coarse(T, ("sp",))]
        self.assertEqual(names, ["sp"])
        row2 = cp.plan_pair(T, [c for c in cgs if c[0] == "sp"], s, g, keys={"oracle", "px", "sp_k1"})
        self.assertIn("px|haz_mean_prob", row2)
        self.assertEqual(row2["sp_k1|success"], full["sp_k1|success"])

    def test_length_m_metric(self):
        T = self._tile()
        cgs = [(name, cg, T["cost_true"] if name == "true" else T["cost_pred"]) for name, cg in cp.build_coarse(T)]
        row = cp.plan_pair(T, cgs, (2, 3), (45, 44))
        self.assertEqual(cp.METRICS[-1], "length_m")
        self.assertGreater(row["oracle|length_m"], 0.0)
        self.assertAlmostEqual(row["px|length_m"] / T["px_m"] / row["px|length_ratio"],
                               row["oracle|length_m"] / T["px_m"], places=6)


class TestFlags(unittest.TestCase):
    def test_flags_default(self):
        a = cp.build_parser().parse_args(["--mode", "plan", "--out_prefix", "x"])
        self.assertEqual((a.cost_family, a.cost_knob, a.setting_name, a.keys, a.force_timing),
                         ("base", 1.0, "base", None, False))
        a = cp.build_parser().parse_args(["--mode", "plan", "--out_prefix", "x", "--cost_family", "ucb_mc",
                                          "--cost_knob", "2", "--setting_name", "unc", "--keys", "oracle,px,sp_k1"])
        self.assertEqual((a.cost_family, a.cost_knob, a.setting_name), ("ucb_mc", 2.0, "unc"))
        self.assertEqual(cp.parse_keys(a.keys), ["oracle", "px", "sp_k1"])
        with self.assertRaises(SystemExit):
            cp.parse_keys("oracle,nope")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cp.build_parser().parse_args(["--mode", "plan", "--out_prefix", "x", "--cost_family", "mean"])


class TestBusyCheck(unittest.TestCase):
    def setUp(self):
        self._orig = cp._process_probe

    def tearDown(self):
        cp._process_probe = self._orig

    def _probe(self, gpu=(), procs=()):
        return lambda: {"gpu_apps": list(gpu), "procs": list(procs), "cpu_percent": 3.0, "nvidia_smi_error": None}

    def test_timing_refuses_busy_machine(self):
        cp._process_probe = self._probe(gpu=[{"pid": 999999, "name": r"C:\envs\research\python.exe"}])
        with tempfile.TemporaryDirectory() as td:
            args = cp.build_parser().parse_args(["--mode", "timing", "--out_prefix", str(Path(td) / "smoke_t")])
            with self.assertRaises(SystemExit) as cm:
                cp.run_timing(args)
            self.assertIn("busy", str(cm.exception))
            self.assertFalse((Path(td) / "smoke_t_timing.json").exists())
            chk = cp.timing_preflight(cp.build_parser().parse_args(
                ["--mode", "timing", "--out_prefix", "x", "--force_timing"]))
            self.assertTrue(chk["busy"])
            self.assertTrue(chk["forced"])

    def test_busy_check_cmdline_and_exclusions(self):
        me = os.getpid()
        cp._process_probe = self._probe(
            gpu=[{"pid": me, "name": "python.exe"}, {"pid": 4242, "name": r"C:\Windows\explorer.exe"}],
            procs=[{"pid": me, "name": "python.exe", "cmdline": "python scripts/corridor_p0.py --mode timing"},
                   {"pid": 5151, "name": "python.exe", "cmdline": "python -m http.server"}])
        chk = cp.busy_check()
        self.assertFalse(chk["busy"], chk)
        cp._process_probe = self._probe(
            procs=[{"pid": 5152, "name": "python.exe", "cmdline": "python scripts/precompute_graphs.py --split val"}])
        chk = cp.busy_check()
        self.assertTrue(chk["busy"])
        self.assertEqual([p["pid"] for p in chk["python_job_others"]], [5152])


class TestLeanPartition(unittest.TestCase):
    """segment_only (partition without GNN node features / KNN edges) must equal build_graph's partition."""

    def _tile(self, seed):
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(seed)
        img = gaussian_filter(rng.random((512, 512)), 4).astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min())
        h = gaussian_filter(rng.random((512, 512)), 40).astype(np.float32)
        return img, (h - h.min()) / (h.max() - h.min())

    def test_segment_only_equals_build_graph_partition(self):
        from src.graph.graph_builder import build_graph
        gcfg = {"K": 5, "flat_threshold": 0.25, "hazard_threshold": 0.60, "allocation_mode": "continuous",
                "gamma": 1.5, "n_min": 1, "n_max": 4, "compactness": 10.0}
        for seed, scale, alloc in ((0, 0.5, "adaptive"), (1, 1.0, "adaptive"), (2, 1.0, "uniform_matched")):
            img, h = self._tile(seed)
            pkw = cp.partition_kwargs(gcfg, scale, alloc)
            data = build_graph(image=img, h_learned=h, risk_target=None, K=5, use_target_for_slic=False, **pkw)
            seg = cp.segment_only(img, h, pkw)
            self.assertEqual(seg.dtype, np.int64)
            self.assertTrue(np.array_equal(seg, data.pixel_membership.numpy().astype(np.int64)),
                            f"partition differs at seed {seed}, scale {scale}, {alloc}")

    def test_partition_kwargs_defaults(self):
        pkw = cp.partition_kwargs({}, 1.0, "adaptive")
        self.assertEqual(pkw, dict(flat_threshold=0.25, hazard_threshold=0.60, allocation_mode="continuous",
                                   gamma=1.5, n_min=1, n_max=4, compactness=10.0, budget_scale=1.0,
                                   allocation="adaptive"))


if __name__ == "__main__":
    unittest.main()
