"""
CNN label-mismatch check (scripts/cnn_label_mismatch.py, scripts/cnn_head_refit_v3.py).
Synthetic data only — no data/, checkpoints/ or GPU needed.

Run from project root:
    python -m unittest tests.test_cnn_label_mismatch -v
"""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.cnn_head_refit_v3 import (
    CLEAN_TRAIN_EXCLUDE, HEAD_KEYS, HeadInput, apply_head, choose_l2, combine_decision, convergence_rule,
    features_at, filter_train, final_verdict, fit_head, focal_f64, head_params, headed_state_dict,
    holdout_split, lbfgs_guard, lbfgs_head, plateau_epoch, train_loss,
)
from scripts.cnn_label_mismatch import (
    boot_curves, check_legacy_rule, decide, e012_pixels, hists_by_group, select_tiles,
    truths_from_rasters,
)
from scripts.evaluate_dem_v2 import auc_from_hist, boot_weights
from src.data.hazard_rule import load_hazard_rule
from src.evaluation.pixel_baselines import sample_pixels

V3, LEGACY = load_hazard_rule("physical_v3"), load_hazard_rule("legacy_v2")


class TestTruths(unittest.TestCase):
    def _t(self, slope, rough, valid=None):
        s, r = np.array(slope, float), np.array(rough, float)
        v = np.ones_like(s, bool) if valid is None else np.array(valid)
        return truths_from_rasters(s, r, v, V3, LEGACY)

    def test_slope_limits(self):
        t = self._t([19.99, 20.0, 20.5, 21.0, 21.01, 45.0], [0.0] * 6)
        np.testing.assert_array_equal(t["v3"], [0, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(t["legacy"], [0, 0, 0, 0, 1, 1])       # 21/30 = 0.7 is not > 0.7
        np.testing.assert_array_equal(t["slope_only"], t["v3"])

    def test_roughness_limits(self):
        t = self._t([0.0] * 5, [1.99, 2.0, 2.05, 2.1, 2.11])
        np.testing.assert_array_equal(t["v3"], [0, 1, 1, 1, 1])
        np.testing.assert_array_equal(t["legacy"], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(t["slope_only"], [0, 0, 0, 0, 0])

    def test_invalid_and_nonfinite_are_false(self):
        # invalid pixel; NaN roughness; NaN slope -> every truth False (pixel treated as invalid)
        t = self._t([45.0, 45.0, np.nan], [5.0, np.nan, 5.0], valid=[False, True, True])
        for k in t:
            np.testing.assert_array_equal(t[k], [0, 0, 0], err_msg=k)

    def test_legacy_positive_implies_v3_positive(self):
        rng = np.random.default_rng(0)
        t = self._t(rng.uniform(0, 40, 5000), rng.uniform(0, 4, 5000))
        self.assertFalse((t["legacy"] & ~t["v3"]).any())

    def test_legacy_rule_constants(self):
        check_legacy_rule(LEGACY)
        with self.assertRaises(ValueError):
            check_legacy_rule(replace(LEGACY, slope_limit_deg=25.0))
        with self.assertRaises(ValueError):
            check_legacy_rule(V3)


class TestDecision(unittest.TestCase):
    L = ["A", "B", "C"]

    def _d(self, a, b, la, lb):
        return decide(a, b, dict(zip(self.L, la)), dict(zip(self.L, lb)))["verdict"]

    def test_no_retrain(self):
        self.assertEqual(self._d(0.80, 0.80, [.8, .7, .6], [.8, .7, .6]), "no_retrain")
        self.assertEqual(self._d(0.80, 0.79, [.8, .7, .6], [.77, .7, .6]), "no_retrain")  # exact edges
        self.assertEqual(self._d(0.80, 0.85, [.8, .7, .6], [.9, .9, .9]), "no_retrain")   # v3 better

    def test_step2(self):
        self.assertEqual(self._d(0.80, 0.785, [.8, .7, .6], [.8, .7, .6]), "step2")
        self.assertEqual(self._d(0.80, 0.77, [.8, .7, .6], [.8, .7, .6]), "step2")         # 0.03 edge
        self.assertEqual(self._d(0.80, 0.80, [.8, .7, .6], [.8, .7, .55]), "step2")        # one location

    def test_full_retrain(self):
        self.assertEqual(self._d(0.80, 0.765, [.8, .7, .6], [.8, .7, .6]), "full_retrain")

    def test_nan_location_ignored_and_reported(self):
        d = decide(0.8, 0.8, {"A": .8, "B": np.nan}, {"A": .8, "B": .5})
        self.assertEqual(d["verdict"], "no_retrain")
        self.assertEqual(d["locations_nan"], ["B"])


class TestBootstrap(unittest.TestCase):
    def test_hist_auc_matches_sklearn(self):
        rng = np.random.default_rng(0)
        n_bins = 2048
        s = (rng.integers(0, n_bins, 4000) + 0.5) / n_bins          # one score per bin centre
        y = rng.uniform(size=s.size) < s
        pos, neg = hists_by_group(s, y, np.zeros(s.size, int), 1, n_bins)
        self.assertAlmostEqual(float(auc_from_hist(pos, neg)[0]), roc_auc_score(y, s), places=10)

    def test_grouped_hist_sums_to_pooled(self):
        rng = np.random.default_rng(1)
        s, y, g = rng.uniform(size=3000), rng.uniform(size=3000) < 0.3, rng.integers(0, 5, 3000)
        pos, neg = hists_by_group(s, y, g, 5)
        p1, n1 = hists_by_group(s, y, np.zeros_like(g), 1)
        np.testing.assert_array_equal(pos.sum(0), p1[0])
        np.testing.assert_array_equal(neg.sum(0), n1[0])

    def test_identical_truths_give_zero_paired_difference(self):
        rng = np.random.default_rng(2)
        s, y, g = rng.uniform(size=3000), rng.uniform(size=3000) < 0.3, rng.integers(0, 7, 3000)
        W = boot_weights(7, 200, np.random.default_rng(0))
        b = boot_curves(s, {"a": y, "b": y.copy()}, g, 7, W)
        np.testing.assert_array_equal(b["a"]["auroc"], b["b"]["auroc"])
        np.testing.assert_array_equal(b["a"]["prauc"], b["b"]["prauc"])


class TestSampling(unittest.TestCase):
    def test_e012_pixels_reproduces_baselines_cnn(self):
        rng = np.random.default_rng(0)
        valid = rng.uniform(size=(32, 32)) > 0.2
        risk = rng.uniform(size=(32, 32)).astype(np.float32)
        risk[0, :8] = np.nan
        haz = (rng.uniform(size=(32, 32)) > 0.7).astype(np.uint8)
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / f"{k}.npy" for k in ("valid", "risk", "haz")]
            for p, a in zip(paths, (valid, risk, haz)):
                np.save(p, a)
            idx, h, v = e012_pixels(*paths, t_idx=5, n=100, seed=0)
        ref_valid = valid & np.isfinite(risk)
        ref = sample_pixels(ref_valid, 100, np.random.default_rng([0, 5]))
        np.testing.assert_array_equal(idx, ref)
        np.testing.assert_array_equal(h, haz.astype(bool).ravel()[ref])
        np.testing.assert_array_equal(v, ref_valid)

    def test_select_tiles_keeps_manifest_index(self):
        rows = [{"alias": a} for a in "AABBBAC"]
        self.assertEqual(select_tiles(rows, None), list(range(7)))
        self.assertEqual(select_tiles(rows, 1), [0, 2, 6])
        self.assertEqual(select_tiles(rows, 2), [0, 1, 2, 3, 6])


class TestCleanTrainSet(unittest.TestCase):
    ROWS = [{"alias": a} for a in ["Volcanic_006712"] * 3 + ["Craters_003125"] * 2
            + ["Canyon Walls_067718", "Canyon Walls_036307", "Dunes_017417"]]

    def test_default_drops_the_three_clean_set_locations(self):
        kept, rec = filter_train(self.ROWS, list(CLEAN_TRAIN_EXCLUDE))
        self.assertEqual({r["alias"] for r in kept}, {"Craters_003125", "Dunes_017417"})
        self.assertEqual(rec["excluded_tiles"],
                         {"Canyon Walls_036307": 1, "Canyon Walls_067718": 1, "Volcanic_006712": 3})
        self.assertEqual((rec["n_excluded_tiles"], rec["n_kept_tiles"], rec["n_train_tiles_total"]), (5, 3, 8))
        self.assertEqual(rec["kept_locations"], {"Craters_003125": 2, "Dunes_017417": 1})
        self.assertIn("K022", rec["excluded_locations"]["Volcanic_006712"])

    def test_unknown_alias_is_an_error(self):
        with self.assertRaises(ValueError):
            filter_train(self.ROWS, ["Volcanic_06712"])          # typo must not silently keep a broken DTM

    def test_empty_exclusion_keeps_everything(self):
        kept, rec = filter_train(self.ROWS, [])
        self.assertEqual(len(kept), len(self.ROWS))
        self.assertEqual(rec["n_excluded_tiles"], 0)

    def test_same_list_as_phase3_gnn_training(self):
        sh = (Path(__file__).resolve().parent.parent / "scripts" / "run_phase3_ablation.sh").read_text()
        line = next(l for l in sh.splitlines() if l.startswith("EXCLUDE="))
        for alias in CLEAN_TRAIN_EXCLUDE:
            self.assertIn(alias, line)
        self.assertEqual(line.count("_0"), len(CLEAN_TRAIN_EXCLUDE))   # no extra locations there


class TestStep2Helpers(unittest.TestCase):
    def test_final_verdict(self):
        ok, owner = "no_full_retrain", "owner_decides_full_retrain"
        self.assertEqual(final_verdict(0.0, {"A": 0.0, "B": -0.05})["verdict"], ok)
        self.assertEqual(final_verdict(0.83 - 0.82, {"A": 0.80 - 0.77})["verdict"], ok)   # float edges
        self.assertEqual(final_verdict(0.011, {"A": 0.0})["verdict"], owner)
        d = final_verdict(0.005, {"A": 0.0, "B": 0.031})
        self.assertEqual((d["verdict"], d["locations_over_tol"]), (owner, ["B"]))
        self.assertEqual(final_verdict(0.0, {"A": 0.0, "B": float("nan")})["locations_nan"], ["B"])
        self.assertEqual(final_verdict(float("nan"), {"A": 0.0})["verdict"], "undetermined")

    def test_plateau_epoch(self):
        # losses[e] = train loss after e epochs; compare L_e with L_{e-3}
        self.assertIsNone(plateau_epoch([1.0, 0.5, 0.4]))                       # too short
        self.assertEqual(plateau_epoch([1.0, 0.5, 0.4, 0.3, 0.299, 0.2985, 0.2984]), 6)
        self.assertEqual(plateau_epoch([1.0, 1.0, 1.0, 0.995]), 3)               # 0.5 % < 1 %
        self.assertIsNone(plateau_epoch([1.0, 0.9, 0.8, 0.7, 0.6, 0.5]))
        self.assertIsNone(plateau_epoch([1.0, 1.0, 1.0, 0.99]))                  # exactly 1 % is not < 1 %

    def test_hooked_features_reproduce_model_output(self):
        import torch
        from src.models.risk_model import RiskEstimator
        torch.manual_seed(0)
        m = RiskEstimator().eval()
        hook = HeadInput(m)
        img = np.random.default_rng(0).uniform(size=(64, 64)).astype(np.float32)
        idx = np.array([0, 5, 100, 2000, 4095])
        f, prob = features_at(m, hook, img, idx, torch.device("cpu"))
        self.assertEqual(tuple(f.shape), (5, 256))
        w, b = head_params(m)
        np.testing.assert_allclose(apply_head(f.numpy(), w, b), prob.numpy(), atol=1e-5)

    def test_headed_state_dict_changes_only_head(self):
        import torch
        sd = {HEAD_KEYS[0]: torch.zeros(1, 4, 1, 1), HEAD_KEYS[1]: torch.zeros(1), "other": torch.ones(3)}
        out = headed_state_dict(sd, np.arange(4.0), 2.5)
        np.testing.assert_array_equal(out[HEAD_KEYS[0]].view(-1).numpy(), np.arange(4.0))
        self.assertEqual(float(out[HEAD_KEYS[1]]), 2.5)
        self.assertTrue(torch.equal(out["other"], sd["other"]))
        self.assertTrue(torch.equal(sd[HEAD_KEYS[0]], torch.zeros(1, 4, 1, 1)))   # input untouched

    def test_fit_head_learns_and_is_deterministic(self):
        rng = np.random.default_rng(0)
        d = 8
        mu = np.zeros(d); mu[0] = 2.0
        def make(n):
            y = rng.uniform(size=n) < 0.25
            X = rng.normal(size=(n, d)) + np.outer(y, mu)
            return X.astype(np.float16), y
        Xtr, ytr = make(4000)
        Xte, yte = make(2000)      # held out; fit_head never sees it
        kw = dict(seed=42, max_epochs=150, lr=1e-2, batch=256, weight_decay=0.0, alpha=0.75, gamma=2.0)
        w1, b1, n1, h1, plat1 = fit_head(Xtr, ytr, np.zeros(d), 0.0, **kw)
        w2, b2, n2, h2, plat2 = fit_head(Xtr, ytr, np.zeros(d), 0.0, **kw)
        np.testing.assert_array_equal(w1, w2)
        self.assertEqual((b1, n1, plat1), (b2, n2, plat2))
        self.assertGreater(roc_auc_score(yte, apply_head(Xte, w1, b1)), 0.85)
        # history = epoch 0 (initial head) .. n1; stopping follows the train-loss plateau rule
        self.assertEqual([r["epoch"] for r in h1], list(range(n1 + 1)))
        self.assertTrue(plat1)
        self.assertEqual(plateau_epoch([r["train_loss"] for r in h1]), n1)
        self.assertLess(h1[-1]["train_loss"], h1[0]["train_loss"])

    def test_convergence_rule(self):
        self.assertEqual(convergence_rule({42: 0.0, 123: 0.005, 7: 0.01}), "stopped")      # <= 1 %
        self.assertEqual(convergence_rule({42: 0.0, 123: 0.0101, 7: 0.0}), "lbfgs")        # any seed > 1 %
        self.assertEqual(convergence_rule({42: -0.002}), "stopped")                       # L-BFGS no better
        self.assertEqual(convergence_rule({42: 0.83 - 0.82}), "stopped")                  # float edge

    def test_lbfgs_reaches_lower_train_loss_than_short_adam(self):
        rng = np.random.default_rng(3)
        d = 8
        y = rng.uniform(size=3000) < 0.25
        X = (rng.normal(size=(3000, d)) + np.outer(y, np.r_[2.0, np.zeros(d - 1)])).astype(np.float16)
        kw = dict(alpha=0.75, gamma=2.0)
        w, b, n, h, _ = fit_head(X, y, np.zeros(d), 0.0, seed=0, max_epochs=2, lr=1e-3, batch=512,
                                 weight_decay=0.0, **kw)
        wl, bl, info = lbfgs_head(X, y, np.zeros(d), 0.0, **kw)
        l_stop, l_lbfgs = train_loss(X, y, w, b, **kw), train_loss(X, y, wl, bl, **kw)
        self.assertAlmostEqual(l_stop, h[-1]["train_loss"], places=6)   # same loss as the plateau rule
        self.assertTrue(info["converged"])
        self.assertLess(info["n_iter"], 2000)
        self.assertLess(l_lbfgs, l_stop)
        self.assertGreater((l_stop - l_lbfgs) / l_stop, 0.01)            # 2 short epochs = under-trained
        # a long Adam run ends near the L-BFGS optimum (gap well under 1 %)
        w2, b2, *_ = fit_head(X, y, np.zeros(d), 0.0, seed=0, max_epochs=400, lr=1e-2, batch=512,
                              weight_decay=0.0, rel_tol=1e-6, **kw)
        self.assertLess((train_loss(X, y, w2, b2, **kw) - l_lbfgs) / l_lbfgs, 0.01)

    def test_focal_f64_matches_project_focal_loss(self):
        import torch
        from src.training.losses import focal_loss
        rng = np.random.default_rng(4)
        p = torch.as_tensor(rng.uniform(0, 1, 500))
        y = torch.as_tensor((rng.uniform(size=500) < 0.3).astype(np.float64))
        ref = float(focal_loss(p.float(), y.float(), None, hazard_threshold=0.5, alpha=0.75, gamma=2.0))
        got = focal_f64(p, y, 0.75, 2.0)
        self.assertEqual(got.dtype, torch.float64)
        self.assertAlmostEqual(float(got), ref, places=6)

    def _toy(self, n=3000, d=8, seed=5):
        rng = np.random.default_rng(seed)
        y = rng.uniform(size=n) < 0.25
        return (rng.normal(size=(n, d)) + np.outer(y, np.r_[2.0, np.zeros(d - 1)])).astype(np.float16), y

    def test_lbfgs_l2_shrinks_weights_and_cap_means_not_converged(self):
        X, y = self._toy()
        kw = dict(alpha=0.75, gamma=2.0)
        norms = []
        for l2 in (1e-4, 1e-2, 1e-1):
            w, b, info = lbfgs_head(X, y, np.zeros(8), 0.0, l2=l2, **kw)
            self.assertTrue(info["converged"], l2)
            norms.append(np.linalg.norm(w))
        self.assertTrue(norms[0] > norms[1] > norms[2])
        *_, info = lbfgs_head(X, y, np.zeros(8), 0.0, max_iter=3, **kw)     # cap hit
        self.assertFalse(info["converged"])

    def test_holdout_split_by_location(self):
        locs = [f"L{i:02d}" for i in range(26)] * 3
        h1 = holdout_split(locs, 0.2, np.random.default_rng(42))
        h2 = holdout_split(locs, 0.2, np.random.default_rng(42))
        self.assertEqual(h1, h2)                                     # seeded
        self.assertEqual(len(h1), 5)                                 # round(0.2 * 26)
        self.assertEqual(len(set(h1)), 5)
        self.assertNotEqual(h1, holdout_split(locs, 0.2, np.random.default_rng(123)))
        self.assertEqual(len(holdout_split(["A", "B"], 0.2, np.random.default_rng(0))), 1)   # >= 1, < n

    def test_choose_l2(self):
        self.assertEqual(choose_l2({1e-4: 0.03, 1e-3: 0.029, 1e-2: 0.031, 1e-1: 0.05}), 1e-3)
        self.assertEqual(choose_l2({1e-4: 0.03, 1e-2: 0.03}), 1e-2)      # tie -> stronger

    def test_lbfgs_guard(self):
        ok = {"lbfgs_converged": True, "holdout_loss_lbfgs": 0.030, "holdout_loss_stopped": 0.031}
        self.assertEqual(lbfgs_guard({42: ok, 7: ok}), (True, []))
        g, why = lbfgs_guard({42: ok, 7: {**ok, "lbfgs_converged": False}})
        self.assertFalse(g)
        self.assertIn("seed 7", why[0])
        g, why = lbfgs_guard({42: {**ok, "holdout_loss_lbfgs": 0.032}})
        self.assertFalse(g)
        self.assertTrue(lbfgs_guard({42: {**ok, "holdout_loss_lbfgs": 0.031}})[0])   # equal is not worse

    def test_combine_decision(self):
        v = {"seed_mean": {"verdict": "no_full_retrain"},
             "seed_mean_lbfgs": {"verdict": "owner_decides_full_retrain"}}
        self.assertEqual(combine_decision("stopped", False, v)[0], "no_full_retrain")   # guard only gates L-BFGS
        self.assertEqual(combine_decision("lbfgs", True, v)[0], "owner_decides_full_retrain")
        v2 = {**v, "seed_mean_lbfgs": {"verdict": "no_full_retrain"}}
        self.assertEqual(combine_decision("lbfgs", True, v2)[0], "no_full_retrain")
        self.assertEqual(combine_decision("lbfgs", False, v2)[0], "owner_decides_full_retrain")

    def test_fit_head_respects_epoch_cap(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(500, 4)).astype(np.float16)
        y = X[:, 0].astype(np.float64) > 0
        w, b, n, h, plat = fit_head(X, y, np.zeros(4), 0.0, seed=0, max_epochs=2, lr=1e-2, batch=64,
                                    weight_decay=0.0, alpha=0.75, gamma=2.0)
        self.assertEqual((n, plat, len(h)), (2, False, 3))


if __name__ == "__main__":
    unittest.main()
