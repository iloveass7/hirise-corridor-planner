"""
Old vs retrained CNN on the E012 val pixels (scripts/eval_cnn_compare.py, D013 rule).
Synthetic data only — no checkpoints or GPU needed.

Run from project root:
    python -m unittest tests.test_eval_cnn_compare -v
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_cnn_compare import (
    d013_verdict, find_tiles, load_head_refit, load_old_expected, mean_location_auroc, mean_diff_ci,
    metric_bundle, old_reproduction, panel_title, parse_args, parse_tile_id, verdict,
)


class TestD013Verdict(unittest.TestCase):
    def test_clear_gain_accepts(self):
        v = d013_verdict(0.690, 0.720)
        self.assertEqual(v["verdict"], "accept_new_cnn")
        self.assertAlmostEqual(v["delta_mean_location_auroc"], 0.030)

    def test_gain_below_tie_margin_keeps_old(self):
        self.assertEqual(d013_verdict(0.690, 0.6919)["verdict"], "keep_old_cnn")

    def test_gain_at_tie_margin_accepts(self):
        # "a difference of LESS than 0.002 counts as not higher"; 0.002 itself is higher
        self.assertEqual(d013_verdict(0.5, 0.502)["verdict"], "accept_new_cnn")

    def test_loss_keeps_old(self):
        self.assertEqual(d013_verdict(0.72, 0.69)["verdict"], "keep_old_cnn")

    def test_nan_keeps_old(self):
        self.assertEqual(d013_verdict(0.7, float("nan"))["verdict"], "keep_old_cnn")


class TestTieMargin(unittest.TestCase):
    """--tie_margin: 0 means strictly higher (D043 / D045); positive keeps D013's >=."""

    def test_tie_margin_zero_is_strictly_higher(self):
        self.assertEqual(verdict(0.7211, 0.7210, 0.0), "accept_new_cnn")     # +0.0001
        self.assertEqual(verdict(0.7210, 0.7210, 0.0), "keep_old_cnn")       # exact tie
        self.assertEqual(verdict(0.7209, 0.7210, 0.0), "keep_old_cnn")

    def test_positive_margin_is_d013(self):
        self.assertEqual(verdict(0.701, 0.700, 0.002), "keep_old_cnn")       # +0.001 < 0.002
        self.assertEqual(verdict(0.702, 0.700, 0.002), "accept_new_cnn")     # exactly the margin
        self.assertEqual(verdict(0.705, 0.700, 0.002), "accept_new_cnn")

    def test_nan_keeps_old_at_any_margin(self):
        for tie in (0.0, 0.002):
            self.assertEqual(verdict(float("nan"), 0.7, tie), "keep_old_cnn")

    def test_d013_verdict_records_the_margin_used(self):
        v = d013_verdict(0.7210, 0.7211, tie=0.0)
        self.assertEqual(v["verdict"], "accept_new_cnn")
        self.assertEqual(v["tie_margin"], 0.0)
        self.assertEqual(d013_verdict(0.7, 0.71)["tie_margin"], 0.002)      # default unchanged

    def test_cli_defaults_and_flags(self):
        a = parse_args(["--out_prefix", "x"])
        self.assertEqual((a.tie_margin, a.old_expected_model), (0.002, None))
        self.assertEqual(a.old_expected, "results/tables/cnn_label_mismatch_val_per_location.csv")
        a = parse_args(["--out_prefix", "x", "--tie_margin", "0", "--old_expected", "t.csv",
                        "--old_expected_model", "new"])
        self.assertEqual((a.tie_margin, a.old_expected, a.old_expected_model), (0.0, "t.csv", "new"))

    def test_negative_tie_margin_refused(self):
        with self.assertRaises(SystemExit):
            parse_args(["--out_prefix", "x", "--tie_margin", "-0.001"])


class TestOldExpected(unittest.TestCase):
    def _write(self, d, rows, fields):
        p = Path(d) / "t.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        return p

    def test_old_expected_column_selection(self):
        # D014-style table: one row per (alias, model); select by the model name
        rows = [{"alias": "A", "model": "old", "auroc": 0.60}, {"alias": "A", "model": "new", "auroc": 0.70},
                {"alias": "B", "model": "old", "auroc": 0.61}, {"alias": "B", "model": "new", "auroc": 0.71},
                {"alias": "A", "model": "e016_head_refit_seed_mean", "auroc": 0.65}]
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, rows, ["alias", "model", "auroc"])
            self.assertEqual(load_old_expected(p, "new"), {"A": 0.70, "B": 0.71})
            self.assertEqual(load_old_expected(p, "old"), {"A": 0.60, "B": 0.61})

    def test_unknown_model_name_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, [{"alias": "A", "model": "old", "auroc": 0.6}], ["alias", "model", "auroc"])
            with self.assertRaises(ValueError):
                load_old_expected(p, "newest")

    def test_model_without_model_column_raises(self):
        # an E016 Step 1 table (no 'model' column) given --old_expected_model: clear error, not a KeyError
        rows = [{"alias": "A", "truth": "v3", "auroc": 0.5}]
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, rows, ["alias", "truth", "auroc"])
            with self.assertRaises(ValueError) as cm:
                load_old_expected(p, "new")
            self.assertIn("no 'model' column", str(cm.exception))

    def test_default_is_e016_step1_format(self):
        rows = [{"alias": "A", "truth": "legacy", "auroc": 0.1}, {"alias": "A", "truth": "v3", "auroc": 0.5}]
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, rows, ["alias", "truth", "auroc"])
            self.assertEqual(load_old_expected(p), {"A": 0.5})


class TestPanelTitle(unittest.TestCase):
    def test_panel_titles_use_ckpt_names(self):
        self.assertEqual(panel_title("old", "checkpoints/cnn_epoch_0007.pt"), "Old CNN (cnn_epoch_0007)")
        self.assertEqual(panel_title("new", "checkpoints/cnn_recipe2_smoke_best.pt"),
                         "New CNN (cnn_recipe2_smoke_best)")

    def test_unknown_role_raises(self):
        with self.assertRaises(ValueError):
            panel_title("middle", "a.pt")


class TestMetrics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = rng.random(5000) < 0.2
        self.s = np.clip(0.3 * self.y + rng.random(5000) * 0.7, 0, 1)

    def test_bundle_matches_reference_values(self):
        m = metric_bundle(self.s, self.y)
        self.assertAlmostEqual(m["auroc"], roc_auc_score(self.y, self.s))
        self.assertAlmostEqual(m["brier"], float(np.mean((self.s - self.y) ** 2)))
        self.assertAlmostEqual(m["prevalence"], self.y.mean())
        self.assertEqual(m["n_px"], 5000)
        self.assertLessEqual(m["recall_fpr05"], m["recall_fpr10"])
        self.assertTrue(0 <= m["ece15"] <= 1)

    def test_perfect_scores(self):
        m = metric_bundle(self.y.astype(float), self.y)
        self.assertEqual(m["auroc"], 1.0)
        self.assertEqual(m["recall_fpr05"], 1.0)
        self.assertEqual(m["brier"], 0.0)

    def test_single_class_gives_nan_ranking(self):
        m = metric_bundle(np.zeros(10), np.zeros(10, bool))
        self.assertTrue(np.isnan(m["auroc"]))

    def test_mean_location_auroc(self):
        per = {"A": {"auroc": 0.6}, "B": {"auroc": 0.8}, "C": {"auroc": 0.7}}
        self.assertAlmostEqual(mean_location_auroc(per), 0.7)
        self.assertAlmostEqual(mean_location_auroc(per, exclude=["B"]), 0.65)

    def test_mean_location_auroc_refuses_nan(self):
        with self.assertRaises(ValueError):
            mean_location_auroc({"A": {"auroc": 0.6}, "B": {"auroc": float("nan")}})

    def test_mean_diff_ci_brackets_mean(self):
        d = np.array([0.01, 0.02, 0.03, -0.01, 0.05, 0.0, 0.02])
        lo, hi = mean_diff_ci(d, 2000, np.random.default_rng(0))
        self.assertLess(lo, d.mean())
        self.assertGreater(hi, d.mean())


class TestTilesAndRefit(unittest.TestCase):
    def test_parse_tile_id_with_space_in_alias(self):
        self.assertEqual(parse_tile_id("Canyon Walls_059382_r00512_c02560"), ("Canyon Walls_059382", 512, 2560))
        self.assertEqual(parse_tile_id("Valleys_042016_r00768_c02560"), ("Valleys_042016", 768, 2560))

    def test_find_tiles(self):
        rows = [{"alias": "A_1", "row": "0", "col": "0"}, {"alias": "A_1", "row": "256", "col": "512"}]
        self.assertEqual(find_tiles(rows, ["A_1_r00256_c00512"]), [1])
        with self.assertRaises(KeyError):
            find_tiles(rows, ["A_1_r00999_c00000"])

    def test_load_head_refit_uses_seed_mean_stopped_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s2.csv"
            with open(p, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["head", "fit", "alias", "auroc"])
                w.writeheader()
                w.writerow({"head": "original", "fit": "original", "alias": "A", "auroc": 0.3})
                w.writerow({"head": "s42", "fit": "stopped", "alias": "A", "auroc": 0.35})
                w.writerow({"head": "seed_mean", "fit": "stopped", "alias": "A", "auroc": 0.39})
            self.assertEqual(load_head_refit(p), {"A": 0.39})


class TestEnsembleOldCkpt(unittest.TestCase):
    """D045 Amendment 3: --old_ckpt takes ensemble specs like --new_ckpt (paired A+B vs A+MOMO comparison)."""

    def test_cli_accepts_specs_for_old_and_new(self):
        a = parse_args(["--out_prefix", "x", "--old_ckpt", "enslogit:a.pt+b.pt", "--new_ckpt", "enslogit:a.pt+m.pt",
                        "--old_expected", "t.csv", "--old_expected_model", "new"])
        self.assertEqual((a.old_ckpt, a.new_ckpt), ("enslogit:a.pt+b.pt", "enslogit:a.pt+m.pt"))
        self.assertEqual(panel_title("old", a.old_ckpt), "Old CNN (ens_logit: a + b)")
        self.assertEqual(panel_title("new", a.new_ckpt), "New CNN (ens_logit: a + m)")

    def test_ckpt_meta_and_loader_for_old_ensemble_specs(self):
        import torch
        from scripts.eval_cnn_compare import _abs, ckpt_meta, load_cnn
        from src.models.risk_model import build_risk_model
        with tempfile.TemporaryDirectory() as t:
            paths = []
            for i in range(2):
                q = Path(t) / f"m{i}.pt"
                torch.save({"model": build_risk_model().state_dict(), "epoch": i + 1, "best_metric": 0.5 + i,
                            "monitor": "val_pr_auc", "run_meta": {"arch": "deeplab_mbv3"}}, q)
                paths.append(str(q))
            for prefix, kind in (("ens:", "ens_mean"), ("enslogit:", "ens_logit"), ("ensmax:", "ens_max")):
                spec = prefix + "+".join(paths)
                meta = ckpt_meta(spec)
                self.assertEqual(meta["kind"], kind)
                self.assertEqual([m["epoch"] for m in meta["members"]], [1, 2])
                m, _ = load_cnn(spec, "cpu", resolve=_abs)       # exactly how main() loads the OLD model
                with torch.no_grad():
                    out = m(torch.rand(1, 1, 32, 32))
                self.assertEqual(tuple(out.shape), (1, 1, 32, 32))
            self.assertEqual(ckpt_meta(paths[0])["epoch"], 1)       # plain path unchanged

    def test_old_expected_selfcheck_compares_old_ensemble_to_new_rows(self):
        # per_location.csv of the A+B run (--out_prefix ..._per_location.csv): rows old (=A) and new (=A+B fusion)
        rows = [{"alias": "L1", "model": "old", "auroc": 0.70}, {"alias": "L1", "model": "new", "auroc": 0.75},
                {"alias": "L2", "model": "old", "auroc": 0.60}, {"alias": "L2", "model": "new", "auroc": 0.66}]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ctrlB_per_location.csv"
            with open(p, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["alias", "model", "auroc"])
                w.writeheader()
                w.writerows(rows)
            expected = load_old_expected(p, "new")
        self.assertEqual(expected, {"L1": 0.75, "L2": 0.66})
        # the paired run's OLD model is the A+B ensemble: it reproduces the 'new' rows, not the 'old' rows
        rep = old_reproduction({"L1": 0.75, "L2": 0.66}, expected)
        self.assertEqual(max(rep.values()), 0.0)
        self.assertGreater(max(old_reproduction({"L1": 0.70, "L2": 0.60}, expected).values()), 1e-4)
        self.assertEqual(old_reproduction({"L1": 0.75, "L3": 0.1}, expected), {"L1": 0.0})   # only shared locations


if __name__ == "__main__":
    unittest.main()
