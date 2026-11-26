"""
CNN recipe v2 (D043) tests: logits path / aux head now, later tasks append more classes.

Run from project root:
    python -m unittest tests.test_cnn_recipe2 -v
"""

import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from src.data.manifest_dataset import HazardTargetTilePair
from src.models.risk_model import build_risk_model
from src.training.losses import (RiskLossFocal, aux_risk_loss, focal_loss,
                                 focal_loss_logits, total_variation_loss)
from src.training import trainer
from src.training.trainer import per_location_ranking
from tests.test_cnn_retrain import _write_tile

E019 = ROOT / "checkpoints" / "cnn_v3clean_s42_best.pt"
KEYS_FILE = ROOT / "tests" / "data" / "risk_estimator_keys_e019.txt"   # frozen from E019 ckpt["model"].keys()
KEYS_BEFORE = KEYS_FILE.read_text().split()


class TestRiskEstimatorLogits(unittest.TestCase):
    def test_forward_is_sigmoid_of_logits(self):
        m = build_risk_model().eval()
        x = torch.rand(1, 1, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(m(x), torch.sigmoid(m.forward_logits(x)), atol=1e-6, rtol=0)

    def test_state_dict_keys_unchanged_without_aux(self):
        self.assertEqual(sorted(build_risk_model().state_dict()), sorted(KEYS_BEFORE))

    def test_aux_adds_only_aux_head_keys(self):
        extra = set(build_risk_model(aux_risk=True).state_dict()) - set(build_risk_model().state_dict())
        self.assertEqual(extra, {"aux_head.weight", "aux_head.bias"})

    def test_forward_train_shapes(self):
        h, r = build_risk_model(aux_risk=True).forward_train(torch.rand(2, 1, 64, 64))
        self.assertEqual(h.shape, (2, 1, 64, 64))
        self.assertEqual(r.shape, (2, 1, 64, 64))

    def test_forward_train_without_aux_returns_none(self):
        h, r = build_risk_model().forward_train(torch.rand(2, 1, 64, 64))
        self.assertEqual(h.shape, (2, 1, 64, 64))
        self.assertIsNone(r)

    def test_forward_train_hazard_logits_match_forward_logits(self):
        m = build_risk_model(aux_risk=True).eval()
        x = torch.rand(1, 1, 64, 64)
        with torch.no_grad():
            h, _ = m.forward_train(x)
            torch.testing.assert_close(h, m.forward_logits(x), atol=1e-6, rtol=0)

    def test_aux_reads_same_decoded_map_as_hazard_head(self):
        m = build_risk_model(aux_risk=True).eval()
        x = torch.rand(1, 1, 64, 64)
        with torch.no_grad():
            h, r = m.forward_train(x)
            feat = m.decoder.decode(m._stride32_feat, m._stride4_feat, (64, 64))
            self.assertEqual(feat.shape, (1, 256, 64, 64))
            torch.testing.assert_close(h, m.decoder.head[0](feat), atol=1e-6, rtol=0)
            # aux head runs before the upsample; 1x1 conv and bilinear upsampling commute
            torch.testing.assert_close(r, m.aux_head(feat), atol=1e-5, rtol=1e-5)

    def test_aux_backward_avoids_full_res_feature_gradient(self):
        # the aux loss alone must not need a gradient of the (B, 256, H, W) map
        m = build_risk_model(aux_risk=True).train()
        x = torch.rand(2, 1, 64, 64)
        seen = []
        h = torch.nn.modules.module.register_module_forward_hook(
            lambda mod, inp, out: seen.append(tuple(inp[0].shape)) if mod is m.aux_head else None)
        try:
            _, r = m.forward_train(x)
        finally:
            h.remove()
        self.assertEqual(seen, [(2, 256, 16, 16)])                   # stride-4 map, not 64x64
        self.assertEqual(tuple(r.shape), (2, 1, 64, 64))

    def test_aux_head_does_not_change_hazard_output(self):
        # same seed -> same backbone/decoder init; aux head is built last so it cannot shift the RNG stream
        torch.manual_seed(0)
        a = build_risk_model().eval()
        torch.manual_seed(0)
        b = build_risk_model(aux_risk=True).eval()
        x = torch.rand(1, 1, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(a(x), b(x), atol=1e-6, rtol=0)

    @unittest.skipUnless(E019.exists(), "E019 checkpoint not present")
    def test_e019_loads_strict(self):
        ck = torch.load(E019, map_location="cpu", weights_only=True)
        build_risk_model().load_state_dict(ck["model"], strict=True)


class TestLogitsLosses(unittest.TestCase):
    def test_logits_focal_matches_prob_focal_when_not_saturated(self):
        g = torch.Generator().manual_seed(0)
        z = torch.rand(2, 1, 16, 16, generator=g) * 6 - 3
        t = (torch.rand(2, 16, 16, generator=g) < 0.5).float()
        v = torch.ones(2, 1, 16, 16)
        torch.testing.assert_close(focal_loss_logits(z, t, v), focal_loss(torch.sigmoid(z), t, v),
                                   rtol=1e-4, atol=1e-6)

    def test_logits_focal_masks_invalid_like_prob_focal(self):
        g = torch.Generator().manual_seed(1)
        z = torch.rand(2, 1, 16, 16, generator=g) * 6 - 3
        t = torch.rand(2, 16, 16, generator=g)           # soft target, binarised at 0.7 inside
        v = (torch.rand(2, 1, 16, 16, generator=g) < 0.6).float()
        torch.testing.assert_close(focal_loss_logits(z, t, v), focal_loss(torch.sigmoid(z), t, v),
                                   rtol=1e-4, atol=1e-6)

    def test_saturated_wrong_pixel_still_gets_gradient(self):
        z = torch.full((1, 1, 4, 4), 20.0, requires_grad=True)
        focal_loss_logits(z, torch.zeros(1, 4, 4), None).backward()
        self.assertTrue(torch.isfinite(z.grad).all() and (z.grad.abs() > 0).all())

    def test_old_path_has_zero_gradient_when_saturated(self):
        # documents M2: p == 1.0 exactly (as fp16 rounds it) -> the clamp kills the gradient
        p = torch.ones(1, 1, 4, 4, requires_grad=True)
        focal_loss(p, torch.zeros(1, 4, 4), None).backward()
        self.assertTrue((p.grad == 0).all())

    def test_risk_loss_focal_on_logits_components(self):
        g = torch.Generator().manual_seed(2)
        z = torch.rand(1, 1, 8, 8, generator=g) * 4 - 2
        t = (torch.rand(1, 8, 8, generator=g) < 0.4).float()
        total, comp = RiskLossFocal(on_logits=True)(z, t, None)
        self.assertEqual(set(comp), {"focal", "tv", "total"})
        want = focal_loss_logits(z, t, None) + 0.01 * total_variation_loss(torch.sigmoid(z))
        torch.testing.assert_close(total, want)

    def test_risk_loss_focal_default_unchanged(self):
        p = torch.rand(1, 1, 8, 8) * 0.98 + 0.01
        t = (torch.rand(1, 8, 8) < 0.4).float()
        total, _ = RiskLossFocal()(p, t, None)
        torch.testing.assert_close(total, focal_loss(p, t, None) + 0.01 * total_variation_loss(p))

    def test_aux_loss_ignores_nan_and_invalid(self):
        z = torch.zeros(1, 1, 4, 4, requires_grad=True)
        soft = torch.full((1, 4, 4), 0.5)
        soft[:, :2] = float("nan")                       # NaN soft risk on half the pixels
        valid = torch.ones(1, 1, 4, 4)
        valid[..., 3] = 0                                # plus an invalid column
        loss = aux_risk_loss(z, soft, valid)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[0, 0, :2].abs().sum().item(), 0.0)   # NaN rows get no gradient
        self.assertEqual(z.grad[0, 0, :, 3].abs().sum().item(), 0.0)  # invalid column gets none
        self.assertAlmostEqual(loss.item(), float(np.log(2.0)), places=5)

    def test_aux_loss_all_nan_is_zero(self):
        z = torch.zeros(1, 1, 4, 4, requires_grad=True)
        soft = torch.full((1, 4, 4), float("nan"))
        loss = aux_risk_loss(z, soft, torch.ones(1, 1, 4, 4))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()                                   # still connected to the graph
        self.assertTrue((z.grad == 0).all())


class TestSoftRiskDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        paths, _, _, _ = _write_tile(Path(self.tmp.name), "A_1_r00000_c00000", rng)
        self.recs = [{"alias": "A_1", "row": 0, "col": 0, **paths}]

    def tearDown(self):
        self.tmp.cleanup()

    def test_soft_risk_is_the_risk_tile_before_overwrite(self):
        s = HazardTargetTilePair(self.recs, split="val", keep_soft_risk=True)[0]
        np.testing.assert_array_equal(s["risk_soft"].numpy(),
                                      np.load(self.recs[0]["risk_npy"]).astype(np.float32))
        self.assertTrue(torch.equal(s["risk"], s["hazard"]))

    def test_default_has_no_soft_risk_key(self):
        self.assertNotIn("risk_soft", HazardTargetTilePair(self.recs, split="val")[0])

    def test_soft_risk_is_independent_of_risk(self):
        s = HazardTargetTilePair(self.recs, split="val", keep_soft_risk=True)[0]
        self.assertNotEqual(s["risk_soft"].data_ptr(), s["risk"].data_ptr())
        self.assertFalse(torch.equal(s["risk_soft"], s["risk"]))


# ---------------------------------------------------------------------------
# Task 6: trainer — logits path, aux term, per-location ranking
# ---------------------------------------------------------------------------
OLD_TRAINER = ROOT / "tests" / "data" / "legacy_trainer_e019.py"


def _load_old_trainer():
    """Snapshot of the pre-Task-6 trainer, loaded under a different module name."""
    spec = importlib.util.spec_from_file_location("trainer_before_t6", OLD_TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TinyNet(torch.nn.Module):
    """1-ch -> hazard map, with the logits/probs API of RiskEstimator (BatchNorm on purpose)."""

    def __init__(self, aux=False):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4),
                                        torch.nn.ReLU())
        self.head = torch.nn.Conv2d(4, 1, 1)
        self.aux_head = torch.nn.Conv2d(4, 1, 1) if aux else None
        self.n_logit_calls = 0

    def forward_logits(self, x):
        self.n_logit_calls += 1
        return self.head(self.body(x))

    def forward(self, x):
        return torch.sigmoid(self.forward_logits(x))

    def forward_train(self, x):
        f = self.body(x)
        return self.head(f), (self.aux_head(f) if self.aux_head is not None else None)


def _tiles(aliases, size=16, seed=0, soft=False):
    g = torch.Generator().manual_seed(seed)
    out = []
    for a in aliases:
        d = {"image": torch.rand(1, size, size, generator=g),
             "risk": torch.rand(size, size, generator=g),
             "valid": (torch.rand(size, size, generator=g) < 0.9).float(),
             "alias": a}
        if soft:
            d["risk_soft"] = torch.rand(size, size, generator=g)
        out.append(d)
    return out


def _same(test, a, b):
    test.assertEqual(sorted(a), sorted(b))
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=0, equal_nan=True, err_msg=k)


class TestTrainerPerLocation(unittest.TestCase):
    # -- pure helper ------------------------------------------------------
    @staticmethod
    def _ranked(n, seed):
        rng = np.random.default_rng(seed)
        return rng.random(n), (rng.random(n) < 0.3).astype(np.uint8)

    def test_loc_mean_is_unweighted(self):
        # loc A: 1000 px with a perfect ranking (AP = 1); loc B: 10 px, positives ranked 1st and 3rd -> AP = 5/6
        pA = np.linspace(0.0, 1.0, 1000)
        yA = (pA > 0.7).astype(np.uint8)
        pB = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
        yB = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8)
        p = np.concatenate([pA, pB]); y = np.concatenate([yA, yB])
        loc = np.array(["A"] * 1000 + ["B"] * 10)
        pr, au, mean = per_location_ranking(p, y, loc)
        self.assertAlmostEqual(pr["A"], average_precision_score(yA, pA))
        self.assertAlmostEqual(pr["B"], average_precision_score(yB, pB))
        self.assertAlmostEqual(pr["A"], 1.0)
        self.assertAlmostEqual(pr["B"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(mean, (pr["A"] + pr["B"]) / 2)
        self.assertNotAlmostEqual(mean, average_precision_score(y, p), places=3)   # not the pooled value
        self.assertAlmostEqual(au["A"], roc_auc_score(yA, pA))
        self.assertAlmostEqual(au["B"], roc_auc_score(yB, pB))

    def test_location_without_positives_is_skipped(self):
        p, y = self._ranked(300, 0)
        loc = np.array(["A"] * 100 + ["B"] * 100 + ["C"] * 100)
        y[loc == "C"] = 0
        pr, au, mean = per_location_ranking(p, y, loc)
        self.assertTrue(math.isnan(pr["C"]) and math.isnan(au["C"]))
        self.assertFalse(math.isnan(mean))
        self.assertAlmostEqual(mean, (pr["A"] + pr["B"]) / 2)

    def test_all_nan_mean_is_nan(self):
        p, y = self._ranked(200, 1)
        loc = np.array(["A"] * 100 + ["B"] * 100)
        pr, _, mean = per_location_ranking(p, np.zeros_like(y), loc)
        self.assertTrue(math.isnan(mean))
        self.assertEqual(sorted(pr), ["A", "B"])

    # -- validate_one_epoch -----------------------------------------------
    def _loader(self, aliases=("A", "A", "B", "B"), bs=2, **kw):
        return DataLoader(_tiles(list(aliases), **kw), batch_size=bs, shuffle=False)

    def test_defaults_reproduce_old_validate(self):
        old = _load_old_trainer()
        loss_fn = RiskLossFocal()
        dev = torch.device("cpu")
        for kwargs in ({}, {"hazard_threshold": 0.5}, {"compute_ranking_metrics": False}):
            torch.manual_seed(0); m1 = _TinyNet()
            torch.manual_seed(0); m2 = _TinyNet()
            want = old.validate_one_epoch(m1, self._loader(), loss_fn, dev, **kwargs)
            got = trainer.validate_one_epoch(m2, self._loader(), loss_fn, dev, **kwargs)
            _same(self, got, want)

    def test_default_result_has_no_per_location_keys(self):
        r = trainer.validate_one_epoch(_TinyNet(), self._loader(), RiskLossFocal(), torch.device("cpu"))
        self.assertFalse({"pr_auc_per_location", "auroc_per_location", "pr_auc_loc_mean", "n_loc_finite"} & set(r))

    def test_per_location_keeps_pooled_metrics_and_adds_keys(self):
        loss_fn, dev = RiskLossFocal(), torch.device("cpu")
        torch.manual_seed(0); m1 = _TinyNet()
        torch.manual_seed(0); m2 = _TinyNet()
        base = trainer.validate_one_epoch(m1, self._loader(), loss_fn, dev)
        r = trainer.validate_one_epoch(m2, self._loader(), loss_fn, dev, per_location=True)
        _same(self, {k: r[k] for k in base}, base)          # RNG sequence and pooled values untouched
        self.assertEqual(sorted(r["pr_auc_per_location"]), ["A", "B"])
        self.assertEqual(sorted(r["auroc_per_location"]), ["A", "B"])
        self.assertAlmostEqual(r["pr_auc_loc_mean"], np.nanmean(list(r["pr_auc_per_location"].values())))
        self.assertEqual(r["n_loc_finite"], 2)
        self.assertIsInstance(r["n_loc_finite"], int)

    def test_n_loc_finite_counts_locations_dropped_from_the_mean(self):
        tiles = _tiles(["A", "B", "C"])
        tiles[2]["risk"] = torch.zeros_like(tiles[2]["risk"])       # C: no hazard pixel -> NaN PR-AUC
        r = trainer.validate_one_epoch(_TinyNet(), DataLoader(tiles, batch_size=1), RiskLossFocal(),
                                       torch.device("cpu"), per_location=True)
        self.assertTrue(math.isnan(r["pr_auc_per_location"]["C"]))
        self.assertEqual(sorted(r["pr_auc_per_location"]), ["A", "B", "C"])
        self.assertEqual(r["n_loc_finite"], 2)
        self.assertAlmostEqual(r["pr_auc_loc_mean"],
                               (r["pr_auc_per_location"]["A"] + r["pr_auc_per_location"]["B"]) / 2)

    def test_n_loc_finite_zero_without_ranking_metrics(self):
        r = trainer.validate_one_epoch(_TinyNet(), self._loader(), RiskLossFocal(), torch.device("cpu"),
                                       compute_ranking_metrics=False, per_location=True)
        self.assertEqual(r["n_loc_finite"], 0)

    def test_per_location_with_subsampling_keeps_pooled_metrics_of_old_trainer(self):
        # 200x200 tiles -> ~36k kept px per tile > 20 000: the subsample (and its RNG stream) is exercised
        old, dev = _load_old_trainer(), torch.device("cpu")
        torch.manual_seed(0); m1 = _TinyNet()
        torch.manual_seed(0); m2 = _TinyNet()
        want = old.validate_one_epoch(m1, self._loader(bs=1, size=200), RiskLossFocal(), dev)
        got = trainer.validate_one_epoch(m2, self._loader(bs=1, size=200), RiskLossFocal(), dev, per_location=True)
        _same(self, {k: got[k] for k in want}, want)
        self.assertEqual(sorted(got["pr_auc_per_location"]), ["A", "B"])

    def test_per_location_matches_independent_computation(self):
        # 16x16 tiles -> 256 px < 20 000, so nothing is subsampled and a by-hand rebuild must agree
        dev = torch.device("cpu")
        torch.manual_seed(0); m = _TinyNet().eval()
        tiles = _tiles(["A", "B", "A", "B", "B"])
        r = trainer.validate_one_epoch(m, DataLoader(tiles, batch_size=2), RiskLossFocal(), dev, per_location=True)
        for a in ("A", "B"):
            ps, ys = [], []
            for t in tiles:
                if t["alias"] != a:
                    continue
                with torch.no_grad():
                    p = m(t["image"][None])[0, 0]
                keep = t["valid"] > 0.5
                ps.append(p[keep].numpy()); ys.append((t["risk"][keep] > 0.7).numpy().astype(np.uint8))
            ps, ys = np.concatenate(ps), np.concatenate(ys)
            self.assertAlmostEqual(r["pr_auc_per_location"][a], average_precision_score(ys, ps), places=5)
            self.assertAlmostEqual(r["auroc_per_location"][a], roc_auc_score(ys, ps), places=5)

    def test_per_location_independent_of_loader_order(self):
        dev = torch.device("cpu")
        tiles = _tiles(["A", "B", "A", "B"])
        res = []
        for order in ([0, 1, 2, 3], [3, 1, 0, 2]):
            torch.manual_seed(0); m = _TinyNet().eval()
            res.append(trainer.validate_one_epoch(m, DataLoader([tiles[i] for i in order], batch_size=2),
                                                  RiskLossFocal(), dev, per_location=True))
        for a in ("A", "B"):
            self.assertAlmostEqual(res[0]["pr_auc_per_location"][a], res[1]["pr_auc_per_location"][a], places=6)

    def test_on_logits_runs_model_once_and_matches_probability_path(self):
        dev = torch.device("cpu")
        torch.manual_seed(0); m1 = _TinyNet()
        torch.manual_seed(0); m2 = _TinyNet()
        want = trainer.validate_one_epoch(m1, self._loader(), RiskLossFocal(), dev)
        got = trainer.validate_one_epoch(m2, self._loader(), RiskLossFocal(on_logits=True), dev, on_logits=True)
        self.assertEqual(m2.n_logit_calls, 2)                # 2 batches, one forward_logits each
        self.assertEqual(sorted(got), sorted(want))
        for k in ("hazard_recall", "hazard_precision", "mIoU", "pr_auc", "auroc"):
            self.assertAlmostEqual(got[k], want[k], places=4, msg=k)
        for k in ("focal", "total"):                         # clamped-prob focal vs logit focal: close, not equal
            self.assertAlmostEqual(got[k], want[k], places=3, msg=k)

    # -- train_one_epoch ----------------------------------------------------
    def test_defaults_reproduce_old_train(self):
        old = _load_old_trainer()
        dev = torch.device("cpu")
        out = []
        for mod in (old, trainer):
            torch.manual_seed(0); m = _TinyNet()
            opt = torch.optim.SGD(m.parameters(), lr=0.1)
            r = mod.train_one_epoch(m, self._loader(), opt, RiskLossFocal(), dev)
            out.append((r, [p.detach().clone() for p in m.parameters()]))
        _same(self, out[0][0], out[1][0])
        for a, b in zip(out[0][1], out[1][1]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_train_on_logits_without_aux(self):
        torch.manual_seed(0); m = _TinyNet()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        r = trainer.train_one_epoch(m, self._loader(), opt, RiskLossFocal(on_logits=True),
                                    torch.device("cpu"), on_logits=True)
        self.assertEqual(sorted(r), ["focal", "loss", "total", "tv"])
        self.assertTrue(np.isfinite(r["loss"]))

    def test_train_aux_term_added_and_reported(self):
        dev = torch.device("cpu")
        torch.manual_seed(0); m0 = _TinyNet(aux=True)
        r0 = trainer.train_one_epoch(m0, self._loader(soft=True), torch.optim.SGD(m0.parameters(), lr=0.0),
                                     RiskLossFocal(on_logits=True), dev, on_logits=True, aux_weight=0.0)
        torch.manual_seed(0); m1 = _TinyNet(aux=True)
        r1 = trainer.train_one_epoch(m1, self._loader(soft=True), torch.optim.SGD(m1.parameters(), lr=0.0),
                                     RiskLossFocal(on_logits=True), dev, on_logits=True, aux_weight=0.5)
        self.assertNotIn("aux", r0)
        self.assertIn("aux", r1)
        self.assertGreater(r1["aux"], 0.0)
        for k in ("focal", "tv", "total"):                   # lr=0 -> same weights; main-loss comps unchanged
            self.assertAlmostEqual(r1[k], r0[k], places=6, msg=k)
        # "aux" is the WEIGHTED value: recompute 0.5 * mean batch aux by hand
        torch.manual_seed(0); m = _TinyNet(aux=True)
        m.train()
        ref = 0.0
        for b in self._loader(soft=True):
            _, ar = m.forward_train(b["image"])
            ref += aux_risk_loss(ar, b["risk_soft"], b["valid"]).item()
        self.assertAlmostEqual(r1["aux"], 0.5 * ref / 2, places=5)

    def test_train_aux_gradient_reaches_aux_head(self):
        torch.manual_seed(0); m = _TinyNet(aux=True)
        w0 = m.aux_head.weight.detach().clone()
        trainer.train_one_epoch(m, self._loader(soft=True), torch.optim.SGD(m.parameters(), lr=0.1),
                                RiskLossFocal(on_logits=True), torch.device("cpu"),
                                on_logits=True, aux_weight=1.0)
        self.assertFalse(torch.equal(w0, m.aux_head.weight))

    def test_train_aux_without_aux_head_or_logits_raises(self):
        dev = torch.device("cpu")
        m = _TinyNet(aux=False)
        with self.assertRaises(ValueError):
            trainer.train_one_epoch(m, self._loader(soft=True), torch.optim.SGD(m.parameters(), lr=0.1),
                                    RiskLossFocal(on_logits=True), dev, on_logits=True, aux_weight=1.0)
        with self.assertRaises(ValueError):
            trainer.train_one_epoch(m, self._loader(soft=True), torch.optim.SGD(m.parameters(), lr=0.1),
                                    RiskLossFocal(), dev, aux_weight=1.0)


# ---------------------------------------------------------------------------
# Task 7: train_cnn.py flags, checkpoint format, run metadata, resume guard
# ---------------------------------------------------------------------------
from scripts import train_cnn as tc                     # noqa: E402
from src.models.load_segmenter import load_segmenter    # noqa: E402
from src.training.losses import build_loss              # noqa: E402

_NEW_META_KEYS = ("encoder_lr", "loss_on_logits", "aux_risk_weight", "select_on", "mae_checkpoint", "arch")
_META_V2 = {"target": "v3", "seed": 42, "init_mode": "mae", "exclude_locations": ["A"],
            "manifest_train": "t.csv", "manifest_val": "v.csv", "max_train_tiles": None,
            "max_val_tiles": None, "max_epochs": None,
            "encoder_lr": 1e-4, "loss_on_logits": True, "aux_risk_weight": 0.5,
            "select_on": "per_location_pr_auc", "mae_checkpoint": "/x/mae_best.pt", "arch": "deeplab_mbv3"}


class _SpyLoss(torch.nn.Module):
    """RiskLossFocal that records the (min, max) of every prediction tensor it is given."""

    def __init__(self, on_logits):
        super().__init__()
        self.inner = RiskLossFocal(on_logits=on_logits)
        self.seen = []

    def forward(self, pred, target, valid):
        self.seen.append((pred.min().item(), pred.max().item()))
        return self.inner(pred, target, valid)


class TestTrainCnnFlags(unittest.TestCase):
    # -- CLI ----------------------------------------------------------------
    def test_defaults_are_e019(self):
        a = tc.parse_args([])
        self.assertEqual((a.encoder_lr, a.loss_on_logits, a.aux_risk_weight, a.select_on, a.mae_checkpoint),
                         (1e-5, False, 0.0, "pooled_pr_auc", None))
        self.assertIsNone(a.periodic_every)                 # None -> configs/cnn.yaml periodic_every (1)

    def test_recipe_v2_flags_parse(self):
        a = tc.parse_args(["--encoder_lr", "1e-4", "--loss_on_logits", "--aux_risk_weight", "0.5",
                           "--select_on", "per_location_pr_auc", "--mae_checkpoint", "m.pt",
                           "--periodic_every", "0"])
        self.assertEqual((a.encoder_lr, a.loss_on_logits, a.aux_risk_weight, a.select_on, a.mae_checkpoint,
                          a.periodic_every), (1e-4, True, 0.5, "per_location_pr_auc", "m.pt", 0))

    def test_select_on_rejects_unknown_value(self):
        with self.assertRaises(SystemExit):
            tc.parse_args(["--select_on", "pr_auc"])

    def test_monitor_key_for_select_on(self):
        self.assertEqual(tc.monitor_for("per_location_pr_auc"), "val_pr_auc_loc_mean")
        self.assertEqual(tc.monitor_for("pooled_pr_auc"), "val_pr_auc")
        with self.assertRaises(ValueError):
            tc.monitor_for("auroc")

    def test_recipe_flag_combinations(self):
        ok = dict(target="legacy", init_mode="mae", loss_on_logits=False, aux_risk_weight=0.0,
                  mae_checkpoint=None, periodic_every=1)
        tc.check_recipe_flags(**ok)                                           # E019 defaults
        tc.check_recipe_flags(**dict(ok, target="v3", loss_on_logits=True, aux_risk_weight=0.5,
                                     mae_checkpoint="m.pt", periodic_every=0))  # recipe v2
        for bad in (dict(target="v3", aux_risk_weight=0.5),                  # aux without logits
                    dict(loss_on_logits=True, aux_risk_weight=0.5),           # aux needs the v3 soft risk
                    dict(target="v3", loss_on_logits=True, aux_risk_weight=-0.1),
                    dict(init_mode="imagenet", mae_checkpoint="m.pt"),        # flag would be ignored
                    dict(periodic_every=-1)):
            with self.assertRaises(ValueError, msg=str(bad)):
                tc.check_recipe_flags(**dict(ok, **bad))

    # -- MAE checkpoint -----------------------------------------------------
    def test_missing_mae_checkpoint_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            tc.resolve_mae_checkpoint("checkpoints/does_not_exist.pt", cfg={})
        with self.assertRaises(FileNotFoundError):
            tc.resolve_mae_checkpoint(None, cfg={"model": {"mae_checkpoint": "checkpoints/does_not_exist.pt"}})

    def test_mae_checkpoint_flag_beats_config_and_relative_paths_use_project_root(self):
        rel = "tests/data/risk_estimator_keys_e019.txt"                      # any file that exists
        self.assertEqual(tc.resolve_mae_checkpoint(rel, cfg={"model": {"mae_checkpoint": "nope.pt"}}), ROOT / rel)
        self.assertEqual(tc.resolve_mae_checkpoint(None, cfg={"model": {"mae_checkpoint": rel}}), ROOT / rel)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mae.pt"
            p.write_bytes(b"x")
            self.assertEqual(tc.resolve_mae_checkpoint(str(p), cfg={}), p)

    # -- optimizer ----------------------------------------------------------
    def test_optimizer_groups_cover_every_parameter_once(self):
        for aux, want_lrs in ((False, [1e-5, 1e-3]), (True, [1e-4, 1e-3, 1e-3])):
            m = build_risk_model(aux_risk=aux)
            opt = tc.build_optimizer(m, encoder_lr=want_lrs[0], weight_decay=1e-4)
            self.assertEqual([g["lr"] for g in opt.param_groups], want_lrs)
            ids = [id(p) for g in opt.param_groups for p in g["params"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(ids), {id(p) for p in m.parameters()})

    # -- loss ---------------------------------------------------------------
    def test_build_loss_on_logits_keeps_config_values(self):
        cfg = tc.load_config(tc.CONFIG_PATH)
        a, b = build_loss(cfg), build_loss(cfg, on_logits=True)
        self.assertFalse(a.on_logits)
        self.assertTrue(b.on_logits)
        for k in ("hazard_threshold", "focal_alpha", "focal_gamma", "tv_coeff"):
            self.assertEqual(getattr(a, k), getattr(b, k), msg=k)
        with self.assertRaises(ValueError):
            build_loss({"loss": {"type": "bce_dice_tv"}}, on_logits=True)

    # -- checkpoint format --------------------------------------------------
    def test_saved_model_state_loads_strict_without_aux(self):
        m = build_risk_model(aux_risk=True)
        model_state, aux_state = tc.split_aux_state(m.state_dict())
        self.assertEqual(set(aux_state), {"aux_head.weight", "aux_head.bias"})
        self.assertFalse(any(k.startswith("aux_head") for k in model_state))
        build_risk_model().load_state_dict(model_state, strict=True)

    def test_split_aux_state_without_aux_keeps_everything(self):
        state = build_risk_model().state_dict()
        model_state, aux_state = tc.split_aux_state(state)
        self.assertEqual(list(model_state), list(state))
        self.assertEqual(aux_state, {})

    def test_checkpoint_state_round_trip_reattaches_aux_head(self):
        torch.manual_seed(0); m = build_risk_model(aux_risk=True)
        ck = tc.model_checkpoint_state(m)
        self.assertEqual(set(ck), {"model", "aux_head"})
        torch.manual_seed(1); m2 = build_risk_model(aux_risk=True)
        tc.load_model_state(m2, ck)
        for k, v in m.state_dict().items():
            torch.testing.assert_close(m2.state_dict()[k], v, atol=0, rtol=0, msg=k)
        # no aux head -> no "aux_head" entry; an aux model cannot silently resume without its head
        self.assertEqual(set(tc.model_checkpoint_state(build_risk_model())), {"model"})
        with self.assertRaises(RuntimeError):
            tc.load_model_state(build_risk_model(aux_risk=True), {"model": ck["model"]})

    def test_checkpoint_dict_loads_with_load_segmenter(self):
        m = build_risk_model(aux_risk=True).eval()
        vm = {"loss": 0.3, "pr_auc": 0.6, "pr_auc_per_location": {"A": 0.5}, "pr_auc_loc_mean": 0.5}
        ck = {**tc.model_checkpoint_state(m), "epoch": 3, "monitor": "val_pr_auc_loc_mean", "best_metric": 0.5,
              "val_metrics": vm, "init_mode": "mae", "run_meta": dict(_META_V2),
              "history": [{"epoch": 3, **tc.flatten_val_metrics(vm)}]}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ck.pt"
            torch.save(ck, p)
            seg = load_segmenter(p)                          # weights_only=True + strict load
        x = torch.rand(1, 1, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(seg(x), m(x), atol=1e-6, rtol=0)

    # -- resume guard -------------------------------------------------------
    def test_resume_with_other_recipe_is_refused(self):
        with self.assertRaises(ValueError):
            tc.check_resume_matches({**_META_V2, "encoder_lr": 1e-5}, {**_META_V2, "encoder_lr": 1e-4})
        for key, val in [("loss_on_logits", False), ("aux_risk_weight", 0.0), ("select_on", "pooled_pr_auc"),
                         ("mae_checkpoint", "/x/other.pt"), ("arch", "other")]:
            with self.assertRaises(ValueError, msg=key):
                tc.check_resume_matches(_META_V2, {**_META_V2, key: val})
        tc.check_resume_matches(_META_V2, {**_META_V2, "max_epochs": 3, "periodic_every": 0})

    def test_resume_of_old_checkpoint_treats_missing_keys_as_defaults(self):
        old = {k: v for k, v in _META_V2.items() if k not in _NEW_META_KEYS}   # E019-style run_meta
        now = {**old, "encoder_lr": 1e-5, "loss_on_logits": False, "aux_risk_weight": 0.0,
               "select_on": "pooled_pr_auc", "mae_checkpoint": None, "arch": "deeplab_mbv3"}
        tc.check_resume_matches(old, now)
        for key, val in [("encoder_lr", 1e-4), ("loss_on_logits", True), ("aux_risk_weight", 0.5),
                         ("select_on", "per_location_pr_auc")]:
            with self.assertRaises(ValueError, msg=key):
                tc.check_resume_matches(old, {**now, key: val})
        # before --mae_checkpoint the path was always configs/cnn.yaml's: the caller supplies it as the default
        mae = {"mae_checkpoint": "/x/mae_best.pt"}
        tc.check_resume_matches(old, {**now, **mae}, missing_defaults=mae)
        with self.assertRaises(ValueError):
            tc.check_resume_matches(old, {**now, "mae_checkpoint": "/x/other.pt"}, missing_defaults=mae)

    def test_mae_checkpoint_stored_relative_to_project_root(self):
        self.assertEqual(tc.portable_path(ROOT / "checkpoints" / "mae_best.pt"), "checkpoints/mae_best.pt")
        self.assertEqual(tc.portable_path("checkpoints/mae_best.pt"), "checkpoints/mae_best.pt")
        self.assertIsNone(tc.portable_path(None))
        with tempfile.TemporaryDirectory() as d:                 # outside the repo: absolute posix
            p = Path(d).resolve() / "mae.pt"
            self.assertEqual(tc.portable_path(p), p.as_posix())
        # a moved repo: the stored value does not depend on where the root is
        other_root = Path(tempfile.gettempdir()) / "elsewhere" / "pa-gnn"
        self.assertEqual(tc.portable_path(other_root / "checkpoints" / "mae_best.pt", root=other_root),
                         "checkpoints/mae_best.pt")

    def test_resume_guard_matches_absolute_and_relative_mae_path(self):
        rel = {**_META_V2, "mae_checkpoint": "checkpoints/mae_best.pt"}
        abs_ = {**_META_V2, "mae_checkpoint": str(ROOT / "checkpoints" / "mae_best.pt")}
        tc.check_resume_matches(rel, abs_)
        tc.check_resume_matches(abs_, rel)
        with self.assertRaises(ValueError):
            tc.check_resume_matches(rel, {**abs_, "mae_checkpoint": str(ROOT / "checkpoints" / "mae_other.pt")})
        # E019-era run_meta (no key) vs a current run that stores the root-relative config path
        old = {k: v for k, v in _META_V2.items() if k not in _NEW_META_KEYS}
        now = {**old, "encoder_lr": 1e-5, "loss_on_logits": False, "aux_risk_weight": 0.0,
               "select_on": "pooled_pr_auc", "mae_checkpoint": "checkpoints/mae_best.pt", "arch": "deeplab_mbv3"}
        tc.check_resume_matches(old, now,
                                missing_defaults={"mae_checkpoint": str(ROOT / "checkpoints" / "mae_best.pt")})
        # same check with the repo at another root
        other_root = Path(tempfile.gettempdir()) / "elsewhere" / "pa-gnn"
        tc.check_resume_matches(rel, {**rel, "mae_checkpoint": str(other_root / "checkpoints" / "mae_best.pt")},
                                root=other_root)

    def test_recipe_flags_reject_non_finite_and_out_of_range_values(self):
        ok = dict(target="v3", init_mode="mae", loss_on_logits=True, aux_risk_weight=0.5,
                  mae_checkpoint=None, periodic_every=1, encoder_lr=1e-4)
        tc.check_recipe_flags(**ok)
        tc.check_recipe_flags(**dict(ok, aux_risk_weight=0.0))                   # 0 = off stays allowed
        for bad in ({"encoder_lr": float("nan")}, {"encoder_lr": float("inf")}, {"encoder_lr": 0.0},
                    {"encoder_lr": -1e-4}, {"aux_risk_weight": float("nan")},
                    {"aux_risk_weight": float("inf")}, {"aux_risk_weight": -0.5}):
            with self.assertRaises(ValueError, msg=str(bad)):
                tc.check_recipe_flags(**dict(ok, **bad))

    # -- history rows -------------------------------------------------------
    def test_history_row_has_only_scalars(self):
        vm = {"loss": 0.3, "total": 0.3, "focal": 0.2, "tv": 0.1, "pr_auc": 0.6, "auroc": 0.7,
              "pr_auc_per_location": {"A": 0.5, "B": float("nan")},
              "auroc_per_location": {"A": 0.8, "B": 0.9}, "pr_auc_loc_mean": 0.5, "n_loc_finite": 1}
        r = tc.flatten_val_metrics(vm)
        self.assertEqual(r["val_n_loc_finite"], 1)                  # scalar column: finite locations behind the mean
        self.assertEqual(r["val_pr_auc_A"], 0.5)
        self.assertTrue(math.isnan(r["val_pr_auc_B"]))
        self.assertEqual(r["val_auroc_A"], 0.8)
        self.assertEqual(r["val_auroc_B"], 0.9)
        self.assertEqual(r["val_pr_auc_loc_mean"], 0.5)
        self.assertEqual(r["val_pr_auc"], 0.6)
        self.assertEqual(r["val_focal"], 0.2)
        for k in ("val_loss", "val_total", "val_pr_auc_per_location", "val_auroc_per_location"):
            self.assertNotIn(k, r)
        self.assertFalse([k for k, v in r.items() if not isinstance(v, (int, float))])

    def test_flatten_without_per_location_matches_old_row(self):
        vm = {"loss": 0.3, "total": 0.3, "focal": 0.2, "mIoU": 0.4, "pr_auc": 0.6, "auroc": 0.7}
        self.assertEqual(tc.flatten_val_metrics(vm),
                         {"val_focal": 0.2, "val_mIoU": 0.4, "val_pr_auc": 0.6, "val_auroc": 0.7})

    def test_flatten_refuses_column_collision(self):
        with self.assertRaises(ValueError):
            tc.flatten_val_metrics({"pr_auc_per_location": {"loc_mean": 0.4}, "pr_auc_loc_mean": 0.5})

    # -- per-location val every 5 epochs -------------------------------------
    def test_validate_per_location_passes_on_logits(self):
        tiles = _tiles(["A", "A", "B"])
        recs = [{"alias": t["alias"], "tile": t} for t in tiles]

        def ds_cls(records, split):
            return [r["tile"] for r in records]

        for on_logits in (False, True):
            torch.manual_seed(0); m = _TinyNet()
            with torch.no_grad():
                m.head.bias.fill_(5.0)                       # logits ~5: outside [0, 1], sigmoid inside
            spy = _SpyLoss(on_logits)
            per = tc.validate_per_location(m, spy, torch.device("cpu"), 2, 0, recs, ds_cls, on_logits=on_logits)
            self.assertEqual(sorted(per), ["A", "B"])
            hi = max(s[1] for s in spy.seen)
            if on_logits:
                self.assertGreater(hi, 1.0)
                self.assertGreater(m.n_logit_calls, 0)
            else:
                self.assertLessEqual(hi, 1.0)

    # -- loop helpers -------------------------------------------------------
    def test_nonfinite_train_loss_stops_run(self):
        tc.check_train_loss_finite(1, 0.3)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(SystemExit) as cm:
                tc.check_train_loss_finite(7, bad)
            self.assertEqual(cm.exception.code, tc.EXIT_NONFINITE_TRAIN_LOSS)
            self.assertNotEqual(cm.exception.code, 0)

    def test_periodic_schedule(self):
        self.assertEqual([e for e in range(1, 13) if tc.is_periodic_epoch(e, 1, 12)], list(range(1, 13)))
        self.assertEqual([e for e in range(1, 13) if tc.is_periodic_epoch(e, 5, 12)], [5, 10, 12])
        self.assertEqual([e for e in range(1, 13) if tc.is_periodic_epoch(e, 0, 12)], [])


# ---------------------------------------------------------------------------
# Task 8: auxiliary-loss gradient balance (scripts/aux_grad_balance.py, pre-run λ choice)
# ---------------------------------------------------------------------------
import contextlib                                       # noqa: E402
import io                                               # noqa: E402
from scripts import aux_grad_balance as agb             # noqa: E402


def _aux_batch(n=2, size=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"image": torch.rand(n, 1, size, size, generator=g),
            "risk": (torch.rand(n, 1, size, size, generator=g) > 0.7).float(),
            "valid": torch.ones(n, 1, size, size),
            "risk_soft": torch.rand(n, 1, size, size, generator=g)}


class TestAuxGradBalance(unittest.TestCase):
    def _choose(self, r):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lam = agb.choose_lambda(r)
        return lam, buf.getvalue()

    def test_choose_lambda_table(self):
        for r, want in [(1.5, 0.5), (2.0, 0.5), (3, 0.2), (6, 0.1), (15, 0.05), (40, 0.02)]:
            lam, out = self._choose(r)
            self.assertEqual(lam, want, f"median_r={r}")
            self.assertEqual(out, "", f"median_r={r} must not warn")

    def test_choose_lambda_boundaries_are_inclusive(self):
        # lambda * median_r <= 1 : 5 -> 0.2, 10 -> 0.1, 20 -> 0.05, 50 -> 0.02
        for r, want in [(5.0, 0.2), (10.0, 0.1), (20.0, 0.05), (50.0, 0.02)]:
            self.assertEqual(self._choose(r)[0], want, f"median_r={r}")

    def test_choose_lambda_none_qualifies_warns_and_returns_floor(self):
        lam, out = self._choose(100)
        self.assertEqual(lam, 0.02)
        self.assertIn("WARNING", out)

    def test_choose_lambda_rejects_nan(self):
        with self.assertRaises(ValueError):
            agb.choose_lambda(float("nan"))

    def test_summarize(self):
        s = agb.summarize([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual((s["median"], s["q25"], s["q75"], s["iqr"], s["n"]), (3.0, 2.0, 4.0, 2.0, 5))

    def test_grad_ratio_is_finite_positive_and_side_effect_free(self):
        torch.manual_seed(0)
        model = build_risk_model(aux_risk=True)
        loss_fn = RiskLossFocal(on_logits=True)
        before = [p.detach().clone() for p in model.parameters()]
        r = agb.grad_ratio(model, _aux_batch(), loss_fn)
        self.assertIsInstance(r, float)
        self.assertTrue(math.isfinite(r) and r > 0, r)
        for b, p in zip(before, model.parameters()):
            self.assertTrue(torch.equal(b, p.detach()))      # no optimizer step
            self.assertIsNone(p.grad)                        # nothing left in .grad
        self.assertTrue(model.training)

    def test_grad_ratio_matches_hand_computed_norms(self):
        torch.manual_seed(1)
        model = build_risk_model(aux_risk=True)             # train mode: dropout is on, so seed each forward
        loss_fn = RiskLossFocal(on_logits=True)
        batch = _aux_batch(seed=3)
        params = list(model.decoder.decode_conv.parameters())

        torch.manual_seed(123)
        h, a = model.forward_train(batch["image"])
        main = loss_fn(h, batch["risk"], batch["valid"])[0]
        aux = aux_risk_loss(a, batch["risk_soft"], batch["valid"])
        norm = lambda loss: torch.sqrt(sum((g ** 2).sum() for g in
                                           torch.autograd.grad(loss, params, retain_graph=True))).item()
        want = norm(aux) / norm(main)

        torch.manual_seed(123)
        self.assertAlmostEqual(agb.grad_ratio(model, batch, loss_fn), want, places=4)

    def test_measure_ratios_updates_with_lambda_zero(self):
        torch.manual_seed(2)
        model = build_risk_model(aux_risk=True)
        loss_fn = RiskLossFocal(on_logits=True)
        opt = tc.build_optimizer(model, 1e-4, 1e-4)
        aux0 = [p.detach().clone() for p in model.aux_head.parameters()]
        dec0 = model.decoder.decode_conv[0].weight.detach().clone()
        rs = agb.measure_ratios(model, [_aux_batch(seed=0), _aux_batch(seed=1), _aux_batch(seed=2)],
                                loss_fn, opt, torch.device("cpu"), n_batches=2, grad_clip=1.0)
        self.assertEqual(len(rs), 2)                         # stops at n_batches
        self.assertTrue(all(math.isfinite(r) and r > 0 for r in rs))
        self.assertFalse(torch.equal(dec0, model.decoder.decode_conv[0].weight.detach()))   # it trained
        for a, p in zip(aux0, model.aux_head.parameters()):                                 # lambda = 0
            self.assertTrue(torch.equal(a, p.detach()))

    def test_out_json_guard_refuses_existing_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            agb.check_out_json_free(p)                       # free: fine
            agb.check_out_json_free(None)                    # no file requested: fine
            p.write_text("{}")
            with self.assertRaises(FileExistsError):
                agb.check_out_json_free(p)

    def test_cli_defaults(self):
        a = agb.parse_args([])
        self.assertEqual((a.n_batches, a.late_fraction, a.device, a.out_json), (None, 0.25, "auto", None))

    def test_micro_batch_ratio_matches_full_batch(self):
        # eval-mode BN so batch statistics cannot differ between chunks; equal valid counts per tile
        torch.manual_seed(0)
        model = build_risk_model(aux_risk=True)
        loss_fn = build_loss({}, on_logits=True)
        g = torch.Generator().manual_seed(3)
        batch = {"image": torch.rand(4, 1, 64, 64, generator=g),
                 "risk": (torch.rand(4, 64, 64, generator=g) > 0.8).float(),
                 "valid": torch.ones(4, 64, 64),
                 "risk_soft": torch.rand(4, 64, 64, generator=g)}
        for m in model.modules():
            if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.Dropout)):
                m.eval()
        model.train = lambda mode=True: model   # keep the eval-mode layers fixed inside grad_ratio
        full = agb.grad_ratio(model, batch, loss_fn, micro_batch=None)
        split = agb.grad_ratio(model, batch, loss_fn, micro_batch=2)
        self.assertAlmostEqual(full, split, places=4)

    def test_late_ratios_takes_the_last_quarter(self):
        self.assertEqual(agb.late_ratios(list(range(8)), 0.25), [6, 7])
        self.assertEqual(agb.late_ratios([1.0, 2.0, 3.0], 0.25), [3.0])     # ceil, at least one
        with self.assertRaises(ValueError):
            agb.late_ratios([1.0], 0.0)


class TestMaeInitGuards(unittest.TestCase):
    """Candidate B must start from a complete Stage 0 v2 export, never a partial or v1 file."""

    def _export(self, d, drop=None, meta=True):
        state = {f"backbone.features.{k}": v for k, v in build_risk_model().features.state_dict().items()}
        if drop:
            del state[f"backbone.features.{drop}"]
        ck = {"encoder_state_dict": state}
        if meta:
            ck["mae_meta"] = {"run_meta": {"run_name": "mae_v2_test"}, "epoch": 1}
        p = Path(d) / "enc.pt"
        torch.save(ck, p)
        return p

    def test_partial_encoder_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                build_risk_model(mae_checkpoint=self._export(d, drop="16.0.weight"))

    def test_complete_encoder_loads(self):
        with tempfile.TemporaryDirectory() as d:
            build_risk_model(mae_checkpoint=self._export(d))

    def test_explicit_checkpoint_needs_v2_meta(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                tc.check_mae_v2_export(self._export(d, meta=False))
            self.assertEqual(tc.check_mae_v2_export(self._export(d))["epoch"], 1)

    @unittest.skipUnless((ROOT / "checkpoints" / "mae_best.pt").exists(), "v1 MAE checkpoint not present")
    def test_v1_mae_best_is_refused_as_explicit_checkpoint(self):
        with self.assertRaises(ValueError):
            tc.check_mae_v2_export(ROOT / "checkpoints" / "mae_best.pt")


# ---------------------------------------------------------------------------
# MOMO plan Task 4: --arch / layer decay / grad accumulation / ensemble specs (pure torch)
# ---------------------------------------------------------------------------
import warnings                                         # noqa: E402
from src.models import load_segmenter as ls             # noqa: E402
from scripts import eval_cnn_compare as ecc             # noqa: E402

_MOMO_OK = dict(target="v3", init_mode="imagenet", loss_on_logits=True, aux_risk_weight=0.0,
                mae_checkpoint=None, periodic_every=0, encoder_lr=1e-4, arch="momo_vitb16",
                momo_weights="w.pt", decoder_lr=1e-3, layer_decay=0.65, batch_size=4, grad_accum=2)


class _FakeViT(torch.nn.Module):
    """The MOMO encoder's parameter names (vit_customized, depth 12) at toy sizes, pure torch."""

    def __init__(self, dim=4, depth=12):
        super().__init__()
        self.patch_embed = torch.nn.Module()
        self.patch_embed.proj = torch.nn.Conv2d(3, dim, 2, stride=2)
        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = torch.nn.Parameter(torch.zeros(1, 5, dim))
        self.blocks = torch.nn.ModuleList()
        for _ in range(depth):
            b = torch.nn.Module()
            b.norm1 = torch.nn.LayerNorm(dim)
            b.mlp = torch.nn.Linear(dim, dim)
            self.blocks.append(b)
        self.norm = torch.nn.LayerNorm(dim)


class _FakeMomo(torch.nn.Module):
    """MomoSegmenter's layout: encoder registered first, seg.encoder IS the encoder, seg.decoder."""

    def __init__(self):
        super().__init__()
        self.encoder = _FakeViT()
        self.seg = torch.nn.Module()
        self.seg.encoder = self.encoder
        self.seg.decoder = torch.nn.Sequential(torch.nn.Conv2d(4, 4, 1), torch.nn.BatchNorm2d(4))


class _NoBNNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Conv2d(1, 3, 3, padding=1), torch.nn.Tanh(),
                                        torch.nn.Conv2d(3, 1, 1))

    def forward(self, x):
        return torch.sigmoid(self.body(x))


def _mse(pred, target, valid):
    loss = ((pred[:, 0] - target) ** 2).mean()          # (B,1,H,W) vs (B,H,W): no broadcasting
    return loss, {"total": loss.item()}


class _CountingSGD(torch.optim.SGD):
    n_steps = 0

    def step(self, closure=None):
        self.n_steps += 1
        return super().step(closure)


def _batches(n_tiles, bs, seed=3):
    tiles = _tiles(["A"] * n_tiles, size=8, seed=seed)
    return [torch.utils.data.default_collate(tiles[i:i + bs]) for i in range(0, n_tiles, bs)]


def _lr_by_name(module, groups):
    names = {id(p): n for n, p in module.named_parameters()}
    return ({names[id(p)]: g["lr"] for g in groups for p in g["params"]},
            {names[id(p)]: g["weight_decay"] for g in groups for p in g["params"]})


class TestMomoTrainingFlags(unittest.TestCase):
    # -- CLI / flags ----------------------------------------------------------
    def test_defaults_unchanged(self):
        a = tc.parse_args([])
        self.assertEqual((a.arch, a.momo_weights, a.decoder_lr, a.layer_decay, a.batch_size, a.grad_accum),
                         ("deeplab_mbv3", None, 1e-3, 1.0, None, 1))
        self.assertEqual(tc.DECODER_LR, 1e-3)
        self.assertEqual(tc.eta_min_for("deeplab_mbv3"), 1e-6)            # E019 schedule floor
        with self.assertRaises(SystemExit):
            tc.parse_args(["--arch", "vit"])

    def test_momo_flags_parse(self):
        a = tc.parse_args(["--arch", "momo_vitb16", "--momo_weights", "w.pt", "--decoder_lr", "5e-4",
                           "--layer_decay", "0.65", "--batch_size", "4", "--grad_accum", "2"])
        self.assertEqual((a.arch, a.momo_weights, a.decoder_lr, a.layer_decay, a.batch_size, a.grad_accum),
                         ("momo_vitb16", "w.pt", 5e-4, 0.65, 4, 2))

    def test_momo_with_aux_is_refused(self):
        tc.check_recipe_flags(**_MOMO_OK)
        with self.assertRaises(ValueError):
            tc.check_recipe_flags(**dict(_MOMO_OK, aux_risk_weight=0.5))

    def test_momo_without_loss_on_logits_is_refused(self):
        with self.assertRaises(ValueError):
            tc.check_recipe_flags(**dict(_MOMO_OK, loss_on_logits=False))
        # the CNN keeps its E019 default (probability loss)
        tc.check_recipe_flags(**dict(_MOMO_OK, arch="deeplab_mbv3", momo_weights=None, layer_decay=1.0,
                                     init_mode="mae", periodic_every=None, loss_on_logits=False))

    def test_momo_flag_errors_come_before_any_output(self):
        """train_cnn raises on the momo flag checks before it resolves paths or writes a file."""
        import unittest.mock as mock
        with mock.patch.object(tc, "resolve_run_paths", side_effect=AssertionError("got past the flag checks")):
            with self.assertRaises(ValueError):
                tc.train_cnn(init_mode="imagenet", target="v3", arch="momo_vitb16", momo_weights="w.pt",
                             loss_on_logits=False, periodic_every=0, run_name="never_written_smoke")

    def test_momo_flag_combinations(self):
        for bad in ({"init_mode": "mae"}, {"init_mode": "random"}, {"momo_weights": None},
                    {"periodic_every": None}, {"periodic_every": 1},
                    {"arch": "deeplab_mbv3"},                  # momo_weights / layer_decay would be ignored
                    {"arch": "deeplab_mbv3", "momo_weights": None},   # layer_decay 0.65 ignored
                    {"arch": "vit"}, {"decoder_lr": 0.0}, {"decoder_lr": float("nan")},
                    {"layer_decay": 0.0}, {"layer_decay": 1.5}, {"layer_decay": float("nan")},
                    {"grad_accum": 0}, {"batch_size": 0}):
            with self.assertRaises(ValueError, msg=str(bad)):
                tc.check_recipe_flags(**dict(_MOMO_OK, **bad))
        # the CNN may use the batch / accumulation / decoder-LR flags
        tc.check_recipe_flags(**dict(_MOMO_OK, arch="deeplab_mbv3", momo_weights=None, layer_decay=1.0,
                                     init_mode="mae", periodic_every=None))

    def test_new_flags_must_match_on_resume(self):
        for k in ("arch", "momo_weights", "decoder_lr", "layer_decay", "batch_size", "grad_accum"):
            self.assertIn(k, tc._RESUME_MUST_MATCH)
        momo = {**_META_V2, "arch": "momo_vitb16", "momo_weights": "checkpoints/external/w.pt",
                "decoder_lr": 1e-3, "layer_decay": 0.65, "batch_size": 4, "grad_accum": 2}
        tc.check_resume_matches(momo, dict(momo))
        tc.check_resume_matches(momo, {**momo, "momo_weights": str(ROOT / "checkpoints" / "external" / "w.pt")})
        for key, val in [("momo_weights", "other.pt"), ("decoder_lr", 5e-4), ("layer_decay", 0.75),
                         ("batch_size", 2), ("grad_accum", 4)]:
            with self.assertRaises(ValueError, msg=key):
                tc.check_resume_matches(momo, {**momo, key: val})
        # a run_meta from before these flags = the E019 defaults (batch size 8 = configs/cnn.yaml)
        old = {k: v for k, v in _META_V2.items() if k != "arch"}
        tc.check_resume_matches(old, {**old, "arch": "deeplab_mbv3", "momo_weights": None, "decoder_lr": 1e-3,
                                      "layer_decay": 1.0, "batch_size": 8, "grad_accum": 1})
        with self.assertRaises(ValueError):
            tc.check_resume_matches(old, {**old, "batch_size": 4})

    def test_cnn_optimizer_decoder_lr_flag(self):
        m = build_risk_model()
        self.assertEqual([g["lr"] for g in tc.build_optimizer(m, 1e-5, 1e-4).param_groups], [1e-5, 1e-3])
        self.assertEqual([g["lr"] for g in tc.build_optimizer(m, 1e-5, 1e-4, decoder_lr=5e-4).param_groups],
                         [1e-5, 5e-4])

    # -- layer-wise LR decay ------------------------------------------------------
    def test_layer_decay_lrs(self):
        enc, base = _FakeViT(), 1e-4
        lr, _ = _lr_by_name(enc, tc.vit_param_groups(enc, base, 0.65, 0.05))
        self.assertEqual(set(lr), {n for n, _ in enc.named_parameters()})
        self.assertAlmostEqual(lr["blocks.11.mlp.weight"], base * 0.65, delta=1e-18)       # layer id 12
        self.assertAlmostEqual(lr["blocks.10.mlp.weight"], base * 0.65 ** 2, delta=1e-18)  # layer id 11
        for n in ("patch_embed.proj.weight", "patch_embed.proj.bias", "cls_token", "pos_embed"):
            self.assertAlmostEqual(lr[n], base * 0.65 ** 13, delta=1e-20, msg=n)            # layer id 0
        self.assertAlmostEqual(lr["norm.weight"], base, delta=1e-18)                       # layer id 13
        for i in range(12):
            self.assertAlmostEqual(lr[f"blocks.{i}.norm1.bias"], base * 0.65 ** (12 - i), delta=1e-18)
        flat, _ = _lr_by_name(enc, tc.vit_param_groups(enc, base, 1.0, 0.05))
        self.assertEqual(set(flat.values()), {base})

    def test_no_decay_on_pos_cls_and_1d(self):
        enc = _FakeViT()
        _, wd = _lr_by_name(enc, tc.vit_param_groups(enc, 1e-4, 0.65, 0.05))
        for n, p in enc.named_parameters():
            want = 0.0 if (p.ndim <= 1 or n in ("pos_embed", "cls_token")) else 0.05
            self.assertEqual(wd[n], want, msg=n)
        self.assertEqual(wd["pos_embed"], 0.0)
        self.assertEqual(wd["cls_token"], 0.0)
        self.assertEqual(wd["blocks.3.mlp.weight"], 0.05)
        self.assertEqual(wd["patch_embed.proj.weight"], 0.05)

    def test_unknown_encoder_parameter_is_refused(self):
        enc = _FakeViT()
        enc.head = torch.nn.Linear(4, 1)
        with self.assertRaises(ValueError):
            tc.vit_param_groups(enc, 1e-4, 0.65, 0.05)

    def test_momo_optimizer_groups_cover_every_parameter_once(self):
        m = _FakeMomo()
        opt = tc.build_momo_optimizer(m, 1e-4, 1e-3, 0.65)
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in m.parameters()})
        enc = [g for g in opt.param_groups if g["layer_id"] is not None]
        dec = [g for g in opt.param_groups if g["layer_id"] is None]
        self.assertEqual(opt.param_groups[-len(dec):], dec)                  # decoder groups come last
        self.assertEqual({id(p) for g in dec for p in g["params"]}, {id(p) for p in m.seg.decoder.parameters()})
        self.assertEqual({id(p) for g in enc for p in g["params"]}, {id(p) for p in m.encoder.parameters()})
        # one weight decay, 0.05 (D045 / E041), split like the encoder: ndim <= 1 -> 0; never the config 1e-4
        self.assertEqual(tc.MOMO_WEIGHT_DECAY, 0.05)
        for g in dec:
            self.assertEqual(g["lr"], 1e-3)
            for p in g["params"]:
                self.assertEqual(g["weight_decay"], 0.0 if p.ndim <= 1 else 0.05)
        self.assertEqual(sorted(g["weight_decay"] for g in dec), [0.0, 0.05])
        self.assertEqual(opt.defaults["weight_decay"], 0.05)

    def test_momo_cosine_eta_min_zero(self):
        def run(eta_min):
            opt = tc.build_momo_optimizer(_FakeMomo(), 1e-4, 1e-3, 0.65)
            sched = tc.build_scheduler(opt, 60, eta_min)
            start = [g["initial_lr"] for g in opt.param_groups]
            worst = [0.0] * len(start)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")              # scheduler.step() without optimizer.step()
                for _ in range(60):
                    sched.step()
                    worst = [max(w, g["lr"]) for w, g in zip(worst, opt.param_groups)]
            return start, worst, [g["lr"] for g in opt.param_groups]

        start, worst, end = run(tc.eta_min_for("momo_vitb16"))
        self.assertEqual(tc.eta_min_for("momo_vitb16"), 0.0)
        for s, w, e in zip(start, worst, end):
            self.assertLessEqual(w, s * (1 + 1e-9))          # never above its base LR
            self.assertLessEqual(e, s)
        self.assertAlmostEqual(min(start), 1e-4 * 0.65 ** 13, delta=1e-20)
        # sensitivity: the CNN floor 1e-6 would lift the lowest groups above their base LR
        start, _, end = run(1e-6)
        self.assertTrue(any(e > s for s, e in zip(start, end)))

    # -- gradient accumulation ----------------------------------------------------
    def test_grad_accum_equals_big_batch(self):
        dev = torch.device("cpu")
        for clip in (1e9, 0.01):                             # 0.01: clipping active, on the summed gradient
            torch.manual_seed(0); big = _NoBNNet()
            trainer.train_one_epoch(big, _batches(8, 8), torch.optim.SGD(big.parameters(), lr=0.1), _mse, dev,
                                    grad_clip=clip)
            torch.manual_seed(0); acc = _NoBNNet()
            trainer.train_one_epoch(acc, _batches(8, 4), torch.optim.SGD(acc.parameters(), lr=0.1), _mse, dev,
                                    grad_clip=clip, grad_accum=2)
            for a, b in zip(big.parameters(), acc.parameters()):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
        torch.manual_seed(0); two = _NoBNNet()                # sensitivity: two plain steps differ
        trainer.train_one_epoch(two, _batches(8, 4), torch.optim.SGD(two.parameters(), lr=0.1), _mse, dev)
        self.assertGreater(max((a - b).abs().max().item() for a, b in zip(big.parameters(), two.parameters())),
                           1e-5)

    def test_grad_accum_leftover_discarded(self):
        dev = torch.device("cpu")
        torch.manual_seed(0); m = _NoBNNet()
        opt = _CountingSGD(m.parameters(), lr=0.1)
        with self.assertLogs("src.training.trainer", level="WARNING") as cm:
            r = trainer.train_one_epoch(m, _batches(10, 2), opt, _mse, dev, grad_accum=2)  # 5 micro-batches
        self.assertEqual(opt.n_steps, 2)
        self.assertTrue(any("discarded 1 leftover" in line for line in cm.output), cm.output)
        self.assertTrue(all(p.grad is None for p in m.parameters()))       # leftover gradient dropped
        torch.manual_seed(0); ref = _NoBNNet()                              # = the first 4 micro-batches only
        trainer.train_one_epoch(ref, _batches(10, 2)[:4], torch.optim.SGD(ref.parameters(), lr=0.1), _mse, dev,
                                grad_accum=2)
        for a, b in zip(m.parameters(), ref.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertTrue(np.isfinite(r["loss"]))

    def test_grad_accum_amp_branch_with_mock_scaler(self):
        """scaler branch: scale(micro loss / K) for every micro-batch (leftover included, and it is
        backpropagated); unscale_ / step / update once per K micro-batches; no step on the leftover;
        reported loss = undivided mean over all micro-batches."""
        events, scaled, micro = [], [], []

        class _MockScaler:
            def scale(self, loss):
                scaled.append(loss.item())
                events.append("scale")
                return loss

            def unscale_(self, opt):
                events.append("unscale_")

            def step(self, opt):
                events.append("step")
                opt.step()

            def update(self):
                events.append("update")

        def loss_fn(pred, target, valid):
            loss, comps = _mse(pred, target, valid)
            micro.append(loss.item())
            return loss, comps

        torch.manual_seed(0); m = _NoBNNet()
        n_backward = []
        m.body[0].weight.register_hook(lambda g: n_backward.append(1))
        opt = _CountingSGD(m.parameters(), lr=0.1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                  # autocast('cuda') on CPU tensors
            with self.assertLogs("src.training.trainer", level="WARNING") as cm:
                r = trainer.train_one_epoch(m, _batches(10, 2), opt, loss_fn, torch.device("cpu"),
                                            scaler=_MockScaler(), grad_accum=2)
        self.assertEqual(len(micro), 5)
        self.assertEqual(len(scaled), 5)
        for s, u in zip(scaled, micro):
            self.assertAlmostEqual(s, u / 2, places=7)
        self.assertEqual(len(n_backward), 5)                 # leftover backpropagated too ...
        self.assertEqual(events, ["scale", "scale", "unscale_", "step", "update",
                                  "scale", "scale", "unscale_", "step", "update",
                                  "scale"])                  # ... but never stepped
        self.assertEqual(opt.n_steps, 2)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertTrue(any("discarded 1 leftover" in line for line in cm.output), cm.output)
        self.assertAlmostEqual(r["loss"], sum(micro) / 5, places=7)

    def test_grad_accum_one_steps_every_batch_without_warning(self):
        torch.manual_seed(0); m = _NoBNNet()
        opt = _CountingSGD(m.parameters(), lr=0.1)
        with self.assertNoLogs("src.training.trainer", level="WARNING"):
            trainer.train_one_epoch(m, _batches(10, 2), opt, _mse, torch.device("cpu"))
        self.assertEqual(opt.n_steps, 5)
        with self.assertRaises(ValueError):
            trainer.train_one_epoch(m, _batches(4, 2), opt, _mse, torch.device("cpu"), grad_accum=0)


class TestEnsembleSpecs(unittest.TestCase):
    """load_segmenter("ens:a+b" / "ensmax:" / "enslogit:"), eval_cnn_compare.ckpt_meta."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.paths = []
        for i, seed in enumerate((1, 2)):
            torch.manual_seed(seed)
            p = d / f"m{i}.pt"
            torch.save({"model": build_risk_model().state_dict(), "epoch": 3 + i, "monitor": "val_pr_auc_loc_mean",
                        "best_metric": 0.5 + i / 10, "run_meta": {"arch": "deeplab_mbv3", "seed": seed}}, p)
            cls.paths.append(str(p))
        torch.manual_seed(0)
        cls.x = torch.rand(2, 1, 64, 64)
        cls.members = [ls.load_segmenter(p) for p in cls.paths]
        with torch.no_grad():
            cls.p = [m(cls.x) for m in cls.members]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _spec(self, prefix):
        return prefix + "+".join(self.paths)

    def test_members_differ(self):
        self.assertGreater((self.p[0] - self.p[1]).abs().max().item(), 1e-4)

    def test_ens_is_mean_of_member_probs(self):
        ens = ls.load_segmenter(self._spec("ens:"))
        self.assertIsInstance(ens, ls.EnsembleMean)
        self.assertTrue(all(not m.training for m in ens.members))
        out = ens(self.x)
        torch.testing.assert_close(out, (self.p[0] + self.p[1]) / 2, atol=0, rtol=0)
        self.assertFalse(out.requires_grad)
        ens.train()                                          # must not reach the members (BN would change)
        self.assertTrue(ens.training)
        self.assertTrue(all(not m.training for m in ens.members))
        torch.testing.assert_close(ens(self.x), out, atol=0, rtol=0)

    def test_ensmax(self):
        ens = ls.load_segmenter(self._spec("ensmax:"))
        self.assertIsInstance(ens, ls.EnsembleMax)
        torch.testing.assert_close(ens(self.x), torch.maximum(self.p[0], self.p[1]), atol=0, rtol=0)
        ens.train(True)
        self.assertTrue(all(not m.training for m in ens.members))

    def test_enslogit_is_sigmoid_of_mean_clipped_logit(self):
        ens = ls.load_segmenter(self._spec("enslogit:"))
        self.assertIsInstance(ens, ls.EnsembleLogitMean)
        def hand(probs):          # exact clip [1e-6, 1 - 1e-6], logit / mean / sigmoid, all in float64
            q = [p.double().clamp(1e-6, 1 - 1e-6) for p in probs]
            return torch.sigmoid(sum(torch.log(v / (1 - v)) for v in q) / len(q))

        out = ens(self.x)
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out.double(), hand(self.p), atol=1e-6, rtol=0)
        # clipping is exact: members saturated at 0 and 1 cancel to 0.5; one member at 0 and one at
        # 1e-6 give the same output (both clip to 1e-6)
        sat_in = [torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)]
        sat = ens.combine(sat_in)
        self.assertEqual(sat.dtype, torch.float32)
        self.assertTrue(torch.isfinite(sat).all())
        torch.testing.assert_close(sat.double(), hand(sat_in), atol=1e-6, rtol=0)
        torch.testing.assert_close(sat, torch.full((1, 1, 2, 2), 0.5), atol=1e-7, rtol=0)
        lo = torch.full((1, 1, 2, 2), 1e-6, dtype=torch.float64)
        torch.testing.assert_close(ens.combine([torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2)]),
                                   lo.float(), atol=1e-12, rtol=0)
        ens.train()
        self.assertTrue(all(not m.training for m in ens.members))

    def test_members_are_resolved_one_by_one(self):
        d = Path(self.paths[0]).parent
        ens = ls.load_segmenter("ens:m0.pt+m1.pt", resolve=lambda m: d / m)
        torch.testing.assert_close(ens(self.x), (self.p[0] + self.p[1]) / 2, atol=0, rtol=0)

    def test_members_dispatch_on_their_own_arch(self):
        class _Const(torch.nn.Module):
            def forward(self, x):
                return torch.full_like(x, 0.25)

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "const.pt"
            torch.save({"model": {}, "run_meta": {"arch": "_test_const"}}, p)
            ls.ARCH_BUILDERS["_test_const"] = lambda ck: _Const()
            try:
                ens = ls.load_segmenter(f"ens:{self.paths[0]}+{p}")
            finally:
                del ls.ARCH_BUILDERS["_test_const"]
        self.assertIsInstance(ens.members[0], type(self.members[0]))
        self.assertIsInstance(ens.members[1], _Const)
        torch.testing.assert_close(ens(self.x), (self.p[0] + 0.25) / 2, atol=0, rtol=0)

    def test_bad_specs_are_refused(self):
        self.assertIsNone(ls.parse_ensemble_spec("checkpoints/cnn_recipe2_s42_best.pt"))
        for bad in ("ens:a.pt", "ens:a.pt+", "ensmax:+b.pt", "enslogit:", "ens:ensmax:a.pt+b.pt+c.pt"):
            with self.assertRaises(ValueError, msg=bad):
                ls.parse_ensemble_spec(bad)

    def test_ckpt_meta_for_spec(self):
        one = ecc.ckpt_meta(self.paths[0])
        self.assertEqual(set(one), {"epoch", "monitor", "best_metric", "run_meta"})
        self.assertEqual((one["epoch"], one["monitor"], one["best_metric"]), (3, "val_pr_auc_loc_mean", 0.5))
        for prefix, kind in (("ens:", "ens_mean"), ("ensmax:", "ens_max"), ("enslogit:", "ens_logit")):
            meta = ecc.ckpt_meta(self._spec(prefix))
            self.assertEqual(meta["kind"], kind)
            self.assertEqual(meta["members"], [ecc.ckpt_meta(p) for p in self.paths])
            self.assertEqual([m["epoch"] for m in meta["members"]], [3, 4])

    def test_panel_title_for_spec(self):
        self.assertEqual(ecc.panel_title("new", "enslogit:checkpoints/a_best.pt+checkpoints/b_best.pt"),
                         "New CNN (ens_logit: a_best + b_best)")
        self.assertEqual(ecc.panel_title("old", "checkpoints/a_best.pt"), "Old CNN (a_best)")


if __name__ == "__main__":
    unittest.main()
