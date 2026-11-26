"""
MAE v2 (Stage 0 v2, D044) tests: patch masks + label-free tile corpus (Task 2),
the dense masked autoencoder (Task 3), the stage-3 encoder export (Task 4) and the
training-script guards (Task 5).

Run from project root:
    python -m unittest tests.test_mae_dense -v
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.train_cnn import CLEAN_TRAIN_EXCLUDE
from src.data.ssl_tiles import ImageOnlyTiles, ssl_records
from src.models.mae_dense import (TAP_CHANNELS, TAP_INDICES, DenseMaskedAutoencoder, make_patch_mask,
                                  masked_input, patch_norm_mse, upsample_mask)

V3_TRAIN = ROOT / "data" / "processed" / "tile_manifest_physical_v3_train.csv"
MANIFEST_FIELDS = ["split", "alias", "row", "col", "image_npy", "risk_npy", "hazard_npy", "valid_npy",
                   "nodata_frac", "sat_frac", "hazardous_frac", "hazard_rule", "pixel_size_m"]


def _write_manifest(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "0") for k in MANIFEST_FIELDS})
    return path


def _row(split: str, alias: str, i: int, image_npy: str = "x.npy") -> dict:
    return {"split": split, "alias": alias, "row": str(i), "col": "0", "image_npy": image_npy,
            "risk_npy": "missing_risk.npy", "hazard_npy": "missing_hazard.npy",
            "valid_npy": "missing_valid.npy"}


# ---------------------------------------------------------------------------
# Task 2: masks and the SSL corpus
# ---------------------------------------------------------------------------

class TestPatchMask(unittest.TestCase):
    def test_mask_count_exact(self):
        m = make_patch_mask(4, 16, 0.6, torch.Generator().manual_seed(0))
        self.assertEqual(m.shape, (4, 16, 16))
        self.assertEqual(m.dtype, torch.bool)
        self.assertTrue((m.flatten(1).sum(1) == 154).all())

    def test_mask_reproducible_with_generator(self):
        a = make_patch_mask(2, 16, .6, torch.Generator().manual_seed(1))
        b = make_patch_mask(2, 16, .6, torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a[0], a[1]))      # each sample draws its own mask

    def test_upsample_mask_blocks(self):
        m = make_patch_mask(4, 16, 0.6, torch.Generator().manual_seed(0))
        u = upsample_mask(m, 512)
        self.assertEqual(u.shape, (4, 1, 512, 512))
        self.assertEqual(u.dtype, torch.bool)
        self.assertTrue(torch.equal(u[:, 0, ::32, ::32], m))
        self.assertTrue(torch.equal(u[:, 0, 31::32, 31::32], m))    # whole 32x32 blocks
        self.assertEqual(int(u.sum()), 4 * 154 * 32 * 32)


class TestSslRecords(unittest.TestCase):
    def test_ssl_records_refuse_val_rows(self):
        with tempfile.TemporaryDirectory() as d:
            bad = _write_manifest(Path(d) / "m.csv", [_row("train", "A_1", 0), _row("val", "B_1", 0)])
            with self.assertRaises(ValueError):
                ssl_records(bad, [])

    def test_ssl_records_monitor_every_nth_in_order(self):
        with tempfile.TemporaryDirectory() as d:
            rows = [_row("train", "A_1" if i < 7 else "B_1", i, f"img{i}.npy") for i in range(12)]
            pre, mon = ssl_records(_write_manifest(Path(d) / "m.csv", rows), ["B_1"], monitor_every=3)
            self.assertEqual([r["image_npy"] for r in mon], ["img0.npy", "img3.npy", "img6.npy"])
            self.assertEqual([r["image_npy"] for r in pre], ["img1.npy", "img2.npy", "img4.npy", "img5.npy"])

    def test_ssl_records_exclusions_and_disjoint_monitor(self):
        pre, mon = ssl_records(V3_TRAIN, CLEAN_TRAIN_EXCLUDE)
        self.assertFalse({r["alias"] for r in pre + mon} & set(CLEAN_TRAIN_EXCLUDE))
        self.assertFalse({r["image_npy"] for r in pre} & {r["image_npy"] for r in mon})
        self.assertEqual(len(pre) + len(mon), 16345)
        self.assertEqual(len(mon), 327)
        self.assertTrue(all(r["split"] == "train" for r in pre + mon))


class TestImageOnlyTiles(unittest.TestCase):
    def test_image_only_tiles_reads_no_labels(self):
        with tempfile.TemporaryDirectory() as d:
            img = np.random.default_rng(0).random((512, 512)).astype(np.float32)
            np.save(Path(d) / "t_image.npy", img)
            recs = [_row("train", "A_1", 0, str(Path(d) / "t_image.npy"))]   # label paths do not exist
            x = ImageOnlyTiles(recs, augment=False)[0]
            self.assertEqual(x.shape, (1, 512, 512))
            self.assertEqual(x.dtype, torch.float32)
            self.assertTrue(torch.equal(x[0], torch.from_numpy(img)))
            self.assertEqual(len(ImageOnlyTiles(recs, augment=True)), 1)

    def test_augmentation_is_flip_rot90_only(self):
        with tempfile.TemporaryDirectory() as d:
            img = np.arange(512 * 512, dtype=np.float32).reshape(512, 512) / (512 * 512)
            np.save(Path(d) / "t_image.npy", img)
            ds = ImageOnlyTiles([_row("train", "A_1", 0, str(Path(d) / "t_image.npy"))], augment=True)
            base = torch.from_numpy(img)
            dihedral = []
            for flip in (False, True):
                b = base.flip(-1) if flip else base
                dihedral += [torch.rot90(b, k, (0, 1)) for k in range(4)]
            torch.manual_seed(0)
            seen = set()
            for _ in range(64):
                x = ds[0][0]
                hit = [i for i, t in enumerate(dihedral) if torch.equal(x, t)]
                self.assertEqual(len(hit), 1)          # exactly one of the 8 dihedral transforms, no interpolation
                seen.add(hit[0])
            self.assertGreater(len(seen), 4)


# ---------------------------------------------------------------------------
# Task 3: the dense masked autoencoder (Review Focus 1, 2, 5)
# ---------------------------------------------------------------------------

def _g(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class TestMaskedInputAndLoss(unittest.TestCase):
    def test_masked_input_fills_with_visible_mean(self):
        x = torch.rand(2, 1, 512, 512, generator=_g(3))
        mask = make_patch_mask(2, 16, .6, _g(0))
        up = upsample_mask(mask, 512)
        xm = masked_input(x, mask)
        self.assertTrue(torch.equal(xm[~up], x[~up]))                 # visible pixels untouched
        for b in range(2):
            vis_mean = x[b][~up[b]].mean()
            torch.testing.assert_close(xm[b][up[b]], vis_mean.expand(int(up[b].sum())), rtol=0, atol=1e-6)

    def test_zero_prediction_loss_is_one(self):
        x = torch.rand(2, 1, 512, 512, generator=_g(4))
        mask = make_patch_mask(2, 16, .6, _g(0))
        loss = patch_norm_mse(torch.zeros_like(x), x, mask, 32)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(loss.ndim, 0)
        torch.testing.assert_close(loss, torch.tensor(1.0), rtol=0, atol=1e-3)

    def test_normalised_target_loss_is_zero(self):
        x = torch.rand(1, 1, 512, 512, generator=_g(5))
        mask = make_patch_mask(1, 16, .6, _g(0))
        p = x.reshape(1, 1, 16, 32, 16, 32)
        mean = p.mean(dim=(3, 5), keepdim=True)
        var = p.var(dim=(3, 5), unbiased=False, keepdim=True)
        pred = ((p - mean) / torch.sqrt(var + 1e-6)).reshape(1, 1, 512, 512)
        self.assertLess(float(patch_norm_mse(pred, x, mask, 32)), 1e-8)

    def test_constant_tile_loss_is_finite(self):
        x = torch.full((2, 1, 512, 512), 0.5)
        mask = make_patch_mask(2, 16, .6, _g(0))
        self.assertEqual(float(patch_norm_mse(torch.zeros_like(x), x, mask, 32)), 0.0)
        m = DenseMaskedAutoencoder().eval()
        with torch.no_grad():
            loss, pred, _ = m(x, mask)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(pred).all())

    def test_loss_ignores_visible_patches(self):
        x = torch.rand(2, 1, 512, 512, generator=_g(6))
        mask = make_patch_mask(2, 16, .6, _g(0))
        pred = torch.randn(2, 1, 512, 512, generator=_g(7))
        pred2 = pred.clone()
        vis = ~upsample_mask(mask, 512)
        pred2[vis] = torch.randn(int(vis.sum()), generator=_g(8)) * 100
        self.assertTrue(torch.equal(patch_norm_mse(pred, x, mask, 32), patch_norm_mse(pred2, x, mask, 32)))
        pred3 = pred.clone()
        pred3[~vis] += 1.0                                             # masked pixels do count
        self.assertFalse(torch.equal(patch_norm_mse(pred, x, mask, 32), patch_norm_mse(pred3, x, mask, 32)))


class TestDenseMaskedAutoencoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = DenseMaskedAutoencoder().eval()

    def test_constants(self):
        self.assertEqual(TAP_INDICES, (3, 6, 12, 16))
        self.assertEqual(TAP_CHANNELS, (24, 40, 112, 960))
        self.assertEqual(len(self.model.mask_tokens), 4)
        for t, c in zip(self.model.mask_tokens, TAP_CHANNELS):
            self.assertEqual(t.shape, (1, c, 1, 1))

    def test_tap_shapes(self):
        with torch.no_grad():
            taps = self.model.tap_features(torch.rand(2, 1, 512, 512))
        self.assertEqual([tuple(t.shape) for t in taps],
                         [(2, 24, 128, 128), (2, 40, 64, 64), (2, 112, 32, 32), (2, 960, 16, 16)])

    def test_forward_shapes_and_drawn_mask(self):
        with torch.no_grad():
            loss, pred, mask = self.model(torch.rand(2, 1, 512, 512), generator=_g(1))
        self.assertEqual(pred.shape, (2, 1, 512, 512))
        self.assertEqual(mask.shape, (2, 16, 16))
        self.assertTrue((mask.flatten(1).sum(1) == 154).all())
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.equal(mask, make_patch_mask(2, 16, .6, _g(1))))

    def _hidden_pixels_test(self, model):
        x = torch.rand(2, 1, 512, 512, generator=_g(10))
        mask = make_patch_mask(2, 16, .6, _g(0))
        up = upsample_mask(mask, 512)
        x2 = x.clone()
        x2[up] = torch.rand(int(up.sum()), generator=_g(11))
        with torch.no_grad():
            _, p1, _ = model(x, mask)
            _, p2, _ = model(x2, mask)
        self.assertFalse(torch.equal(x, x2))
        self.assertTrue(torch.equal(p1, p2))

    def test_hidden_pixels_do_not_change_prediction(self):
        # Review Focus 1 (the A2 leak in a new form): bit-identical full prediction, eval mode
        self._hidden_pixels_test(self.model)

    def test_hidden_pixels_do_not_change_prediction_train_mode(self):
        torch.manual_seed(0)
        self._hidden_pixels_test(DenseMaskedAutoencoder().train())   # BN batch stats see only the fill

    def test_visible_context_changes_masked_prediction(self):
        x = torch.rand(2, 1, 512, 512, generator=_g(12))
        mask = make_patch_mask(2, 16, .6, _g(0))
        up = upsample_mask(mask, 512)
        x2 = x.clone()
        x2[~up] = torch.rand(int((~up).sum()), generator=_g(13))
        with torch.no_grad():
            _, p1, _ = self.model(x, mask)
            _, p2, _ = self.model(x2, mask)
        self.assertGreater(float((p1 - p2)[up].abs().max()), 1e-4)

    def _grad_check(self, imagenet_init: bool, exempt: set) -> DenseMaskedAutoencoder:
        torch.manual_seed(0)
        m = DenseMaskedAutoencoder(imagenet_init=imagenet_init).train()
        loss, _, _ = m(torch.rand(2, 1, 512, 512))
        loss.backward()
        names = [n for n, _ in m.features.named_parameters()]
        self.assertEqual(len(names), 170)
        for n, p in m.features.named_parameters():
            self.assertTrue(p.grad is not None and bool(torch.isfinite(p.grad).all()), n)
            if n not in exempt:
                self.assertGreater(float(p.grad.abs().sum()), 0, n)
        for t in m.mask_tokens:
            self.assertTrue(t.grad is not None and float(t.grad.abs().sum()) > 0)
        for n, p in m.decoder.named_parameters():
            self.assertTrue(p.grad is not None and float(p.grad.abs().sum()) > 0, n)
        return m

    def test_every_backbone_parameter_gets_gradient(self):
        # Review Focus 2 (the A1 bug in a new form): the wiring. Random init, so no
        # pretrained dead unit can hide a missing path: all 170 tensors get a non-zero grad.
        self._grad_check(imagenet_init=False, exempt=set())

    def test_every_backbone_parameter_gets_gradient_imagenet_init(self):
        # With the ImageNet V2 weights, the squeeze-excite block of features[4] is collapsed in
        # the checkpoint itself (fc1 weights and bias ~1e-8, all 24 ReLU units output 0 on any
        # input, RGB included), so fc1.weight, fc1.bias and fc2.weight cannot get a gradient.
        # Exactly these three are exempt, and only while their fc1 is dead; everything else,
        # fc2.bias included, must get a non-zero gradient.
        dead = {"4.block.2.fc1.weight", "4.block.2.fc1.bias", "4.block.2.fc2.weight"}
        seen = {}
        m = DenseMaskedAutoencoder()
        h = m.features[4].block[2].fc1.register_forward_hook(lambda mod, i, o: seen.__setitem__("fc1", o))
        torch.manual_seed(0)
        m.train()(torch.rand(2, 1, 512, 512))
        h.remove()
        self.assertTrue(bool((seen["fc1"] <= 0).all()))               # the documented cause still holds
        m = self._grad_check(imagenet_init=True, exempt=dead)
        zero = {n for n, p in m.features.named_parameters() if float(p.grad.abs().sum()) == 0}
        self.assertEqual(zero, dead)

    def test_features_match_risk_estimator_keys(self):
        from src.models.risk_model import RiskEstimator
        ref = RiskEstimator().features.state_dict()
        mine = self.model.features.state_dict()
        self.assertEqual(len(mine), 308)
        self.assertEqual(list(mine), list(ref))
        self.assertTrue(all(mine[k].shape == ref[k].shape for k in ref))

    def test_imagenet_init(self):
        from src.models.risk_model import RiskEstimator
        imnet = RiskEstimator(pretrained_imagenet=True).features.state_dict()
        for k, v in self.model.features.state_dict().items():
            self.assertTrue(torch.equal(v, imnet[k]), k)

    def test_rejects_mask_patch_off_the_stride32_grid(self):
        with self.assertRaises(ValueError):
            DenseMaskedAutoencoder(mask_patch=16, imagenet_init=False)


# ---------------------------------------------------------------------------
# Task 4: encoder export in the stage-3 format (Review Focus 3)
# ---------------------------------------------------------------------------

class TestEncoderExport(unittest.TestCase):
    def test_export_loads_into_risk_estimator(self):
        from src.models.risk_model import RiskEstimator, build_risk_model
        torch.manual_seed(0)
        m = DenseMaskedAutoencoder()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        for _ in range(2):
            opt.zero_grad()
            m(torch.rand(2, 1, 512, 512))[0].backward()
            opt.step()
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "mae_v2_test_last.pt"
            with self.assertLogs("src.models.risk_model", level="INFO") as logs:
                m.export_encoder_checkpoint(tmp, {"run": "test"})
                r = build_risk_model(mae_checkpoint=tmp)
            ck = torch.load(tmp, map_location="cpu", weights_only=True)
        self.assertEqual(ck["mae_meta"], {"run": "test"})
        self.assertEqual(len(ck["encoder_state_dict"]), 308)
        self.assertTrue(all(k.startswith("backbone.features.") for k in ck["encoder_state_dict"]))
        self.assertTrue(any("MAE encoder loaded: 308/308 weights" in s and "(0 missing, 0 unexpected)" in s
                            for s in logs.output), logs.output)
        rs = r.features.state_dict()
        for k, v in m.features.state_dict().items():
            torch.testing.assert_close(rs[k], v, rtol=0, atol=0)
        imnet = RiskEstimator(pretrained_imagenet=True)
        self.assertFalse(torch.equal(r.features[0][0].weight, imnet.features[0][0].weight))   # training moved the stem

    def test_export_refuses_overwrite(self):
        m = DenseMaskedAutoencoder(imagenet_init=False)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "x_last.pt"
            tmp.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                m.export_encoder_checkpoint(tmp, {})
            self.assertEqual(tmp.read_bytes(), b"keep")


# ---------------------------------------------------------------------------
# Task 5: training-script guards (scripts/train_mae_v2.py)
# ---------------------------------------------------------------------------

class TestTrainMaeV2Guards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import scripts.train_mae_v2 as t
        cls.t = t
        torch.manual_seed(0)
        cls.model = DenseMaskedAutoencoder(imagenet_init=False)

    def _groups(self):
        return self.t.param_groups_no_decay(self.model, encoder_lr=1e-4, decoder_lr=1e-3, weight_decay=0.05)

    def test_no_decay_groups(self):
        groups = self._groups()
        no_decay = {id(p) for g in groups if g["weight_decay"] == 0 for p in g["params"]}
        decay = {id(p) for g in groups if g["weight_decay"] == 0.05 for p in g["params"]}
        self.assertEqual(len(groups), len([g for g in groups if g["weight_decay"] in (0, 0.05)]))
        for mod in self.model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                self.assertIn(id(mod.weight), no_decay)
                self.assertIn(id(mod.bias), no_decay)
            if isinstance(mod, torch.nn.Conv2d):
                self.assertIn(id(mod.weight), decay)
                if mod.bias is not None:
                    self.assertIn(id(mod.bias), no_decay)
        for tok in self.model.mask_tokens:
            self.assertIn(id(tok), no_decay)
        # the default signature works too (§3 values)
        self.assertEqual(sorted({(g["lr"], g["weight_decay"]) for g in self.t.param_groups_no_decay(self.model)}),
                         [(1e-4, 0.0), (1e-4, 0.05), (1e-3, 0.0), (1e-3, 0.05)])

    def test_lr_groups(self):
        groups = self._groups()
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))                          # exactly one group each
        self.assertEqual(set(ids), {id(p) for p in self.model.parameters()})
        enc = {id(p) for p in self.model.features.parameters()}
        dec = {id(p) for p in self.model.decoder.parameters()} | {id(p) for p in self.model.mask_tokens}
        for g in groups:
            want = 1e-4 if {id(p) for p in g["params"]} <= enc else 1e-3
            if want == 1e-3:
                self.assertTrue({id(p) for p in g["params"]} <= dec)
            self.assertEqual(g["lr"], want)
            self.assertEqual(g["base_lr"], want)
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))                # AdamW accepts the groups
        self.assertEqual(len(opt.param_groups), len(groups))

    def test_lr_schedule(self):
        lr = self.t.lr_at
        self.assertAlmostEqual(lr(1, 1e-4, 40, 5), 1e-5)                   # warm-up starts at ×0.1
        self.assertLess(lr(5, 1e-4, 40, 5), 1e-4)
        self.assertAlmostEqual(lr(6, 1e-4, 40, 5), 1e-4)                   # cosine starts at the base LR
        self.assertTrue(all(lr(e, 1e-4, 40, 5) >= lr(e + 1, 1e-4, 40, 5) for e in range(6, 40)))
        self.assertGreater(lr(40, 1e-4, 40, 5), 1e-6)
        self.assertAlmostEqual(lr(2, 1e-3, 2, 5), 1e-3 * (0.1 + 0.9 / 5))  # 2-epoch smoke: still in warm-up

    def test_health_check(self):
        hc = self.t.health_check
        ok = [{"epoch": e, "train_loss": 1.0 - 0.01 * e, "monitor_loss": 1.0 - 0.02 * e,
               "encoder_drift": 0.002 * e, "encoder_drift_nodecay": 0.0005 * e} for e in range(1, 8)]
        self.assertIsNone(hc(ok))
        self.assertIsNone(hc(ok[:4]))                                       # no drift / monitor check before epoch 5
        self.assertIsNone(hc([]))
        for key in ("train_loss", "monitor_loss"):                          # non-finite at ANY epoch (minor 3)
            for bad in (float("nan"), float("inf")):
                h = [dict(r) for r in ok[:2]]
                h[1][key] = bad
                self.assertIn(key.replace("_", " "), hc(h))
                self.assertIsNotNone(self.t.nonfinite_reason(h))
        self.assertIsNone(self.t.nonfinite_reason(ok))
        h = [dict(r) for r in ok]
        h[4]["monitor_loss"] = h[0]["monitor_loss"]                         # epoch 5 not below epoch 1
        self.assertIn("monitor", hc(h))
        self.assertIsNone(self.t.nonfinite_reason(h))                       # finite stop: save-then-stop path
        h = [dict(r) for r in ok]
        h[4]["encoder_drift_nodecay"] = 5e-5                                # encoder not moving (M5: < 1e-4)
        self.assertIn("encoder_drift_nodecay", hc(h))
        h = [dict(r) for r in ok]
        h[4]["encoder_drift"] = 5e-4                                        # the old rule is gone: total drift
        self.assertIsNone(hc(h))                                            # is logged only (weight decay moves it)
        h = [dict(r) for r in ok[:5]]
        h[0]["encoder_drift_nodecay"] = 0.0                                 # only epoch 5's drift counts
        self.assertIsNone(hc(h))

    def test_drift_zero_at_init(self):
        m = DenseMaskedAutoencoder(imagenet_init=False)
        ref = self.t.features_reference(m)
        self.assertEqual(self.t.encoder_drift(m, ref), 0.0)
        self.assertEqual(self.t.encoder_drift_nodecay(m, ref), 0.0)
        with torch.no_grad():
            m.features[0][0].weight.mul_(1.1)
            m.features[1].block[0][1].running_mean.add_(100.0)              # BN buffers do not count
        d = self.t.encoder_drift(m, ref)
        w0 = ref["0.0.weight"]
        total = torch.sqrt(sum((v.double() ** 2).sum() for k, v in ref.items()))
        self.assertAlmostEqual(d, float(0.1 * w0.double().norm() / total), delta=1e-8)   # fp32 ×1.1 rounding
        self.assertEqual(self.t.encoder_drift_nodecay(m, ref), 0.0)         # a conv weight is a decay param

    def test_nodecay_drift_covers_exactly_the_encoder_no_decay_group(self):
        m = DenseMaskedAutoencoder(imagenet_init=False)
        groups = {g["name"]: {id(p) for p in g["params"]} for g in self.t.param_groups_no_decay(m)}
        nodecay = {id(p) for n, p in m.features.named_parameters() if p.ndim <= 1}
        self.assertEqual(nodecay, groups["encoder_no_decay"])
        ref = self.t.features_reference(m)
        with torch.no_grad():
            m.features[1].block[0][1].bias.add_(1.0)                        # a BN bias: no-decay param
        self.assertGreater(self.t.encoder_drift_nodecay(m, ref), 0.0)

    def _steps(self, m, freeze: str, n: int = 3):
        """n AdamW steps (§3 groups, wd 0.05, lr 1e-3 for both) on 64² inputs; `freeze`:
        'none' | 'zero_grad' (disconnected encoder: grads present but 0) | 'requires_grad'."""
        if freeze == "requires_grad":
            m.features.requires_grad_(False)
        opt = torch.optim.AdamW(self.t.param_groups_no_decay(m, 1e-3, 1e-3, 0.05), betas=(0.9, 0.95))
        g = torch.Generator().manual_seed(0)
        for _ in range(n):
            opt.zero_grad(set_to_none=False)
            m(torch.rand(2, 1, 64, 64, generator=g), generator=g)[0].backward()
            if freeze == "zero_grad":
                for p in m.features.parameters():
                    p.grad.zero_()
            opt.step()

    def test_frozen_encoder_with_weight_decay_gives_zero_nodecay_drift_and_stops(self):
        # Ruling M5: with a disconnected encoder, AdamW's decoupled decay still moves the decayed
        # conv weights (encoder_drift > 0), but the no-decay drift is exactly 0 and the stop fires.
        for freeze in ("zero_grad", "requires_grad"):
            torch.manual_seed(0)
            m = DenseMaskedAutoencoder(imagenet_init=False).train()
            ref = self.t.features_reference(m)
            self._steps(m, freeze)
            nd = self.t.encoder_drift_nodecay(m, ref)
            self.assertEqual(nd, 0.0, freeze)
            if freeze == "zero_grad":
                self.assertGreater(self.t.encoder_drift(m, ref), 0.0)       # weight decay alone moved it
            hist = [{"epoch": e, "train_loss": 1.0, "monitor_loss": 1.0 - 0.01 * e,
                     "encoder_drift": 5e-3, "encoder_drift_nodecay": nd} for e in range(1, 6)]
            self.assertIn("encoder_drift_nodecay", self.t.health_check(hist), freeze)

    def test_normal_step_moves_nodecay_drift(self):
        torch.manual_seed(0)
        m = DenseMaskedAutoencoder(imagenet_init=False).train()
        ref = self.t.features_reference(m)
        self._steps(m, "none")
        self.assertGreater(self.t.encoder_drift_nodecay(m, ref), 0.0)

    def test_refuses_existing_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            paths = self.t.resolve_paths("mae_v2_unit", root=Path(d))
            self.assertEqual(paths.latest, Path(d) / "checkpoints" / "mae_v2_unit_latest.pt")
            self.assertEqual(paths.last, Path(d) / "checkpoints" / "mae_v2_unit_last.pt")
            self.assertEqual(paths.log_csv, Path(d) / "data" / "processed" / "mae_v2_unit_log.csv")
            self.assertEqual(paths.results_dir, Path(d) / "results" / "mae_v2" / "mae_v2_unit")
            self.assertEqual(paths.text_log, Path(d) / "results" / "logs" / "mae_v2_unit.log")
            self.t.check_outputs_free(paths, resume=False)                  # nothing there yet
            with self.assertRaises(FileNotFoundError):
                self.t.check_outputs_free(paths, resume=True)               # nothing to resume
            self.assertEqual(paths.latest_unhealthy, Path(d) / "checkpoints" / "mae_v2_unit_latest_unhealthy.pt")
            for p in (paths.latest_unhealthy, paths.latest, paths.log_csv, paths.text_log,
                      paths.results_dir / "run_meta.json"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x")
                with self.assertRaises(FileExistsError):
                    self.t.check_outputs_free(paths, resume=False)
                if p != paths.latest:
                    p.unlink()
            self.t.check_outputs_free(paths, resume=True)                   # latest exists
            paths.last.write_text("x")
            with self.assertRaises(FileExistsError):
                self.t.check_outputs_free(paths, resume=True)               # finished run
            with self.assertRaises(ValueError):
                self.t.resolve_paths("../escape", root=Path(d))

    def test_smoke_name_required_for_max_tiles(self):
        a = self.t.parse_args(["--run_name", "mae_v2_try", "--max_tiles", "64"])
        with self.assertRaises(ValueError):
            self.t.check_args(a)
        self.t.check_args(self.t.parse_args(["--run_name", "mae_v2_smoke", "--max_tiles", "64", "--epochs", "2"]))
        self.t.check_args(self.t.parse_args(["--run_name", "mae_v2_s42"]))

    def test_cli_defaults(self):
        a = self.t.parse_args(["--run_name", "r"])
        self.assertEqual((a.epochs, a.batch_size, a.encoder_lr, a.decoder_lr, a.weight_decay, a.warmup_epochs,
                          a.mask_ratio, a.mask_patch, a.seed, a.num_workers, a.max_tiles, a.resume, a.device),
                         (40, 16, 1e-4, 1e-3, 0.05, 5, 0.6, 32, 42, 2, None, False, "auto"))
        with self.assertRaises(SystemExit):
            self.t.parse_args([])                                           # --run_name is required

    def _synthetic(self, d: Path) -> Path:
        rng = np.random.default_rng(0)
        rows = []
        for i in range(6):                                                  # monitor = tile 0, pretrain = 5
            p = d / f"t{i}_image.npy"
            np.save(p, rng.random((512, 512)).astype(np.float32))
            rows.append(_row("train", "A_1" if i < 3 else "B_1", i, str(p)))
        return _write_manifest(d / "m.csv", rows)

    def test_train_end_to_end_cpu_synthetic(self):
        # Code check of the loop / checkpoint / export path on 6 synthetic tiles (no real data,
        # no GPU); not the Task 5 smoke run.
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            manifest = self._synthetic(d)
            argv = ["--run_name", "mae_v2_unit_smoke", "--epochs", "2", "--batch_size", "2",
                    "--num_workers", "0", "--device", "cpu", "--max_tiles", "5"]
            self.t.train(self.t.parse_args(argv), root=d, manifest=manifest, exclude=[])
            paths = self.t.resolve_paths("mae_v2_unit_smoke", root=d)
            for p in (paths.last, paths.latest, paths.log_csv, paths.text_log, paths.panel(2),
                      paths.results_dir / "run_meta.json"):
                self.assertTrue(p.exists(), p)
            with open(paths.log_csv, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(list(rows[0]), self.t.LOG_COLUMNS)
            self.assertEqual([int(r["epoch"]) for r in rows], [1, 2])
            self.assertTrue(all(np.isfinite(float(r["train_loss"])) for r in rows))
            self.assertGreater(float(rows[-1]["encoder_drift"]), 0.0)
            text = paths.text_log.read_text(encoding="utf-8")
            self.assertIn(self.t.DONE_MARKER, text)
            self.assertIn("MAE encoder loaded: 308/308 weights", text)
            self.assertIn("(0 missing, 0 unexpected)", text)
            ck = torch.load(paths.last, map_location="cpu", weights_only=True)
            self.assertEqual(ck["mae_meta"]["epoch"], 2)
            with self.assertRaises(FileExistsError):
                self.t.train(self.t.parse_args(argv), root=d, manifest=manifest, exclude=[])
            with self.assertRaises(FileExistsError):                        # finished: no resume
                self.t.train(self.t.parse_args(argv + ["--resume"]), root=d, manifest=manifest, exclude=[])

    def test_health_stop_exit_3_after_writing_latest(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            manifest = self._synthetic(d)
            # encoder LR so small that drift at epoch 5 is < 1e-3 -> health stop
            argv = ["--run_name", "mae_v2_unit_smoke", "--epochs", "6", "--batch_size", "4",
                    "--num_workers", "0", "--device", "cpu", "--encoder_lr", "1e-9", "--max_tiles", "4"]
            with self.assertRaises(SystemExit) as cm:
                self.t.train(self.t.parse_args(argv), root=d, manifest=manifest, exclude=[])
            self.assertEqual(cm.exception.code, 3)
            paths = self.t.resolve_paths("mae_v2_unit_smoke", root=d)
            self.assertFalse(paths.last.exists())
            ck = torch.load(paths.latest, map_location="cpu", weights_only=False)
            self.assertEqual(ck["epoch"], 5)
            self.assertIsNotNone(self.t.health_check(ck["history"]))         # reasons: test_health_check
            self.assertIn("HEALTH STOP after epoch 5", paths.text_log.read_text(encoding="utf-8"))
            with self.assertRaises(SystemExit) as cm:                       # resume stops again, no training
                self.t.train(self.t.parse_args(argv + ["--resume"]), root=d, manifest=manifest, exclude=[])
            self.assertEqual(cm.exception.code, 3)
            self.assertEqual(torch.load(paths.latest, map_location="cpu", weights_only=False)["epoch"], 5)
            with self.assertRaises(ValueError):                             # flags must match on resume
                self.t.train(self.t.parse_args([a if a != "6" else "7" for a in argv] + ["--resume"]),
                             root=d, manifest=manifest, exclude=[])

    def _nonfinite_at_epoch2(self, patch_name: str):
        """Run 3 epochs with `patch_name` (train_one_epoch / monitor_loss) returning inf at epoch 2."""
        from unittest import mock
        real = getattr(self.t, patch_name)
        calls = {"n": 0}

        def fake(*a, **k):
            calls["n"] += 1
            v = real(*a, **k)
            return float("inf") if calls["n"] == 2 else v

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            manifest = self._synthetic(d)
            argv = ["--run_name", "mae_v2_unit_smoke", "--epochs", "3", "--batch_size", "4",
                    "--num_workers", "0", "--device", "cpu", "--max_tiles", "4"]
            paths = self.t.resolve_paths("mae_v2_unit_smoke", root=d)
            snap = {}
            real_save = self.t.atomic_torch_save

            def save_and_snapshot(obj, path):                               # bytes of latest after epoch 1
                real_save(obj, path)
                if Path(path) == paths.latest:
                    snap["latest"] = paths.latest.read_bytes()

            with mock.patch.object(self.t, patch_name, side_effect=fake), \
                 mock.patch.object(self.t, "atomic_torch_save", side_effect=save_and_snapshot):
                with self.assertRaises(SystemExit) as cm:
                    self.t.train(self.t.parse_args(argv), root=d, manifest=manifest, exclude=[])
            self.assertEqual(cm.exception.code, 3)
            self.assertEqual(paths.latest.read_bytes(), snap["latest"])     # untouched since epoch 1
            healthy = torch.load(paths.latest, map_location="cpu", weights_only=False)
            self.assertEqual(healthy["epoch"], 1)
            self.assertIsNone(self.t.health_check(healthy["history"]))
            bad = torch.load(paths.latest_unhealthy, map_location="cpu", weights_only=False)
            self.assertEqual(bad["epoch"], 2)
            self.assertIsNotNone(self.t.nonfinite_reason(bad["history"]))
            self.assertFalse(paths.last.exists())
            text = paths.text_log.read_text(encoding="utf-8")
            self.assertIn("HEALTH STOP after epoch 2", text)
            self.assertIn(paths.latest_unhealthy.name, text)

    def test_nonfinite_train_loss_keeps_latest_and_writes_unhealthy(self):
        self._nonfinite_at_epoch2("train_one_epoch")                        # ruling M6

    def test_nonfinite_monitor_loss_stops_at_any_epoch(self):
        self._nonfinite_at_epoch2("monitor_loss")                           # minor 3 (+ M6)

    def test_deterministic_failures_exit_5(self):
        # Minor 2: a failed export check, and the resulting finished-but-unmarked run, are fatal (exit 5),
        # not crashes the K030 loop would retry.
        from unittest import mock
        from src.models.risk_model import RiskEstimator
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            manifest = self._synthetic(d)
            argv = ["--run_name", "mae_v2_unit_smoke", "--epochs", "1", "--batch_size", "4",
                    "--num_workers", "0", "--device", "cpu", "--max_tiles", "4"]
            kw = dict(root=d, manifest=manifest, exclude=[])
            with mock.patch.object(self.t, "build_risk_model", side_effect=lambda **k: RiskEstimator()):
                with self.assertRaises(SystemExit) as cm:
                    self.t.main(argv, **kw)                                 # export does not match -> fatal
            self.assertEqual(cm.exception.code, self.t.EXIT_FATAL)
            self.assertEqual(self.t.EXIT_FATAL, 5)
            paths = self.t.resolve_paths("mae_v2_unit_smoke", root=d)
            self.assertTrue(paths.last.exists())
            self.assertNotIn(self.t.DONE_MARKER, paths.text_log.read_text(encoding="utf-8"))
            with self.assertRaises(SystemExit) as cm:                       # finished but unmarked: resume refused
                self.t.main(argv + ["--resume"], **kw)
            self.assertEqual(cm.exception.code, 5)
            with self.assertRaises(SystemExit) as cm:                       # fresh start over outputs
                self.t.main(argv, **kw)
            self.assertEqual(cm.exception.code, 5)
            with self.assertRaises(SystemExit) as cm:                       # bad flags
                self.t.main(["--run_name", "mae_v2_try", "--max_tiles", "4"], **kw)
            self.assertEqual(cm.exception.code, 5)

    def test_resume_flags_must_match(self):
        a = self.t.run_meta_from_args(self.t.parse_args(["--run_name", "r"]))
        self.t.check_resume_matches(a, dict(a))
        self.t.check_resume_matches(a, {**a, "num_workers": 0, "device": "cpu"})   # may change
        for k, v in (("epochs", 30), ("encoder_lr", 2e-4), ("mask_ratio", 0.75), ("seed", 1), ("batch_size", 8)):
            with self.assertRaises(ValueError):
                self.t.check_resume_matches(a, {**a, k: v})


if __name__ == "__main__":
    unittest.main()
