"""
MOMO second segmenter (D045): vendored upstream code + tensors-only weight file + MomoSegmenter wrapper.

Runs in the `momo` conda env (timm 0.9.16 + einops), from the project root:
    conda run -n momo python -m unittest tests.test_momo_seg -v
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

TENSORS = ROOT / "checkpoints" / "external" / "momo_vitb16_tensors.pt"
EXPECTED_SHA256 = "897fffc09a180a16cf5d94261a17af8c6bad7f292f8b05e690fe2ce6828ebc32"


class TestMomoTensorsFile(unittest.TestCase):
    def test_tensors_file_loads_weights_only(self):
        d = torch.load(TENSORS, map_location="cpu", weights_only=True)
        self.assertEqual(set(d), {"model", "source_sha256", "source"})
        self.assertEqual(d["source_sha256"], EXPECTED_SHA256)
        self.assertEqual(d["source"], "Mirali33/MOMO vit-b-16/momo.pth")
        self.assertGreater(len(d["model"]), 0)
        for k, v in d["model"].items():
            self.assertIsInstance(k, str)
            self.assertIsInstance(v, torch.Tensor, k)

    def test_vendored_encoder_keys_map_to_checkpoint(self):
        """Vendored ViT-B/16 (timm 0.9.16) must load the checkpoint with no missing key but the head."""
        from third_party.momo.models_vit import vit_customized
        from third_party.momo.pos_embed import interpolate_pos_embed

        ck = dict(torch.load(TENSORS, map_location="cpu", weights_only=True)["model"])
        enc = vit_customized(img_size=512, patch_size=16, in_chans=3, embed_dim=768, depth=12,
                             num_heads=12, drop_path_rate=0.0, global_pool=False, num_classes=1)
        interpolate_pos_embed(enc, ck)
        msg = enc.load_state_dict(ck, strict=False)
        self.assertEqual(set(msg.missing_keys), {"head.weight", "head.bias"})
        # MAE-pretraining decoder tensors are in the file but unused by the segmenter
        self.assertTrue(all(k.split(".")[0] in {"mask_token", "decoder_pos_embed", "decoder_embed",
                                                "decoder_blocks", "decoder_norm", "decoder_pred"}
                            for k in msg.unexpected_keys))

    def test_vendored_segmenter_forward_shape(self):
        from third_party.momo.models_vit import vit_customized
        from third_party.momo.unetformer import Segmentation_ViT_UNetFormer

        enc = vit_customized(img_size=256, patch_size=16, in_chans=3, embed_dim=768, depth=2,
                             num_heads=12, num_classes=1)
        enc.head = torch.nn.Identity()
        seg = Segmentation_ViT_UNetFormer(encoder=enc, encoder_output_dim=768, num_classes=1).eval()
        with torch.no_grad():
            out = seg(torch.zeros(1, 3, 256, 256))
        self.assertEqual(tuple(out.shape), (1, 1, 256, 256))

    def test_reference_preprocessing_shape_and_range(self):
        from third_party.momo.transforms_ref import preprocess_reference

        img = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
        x = preprocess_reference(img)
        self.assertEqual(x.shape, (3, 16, 16))
        self.assertEqual(x.dtype, np.float32)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        raw = np.rint((x * std + mean) * 255.0)  # back to uint8 values, one plane per channel
        np.testing.assert_array_equal(raw[0], raw[1])
        np.testing.assert_array_equal(raw[0], raw[2])
        self.assertEqual(raw.min(), 0)
        self.assertEqual(raw.max(), 255)


class TestMomoPreprocess(unittest.TestCase):
    """src.models.momo_seg.momo_preprocess against the numpy reference of the upstream eval path."""

    def test_reference_pinned_on_hand_computed_case(self):
        """float 0, 0.4, 1 -> min-max*255 = 0, 102, 255 (uint8 truncation) -> exact ImageNet-normalised floats."""
        from third_party.momo.transforms_ref import IMAGENET_MEAN, IMAGENET_STD, preprocess_reference

        self.assertEqual(IMAGENET_MEAN, (0.485, 0.456, 0.406))
        self.assertEqual(IMAGENET_STD, (0.229, 0.224, 0.225))
        x = preprocess_reference(np.array([[0.0, 0.4, 1.0]], dtype=np.float32))
        self.assertEqual(x.shape, (3, 1, 3))
        for c, (m, s) in enumerate(zip(IMAGENET_MEAN, IMAGENET_STD)):
            expected = [(v / 255.0 - m) / s for v in (0, 102, 255)]
            np.testing.assert_allclose(x[c, 0], expected, rtol=0, atol=1e-6)
        # two values written out by hand: channel 0 at 255 -> (1 - 0.485) / 0.229 ; channel 2 at 0 -> -0.406 / 0.225
        self.assertAlmostEqual(float(x[0, 0, 2]), 2.2489083, places=5)
        self.assertAlmostEqual(float(x[2, 0, 0]), -1.8044444, places=5)

    def test_preprocess_matches_upstream_reference(self):
        from src.models.momo_seg import IMAGENET_MEAN, IMAGENET_STD, momo_preprocess
        from third_party.momo.transforms_ref import preprocess_reference

        rng = np.random.RandomState(0)
        yy, xx = np.mgrid[0:64, 0:64]
        # non-constant, non-integer, offset and scaled (so a missing min-max would be caught)
        tile = (11.3 + 3.7 * (0.5 * np.sin(xx / 5.0) + 0.3 * yy / 64.0 + 0.2 * rng.rand(64, 64))).astype(np.float32)
        ref = preprocess_reference(tile)
        got = momo_preprocess(torch.from_numpy(tile)[None, None])[0].numpy()
        self.assertEqual(got.shape, ref.shape)
        bound = 1.0 / 255.0 / 0.224 + 1e-5      # uint8 truncation gap (<= 1 grey level) in normalised units
        diff = np.abs(got - ref)
        self.assertLessEqual(float(diff.max()), bound)
        self.assertGreater(float(diff.max()), 1e-4)              # the truncation really is visible ...
        self.assertLess(float(diff.mean()), 0.75 * bound)        # ... and averages about half a grey level
        # the test is sensitive: wrong mean, wrong std or a missing min-max all fall outside the bound
        mm = ((tile - tile.min()) / (tile.max() - tile.min()))[None]
        mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
        std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
        for wrong in ((mm - 0.5) / std, (mm - mean) / 0.226, (tile[None] - mean) / std):
            self.assertGreater(float(np.abs(wrong - ref).max()), bound)

    def test_preprocess_channels_identical(self):
        from src.models.momo_seg import IMAGENET_MEAN, IMAGENET_STD, momo_preprocess

        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        y = momo_preprocess(torch.rand(2, 1, 64, 64))
        self.assertEqual(tuple(y.shape), (2, 3, 64, 64))
        un = y * std + mean
        torch.testing.assert_close(un[:, 0], un[:, 1])
        torch.testing.assert_close(un[:, 0], un[:, 2])

    def test_preprocess_is_per_image_minmax(self):
        from src.models.momo_seg import IMAGENET_MEAN, IMAGENET_STD, momo_preprocess

        a = torch.rand(1, 1, 16, 16) * 0.2 + 0.5            # different ranges in one batch
        b = torch.rand(1, 1, 16, 16)
        y = momo_preprocess(torch.cat([a, b]))
        un = y * torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) + torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        for i in range(2):
            self.assertAlmostEqual(float(un[i].min()), 0.0, places=5)
            self.assertAlmostEqual(float(un[i].max()), 1.0, places=5)
        torch.testing.assert_close(y[:1], momo_preprocess(a))       # batch result equals single-image result

    def test_preprocess_constant_image_is_finite(self):
        from src.models.momo_seg import momo_preprocess

        y = momo_preprocess(torch.full((1, 1, 8, 8), 0.3))
        self.assertTrue(torch.isfinite(y).all())

    def test_preprocess_rejects_wrong_channels(self):
        from src.models.momo_seg import momo_preprocess

        with self.assertRaises(ValueError):
            momo_preprocess(torch.rand(1, 3, 8, 8))


class TestPosEmbedInterpolation(unittest.TestCase):
    def _tiny_encoder(self):
        from third_party.momo.models_vit import vit_customized
        return vit_customized(img_size=512, patch_size=16, in_chans=3, embed_dim=48, depth=1,
                              num_heads=2, num_classes=0, global_pool=False)

    def test_pos_embed_identity_when_same_grid(self):
        """interpolate_pos_embed on a 32x32 checkpoint leaves pos_embed bit-identical."""
        from third_party.momo.pos_embed import interpolate_pos_embed

        enc = self._tiny_encoder()
        pe = torch.randn(1, 1 + 32 * 32, 48)
        ck = {"pos_embed": pe.clone()}
        interpolate_pos_embed(enc, ck)
        torch.testing.assert_close(ck["pos_embed"], pe, rtol=0, atol=0)

    def test_pos_embed_resized_from_14x14(self):
        from third_party.momo.pos_embed import interpolate_pos_embed

        enc = self._tiny_encoder()
        pe = torch.randn(1, 1 + 14 * 14, 48)
        ck = {"pos_embed": pe.clone()}
        interpolate_pos_embed(enc, ck)
        self.assertEqual(tuple(ck["pos_embed"].shape), (1, 1 + 32 * 32, 48))
        torch.testing.assert_close(ck["pos_embed"][:, :1], pe[:, :1], rtol=0, atol=0)   # cls token untouched


class TestMomoSegmenter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.models.momo_seg import MomoSegmenter
        cls.model = MomoSegmenter(str(TENSORS)).eval()
        cls.ck = torch.load(TENSORS, map_location="cpu", weights_only=True)["model"]

    def test_weights_load_completely(self):
        m = self.model
        self.assertTrue(set(m.load_report["missing"]) <= {"head.weight", "head.bias"})
        self.assertTrue(all(k.startswith(("decoder_", "mask_token")) for k in m.load_report["unexpected"]))
        self.assertGreater(len(m.load_report["unexpected"]), 0)      # the MAE decoder tensors are there and ignored
        ck = self.ck
        torch.testing.assert_close(m.encoder.blocks[0].attn.qkv.weight, ck["blocks.0.attn.qkv.weight"], rtol=0, atol=0)
        torch.testing.assert_close(m.encoder.blocks[11].mlp.fc2.bias, ck["blocks.11.mlp.fc2.bias"], rtol=0, atol=0)
        torch.testing.assert_close(m.encoder.norm.weight, ck["norm.weight"], rtol=0, atol=0)
        torch.testing.assert_close(m.encoder.patch_embed.proj.weight, ck["patch_embed.proj.weight"], rtol=0, atol=0)
        torch.testing.assert_close(m.encoder.cls_token, ck["cls_token"], rtol=0, atol=0)

    def test_every_encoder_tensor_is_the_checkpoint_one(self):
        """Not only spot checks: all checkpoint keys the encoder has are bit-identical, except pos_embed (resized)."""
        sd = self.model.encoder.state_dict()
        n = 0
        for k, v in self.ck.items():
            if k in sd and k != "pos_embed":
                self.assertTrue(torch.equal(sd[k], v), k)
                n += 1
        self.assertGreater(n, 100)

    def test_pos_embed_grid_512(self):
        self.assertEqual(tuple(self.model.encoder.pos_embed.shape), (1, 1 + 32 * 32, 768))
        self.assertEqual(tuple(self.ck["pos_embed"].shape), (1, 1 + 14 * 14, 768))      # file is the 224 px grid
        torch.testing.assert_close(self.model.encoder.pos_embed[:, :1], self.ck["pos_embed"][:, :1], rtol=0, atol=0)

    def test_encoder_head_is_identity_and_shared_with_seg(self):
        self.assertIsInstance(self.model.encoder.head, torch.nn.Identity)
        self.assertIs(self.model.seg.encoder, self.model.encoder)

    def test_output_shape_and_sigmoid(self):
        m = self.model
        x = torch.rand(1, 1, 512, 512)
        with torch.no_grad():
            p = m(x)
            logits = m.forward_logits(x)
            lt, aux = m.forward_train(x)
        self.assertEqual(tuple(p.shape), (1, 1, 512, 512))
        torch.testing.assert_close(p, torch.sigmoid(logits))
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        torch.testing.assert_close(lt, logits)       # eval mode: deterministic
        self.assertIsNone(aux)

    def test_untrained_init_has_empty_load_report(self):
        from src.models.momo_seg import MomoSegmenter
        m = MomoSegmenter(None, img_size=64)
        self.assertEqual(m.load_report, {"missing": [], "unexpected": []})

    def test_bad_weights_are_refused(self):
        """A state dict missing encoder tensors must raise, not load silently."""
        import tempfile
        from src.models.momo_seg import MomoSegmenter
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "partial.pt"
            torch.save({"model": {k: v for k, v in self.ck.items() if not k.startswith("blocks.3.")}}, tmp)
            with self.assertRaises(RuntimeError):
                MomoSegmenter(str(tmp), img_size=64)

    def test_load_segmenter_dispatches_momo(self):
        import tempfile
        from src.models.load_segmenter import ARCH_BUILDERS, load_segmenter
        from src.models.momo_seg import MomoSegmenter

        self.assertIn("momo_vitb16", ARCH_BUILDERS)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "momo.pt"
            torch.save({"model": self.model.state_dict(), "run_meta": {"arch": "momo_vitb16"}}, tmp)
            m = load_segmenter(tmp)
        self.assertIsInstance(m, MomoSegmenter)
        self.assertFalse(m.training)
        self.assertTrue(torch.equal(m.encoder.blocks[5].mlp.fc1.weight, self.model.encoder.blocks[5].mlp.fc1.weight))
        k = next(iter(m.seg.decoder.state_dict()))
        self.assertTrue(torch.equal(m.seg.decoder.state_dict()[k], self.model.seg.decoder.state_dict()[k]))


class TestMomoTraining(unittest.TestCase):
    """Task 4: optimiser groups / checkpoint / ensemble with the real MomoSegmenter (small img_size)."""

    @classmethod
    def setUpClass(cls):
        from src.models.momo_seg import MomoSegmenter
        torch.manual_seed(0)
        cls.model = MomoSegmenter(None, img_size=128)

    def test_momo_optimizer_groups_real_model(self):
        from scripts import train_cnn as tc
        m = self.model
        opt = tc.build_momo_optimizer(m, 1e-4, 1e-3, 0.65)
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in m.parameters()})
        self.assertEqual(len(ids), len(list(m.parameters())))                      # 229 unique tensors
        enc = [g for g in opt.param_groups if g["layer_id"] is not None]
        dec = [g for g in opt.param_groups if g["layer_id"] is None]
        self.assertEqual(opt.param_groups[:len(enc)], enc)
        self.assertEqual(sum(len(g["params"]) for g in enc), len(list(m.encoder.parameters())))   # 150
        self.assertEqual(len(enc), 2 + 12 * 2 + 1)        # layer 0 decay/no-decay, 12 blocks x 2, norm (1-D only)
        names = {id(p): n for n, p in m.encoder.named_parameters()}
        lr = {names[id(p)]: g["lr"] for g in enc for p in g["params"]}
        wd = {names[id(p)]: g["weight_decay"] for g in enc for p in g["params"]}
        self.assertAlmostEqual(lr["patch_embed.proj.weight"], 1e-4 * 0.65 ** 13, delta=1e-20)
        self.assertAlmostEqual(lr["blocks.11.attn.qkv.weight"], 1e-4 * 0.65, delta=1e-18)
        self.assertAlmostEqual(lr["norm.weight"], 1e-4, delta=1e-18)
        self.assertEqual((wd["pos_embed"], wd["cls_token"], wd["blocks.0.norm1.weight"]), (0.0, 0.0, 0.0))
        self.assertEqual(wd["blocks.0.attn.qkv.weight"], 0.05)
        self.assertEqual({id(p) for g in dec for p in g["params"]}, {id(p) for p in m.seg.decoder.parameters()})
        self.assertEqual(len(dec), 2)                       # decoder: decay (ndim > 1) / no decay (ndim <= 1)
        for g in dec:                                       # 0.05 like the encoder, never the config 1e-4
            self.assertEqual(g["lr"], 1e-3)
            self.assertTrue(all(g["weight_decay"] == (0.0 if p.ndim <= 1 else 0.05) for p in g["params"]))
        dnames = {id(p): n for n, p in m.seg.decoder.named_parameters()}
        dwd = {dnames[id(p)]: g["weight_decay"] for g in dec for p in g["params"]}
        self.assertEqual(dwd["b4.attn.relative_position_bias_table"], 0.05)   # 2-D: decayed (ndim rule only)
        self.assertEqual(dwd["pre_conv.1.bias"], 0.0)

    def test_one_accumulated_step_trains_decoder_and_encoder(self):
        from scripts import train_cnn as tc
        from src.models.momo_seg import MomoSegmenter
        from src.training.losses import RiskLossFocal
        from src.training.trainer import train_one_epoch
        torch.manual_seed(0)
        m = MomoSegmenter(None, img_size=128)
        opt = tc.build_momo_optimizer(m, 1e-4, 1e-3, 0.65)
        w_dec = [p.detach().clone() for p in m.seg.decoder.parameters()]
        w_enc = m.encoder.blocks[11].mlp.fc1.weight.detach().clone()
        g = torch.Generator().manual_seed(1)
        batches = [{"image": torch.rand(1, 1, 128, 128, generator=g),
                    "risk": (torch.rand(1, 128, 128, generator=g) > 0.7).float(),
                    "valid": torch.ones(1, 128, 128)} for _ in range(2)]
        r = train_one_epoch(m, batches, opt, RiskLossFocal(on_logits=True), torch.device("cpu"),
                            on_logits=True, grad_accum=2)
        self.assertTrue(np.isfinite(r["loss"]))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(w_dec, m.seg.decoder.parameters())))
        self.assertFalse(torch.equal(w_enc, m.encoder.blocks[11].mlp.fc1.weight))

    def test_checkpoint_state_loads_through_load_segmenter(self):
        import tempfile
        from scripts import train_cnn as tc
        from src.models.load_segmenter import load_segmenter
        m = self.model.eval()
        ck = tc.model_checkpoint_state(m)
        self.assertEqual(set(ck), {"model"})                       # no aux head on MOMO
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "momo.pt"
            torch.save({**ck, "epoch": 1, "run_meta": {"arch": "momo_vitb16", "img_size": 128}}, p)
            seg = load_segmenter(p)
        x = torch.rand(1, 1, 128, 128)
        with torch.no_grad():
            torch.testing.assert_close(seg(x), m(x), atol=1e-6, rtol=0)

    def test_mixed_ensemble_cnn_plus_momo(self):
        """enslogit over a DeepLab CNN + MOMO: each member dispatches on its own run_meta arch."""
        import tempfile
        from src.models.load_segmenter import EnsembleLogitMean, EnsembleMean, load_segmenter
        from src.models.momo_seg import MomoSegmenter
        from src.models.risk_model import RiskEstimator, build_risk_model
        torch.manual_seed(3)
        cnn = build_risk_model().eval()
        momo = self.model.eval()
        x = torch.rand(1, 1, 128, 128)
        with torch.no_grad():
            pc, pm = cnn(x), momo(x)
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "cnn.pt", Path(d) / "momo.pt"
            torch.save({"model": cnn.state_dict(), "run_meta": {"arch": "deeplab_mbv3"}}, a)
            torch.save({"model": momo.state_dict(), "run_meta": {"arch": "momo_vitb16", "img_size": 128}}, b)
            ens = load_segmenter(f"enslogit:{a}+{b}")
            mean = load_segmenter(f"ens:{a}+{b}")
        self.assertIsInstance(ens, EnsembleLogitMean)
        self.assertIsInstance(mean, EnsembleMean)
        self.assertIsInstance(ens.members[0], RiskEstimator)
        self.assertIsInstance(ens.members[1], MomoSegmenter)
        q = [p.double().clamp(1e-6, 1 - 1e-6) for p in (pc, pm)]          # exact clip, float64
        want = torch.sigmoid(sum(torch.log(v / (1 - v)) for v in q) / 2)
        torch.testing.assert_close(ens(x).double(), want, atol=1e-6, rtol=0)
        torch.testing.assert_close(mean(x), (pc + pm) / 2, atol=1e-6, rtol=0)
        ens.train()
        self.assertTrue(all(not mod.training for mod in ens.members[1].modules()))   # dropout / DropPath too
        torch.testing.assert_close(ens(x).double(), want, atol=1e-6, rtol=0)


class TestNoTimmAtImport(unittest.TestCase):
    def test_importing_loader_and_momo_module_does_not_import_timm(self):
        """The research env has no timm; load_segmenter / momo_seg must import cleanly there."""
        import subprocess
        code = ("import sys; import src.models.load_segmenter as l, src.models.momo_seg; "
                "assert 'momo_vitb16' in l.ARCH_BUILDERS; "
                "assert 'timm' not in sys.modules and 'einops' not in sys.modules, 'timm imported at module level'")
        r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])


if __name__ == "__main__":
    unittest.main()
