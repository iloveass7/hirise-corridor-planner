"""
cnn native model, loader and dataset (src/models/risk_model.py NativeRiskEstimator, load_segmenter, TilePair).

Run from project root:
    python -m unittest tests.test_cnn_native -v
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.data.label_generation import TilePair
from src.models.load_segmenter import NATIVE_ARCH, load_segmenter
from src.models.risk_model import NativeRiskEstimator, RiskEstimator, build_risk_model


class TestNativeModel(unittest.TestCase):
    def test_native_output_shapes(self):
        m = NativeRiskEstimator(aux_risk=True).eval()
        x = torch.rand(2, 1, 256, 256)
        with torch.no_grad():
            outs = [m(x), m.forward_logits(x), *m.forward_train(x)]
        for o in outs:
            self.assertEqual(tuple(o.shape), (2, 1, 128, 128))

    def test_native_state_dict_keys_match(self):
        a = NativeRiskEstimator(aux_risk=True).state_dict()
        b = RiskEstimator(aux_risk=True).state_dict()
        self.assertEqual(list(a.keys()), list(b.keys()))
        for k in a:
            self.assertEqual(a[k].shape, b[k].shape)

    def test_factor1_bit_identical(self):
        torch.manual_seed(0)
        m1 = build_risk_model().eval()
        torch.manual_seed(0)
        m2 = RiskEstimator().eval()
        self.assertIs(type(m1), RiskEstimator)
        x = torch.rand(1, 1, 128, 128, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            self.assertTrue(torch.equal(m1(x), m2(x)))

    def test_factor2_builds_native(self):
        self.assertIsInstance(build_risk_model(input_factor=2), NativeRiskEstimator)

    def test_odd_size_refused(self):
        m = NativeRiskEstimator().eval()
        with self.assertRaises(ValueError):
            m(torch.rand(1, 1, 255, 255))

    def test_load_segmenter_native_roundtrip(self):
        sd = NativeRiskEstimator().state_dict()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "native.pt"
            torch.save({"model": sd, "run_meta": {"arch": NATIVE_ARCH}}, p)
            m = load_segmenter(p)
        self.assertEqual(NATIVE_ARCH, "deeplab_mbv3_native2")
        self.assertIsInstance(m, NativeRiskEstimator)
        self.assertFalse(m.training)
        with torch.no_grad():
            self.assertEqual(tuple(m(torch.rand(1, 1, 256, 256)).shape), (1, 1, 128, 128))


class TestTilePairNative(unittest.TestCase):
    def _records(self, d: Path):
        rng = np.random.default_rng(0)
        np.save(d / "i.npy", rng.integers(0, 256, (1024, 1024), dtype=np.uint8))
        for n in ("risk", "hazard", "valid"):
            np.save(d / f"{n}.npy", rng.random((512, 512)).astype(np.float32))
        return [{"alias": "a", "image_npy": str(d / "i.npy"), "risk_npy": str(d / "risk.npy"),
                 "hazard_npy": str(d / "hazard.npy"), "valid_npy": str(d / "valid.npy")}]

    def test_tilepair_native_shapes(self):
        with tempfile.TemporaryDirectory() as t:
            recs = self._records(Path(t))
            for split in ("val", "train"):
                s = TilePair(recs, split=split)[0]
                self.assertEqual(tuple(s["image"].shape), (1, 1024, 1024))
                self.assertEqual(s["image"].dtype, torch.float32)
                self.assertGreaterEqual(float(s["image"].min()), 0.0)
                self.assertLessEqual(float(s["image"].max()), 1.0)
                for k in ("risk", "hazard", "valid"):
                    self.assertEqual(tuple(s[k].shape), (512, 512))

    def test_train_augmentation_keeps_alignment(self):
        import random
        import torch.nn.functional as F
        yy, xx = np.mgrid[0:512, 0:512] / 511.0
        risk = (0.5 + 0.3 * np.sin(6 * xx + 2 * yy) + 0.2 * np.cos(9 * yy - 3 * xx)).astype(np.float32)
        img = np.kron(risk, np.ones((2, 2), np.float32))        # 1024^2 = 2x nearest upsample
        img = np.rint((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            np.save(d / "i.npy", img)
            for n in ("risk", "hazard", "valid"):
                np.save(d / f"{n}.npy", risk)
            recs = [{"alias": "a", "image_npy": str(d / "i.npy"), "risk_npy": str(d / "risk.npy"),
                     "hazard_npy": str(d / "hazard.npy"), "valid_npy": str(d / "valid.npy")}]
            ds = TilePair(recs, split="train")
            for seed in range(8):
                random.seed(seed); torch.manual_seed(seed)
                s = ds[0]
                low = F.avg_pool2d(s["image"][None], 2)[0, 0]
                a, b = low.flatten().double(), s["risk"].flatten().double()
                c = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
                self.assertGreater(c, 0.95, f"seed {seed}: corr {c:.3f}")


class TestNativeTilesImportLight(unittest.TestCase):
    def test_label_generation_import_does_not_load_rasterio(self):
        code = ("import sys; sys.path.insert(0, %r); import src.data.label_generation; "
                "sys.exit(1 if 'rasterio' in sys.modules else 0)" % str(ROOT))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])


class TestNativeTraining(unittest.TestCase):
    def test_arch_validation(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import train_cnn as tc
        ok = dict(target="v3", init_mode="imagenet", loss_on_logits=True, aux_risk_weight=0.1,
                  mae_checkpoint=None, periodic_every=None, arch=tc.NATIVE_ARCH)
        tc.check_recipe_flags(**ok)
        self.assertIn(tc.NATIVE_ARCH, tc.ARCHS)
        with self.assertRaises(ValueError):
            tc.check_recipe_flags(**{**ok, "target": "legacy"})
        with self.assertRaises(ValueError):
            tc.check_recipe_flags(**{**ok, "loss_on_logits": False, "aux_risk_weight": 0.0})
        with self.assertRaises(ValueError):
            tc.check_recipe_flags(**ok, layer_decay=0.65)
        self.assertEqual(tc.input_factor_of(tc.NATIVE_ARCH), 2)
        self.assertEqual(tc.input_factor_of(tc.ARCH), 1)
        self.assertEqual(tc.input_factor_of(tc.MOMO_ARCH), 1)
        self.assertIn("input_factor", tc._RESUME_MUST_MATCH)

    def test_check_input_factor(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import train_cnn as tc
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            np.save(d / "i1024.npy", np.zeros((1024, 1024), np.uint8))
            np.save(d / "i512.npy", np.zeros((512, 512), np.uint8))
            np.save(d / "r.npy", np.zeros((512, 512), np.float32))
            nat = [{"image_npy": str(d / "i1024.npy"), "risk_npy": str(d / "r.npy")}]
            base = [{"image_npy": str(d / "i512.npy"), "risk_npy": str(d / "r.npy")}]
            tc.check_input_factor(nat, 2)
            tc.check_input_factor(base, 1)
            with self.assertRaises(ValueError):
                tc.check_input_factor(nat, 1)
            with self.assertRaises(ValueError):
                tc.check_input_factor(base, 2)


class TestNativeLauncher(unittest.TestCase):
    def _run(self, **env):
        import os
        import shutil
        bash = "C:/Program Files/Git/bin/bash.exe"
        if not Path(bash).exists():
            bash = shutil.which("bash")
        e = {**os.environ, "DRY_RUN": "1", **env}
        return subprocess.run([bash, "scripts/run_cnn_native.sh"], cwd=ROOT, env=e,
                              capture_output=True, text=True)

    def test_launcher_dry_run(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-800:])
        line = next(l for l in r.stdout.splitlines() if "--arch deeplab_mbv3_native2" in l)
        for frag in ("tile_manifest_physical_v3_train_native2.csv", "tile_manifest_physical_v3_val_native2.csv",
                     "--aux_risk_weight 0.1", "--batch_size 4 --grad_accum 2", "--run_name cnn_native_s42"):
            self.assertIn(frag, line)
        self.assertNotEqual(self._run(CN_BATCH="3").returncode, 0)


if __name__ == "__main__":
    unittest.main()
