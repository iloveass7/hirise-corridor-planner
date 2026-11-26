"""
Frozen-encoder linear probe (E038, MAE fix plan Task 7) tests.

Run from project root:
    python -m unittest tests.test_frozen_probe -v
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.train_cnn import CLEAN_TRAIN_EXCLUDE
from src.models.mae_dense import DenseMaskedAutoencoder
from src.models.probe_encoders import PROBE_ENCODERS, build_probe_encoder, recalibrate_bn
from tests.test_cnn_retrain import _write_tile

V3_TRAIN = ROOT / "data" / "processed" / "tile_manifest_physical_v3_train.csv"
V3_VAL = ROOT / "data" / "processed" / "tile_manifest_physical_v3_val.csv"
FOLDS = ROOT / "results" / "tables" / "oof_cnn_folds.csv"
FOLD0 = {"Canyon Walls_088616", "Craters_003125", "Dunes_039932", "Gullies_014081", "Polar_010109",
         "Valleys_003495", "Volcanic_024877"}


def _bns(m):
    return [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]


class TestProbeEncoders(unittest.TestCase):
    def test_encoders_frozen_and_shaped(self):
        enc = build_probe_encoder("mbv3_imagenet")
        self.assertEqual(enc.out_channels, 984)
        with torch.no_grad():
            out = enc(torch.rand(1, 1, 512, 512))
        self.assertEqual(out.shape, (1, 984, 128, 128))
        self.assertFalse(any(p.requires_grad for p in enc.parameters()))
        self.assertFalse(enc.training)
        self.assertTrue(_bns(enc) and all(not b.training for b in _bns(enc)))
        self.assertIn("mbv3_imagenet", PROBE_ENCODERS)
        self.assertIn("mbv3_mae", PROBE_ENCODERS)

    def test_s4_part_is_features3_and_s32_part_is_upsampled_features16(self):
        enc = build_probe_encoder("mbv3_imagenet")
        x = torch.rand(1, 1, 512, 512)
        with torch.no_grad():
            out = enc(x)
            s4 = enc.features[:4](x)
            s32 = enc.features[4:](s4)
        torch.testing.assert_close(out[:, :24], s4, rtol=0, atol=0)
        up = torch.nn.functional.interpolate(s32, size=(128, 128), mode="bilinear", align_corners=False)
        torch.testing.assert_close(out[:, 24:], up, rtol=0, atol=0)

    def test_mae_encoder_loads_the_export(self):
        torch.manual_seed(0)
        m = DenseMaskedAutoencoder(imagenet_init=False)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mae_v2_unit_last.pt"
            m.export_encoder_checkpoint(p, {"run": "unit"})
            enc = build_probe_encoder(f"mbv3_mae:{p}")
        ref = m.features.state_dict()
        for k, v in enc.features.state_dict().items():
            self.assertTrue(torch.equal(v, ref[k]), k)
        self.assertEqual(enc.out_channels, 984)
        self.assertFalse(any(p.requires_grad for p in enc.parameters()))
        imnet = build_probe_encoder("mbv3_imagenet")
        self.assertFalse(torch.equal(enc.features[0][0].weight, imnet.features[0][0].weight))

    def test_bad_names(self):
        for name in ("vit_nope", "mbv3_mae", "mbv3_imagenet:extra"):
            with self.assertRaises(ValueError):
                build_probe_encoder(name)
        with self.assertRaises(FileNotFoundError):
            build_probe_encoder("mbv3_mae:does/not/exist.pt")

    def test_bn_recalibration_changes_running_stats_only(self):
        enc = build_probe_encoder("mbv3_imagenet")
        weights = {k: v.clone() for k, v in enc.named_parameters()}
        stats = {k: v.clone() for k, v in enc.state_dict().items() if "running_" in k}
        momenta = [b.momentum for b in _bns(enc)]
        g = torch.Generator().manual_seed(0)
        batches = [torch.rand(2, 1, 128, 128, generator=g) for _ in range(3)]
        recalibrate_bn(enc, batches)
        for k, v in enc.named_parameters():
            self.assertTrue(torch.equal(v, weights[k]), k)                  # every weight tensor unchanged
            self.assertFalse(v.requires_grad)
        after = {k: v for k, v in enc.state_dict().items() if "running_" in k}
        self.assertEqual(set(after), set(stats))
        self.assertTrue(all(not torch.equal(after[k], stats[k]) for k in stats))   # every BN re-estimated
        self.assertFalse(enc.training)
        self.assertTrue(all(not b.training for b in _bns(enc)))
        self.assertEqual([b.momentum for b in _bns(enc)], momenta)

    def test_bn_recalibration_is_a_cumulative_average(self):
        # momentum=None: running_mean = mean of the per-batch means (equal batch sizes)
        enc = build_probe_encoder("mbv3_imagenet")
        bn0 = enc.features[0][1]
        g = torch.Generator().manual_seed(1)
        batches = [torch.rand(2, 1, 64, 64, generator=g) for _ in range(2)]
        recalibrate_bn(enc, [{"image": b} for b in batches])                # dict batches work too
        with torch.no_grad():
            means = [enc.features[0][0](b).mean(dim=(0, 2, 3)) for b in batches]
        torch.testing.assert_close(bn0.running_mean, (means[0] + means[1]) / 2, rtol=1e-5, atol=1e-6)


class TestProbeRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import scripts.frozen_probe as fp
        cls.fp = fp

    def test_fold0_has_seven_locations_one_per_terrain(self):
        folds = self.fp.read_folds(FOLDS)
        fold0 = {a for a, (_, f) in folds.items() if f == 0}
        self.assertEqual(fold0, FOLD0)
        self.assertEqual(len({folds[a][0] for a in fold0}), 7)
        train, test = self.fp.probe_records(V3_TRAIN, FOLDS, 0, 30)
        self.assertEqual({r["alias"] for r in test}, FOLD0)

    def test_probe_never_reads_val(self):
        with self.assertRaises(ValueError):
            self.fp.probe_records(V3_VAL, FOLDS, 0, 30)

    def test_test_fold_disjoint_from_train(self):
        train, test = self.fp.probe_records(V3_TRAIN, FOLDS, 0, 30)
        folds = self.fp.read_folds(FOLDS)
        tr_alias = {r["alias"] for r in train}
        self.assertFalse(tr_alias & {r["alias"] for r in test})
        self.assertFalse({r["image_npy"] for r in train} & {r["image_npy"] for r in test})
        self.assertEqual(tr_alias, {a for a, (_, f) in folds.items() if f in (1, 2, 3)})
        self.assertFalse((tr_alias | {r["alias"] for r in test}) & set(CLEAN_TRAIN_EXCLUDE))
        self.assertEqual(len(train), 30 * len(tr_alias))
        # first 30 tiles of each location in manifest order; all tiles of the test locations
        manifest = list(csv.DictReader(open(V3_TRAIN, newline="")))
        for a in tr_alias:
            want = [r["image_npy"] for r in manifest if r["alias"] == a][:30]
            self.assertEqual([r["image_npy"] for r in train if r["alias"] == a], want)
        self.assertEqual(len(test), sum(1 for r in manifest if r["alias"] in FOLD0))
        self.assertTrue(all(r["split"] == "train" for r in train + test))

    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            prefix = Path(d) / "probe"
            self.fp.check_outputs_free(prefix)
            (Path(d) / "probe_meta.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                self.fp.check_outputs_free(prefix)

    def test_probe_end_to_end_cpu_synthetic(self):
        # Code check of train / score / write on synthetic 512² tiles (no real data, no GPU).
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rng = np.random.default_rng(0)
            folds = {"Craters_A": ("Craters", 0), "Dunes_B": ("Dunes", 0), "Polar_C": ("Polar", 1),
                     "Gullies_D": ("Gullies", 2)}
            rows = []
            for alias in folds:
                for i in range(3):
                    paths, *_ = _write_tile(d, f"{alias}_{i}", rng, size=512)
                    rows.append({"split": "train", "alias": alias, "row": str(i), "col": "0", **paths})
            manifest = d / "m.csv"
            with open(manifest, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["split", "alias", "row", "col", "image_npy", "risk_npy",
                                                  "hazard_npy", "valid_npy"])
                w.writeheader()
                w.writerows(rows)
            folds_csv = d / "folds.csv"
            with open(folds_csv, "w", newline="") as f:
                f.write("alias,terrain,fold,n_tiles\n")
                for a, (t, k) in folds.items():
                    f.write(f"{a},{t},{k},3\n")
            prefix = d / "out" / "probe_unit"
            argv = ["--encoder", "mbv3_imagenet", "--folds_csv", str(folds_csv), "--manifest", str(manifest),
                    "--test_fold", "0", "--train_tiles_per_location", "2", "--epochs", "1",
                    "--px_per_tile", "64", "--device", "cpu", "--num_workers", "0", "--out_prefix", str(prefix)]
            self.fp.main(self.fp.parse_args(argv), exclude=[])
            with open(f"{prefix}_per_location.csv", newline="") as f:
                out = list(csv.DictReader(f))
            self.assertEqual(list(out[0]), ["alias", "n_px", "prevalence", "auroc", "pr_auc"])
            self.assertEqual({r["alias"] for r in out}, {"Craters_A", "Dunes_B"})
            self.assertTrue(all(int(r["n_px"]) == 3 * 64 for r in out))
            meta = json.loads(Path(f"{prefix}_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["n_train_tiles"], 4)
            self.assertEqual(meta["bn_recalibrated"], True)
            self.assertEqual(sorted(meta["train_locations"]), ["Gullies_D", "Polar_C"])
            with self.assertRaises(FileExistsError):
                self.fp.main(self.fp.parse_args(argv), exclude=[])


if __name__ == "__main__":
    unittest.main()
