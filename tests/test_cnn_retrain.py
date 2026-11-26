"""
CNN retrain on v3 labels + clean train set (docs/cnn_retrain.md, Phase 1).
Covers scripts/train_cnn.py run options and src/data/manifest_dataset.py.
Synthetic tiles for the logic; the real v3 manifests (CSV only) for the tile counts.
No checkpoints or GPU needed.

Run from project root:
    python -m unittest tests.test_cnn_retrain -v
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_cnn import (
    CLEAN_TRAIN_EXCLUDE, check_outputs_free, check_resume_matches, load_config, parse_args, resolve_run_paths,
    seed_everything, CONFIG_PATH,
)
from src.data.label_generation import TilePair
from src.data.manifest_dataset import (
    HazardTargetTilePair, filter_locations, limit_records, manifest_prevalence, read_manifest,
)
from src.training.losses import focal_loss

V3_TRAIN = PROJECT_ROOT / "data" / "processed" / "tile_manifest_physical_v3_train.csv"
V3_VAL = PROJECT_ROOT / "data" / "processed" / "tile_manifest_physical_v3_val.csv"
MANIFEST_COLS = ["split", "alias", "row", "col", "image_npy", "risk_npy", "hazard_npy", "valid_npy",
                 "nodata_frac", "sat_frac", "hazardous_frac", "hazard_rule", "pixel_size_m"]


def _write_tile(d: Path, stem: str, rng, size=32):
    """One synthetic quad. Legacy-style risk in [0.05, 0.95] that DISAGREES with the v3 hazard
    mask on many pixels, so a test can tell which one became the training target."""
    image = rng.random((size, size)).astype(np.float32)
    risk = rng.uniform(0.05, 0.95, (size, size)).astype(np.float32)
    hazard = (rng.random((size, size)) < 0.3).astype(np.uint8)
    valid = np.ones((size, size), np.uint8)
    valid[:, :4] = 0
    hazard[valid == 0] = 0
    paths = {}
    for name, arr in [("image", image), ("risk", risk), ("hazard", hazard), ("valid", valid)]:
        p = d / f"{stem}_{name}.npy"
        np.save(p, arr)
        paths[f"{name}_npy"] = str(p)
    return paths, risk, hazard, valid


def _records(d: Path, aliases_tiles: dict, rng):
    recs = []
    for alias, n in aliases_tiles.items():
        for i in range(n):
            paths, *_ = _write_tile(d, f"{alias}_r{i:05d}_c00000", rng)
            recs.append({"alias": alias, "row": i, "col": 0, **paths})
    return recs


class TestV3Target(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.tiles = []
        self.recs = []
        for i in range(3):
            paths, risk, hazard, valid = _write_tile(self.d, f"Loc_r{i:05d}_c00000", rng)
            self.tiles.append((risk, hazard, valid))
            self.recs.append({"alias": "Loc", "row": i, "col": 0, **paths})

    def tearDown(self):
        self.tmp.cleanup()

    def test_v3_positives_equal_hazard_on_valid_pixels(self):
        ds = HazardTargetTilePair(self.recs, split="val")
        for i, (risk, hazard, valid) in enumerate(self.tiles):
            s = ds[i]
            v = s["valid"].bool().numpy()
            # the loss binarises the target at hazard_threshold 0.7 (losses.focal_loss)
            pos = (s["risk"].numpy() > 0.7)
            np.testing.assert_array_equal(pos[v], (hazard == 1)[v])
            # and it differs from the legacy rule on these tiles (the test can tell them apart)
            self.assertFalse(np.array_equal(pos[v], (risk > 0.7)[v]))

    def test_v3_target_follows_train_augmentation(self):
        ds = HazardTargetTilePair(self.recs, split="train")
        for i in range(3):
            s = ds[i]
            self.assertTrue(torch.equal(s["risk"], s["hazard"]))
            self.assertTrue(set(np.unique(s["risk"].numpy())) <= {0.0, 1.0})

    def test_focal_loss_sees_hazard_as_positive(self):
        ds = HazardTargetTilePair(self.recs, split="val")
        s = ds[0]
        target = s["risk"][None]
        valid = s["valid"][None]
        hz = s["hazard"][None]
        p_hz = torch.where(hz > 0, 0.99, 0.01)[:, None]
        p_legacy = torch.where(torch.from_numpy(self.tiles[0][0] > 0.7)[None], 0.99, 0.01)[:, None]
        self.assertLess(focal_loss(p_hz, target, valid).item(), focal_loss(p_legacy, target, valid).item())

    def test_legacy_mode_still_thresholds_risk(self):
        ds = TilePair(self.recs, split="val")
        for i, (risk, hazard, valid) in enumerate(self.tiles):
            s = ds[i]
            np.testing.assert_array_equal(s["risk"].numpy() > 0.7, risk > 0.7)


class TestExclusion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(1)
        d = Path(self.tmp.name)
        self.train = _records(d, {"A_1": 3, "B_2": 2, "C_3": 4}, rng)
        self.val = _records(d, {"V_9": 2}, rng)

    def tearDown(self):
        self.tmp.cleanup()

    def test_excluded_locations_give_zero_samples(self):
        kept, dropped = filter_locations(self.train, ["B_2", "C_3"], protected=["V_9"])
        self.assertEqual({r["alias"] for r in kept}, {"A_1"})
        self.assertEqual(len(kept), 3)
        self.assertEqual(dropped, {"B_2": 2, "C_3": 4})
        self.assertEqual(len(HazardTargetTilePair(kept, split="train")), 3)

    def test_val_is_unchanged(self):
        before = [dict(r) for r in self.val]
        filter_locations(self.train, ["B_2"], protected=[r["alias"] for r in self.val])
        self.assertEqual(self.val, before)

    def test_unknown_alias_fails(self):
        with self.assertRaises(ValueError):
            filter_locations(self.train, ["B_2", "Typo_000"], protected=["V_9"])

    def test_excluding_a_val_location_fails(self):
        with self.assertRaises(ValueError):
            filter_locations(self.train + self.val, ["V_9"], protected=["V_9"])

    def test_no_exclusion_keeps_everything(self):
        kept, dropped = filter_locations(self.train, [], protected=["V_9"])
        self.assertEqual(kept, self.train)
        self.assertEqual(dropped, {})


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _manifest(self, splits):
        p = self.d / "m.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
            w.writeheader()
            for i, s in enumerate(splits):
                w.writerow({"split": s, "alias": f"L_{i}", "row": 0, "col": 0, "image_npy": "i",
                            "risk_npy": "r", "hazard_npy": "h", "valid_npy": "v", "nodata_frac": 0.5,
                            "sat_frac": 0, "hazardous_frac": 0.2 * (i + 1), "hazard_rule": "physical_v3",
                            "pixel_size_m": 1.0})
        return p

    def test_wrong_split_rows_are_refused(self):
        with self.assertRaises(ValueError):
            read_manifest(self._manifest(["train", "test"]), expected_split="train")

    def test_rows_parsed(self):
        rows = read_manifest(self._manifest(["val", "val"]), expected_split="val")
        self.assertEqual([r["alias"] for r in rows], ["L_0", "L_1"])
        self.assertEqual(rows[0]["row"], 0)

    def test_prevalence_is_valid_pixel_weighted(self):
        rows = [{"hazardous_frac": "0.5", "nodata_frac": "0.0"},
                {"hazardous_frac": "0.0", "nodata_frac": "0.75"}]
        # weights 1.0 and 0.25 → 0.5 / 1.25
        self.assertAlmostEqual(manifest_prevalence(rows), 0.4)

    def test_limit_records_is_deterministic_and_spread(self):
        recs = [{"alias": f"L{i // 10}", "i": i} for i in range(70)]
        sub = limit_records(recs, 7)
        self.assertEqual(len(sub), 7)
        self.assertEqual(len({r["alias"] for r in sub}), 7)
        self.assertEqual(sub, limit_records(recs, 7))
        self.assertEqual(limit_records(recs, None), recs)
        self.assertEqual(limit_records(recs, 1000), recs)


@unittest.skipUnless(V3_TRAIN.exists() and V3_VAL.exists(), "v3 manifests not present")
class TestRealManifests(unittest.TestCase):
    def test_clean_train_set_matches_e016(self):
        train = read_manifest(V3_TRAIN, "train")
        val = read_manifest(V3_VAL, "val")
        kept, dropped = filter_locations(train, list(CLEAN_TRAIN_EXCLUDE), protected={r["alias"] for r in val})
        self.assertEqual(len(train), 19075)
        self.assertEqual(sum(dropped.values()), 2730)
        self.assertEqual(len(kept), 16345)
        self.assertEqual(len({r["alias"] for r in kept}), 26)

    def test_val_manifest_prevalence(self):
        val = read_manifest(V3_VAL, "val")
        self.assertEqual(len(val), 3820)
        self.assertEqual(len({r["alias"] for r in val}), 7)
        self.assertAlmostEqual(manifest_prevalence(val), 0.1535, places=3)

    def test_real_v3_tiles_target_is_hazard_mask(self):
        val = read_manifest(V3_VAL, "val")
        recs = limit_records(val, 3)
        ds = HazardTargetTilePair(recs, split="val")
        for i, r in enumerate(recs):
            s = ds[i]
            v = np.load(r["valid_npy"]).astype(bool)
            h = np.load(r["hazard_npy"]) == 1
            np.testing.assert_array_equal(s["valid"].bool().numpy(), v)
            np.testing.assert_array_equal((s["risk"].numpy() > 0.7)[v], h[v])

    def test_train_and_val_locations_disjoint(self):
        train = {r["alias"] for r in read_manifest(V3_TRAIN, "train")}
        val = {r["alias"] for r in read_manifest(V3_VAL, "val")}
        self.assertEqual(train & val, set())


class TestOutputGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = resolve_run_paths("cnn_test_run", root=self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fresh_run_passes(self):
        check_outputs_free(self.paths, resume=False)

    def test_refuses_existing_best_checkpoint(self):
        self.paths.best.parent.mkdir(parents=True)
        self.paths.best.write_bytes(b"x")
        with self.assertRaises(FileExistsError):
            check_outputs_free(self.paths, resume=False)

    def test_refuses_existing_periodic_checkpoint(self):
        p = self.paths.epoch_ckpt(3)
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x")
        with self.assertRaises(FileExistsError):
            check_outputs_free(self.paths, resume=False)

    def test_refuses_existing_log_csv_or_text_log(self):
        for p in (self.paths.log_csv, self.paths.text_log):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
            with self.assertRaises(FileExistsError):
                check_outputs_free(self.paths, resume=False)
            p.unlink()

    def test_resume_allows_existing_outputs(self):
        self.paths.latest.parent.mkdir(parents=True)
        self.paths.latest.write_bytes(b"x")
        self.paths.best.write_bytes(b"x")
        check_outputs_free(self.paths, resume=True)

    def test_resume_without_latest_fails(self):
        with self.assertRaises(FileNotFoundError):
            check_outputs_free(self.paths, resume=True)

    def test_resume_of_the_july_run_is_refused(self):
        july = resolve_run_paths(None, root=self.root)
        july.latest.parent.mkdir(parents=True)
        july.latest.write_bytes(b"x")
        with self.assertRaises(FileExistsError):
            check_outputs_free(july, resume=True)

    def test_resume_with_different_data_flags_is_refused(self):
        saved = {"target": "v3", "seed": 42, "init_mode": "mae",
                 "exclude_locations": ["A", "B"], "manifest_train": "t.csv", "manifest_val": "v.csv",
                 "max_train_tiles": None, "max_val_tiles": None, "max_epochs": None}
        check_resume_matches(saved, dict(saved, max_epochs=3))      # loop length may change
        for key, val in [("target", "legacy"), ("seed", None), ("exclude_locations", []),
                         ("manifest_val", "other.csv"), ("init_mode", "random"), ("max_train_tiles", 40)]:
            with self.assertRaises(ValueError, msg=key):
                check_resume_matches(saved, dict(saved, **{key: val}))

    def test_run_name_cannot_take_july_names(self):
        for bad in ("cnn", "cnn_epoch_0007", "", "../x", "a/b"):
            with self.assertRaises(ValueError):
                resolve_run_paths(bad, root=self.root)


class TestLegacyDefaults(unittest.TestCase):
    def test_no_flags_gives_july_behaviour(self):
        a = parse_args([])
        self.assertEqual(a.init, "mae")
        self.assertEqual(a.target, "legacy")
        self.assertIsNone(a.run_name)
        self.assertIsNone(a.seed)
        self.assertEqual(a.exclude_locations, [])
        self.assertIsNone(a.manifest_train)
        self.assertIsNone(a.manifest_val)
        self.assertIsNone(a.max_train_tiles)
        self.assertIsNone(a.max_val_tiles)
        self.assertIsNone(a.max_epochs)
        # recipe v2 flags (D043) default to the E019 recipe
        self.assertEqual(a.encoder_lr, 1e-5)
        self.assertFalse(a.loss_on_logits)
        self.assertEqual(a.aux_risk_weight, 0.0)
        self.assertEqual(a.select_on, "pooled_pr_auc")
        self.assertIsNone(a.mae_checkpoint)
        self.assertIsNone(a.periodic_every)

    def test_no_run_name_resolves_to_july_paths(self):
        p = resolve_run_paths(None)
        self.assertEqual(p.best, PROJECT_ROOT / "checkpoints" / "cnn_best.pt")
        self.assertEqual(p.latest, PROJECT_ROOT / "checkpoints" / "cnn_latest.pt")
        self.assertEqual(p.epoch_ckpt(7), PROJECT_ROOT / "checkpoints" / "cnn_epoch_0007.pt")
        self.assertEqual(p.log_csv, PROJECT_ROOT / "data" / "processed" / "cnn_train_log.csv")
        self.assertEqual(p.results_dir, PROJECT_ROOT / "results" / "stage3")
        self.assertEqual(p.pred_dir, PROJECT_ROOT / "results" / "stage3" / "predictions")
        self.assertIsNone(p.text_log)

    def test_run_name_paths(self):
        p = resolve_run_paths("cnn_v3clean_s42")
        self.assertEqual(p.best, PROJECT_ROOT / "checkpoints" / "cnn_v3clean_s42_best.pt")
        self.assertEqual(p.latest, PROJECT_ROOT / "checkpoints" / "cnn_v3clean_s42_latest.pt")
        self.assertEqual(p.epoch_ckpt(12), PROJECT_ROOT / "checkpoints" / "cnn_v3clean_s42_epoch_0012.pt")
        self.assertEqual(p.log_csv, PROJECT_ROOT / "data" / "processed" / "cnn_v3clean_s42_train_log.csv")
        self.assertEqual(p.results_dir, PROJECT_ROOT / "results" / "stage3_v3clean_s42")
        self.assertEqual(p.text_log, PROJECT_ROOT / "results" / "logs" / "cnn_v3clean_s42.log")

    def test_july_guard_protects_existing_july_outputs(self):
        if not (PROJECT_ROOT / "checkpoints" / "cnn_best.pt").exists():
            self.skipTest("July checkpoints not present")
        with self.assertRaises(FileExistsError):
            check_outputs_free(resolve_run_paths(None), resume=False)

    def test_config_holds_july_values(self):
        cfg = load_config(CONFIG_PATH)
        self.assertEqual(cfg["training"]["batch_size"], 8)
        self.assertEqual(cfg["training"]["max_epochs"], 60)
        self.assertEqual(float(cfg["training"]["weight_decay"]), 1e-4)
        self.assertEqual(cfg["training"]["grad_clip"], 1.0)
        self.assertTrue(cfg["training"]["use_amp"])
        self.assertEqual(cfg["early_stopping"], {"patience": 15, "monitor": "val_pr_auc", "mode": "max"})
        self.assertEqual(cfg["loss"]["type"], "focal_tv")
        self.assertEqual(cfg["loss"]["hazard_threshold"], 0.7)
        self.assertEqual(cfg["loss"]["focal_alpha"], 0.75)
        self.assertEqual(cfg["loss"]["focal_gamma"], 2.0)
        self.assertEqual(cfg["loss"]["tv_coeff"], 0.01)
        self.assertEqual(cfg["dataloader"]["num_workers"], 2)
        self.assertEqual(cfg["model"]["mae_checkpoint"], "checkpoints/mae_best.pt")

    def test_v3_flags_parse(self):
        a = parse_args(["--target", "v3", "--exclude_locations",
                        "Volcanic_006712,Canyon Walls_067718, Canyon Walls_036307",
                        "--seed", "42", "--run_name", "cnn_v3clean_s42"])
        self.assertEqual(a.exclude_locations, ["Volcanic_006712", "Canyon Walls_067718", "Canyon Walls_036307"])
        self.assertEqual(a.seed, 42)

    def test_clean_list_is_d010_d011(self):
        self.assertEqual(set(CLEAN_TRAIN_EXCLUDE),
                         {"Volcanic_006712", "Canyon Walls_067718", "Canyon Walls_036307"})


class TestSeed(unittest.TestCase):
    def test_seed_everything_repeats_all_rngs(self):
        import random
        out = []
        for _ in range(2):
            g = seed_everything(42)
            out.append((random.random(), np.random.rand(), torch.rand(1).item(),
                        torch.randperm(10, generator=g).tolist()))
        self.assertEqual(out[0], out[1])

    def test_seed_none_returns_none(self):
        self.assertIsNone(seed_everything(None))


if __name__ == "__main__":
    unittest.main()
