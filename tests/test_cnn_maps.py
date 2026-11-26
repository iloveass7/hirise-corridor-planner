"""
Leak-safe CNN maps (src/evaluation/cnn_maps.py; corridor P0 plan Task 3, D026/D020).

Run from project root:
    python -m unittest tests.test_cnn_maps -v
"""

import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.cnn_maps import CNN_SETS, FOLD_CKPT, FULL_CKPT, CnnMapper, ckpt_for_location

FULL = "checkpoints/cnn_v3clean_s42_best.pt"


class TestFoldMapping(unittest.TestCase):
    def test_fold_mapping(self):
        self.assertEqual(ckpt_for_location("Craters_003125", "train"), "checkpoints/cnn_v3clean_oof_f0_s42_best.pt")
        self.assertEqual(ckpt_for_location("Craters_003156", "train"), "checkpoints/cnn_v3clean_oof_f1_s42_best.pt")
        self.assertEqual(ckpt_for_location("Craters_017719", "val"), FULL)
        with self.assertRaises(KeyError):
            ckpt_for_location("Nowhere_000000", "train")
        with self.assertRaises(ValueError):
            ckpt_for_location("Craters_017719", "test")


class TestCnnSetRouting(unittest.TestCase):
    """D043: a CNN set swaps both the full (val) and the OOF fold (train) checkpoints."""

    def test_cnn_set_routing(self):
        self.assertEqual(set(CNN_SETS), {"e019", "recipe2", "recipe2_maev2", "native", "native_final"})
        self.assertEqual(CNN_SETS["native"][0], "checkpoints/cnn_native_s42_best.pt")
        self.assertEqual(CNN_SETS["native_final"][0], "checkpoints/cnn_native_s42_epoch_0008.pt")   # E053
        self.assertEqual(CNN_SETS["e019"], (FULL_CKPT, FOLD_CKPT))
        for name in ("recipe2", "recipe2_maev2"):
            full = f"checkpoints/cnn_{name}_s42_best.pt"
            self.assertEqual(ckpt_for_location("Craters_017719", "val", cnn_set=name), full)
            self.assertEqual(ckpt_for_location("Craters_003125", "train", cnn_set=name),
                             f"checkpoints/cnn_{name}_oof_f0_s42_best.pt")
            self.assertEqual(ckpt_for_location("Craters_003156", "train", cnn_set=name),
                             f"checkpoints/cnn_{name}_oof_f1_s42_best.pt")
        with self.assertRaises(KeyError):
            ckpt_for_location("Craters_017719", "val", cnn_set="nope")
        with self.assertRaises(KeyError):
            ckpt_for_location("Craters_003125", "train", cnn_set="nope")
        with self.assertRaises(KeyError):                       # alias not in any fold, new set
            ckpt_for_location("Nowhere_000000", "train", cnn_set="recipe2")
        with self.assertRaises(ValueError):                     # test split stays refused
            ckpt_for_location("Craters_017719", "test", cnn_set="recipe2")

    def test_default_is_e019(self):
        self.assertEqual(ckpt_for_location("Craters_017719", "val"),
                         ckpt_for_location("Craters_017719", "val", cnn_set="e019"))
        self.assertEqual(ckpt_for_location("Craters_003125", "train"),
                         ckpt_for_location("Craters_003125", "train", cnn_set="e019"))

    def test_ensemble_follows_set(self):
        from src.evaluation.cnn_maps import VAL_ENSEMBLE, ensemble_ckpts
        self.assertEqual(ensemble_ckpts("Craters_017719", "val"), VAL_ENSEMBLE)
        ck = ensemble_ckpts("Craters_017719", "val", cnn_set="recipe2")
        self.assertEqual(ck[0], "checkpoints/cnn_recipe2_s42_best.pt")
        self.assertEqual(ck[1:], [f"checkpoints/cnn_recipe2_oof_f{k}_s42_best.pt" for k in range(4)])
        with self.assertRaises(KeyError):
            ensemble_ckpts("Craters_017719", "val", cnn_set="nope")
        with self.assertRaises(ValueError):
            ensemble_ckpts("Craters_003125", "train", cnn_set="recipe2")


FINAL_GRAPHS = "graphs_A_ad_s0p5"     # the final pipeline's graphs (CNN A, D047); older graph dirs were removed 2026-11-08


@unittest.skipUnless((ROOT / CNN_SETS["recipe2"][0]).exists() and (ROOT / "data/processed" / FINAL_GRAPHS / "val").is_dir(),
                     "pipeline CNN A checkpoint or final val graphs missing")
class TestReproduction(unittest.TestCase):
    def test_reproduces_stored_node_means(self):
        import torch
        mapper = CnnMapper()
        for split, gdir in (("val", FINAL_GRAPHS),):
            with open(ROOT / f"data/processed/tile_manifest_physical_v3_{split}.csv") as f:
                recs = list(csv.DictReader(f))
            done = 0
            for r in recs:
                gp = ROOT / "data/processed" / gdir / split / f'{r["alias"]}_r{r["row"]}_c{r["col"]}.pt'
                if not gp.exists():
                    continue
                d = torch.load(str(gp), weights_only=False)
                prob = mapper.prob(np.load(r["image_npy"]).astype(np.float32),
                                   ckpt_for_location(r["alias"], split, cnn_set="recipe2"))
                lab = d.pixel_membership.numpy().astype(np.int64).ravel()
                n = d.x.shape[0]
                mean = np.bincount(lab, prob.astype(np.float64).ravel(), n) / np.bincount(lab, minlength=n)
                self.assertLess(float(np.abs(mean - d.x[:, 5].numpy()).max()), 1e-3, gp.name)
                done += 1
                if done == 3:
                    break
            self.assertEqual(done, 3, split)


class TestMapperSpecStrings(unittest.TestCase):
    """MOMO Task 10 (Task 4 minor): CnnMapper accepts load_segmenter ensemble specs; each member path is
    resolved from the project root on its own, plain paths exactly as before."""

    def test_resolve_per_member(self):
        from unittest import mock
        import src.models.load_segmenter as ls
        seen = []
        with mock.patch.object(ls, "load_segmenter", side_effect=lambda c, d, resolve=None: seen.append(
                (c, resolve)) or object()):
            m = CnnMapper("cpu")
            m._model("ens:checkpoints/a.pt+checkpoints/b.pt")
            m._model(FULL)
        (spec, res_spec), (plain, res_plain) = seen
        self.assertEqual(spec, "ens:checkpoints/a.pt+checkpoints/b.pt")
        self.assertEqual(res_spec("checkpoints/a.pt"), ROOT / "checkpoints/a.pt")
        self.assertEqual(plain, FULL)
        self.assertEqual(res_plain(FULL), ROOT / FULL)
        self.assertEqual(res_plain(str(ROOT / FULL)), ROOT / FULL)          # absolute paths unchanged

    @unittest.skipUnless((ROOT / FULL).exists(), "pipeline CNN checkpoint missing")
    def test_ensemble_spec_loads(self):
        from src.models.load_segmenter import EnsembleMean
        mapper = CnnMapper("cpu")
        model = mapper._model(f"ens:{FULL}+{FULL}")
        self.assertIsInstance(model, EnsembleMean)
        self.assertEqual(len(model.members), 2)
        self.assertFalse(model.training)


class TestValEnsemble(unittest.TestCase):
    def test_val_ensemble_membership(self):
        from src.evaluation.cnn_maps import ensemble_ckpts
        ck = ensemble_ckpts("Craters_017719", "val")
        self.assertEqual(len(set(ck)), 5)
        self.assertEqual(ck[0], FULL)
        self.assertEqual(ck[1:], [f"checkpoints/cnn_v3clean_oof_f{k}_s42_best.pt" for k in range(4)])
        self.assertTrue(all((ROOT / c).exists() for c in ck))
        with self.assertRaises(ValueError):
            ensemble_ckpts("Craters_003125", "train")


def _val_image():
    with open(ROOT / "data/processed/tile_manifest_physical_v3_val.csv") as f:
        r = next(csv.DictReader(f))
    return np.load(r["image_npy"]).astype(np.float32)


@unittest.skipUnless((ROOT / FULL).exists(), "pipeline CNN checkpoint missing")
class TestMcDropout(unittest.TestCase):
    def test_mc_dropout_bn_frozen(self):
        import torch
        mapper = CnnMapper()
        img = _val_image()
        model = mapper._model(FULL)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        stack = mapper.prob_mc(img, FULL, n=3, seed=0)
        self.assertEqual(stack.shape, (3,) + img.shape)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v), k)
        self.assertFalse(np.array_equal(stack[0], stack[1]))
        self.assertFalse(any(m.training for m in model.modules()))

    def test_mc_seed_reproducible(self):
        mapper = CnnMapper()
        img = _val_image()
        np.testing.assert_array_equal(mapper.prob_mc(img, FULL, n=2, seed=0), mapper.prob_mc(img, FULL, n=2, seed=0))

    def test_prob_stack_matches_prob(self):
        mapper = CnnMapper()
        img = _val_image()
        st = mapper.prob_stack(img, [FULL, FULL])
        np.testing.assert_array_equal(st[0], mapper.prob(img, FULL))


if __name__ == "__main__":
    unittest.main()
