"""
E043 paths (scripts/momo_paths.py; MOMO integration plan Task 10, D045 + Amendment 2): pure helpers —
fusion maps equal the load_segmenter ensembles (float32), fixed / broken counts, failure-set Jaccard, best-of-K,
the replication guard (success, found, n_regions) and the reference-file lookup per CNN set, checkpoint
identity, the equal-weight location-mean bootstrap, and an end-to-end aggregate on synthetic shards.

Run from project root (momo env):
    conda run -n momo python -m unittest tests.test_momo_paths -v
"""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.momo_paths import (FUSION_KEYS, MAP_KEYS, best_of_k, build_maps, ckpt_identity, failure_jaccard,
                                failure_phi, fixed_broken, load_reference, loc_mean_boot, pairs_diff_rows,
                                recheck_sha, reference_glob, replication_guard, run_aggregate, same_identity)
from src.models.load_segmenter import (FUSIONS, EnsembleLogitMean, EnsembleMax, EnsembleMean, fuse_logit_mean,
                                       fuse_max, fuse_mean)


class _Const(torch.nn.Module):
    """Ensemble member that returns a fixed (1, 1, H, W) probability map."""

    def __init__(self, p):
        super().__init__()
        self.p = torch.as_tensor(p, dtype=torch.float32)[None, None]

    def forward(self, x):
        return self.p.clone()


def _maps(seed=0, shape=(17, 23)):
    rng = np.random.default_rng(seed)
    a = rng.random(shape).astype(np.float32)
    b = rng.random(shape).astype(np.float32)
    a[0, :4] = [0.0, 1.0, 1e-9, 1 - 1e-9]                 # clip edges of the logit fusion
    b[0, :4] = [1.0, 0.0, 0.5, 1e-8]
    return a, b


class TestFusion(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(MAP_KEYS, ("cnn", "momo", "ens_mean", "ens_logit", "ens_max"))
        self.assertEqual(FUSION_KEYS, ("ens_mean", "ens_logit", "ens_max"))
        self.assertEqual(set(FUSIONS), set(FUSION_KEYS))

    def test_pure_helpers_equal_ensemble_modules(self):
        a, b = _maps()
        x = torch.zeros(1, 1, *a.shape)
        ta, tb = torch.from_numpy(a), torch.from_numpy(b)
        for cls, fn in ((EnsembleMean, fuse_mean), (EnsembleMax, fuse_max)):
            mod = cls([_Const(a), _Const(b)])(x)[0, 0]
            self.assertTrue(torch.equal(mod, fn([ta, tb])), cls.__name__)
        mod = EnsembleLogitMean([_Const(a), _Const(b)])(x)[0, 0]
        self.assertTrue(torch.equal(mod, fuse_logit_mean([ta, tb]).float()))
        self.assertEqual(fuse_logit_mean([ta, tb]).dtype, torch.float64)

    def test_build_maps_float32_equal_ensemble_modules(self):
        a, b = _maps(1)
        x = torch.zeros(1, 1, *a.shape)
        maps = build_maps(a, b)
        self.assertEqual(list(maps), list(MAP_KEYS))
        self.assertIs(maps["cnn"], a)
        self.assertIs(maps["momo"], b)
        for k in MAP_KEYS:                                       # review M1: every map float32, as CnnMapper
            self.assertEqual(maps[k].dtype, np.float32, k)
        for k, cls in (("ens_mean", EnsembleMean), ("ens_logit", EnsembleLogitMean), ("ens_max", EnsembleMax)):
            mod = cls([_Const(a), _Const(b)])(x)[0, 0].numpy()
            # float64 fusion of float32 members, cast once, equals the float32 module bit for bit
            np.testing.assert_array_equal(maps[k], mod, err_msg=k)
        np.testing.assert_array_equal(maps["ens_mean"], ((a.astype(np.float64) + b) / 2).astype(np.float32))
        np.testing.assert_array_equal(maps["ens_max"], np.maximum(a, b))
        lg = lambda p: np.log(np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6) / (1 - np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)))
        np.testing.assert_allclose(maps["ens_logit"], 1 / (1 + np.exp(-(lg(a) + lg(b)) / 2)), rtol=2e-7, atol=1e-12)

    def test_nan_propagates(self):
        a, b = _maps(2)
        b[3, 3] = np.nan
        maps = build_maps(a, b)
        for k in FUSION_KEYS:
            self.assertTrue(np.isnan(maps[k][3, 3]), k)
            self.assertEqual(int((~np.isfinite(maps[k])).sum()), 1, k)


class TestPairStats(unittest.TestCase):
    base = np.array([1, 1, 0, 0, 0, 1, 0, 1], float)
    other = np.array([1, 0, 1, 0, 1, 1, 0, 0], float)

    def test_fixed_broken_counts(self):
        self.assertEqual(fixed_broken(self.base, self.other), (2, 2))          # fixed: idx 2, 4; broken: 1, 7
        self.assertEqual(fixed_broken(self.base, self.base), (0, 0))
        self.assertEqual(fixed_broken(np.zeros(4), np.ones(4)), (4, 0))
        self.assertEqual(fixed_broken(np.ones(4), np.zeros(4)), (0, 4))

    def test_jaccard_of_failures(self):
        # failures base {2, 3, 4, 6}, other {1, 3, 6, 7}: |∩| = 2, |∪| = 6
        self.assertAlmostEqual(failure_jaccard(self.base, self.other), 2 / 6)
        self.assertEqual(failure_jaccard(self.base, self.base), 1.0)
        self.assertTrue(math.isnan(failure_jaccard(np.ones(3), np.ones(3))))    # no failures at all
        self.assertEqual(failure_jaccard(np.array([0, 1.]), np.array([1, 0.])), 0.0)

    def test_phi_of_failures(self):
        self.assertAlmostEqual(failure_phi(self.base, self.base), 1.0)
        self.assertAlmostEqual(failure_phi(self.base, 1 - self.base), -1.0)
        # 2x2: both fail 2, only base 2, only other 2, neither 2 -> phi 0
        self.assertAlmostEqual(failure_phi(self.base, self.other), 0.0)
        self.assertTrue(math.isnan(failure_phi(np.ones(3), np.array([1, 0, 1.]))))   # constant -> undefined

    def test_best_of_two(self):
        np.testing.assert_array_equal(best_of_k(self.base, self.other), [1, 1, 1, 0, 1, 1, 0, 1])
        self.assertAlmostEqual(float(best_of_k(self.base, self.other).mean()), 6 / 8)
        np.testing.assert_array_equal(best_of_k(self.base), self.base)
        # best-of-K >= every member, and = mean(base) + fixed / n
        fixed, _ = fixed_broken(self.base, self.other)
        self.assertAlmostEqual(best_of_k(self.base, self.other).mean(), self.base.mean() + fixed / len(self.base))
        np.testing.assert_array_equal(best_of_k(self.base, self.other, np.ones(8)), np.ones(8))

    def test_pairs_diff_rows(self):
        rows = []
        succ = {"cnn": self.base, "momo": self.other}
        for i in range(8):
            r = {"pair_id": f"p{i}", "alias": "A" if i < 4 else "B"}
            for k in MAP_KEYS:
                r[f"{k}|success"] = str(succ.get(k, self.base)[i])
            rows.append(r)
        out = {(r["scope"], r["key"]): r for r in pairs_diff_rows(rows)}
        self.assertEqual(out[("all", "momo")]["fixed"], 2)
        self.assertEqual(out[("all", "momo")]["broken"], 2)
        self.assertEqual(out[("all", "momo")]["net"], 0)
        self.assertAlmostEqual(out[("all", "momo")]["fail_jaccard_vs_cnn"], 2 / 6)
        self.assertAlmostEqual(out[("all", "momo")]["best_of_cnn_and_key"], 6 / 8)
        self.assertEqual(out[("A", "momo")]["fixed"], 1)               # pair 2
        self.assertEqual(out[("A", "momo")]["broken"], 1)              # pair 1
        self.assertEqual(out[("B", "momo")]["fixed"], 1)               # pair 4
        self.assertEqual(out[("B", "momo")]["broken"], 1)              # pair 7
        self.assertEqual(out[("all", "ens_mean")]["fixed"], 0)
        self.assertNotIn(("all", "cnn"), out)


def _rows(succ, found=None):
    found = found if found is not None else [1.0] * len(succ)
    return [{"pair_id": f"p{i}", "stem": "t0" if i < 2 else "t1", "alias": "A", "cnn|success": str(float(s)),
             "cnn|found": str(float(f))} for i, (s, f) in enumerate(zip(succ, found))]


def _ref(succ, found=None, n_regions=None):
    found = found if found is not None else [1.0] * len(succ)
    nr = n_regions if n_regions is not None else [None] * len(succ)
    return {f"p{i}": {"success": float(s), "found": float(f), "n_regions": r}
            for i, (s, f, r) in enumerate(zip(succ, found, nr))}


def _write(d, name, rows):
    with open(Path(d) / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


class TestReplicationGuard(unittest.TestCase):
    def test_guard_passes_when_equal(self):
        rows = _rows([1, 0, 1, 1])
        ref = _ref([1, 0, 1, 1], n_regions=[5, 5, 7, 7])
        ref["extra"] = {"success": 0.0, "found": 0.0, "n_regions": None}
        res = replication_guard(rows, ref, {"t0": 5, "t1": 7})
        self.assertTrue(res["pass"])
        self.assertEqual(res["n_pairs"], 4)
        self.assertEqual(res["n_mismatch"], 0)
        self.assertEqual(res["n_found_checked"], 4)
        self.assertEqual(res["n_regions_checked"], 4)

    def test_replication_guard_trips(self):
        with self.assertRaises(SystemExit):                             # one flipped pair
            replication_guard(_rows([1, 0, 1, 1]), _ref([1, 1, 1, 1]))

    def test_guard_trips_on_found(self):                               # review M2
        with self.assertRaises(SystemExit):
            replication_guard(_rows([0, 0], found=[1, 0]), _ref([0, 0], found=[0, 0]))

    def test_guard_skips_found_when_reference_lacks_column(self):
        res = replication_guard(_rows([0, 0], found=[1, 0]), _ref([0, 0], found=[float("nan")] * 2))
        self.assertTrue(res["pass"])
        self.assertEqual(res["n_found_checked"], 0)

    def test_guard_trips_on_n_regions(self):                           # review M2
        with self.assertRaises(SystemExit):
            replication_guard(_rows([1, 0, 1, 1]), _ref([1, 0, 1, 1], n_regions=[5, 5, 7, 8]), {"t0": 5, "t1": 7})

    def test_guard_trips_on_missing_reference_pair(self):
        with self.assertRaises(SystemExit):
            replication_guard(_rows([1, 0]), _ref([1]))

    def test_guard_trips_on_empty_rows(self):
        with self.assertRaises(SystemExit):
            replication_guard([], _ref([1]))

    def test_reference_glob_follows_cnn_set(self):
        self.assertEqual(reference_glob("e019"), "corridor_p0_val_shard*of5_per_pair.csv")
        self.assertEqual(reference_glob("recipe2"), "corridor_p0_recipe2_val_shard*_per_pair.csv")
        with self.assertRaises(KeyError):
            reference_glob("nope")

    def test_load_reference(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "corridor_p0_recipe2_val_shard0of2_per_pair.csv",
                   [{"pair_id": "p0", "n_regions": "12", "sp_k1|found": "1.0", "sp_k1|success": "1.0"},
                    {"pair_id": "p1", "n_regions": "12", "sp_k1|found": "0.0", "sp_k1|success": "nan"},
                    {"pair_id": "zz", "n_regions": "9", "sp_k1|found": "1.0", "sp_k1|success": "1.0"}])
            _write(d, "corridor_p0_recipe2_val_shard1of2_per_pair.csv",
                   [{"pair_id": "p2", "n_regions": "9", "sp_k1|found": "0.0", "sp_k1|success": ""},
                    {"pair_id": "p3", "n_regions": "9", "sp_k1|found": "1.0", "sp_k1|success": "0.0"}])
            _write(d, "corridor_p0_recipe2_smoke_val_shard0of1_per_pair.csv",   # not matched
                   [{"pair_id": "p0", "sp_k1|success": "0.0"}])
            ref, files = load_reference("recipe2", {"p0", "p1", "p2", "p3"}, ref_dir=d)
            self.assertEqual({k: v["success"] for k, v in ref.items()},
                             {"p0": 1.0, "p1": 0.0, "p2": 0.0, "p3": 0.0})       # not found (NaN) = 0
            self.assertEqual({k: v["found"] for k, v in ref.items()}, {"p0": 1.0, "p1": 0.0, "p2": 0.0, "p3": 1.0})
            self.assertEqual({k: v["n_regions"] for k, v in ref.items()}, {"p0": 12, "p1": 12, "p2": 9, "p3": 9})
            self.assertEqual(len(files), 2)

    def test_load_reference_without_optional_columns(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "corridor_p0_recipe2_val_shard0of1_per_pair.csv", [{"pair_id": "p0", "sp_k1|success": "1.0"}])
            ref, _ = load_reference("recipe2", {"p0"}, ref_dir=d)
            self.assertTrue(math.isnan(ref["p0"]["found"]))
            self.assertIsNone(ref["p0"]["n_regions"])

    def test_load_reference_missing_files_exits(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as cm:
                load_reference("recipe2", {"p0"}, ref_dir=d)
            self.assertIn("corridor_p0", str(cm.exception.code))

    def test_load_reference_conflicting_duplicate_exits(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "corridor_p0_recipe2_val_shard0of1_per_pair.csv", [{"pair_id": "p0", "sp_k1|success": "1.0"}])
            _write(d, "corridor_p0_recipe2_val_shard0of2_per_pair.csv", [{"pair_id": "p0", "sp_k1|success": "0.0"}])
            with self.assertRaises(SystemExit):
                load_reference("recipe2", {"p0"}, ref_dir=d)


class TestLocationMeanBoot(unittest.TestCase):
    def test_loc_mean_boot(self):                                       # review M5
        W = np.array([[1, 1, 1], [3, 0, 0], [0, 1, 2]], float)
        np.testing.assert_allclose(loc_mean_boot([0.2, 0.4, 0.6], W), [0.4, 0.2, (0.4 + 1.2) / 3])
        # paired difference = bootstrap of the per-location differences with the same W
        a, b = np.array([0.5, 0.1, 0.3]), np.array([0.2, 0.2, 0.2])
        np.testing.assert_allclose(loc_mean_boot(a - b, W), loc_mean_boot(a, W) - loc_mean_boot(b, W))


class TestCheckpointIdentity(unittest.TestCase):
    def test_identity_and_recheck(self):                                # review I2
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "x.pt"
            torch.save({"model": {"w": torch.zeros(3)}, "epoch": 7, "best_metric": 0.5, "monitor": "pr_auc"}, ck)
            i = ckpt_identity(ck)
            self.assertEqual((i["epoch"], i["best_metric"], i["monitor"]), (7, 0.5, "pr_auc"))
            self.assertEqual(i["sha256"], hashlib.sha256(ck.read_bytes()).hexdigest())
            recheck_sha(i)                                              # unchanged: no exit
            self.assertTrue(same_identity([i, dict(i)]))
            self.assertFalse(same_identity([i, dict(i, epoch=8)]))
            self.assertFalse(same_identity([i, dict(i, sha256="0" * 64)]))
            torch.save({"model": {"w": torch.ones(3)}, "epoch": 7, "best_metric": 0.5}, ck)
            with self.assertRaises(SystemExit):
                recheck_sha(i)


IDENT = {"cnn": {"path": "c.pt", "sha256": "a" * 64, "epoch": 3, "best_metric": 0.7, "monitor": "m"},
         "momo": {"path": "m.pt", "sha256": "b" * 64, "epoch": 5, "best_metric": 0.6, "monitor": "m"}}


def _shard_rows(stems, succ):
    rows, k = [], 0
    for stem, alias in stems:
        for j in range(2):
            r = {"pair_id": f"{stem}#{j}", "stem": stem, "alias": alias, "difficulty": "easy" if j else "hard"}
            for key in MAP_KEYS:
                s = succ[key][k]
                r.update({f"{key}|found": 1.0, f"{key}|success": float(s), f"{key}|hazard_len_m": 0.0 if s else 3.0,
                          f"{key}|rel_regret": 0.1})
            rows.append(r)
            k += 1
    return rows


class TestAggregate(unittest.TestCase):
    """End-to-end aggregate on synthetic shards: guard, identity, conventions, atomic outputs (review I1/I2/M2/M3)."""

    def _setup(self, d, ident1=IDENT, ref_flip=False):
        succ = {"cnn": [1, 0, 1, 0, 1, 1, 0, 0], "momo": [0, 1, 1, 0, 1, 0, 1, 0]}
        for k in FUSION_KEYS:
            succ[k] = succ["cnn"]
        stems = [("A_t0", "A"), ("A_t1", "A"), ("B_t0", "B"), ("Polar_057851_t0", "Polar_057851")]
        rows = _shard_rows(stems, succ)
        prefix = Path(d) / "smoke_mp"
        for i, (part, ident) in enumerate(((rows[:4], IDENT), (rows[4:], ident1))):
            base = f"{prefix}_val_shard{i}of2"
            _write(d, Path(base + "_per_pair.csv").name, part)
            _write(d, Path(base + "_per_tile.csv").name,
                   [{"stem": s, "n_regions": 10} for s in dict.fromkeys(r["stem"] for r in part)])
            Path(base + "_meta.json").write_text(json.dumps(
                {"args": {"cnn_set": "recipe2", "graph_dir": "g", "momo_ckpt": "m.pt"}, "ckpt_identity": ident}))
        ref_dir = Path(d) / "ref"
        ref_dir.mkdir()
        ref = [{"pair_id": r["pair_id"], "n_regions": 10, "sp_k1|found": 1.0,
                "sp_k1|success": (1.0 - float(r["cnn|success"])) if (ref_flip and n == 0) else r["cnn|success"]}
               for n, r in enumerate(rows)]
        _write(ref_dir, "corridor_p0_recipe2_val_shard0of1_per_pair.csv", ref)
        args = argparse.Namespace(out_prefix=str(prefix), cnn_set=None, ref_dir=str(ref_dir))
        return prefix, args

    def _outs(self, prefix):
        return [Path(f"{prefix}_{s}") for s in ("summary.csv", "per_location.csv", "pairs_diff.csv", "readout.json")]

    def test_aggregate_writes_all_with_conventions(self):
        with tempfile.TemporaryDirectory() as d:
            prefix, args = self._setup(d)
            with mock.patch("sys.stdout", new=io.StringIO()):
                run_aggregate(args)
            outs = self._outs(prefix)
            self.assertTrue(all(p.exists() for p in outs))
            self.assertEqual(list(Path(d).glob("*.tmp")), [])
            ro = json.loads(outs[3].read_text())
            self.assertTrue(ro["replication_guard"]["pass"])
            self.assertEqual(ro["replication_guard"]["n_regions_checked"], 8)
            self.assertEqual(ro["replication_guard"]["n_found_checked"], 8)
            self.assertEqual(ro["checkpoints"]["momo"]["sha256"], "b" * 64)
            # best-of-2: pooled 6/8; per location A [1,1,1,0] = 0.75, B [1,1] = 1, Polar [1,0] = 0.5
            self.assertAlmostEqual(ro["cnn_momo"]["best_of_cnn_momo_pooled"], 6 / 8)
            self.assertAlmostEqual(ro["cnn_momo"]["best_of_cnn_momo_location_mean"], (0.75 + 1 + 0.5) / 3)
            self.assertAlmostEqual(ro["success_all"]["cnn"]["success_location_mean"], (0.5 + 1 + 0) / 3)
            self.assertAlmostEqual(ro["success_all"]["cnn"]["success"], 4 / 8)
            self.assertIn("location_mean_ci_lo", ro["success_all"]["momo"])
            ctx = ro["context_not_recomputed"]
            self.assertIn("equal-weight", ctx["best_of_5_cnn_maps"]["convention"])
            self.assertEqual(ctx["best_of_5_cnn_maps"]["value"], 0.560)
            self.assertIn("unverified", ctx["failure_jaccard_among_5_cnn_maps"]["convention"])
            self.assertIn("unverified", ctx["failure_phi_among_5_cnn_maps"]["convention"])
            with open(outs[0], newline="") as fh:
                summ = {(r["subset"], r["key"]): r for r in csv.DictReader(fh)}
            lo = float(summ[("all", "cnn")]["location_mean_ci_lo"])
            hi = float(summ[("all", "cnn")]["location_mean_ci_hi"])
            self.assertTrue(0.0 <= lo <= (0.5 + 1 + 0) / 3 <= hi <= 1.0)
            self.assertEqual(float(summ[("all", "ens_mean")]["d_location_mean_ci_lo"]), 0.0)   # paired, identical
            self.assertEqual(float(summ[("all", "ens_mean")]["d_location_mean_ci_hi"]), 0.0)
            with self.assertRaises(SystemExit):                          # never overwrites
                run_aggregate(args)

    def test_aggregate_guard_failure_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            prefix, args = self._setup(d, ref_flip=True)
            with mock.patch("sys.stdout", new=io.StringIO()), self.assertRaises(SystemExit):
                run_aggregate(args)
            self.assertFalse(any(p.exists() for p in self._outs(prefix)))
            self.assertEqual(list(Path(d).glob("*.tmp")), [])

    def test_aggregate_refuses_mixed_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            other = {"cnn": IDENT["cnn"], "momo": dict(IDENT["momo"], sha256="c" * 64)}
            prefix, args = self._setup(d, ident1=other)
            with self.assertRaises(SystemExit) as cm:
                run_aggregate(args)
            self.assertIn("momo", str(cm.exception.code))
            self.assertFalse(any(p.exists() for p in self._outs(prefix)))


if __name__ == "__main__":
    unittest.main()
