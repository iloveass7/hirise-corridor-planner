"""
scripts/train_judge.py (corridor-judge plan Task 6, D038): epoch choice by location-grouped CV on train,
K=3 greedy subset on train, fits on all train locations and the single val scoring.

CPU only (run with CUDA_VISIBLE_DEVICES empty). No CNN, no tile and no real candidate npz is read: every data
test writes small synthetic shards in the Task 4 format (tests.test_corridor_judge.write_shard) into a temp
dir. Only the two alias lists are read from the repo (val manifest, results/tables/oof_cnn_folds.csv).

Run from project root:
    CUDA_VISIBLE_DEVICES= conda run -n research python -m unittest tests.test_train_judge -v
"""

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.train_judge as tj
from src.data.judge_dataset import VARIANT_KEYS, JudgeData, Standardiser
from tests.test_corridor_judge import VAL_ALIASES, write_shard

torch.set_num_threads(1)
FOLDS = tj.cv_folds()
BY_FOLD = {f: sorted(a for a, g in FOLDS.items() if g == f) for f in range(4)}
TRAIN8 = [BY_FOLD[f][j] for f in range(4) for j in range(2)]          # 2 train locations per OOF fold


class _Tmp(unittest.TestCase):
    """Synthetic train (8 locations, 2 per fold) and val (2 locations) shards in a temp dir."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name)
        self.npz = self.dir / "npz"
        self.cands = str(self.dir / "jc")
        self.prefix = str(self.dir / "judge_smoke")
        self.ckpt_dir = self.dir / "ckpt"

    def tearDown(self):
        self._td.cleanup()

    def write(self, train_aliases=TRAIN8, val_aliases=VAL_ALIASES[:2], pairs=4, n_sh=2):
        for set_name, aliases, seed in (("train", train_aliases, 0), ("val", val_aliases, 50)):
            for i in range(n_sh):
                tiles = [(f"{a}_r{i}_c{j}", a, pairs) for j, a in enumerate(aliases)]
                write_shard(self.npz, self.cands, set_name, i, n_sh, tiles, seed + i)

    def argv(self, mode, **kw):
        a = ["--mode", mode, "--npz_dir", str(self.npz), "--outcomes_prefix", self.cands,
             "--out_prefix", self.prefix, "--ckpt_dir", str(self.ckpt_dir), "--device", "cpu", "--threads", "1"]
        for k, v in kw.items():
            a += [f"--{k}", str(v)]
        return a

    def scores_path(self, model, tag, seed):
        return Path(f"{self.prefix}_scores_{model}_{tag}_s{seed}_val.csv")

    def ckpt_path(self, model, tag, seed):
        return self.ckpt_dir / f"judge_{model}_{tag}_s{seed}.pt"


def _read_csv(path):
    with open(path, newline="") as fh:
        r = csv.reader(fh)
        head = next(r)
        return head, list(r)


# --------------------------------------------------------------------------- pure functions
class TestPure(unittest.TestCase):
    def test_choose_epochs(self):
        self.assertEqual(tj.choose_epochs(np.array([[.1, .3, .3], [.2, .4, .1]])), 2)
        self.assertEqual(tj.choose_epochs(np.array([[.2, .2]])), 1)
        self.assertEqual(tj.choose_epochs(np.array([[.1, .5, .5]])), 2)          # ties -> smaller epoch
        with self.assertRaises(ValueError):
            tj.choose_epochs(np.array([[.1, np.nan]]))
        with self.assertRaises(ValueError):
            tj.choose_epochs(np.zeros((0, 3)))

    def test_greedy_subset(self):
        succ = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float).T   # columns A..D
        self.assertEqual(tj.greedy_subset(succ, ["A", "B", "C", "D"], k=3, forced="A"), ["A", "B", "D"])
        # ties -> lower column index: after A, B and C add the same
        succ2 = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0]], float).T
        self.assertEqual(tj.greedy_subset(succ2, ["A", "B", "C"], k=2, forced="A"), ["A", "B"])
        with self.assertRaises(ValueError):
            tj.greedy_subset(succ, ["A", "B", "C", "D"], k=3, forced="Z")

    def test_top1_not_found_is_failure(self):
        logits = np.array([[5.0, 1.0, 0.0], [0.0, 9.0, 1.0], [1.0, 2.0, 3.0]])
        found = np.array([[True, True, True], [True, False, True], [False, False, False]])
        succ = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(tj.top1_success(logits, found, succ), [0.0, 1.0, 0.0])
        # review N4: hand-built row (bypasses JudgeData's contract) with success on a not-found column 0:
        # nothing found -> 0, never the success of column 0
        np.testing.assert_array_equal(tj.top1_success(np.array([[9.0, 0.0]]), np.array([[False, False]]),
                                                      np.array([[1.0, 0.0]])), [0.0])

    def test_cv_folds_file(self):
        self.assertEqual(len(FOLDS), 26)
        self.assertEqual(set(FOLDS.values()), {0, 1, 2, 3})
        self.assertEqual(set(FOLDS) & set(VAL_ALIASES), set())


# --------------------------------------------------------------------------- CV (Review Focus 5)
class TestCV(_Tmp):
    def test_choose_epochs_uses_train_folds_only(self):
        self.write()
        d = JudgeData("train", npz_dir=self.npz, outcomes_prefix=self.cands)
        splits = tj.cv_split(d.aliases, FOLDS)
        self.assertEqual([f for f, _, _ in splits], [0, 1, 2, 3])
        held = []
        for f, tr, ho in splits:
            ho_al, tr_al = set(d.aliases[ho]), set(d.aliases[tr])
            self.assertTrue(ho_al <= set(FOLDS))
            self.assertEqual(ho_al & set(VAL_ALIASES), set())
            self.assertEqual(tr_al & set(VAL_ALIASES), set())
            self.assertEqual(ho_al & tr_al, set())                          # location-grouped
            self.assertTrue(all(FOLDS[a] == f for a in ho_al))
            self.assertEqual(len(tr) + len(ho), len(d))
            held += sorted(ho_al)
        self.assertEqual(sorted(held), sorted(set(d.aliases)))              # each alias held out exactly once
        with self.assertRaises(ValueError):                                 # an alias without a fold
            tj.cv_split(np.array([VAL_ALIASES[0]]), FOLDS)

        # the CV mode reads TRAIN only (val shards exist in the same dir but are never loaded)
        seen = []
        real = tj.JudgeData

        def spy(set_name, *a, **k):
            seen.append(set_name)
            return real(set_name, *a, **k)

        with mock.patch.object(tj, "JudgeData", spy):
            tj.main(self.argv("cv", model="mlp", max_epochs=2))
        self.assertEqual(seen, ["train"])
        head, rows = _read_csv(f"{self.prefix}_cv_mlp.csv")
        self.assertEqual(head[:3], ["fold", "epoch", "top1"])
        self.assertEqual(len(rows), 4 * 2)
        js = json.loads(Path(f"{self.prefix}_cv_mlp.json").read_text())
        self.assertIn(js["E_star"], (1, 2))
        self.assertEqual(js["seed"], 42)
        self.assertEqual(len(js["folds"]), 4)
        for fr in js["folds"]:
            self.assertEqual(len(fr["epoch_loss"]), 2)
            self.assertEqual(set(fr["heldout_aliases"]) & set(fr["train_aliases"]), set())
            self.assertGreater(fr["wall_s"], 0)
        curves = np.array(js["curves"])
        self.assertEqual(js["E_star"], tj.choose_epochs(curves))
        with self.assertRaises(SystemExit):                                 # never overwrite
            tj.main(self.argv("cv", model="mlp", max_epochs=2))
        self.assertEqual(js["data"]["fingerprint"], tj.train_fingerprint(argparse.Namespace(
            npz_dir=str(self.npz), outcomes_prefix=self.cands)))

    def test_cv_standardiser_fitted_on_training_folds_only(self):
        """Review I1: per fold, ONE Standardiser is fitted on exactly that fold's training locations (no
        held-out alias, not all of train, not reused across folds) and applied to its training and held-out
        subsets; its statistics equal an independent fit on D.subset(train_idx)."""
        self.write()
        fits, applies = [], []

        class RecStandardiser(Standardiser):
            def fit(self, d):
                fits.append((id(self), sorted(set(d.aliases.tolist())), d))
                return super().fit(d)

            def apply(self, d):
                applies.append((id(self), sorted(set(d.aliases.tolist()))))
                return super().apply(d)

        with mock.patch.object(tj, "Standardiser", RecStandardiser):
            tj.main(self.argv("cv", model="mlp", max_epochs=1))
        self.assertEqual(len(fits), 4)
        self.assertEqual(len({i for i, _, _ in fits}), 4)                   # a fresh Standardiser per fold
        D = JudgeData("train", npz_dir=self.npz, outcomes_prefix=self.cands)
        for f, (sid, al, d) in enumerate(fits):
            want_tr = sorted(a for a in set(D.aliases.tolist()) if FOLDS[a] != f)
            want_ho = sorted(a for a in set(D.aliases.tolist()) if FOLDS[a] == f)
            self.assertEqual(al, want_tr, f"fold {f}")
            self.assertEqual(set(al) & set(want_ho), set())
            self.assertEqual([a for i, a in applies if i == sid], [want_tr, want_ho])
        # the statistics stored in each fold record equal a fit on that fold's training subset only
        js = json.loads(Path(f"{self.prefix}_cv_mlp.json").read_text())
        for f, tr_idx, ho_idx in tj.cv_split(D.aliases, FOLDS):
            ref = Standardiser().fit(D.subset(tr_idx))
            allf = Standardiser().fit(D)
            st = js["folds"][f]["standardiser"]
            np.testing.assert_allclose(st["cand_mean"], ref.cand_mean, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(st["node_std"], ref.node_std, rtol=1e-6, atol=1e-7)
            self.assertFalse(np.allclose(st["node_mean"], allf.node_mean))  # differs from a fit on all train

    def test_cv_seeds_42_every_fold(self):
        """Review M2: torch.manual_seed and numpy default_rng are called with 42 at the start of every fold."""
        self.write(pairs=2, n_sh=1)
        t_calls, n_calls = [], []
        real_t, real_n = torch.manual_seed, np.random.default_rng

        def t_spy(s):
            t_calls.append(s)
            return real_t(s)

        def n_spy(*a, **k):
            n_calls.append(a[0] if a else k.get("seed"))
            return real_n(*a, **k)

        with mock.patch.object(tj.torch, "manual_seed", t_spy), mock.patch.object(tj.np.random, "default_rng", n_spy):
            tj.main(self.argv("cv", model="mlp", max_epochs=1))
        self.assertEqual(t_calls, [42] * 4)
        self.assertEqual(n_calls, [42] * 4)

    def test_cv_gnn_runs(self):
        self.write(pairs=3, n_sh=1)
        tj.main(self.argv("cv", model="gnn", max_epochs=1))
        js = json.loads(Path(f"{self.prefix}_cv_gnn.json").read_text())
        self.assertEqual(js["E_star"], 1)
        self.assertEqual(np.array(js["curves"]).shape, (4, 1))

    def test_max_epochs_needs_smoke(self):
        self.write(pairs=2, n_sh=1)
        argv = self.argv("cv", model="mlp", max_epochs=2)
        argv[argv.index("--out_prefix") + 1] = str(self.dir / "judge_full")
        with self.assertRaises(SystemExit):
            tj.main(argv)


# --------------------------------------------------------------------------- subset
class TestSubset(_Tmp):
    def test_subset_mode_and_k3_fit(self):
        self.write(pairs=3)
        tj.main(self.argv("subset"))
        js = json.loads(Path(f"{self.prefix}_k3_subset.json").read_text())
        self.assertEqual(len(js["subset"]), 3)
        self.assertEqual(js["subset"][0], "base|1|k1")
        self.assertEqual(sorted(js["lolo"]), sorted(TRAIN8))
        self.assertEqual(js["lolo_agree"], sum(set(s) == set(js["subset"]) for s in js["lolo"].values()))
        d = JudgeData("train", npz_dir=self.npz, outcomes_prefix=self.cands)
        self.assertEqual(js["subset"], tj.greedy_subset(d.success, list(d.variant_keys), 3, "base|1|k1"))
        with self.assertRaises(SystemExit):
            tj.main(self.argv("subset"))
        tj.main(self.argv("fit", model="gnn", tag="k3", seed=7, epochs=1))
        head, rows = _read_csv(self.scores_path("gnn", "k3", 7))
        self.assertEqual(head, ["pair_id"] + [k for k in VARIANT_KEYS if k in js["subset"]])   # canonical order
        self.assertEqual(len(rows), 2 * 2 * 3)


# --------------------------------------------------------------------------- fit
class TestFit(_Tmp):
    def test_fit_refuses_overwrite(self):
        self.write(pairs=2, n_sh=1)
        ck = self.ckpt_path("mlp", "main", 42)
        ck.parent.mkdir(parents=True)
        ck.write_bytes(b"old")
        calls = []
        with mock.patch.object(tj, "make_loader", lambda *a, **k: calls.append(1)):
            with self.assertRaises(SystemExit):
                tj.main(self.argv("fit", model="mlp", tag="main", seed=42, epochs=1))
        self.assertEqual(calls, [])
        self.assertEqual(ck.read_bytes(), b"old")
        self.assertFalse(self.scores_path("mlp", "main", 42).exists())

    def test_val_scored_after_training_only(self):
        self.write()
        n_val = 2 * 2 * 4
        for model in ("mlp", "gnn"):
            events = []
            real_loader, real_step, real_jd = tj.make_loader, tj.optim_step, tj.JudgeData

            def loader(d, *a, **k):
                events.append(("loader", d.set_name, tj.val_is_locked()))
                return real_loader(d, *a, **k)

            def step(*a, **k):
                events.append(("step", None, tj.val_is_locked()))
                return real_step(*a, **k)

            def jd(set_name, *a, **k):                                   # review M1: count val CONSTRUCTIONS too
                events.append(("data", set_name, tj.val_is_locked()))
                return real_jd(set_name, *a, **k)

            with mock.patch.object(tj, "make_loader", loader), mock.patch.object(tj, "optim_step", step), \
                    mock.patch.object(tj, "JudgeData", jd):
                tj.main(self.argv("fit", model=model, tag="main", seed=42, epochs=1))
            val_at = [i for i, e in enumerate(events) if e[:2] == ("loader", "val")]
            val_data = [i for i, e in enumerate(events) if e[:2] == ("data", "val")]
            steps = [i for i, e in enumerate(events) if e[0] == "step"]
            self.assertEqual(len(val_at), 1, model)
            self.assertEqual(len(val_data), 1, model)                    # val built exactly once ...
            self.assertGreater(len(steps), 0, model)
            self.assertGreater(val_data[0], max(steps), model)           # ... after the last optimiser step
            self.assertGreater(val_at[0], val_data[0], model)
            self.assertEqual(val_at[0], len(events) - 1, model)
            self.assertTrue(all(e[2] for e in events if e[0] == "step"))      # training ran under the val lock
            self.assertFalse(any(e[2] for e in events if e[1] == "val"))      # val only after it was released
            self.assertEqual([e[1] for e in events if e[0] == "data"], ["train", "val"])

            head, rows = _read_csv(self.scores_path(model, "main", 42))
            self.assertEqual(head, ["pair_id"] + list(VARIANT_KEYS))
            self.assertEqual(len(rows), n_val)
            va = JudgeData("val", npz_dir=self.npz, outcomes_prefix=self.cands)
            self.assertEqual([r[0] for r in rows], list(va.pair_id))
            self.assertTrue(np.isfinite(np.array([r[1:] for r in rows], float)).all())

            ck = torch.load(self.ckpt_path(model, "main", 42), map_location="cpu", weights_only=True)
            tr = JudgeData("train", npz_dir=self.npz, outcomes_prefix=self.cands)
            st = Standardiser().fit(tr)                                    # train only
            np.testing.assert_allclose(ck["standardiser"]["cand_mean"], st.cand_mean, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(ck["standardiser"]["node_std"], st.node_std, rtol=1e-6, atol=1e-7)
            self.assertEqual(ck["epochs"], 1)
            self.assertEqual(ck["seed"], 42)
            rec = json.loads(Path(f"{self.prefix}_train_{model}_main_s42.json").read_text())
            self.assertEqual(len(rec["epoch_loss"]), 1)
            self.assertIsNone(rec["nonfinite"])
            self.assertIn("peak_gpu_mb", rec)
            self.assertGreater(rec["wall_s"], 0)

    def test_fit_deterministic_and_score_restart(self):
        self.write(pairs=3, n_sh=1)
        tj.main(self.argv("fit", model="gnn", tag="main", seed=123, epochs=2))
        sp = self.scores_path("gnn", "main", 123)
        _, rows_a = _read_csv(sp)
        with self.assertRaises(SystemExit):                                 # score refuses an existing CSV
            tj.main(self.argv("score", model="gnn", tag="main", seed=123))
        sp.rename(sp.with_name("moved.csv"))                                 # simulate a crash before scoring
        tj.main(self.argv("score", model="gnn", tag="main", seed=123))
        _, rows_b = _read_csv(sp)
        self.assertEqual(rows_a, rows_b)
        # same seed, fresh run -> same logits on CPU
        self.prefix = str(self.dir / "judge2_smoke")
        self.ckpt_dir = self.dir / "ckpt2"
        tj.main(self.argv("fit", model="gnn", tag="main", seed=123, epochs=2))
        _, rows_c = _read_csv(self.scores_path("gnn", "main", 123))
        np.testing.assert_allclose(np.array([r[1:] for r in rows_a], float),
                                   np.array([r[1:] for r in rows_c], float), rtol=1e-5, atol=1e-6)

    def test_nounc_fit_drops_unc_columns(self):
        self.write(pairs=2, n_sh=1)
        tj.main(self.argv("fit", model="gnn", tag="nounc", seed=42, epochs=1))
        ck = torch.load(self.ckpt_path("gnn", "nounc", 42), map_location="cpu", weights_only=True)
        self.assertTrue(ck["drop_unc"])
        self.assertNotIn("s_mc_mean", ck["node_names"])
        self.assertNotIn("s_mc_mean_path", ck["cand_names"])
        head, rows = _read_csv(self.scores_path("gnn", "nounc", 42))
        self.assertEqual(head, ["pair_id"] + list(VARIANT_KEYS))

    def test_nonfinite_loss_fails_before_val(self):
        self.write(pairs=2, n_sh=1)
        events = []
        real_loader = tj.make_loader

        def loader(d, *a, **k):
            events.append(d.set_name)
            return real_loader(d, *a, **k)

        def nan_loss(logits, success, found):
            return logits.sum() * float("nan")

        with mock.patch.object(tj, "make_loader", loader), mock.patch.object(tj, "listwise_loss", nan_loss):
            with self.assertRaises(SystemExit) as cm:
                tj.main(self.argv("fit", model="mlp", tag="main", seed=42, epochs=1))
        self.assertEqual(cm.exception.code, tj.EXIT_NONFINITE)
        self.assertNotIn("val", events)
        self.assertFalse(self.ckpt_path("mlp", "main", 42).exists())
        self.assertFalse(self.scores_path("mlp", "main", 42).exists())
        self.assertFalse(Path(f"{self.prefix}_train_mlp_main_s42.json").exists())
        failed = list(self.dir.glob("judge_smoke_train_mlp_main_s42_FAILED_*.json"))
        self.assertEqual(len(failed), 1)
        self.assertIsNotNone(json.loads(failed[0].read_text())["nonfinite"])

    def test_exit_codes_training_error_vs_refusal(self):
        """Review M3: an exception inside training exits 5 with a FAILED json (a D038 seed failure); a
        refusal before training exits with a non-int message (exit 1), which the runner never counts."""
        self.write(pairs=2, n_sh=1)

        def boom(logits, success, found):
            raise RuntimeError("synthetic training crash")

        with mock.patch.object(tj, "listwise_loss", boom):
            with self.assertRaises(SystemExit) as cm:
                tj.main(self.argv("fit", model="gnn", tag="main", seed=7, epochs=1))
        self.assertEqual(cm.exception.code, tj.EXIT_TRAIN_ERROR)
        self.assertFalse(self.ckpt_path("gnn", "main", 7).exists())
        failed = list(self.dir.glob("judge_smoke_train_gnn_main_s7_FAILED_*.json"))
        self.assertEqual(len(failed), 1)
        self.assertIn("synthetic training crash", json.loads(failed[0].read_text())["error"])
        self.assertFalse(tj.val_is_locked())
        # refusals: existing checkpoint, missing E* json
        ck = self.ckpt_path("mlp", "main", 42)
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(b"old")
        for argv in (self.argv("fit", model="mlp", tag="main", seed=42, epochs=1),
                     self.argv("fit", model="gnn", tag="main", seed=42)):
            with self.assertRaises(SystemExit) as cm:
                tj.main(argv)
            self.assertNotIn(cm.exception.code, (tj.EXIT_NONFINITE, tj.EXIT_TRAIN_ERROR, 0, None))

    def test_status_and_full_val_size_check(self):
        """Review M4 (status / GNN gate line) and N1 (a full-prefix scoring refuses a val set that is not
        38,200 pairs over 7 locations)."""
        self.write(pairs=2, n_sh=1)
        tj.main(self.argv("fit", model="gnn", tag="main", seed=42, epochs=1))
        fl = self.dir / "logs"
        fl.mkdir()
        (fl / "judge_train_fit_gnn_main_s123.failures").write_text("a\nb\n")
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            tj.main(["--mode", "status", "--out_prefix", self.prefix, "--ckpt_dir", str(self.ckpt_dir),
                     "--log_dir", str(fl)])
        txt = out.getvalue()
        self.assertRegex(txt, r"gnn_main_s42\s+scored")
        self.assertRegex(txt, r"gnn_main_s123\s+NOT TRAINED")
        self.assertRegex(txt, r"mlp_main_s7\s+missing")
        self.assertIn("GNN GATE: 1/3 main seeds trained", txt)
        # N1: score the same checkpoint into a NON-smoke prefix -> the 4-pair val set is refused
        full = str(self.dir / "judge_full")
        argv = self.argv("score", model="gnn", tag="main", seed=42)
        argv[argv.index("--out_prefix") + 1] = full
        with self.assertRaises(SystemExit) as cm:
            tj.main(argv)
        self.assertIn("38200", str(cm.exception.code))
        self.assertFalse(Path(f"{full}_scores_gnn_main_s42_val.csv").exists())


# --------------------------------------------------------------------------- CLI guards
class TestGuards(_Tmp):
    def _ns(self, **kw):
        a = dict(mode="fit", model="gnn", tag="main", seed=42, epochs=None, out_prefix=self.prefix,
                 ckpt_dir=None, npz_dir=None, outcomes_prefix=None, max_epochs=None)
        a.update(kw)
        return argparse.Namespace(**a)

    def test_epochs_resolution(self):
        self.write(pairs=2, n_sh=1)
        smoke = self._ns()
        with self.assertRaises(SystemExit):                                 # smoke, no CV json, no --epochs
            tj.resolve_epochs(smoke, True)
        self.assertEqual(tj.resolve_epochs(self._ns(epochs=3), True), 3)
        Path(f"{self.prefix}_cv_gnn.json").write_text(json.dumps({"model": "gnn", "E_star": 5}))
        self.assertEqual(tj.resolve_epochs(smoke, True), 5)
        self.assertEqual(tj.resolve_epochs(self._ns(tag="nounc"), True), 5)  # ablations reuse E*_gnn

        full = str(self.dir / "judge")
        data = dict(npz_dir=str(self.npz), outcomes_prefix=self.cands)
        fp = tj.train_fingerprint(self._ns(**data))
        self.assertEqual(len(fp), 2)                                        # npz + outcomes CSV of 1 shard
        good = {"model": "gnn", "E_star": 5, "seed": 42, "max_epochs": 40, "smoke": False,
                "data": {"fingerprint": fp}}

        def full_ns(**kw):
            return self._ns(out_prefix=full, **data, **kw)

        cvj = Path(f"{full}_cv_gnn.json")
        cvj.write_text(json.dumps(good))
        self.assertEqual(tj.resolve_epochs(full_ns(), False), 5)
        self.assertEqual(tj.resolve_epochs(full_ns(epochs=5), False), 5)
        self.assertEqual(tj.resolve_epochs(full_ns(tag="k3"), False), 5)
        with self.assertRaises(SystemExit):                                 # full run: --epochs must equal E*
            tj.resolve_epochs(full_ns(epochs=4), False)
        with self.assertRaises(SystemExit):                                 # full run: E*_mlp json missing
            tj.resolve_epochs(full_ns(model="mlp"), False)
        # review M5: a full fit refuses a CV that was not seed 42 / 40 epochs / on the same train shards
        for bad in ({"seed": 7}, {"max_epochs": 2}, {"smoke": True},
                    {"data": {"fingerprint": [dict(fp[0], sha256="0" * 64), fp[1]]}}, {"data": {}}):
            cvj.write_text(json.dumps(dict(good, **bad)))
            with self.assertRaises(SystemExit, msg=str(bad)):
                tj.resolve_epochs(full_ns(), False)
        cvj.write_text(json.dumps(good))
        with open(self.npz / "cands_train_shard0of1.npz", "ab") as fh:     # shards regenerated after the CV
            fh.write(b"\0")
        with self.assertRaises(SystemExit):
            tj.resolve_epochs(full_ns(), False)
        with self.assertRaises(SystemExit):
            tj.resolve_epochs(self._ns(epochs=41), True)
        with self.assertRaises(SystemExit):
            tj.resolve_epochs(self._ns(epochs=0), True)

    def test_val_lock(self):
        """Review M1: while val_locked() is held, no val JudgeData and no loader over val can be built."""
        self.write(pairs=2, n_sh=1)
        va = tj.JudgeData("val", npz_dir=self.npz, outcomes_prefix=self.cands)          # unlocked: fine
        with tj.val_locked():
            with self.assertRaises(tj.ValAccessError):
                tj.JudgeData("val", npz_dir=self.npz, outcomes_prefix=self.cands)
            with self.assertRaises(tj.ValAccessError):
                tj.make_loader(va, "mlp", np.arange(len(va)), 4, train=False, pooled=tj.precompute_pooled(va),
                               device=torch.device("cpu"))
            tj.JudgeData("train", npz_dir=self.npz, outcomes_prefix=self.cands)          # train is allowed
        self.assertFalse(tj.val_is_locked())

    def test_stealth_val_access_in_fit_or_cv_raises(self):
        """A val read hidden inside the training loop (no make_loader) is impossible in fit and cv."""
        self.write(pairs=2, n_sh=1)

        def sneaky_step(model, opt):
            tj.JudgeData("val", npz_dir=self.npz, outcomes_prefix=self.cands)
            opt.step()

        for argv in (self.argv("fit", model="mlp", tag="main", seed=42, epochs=1),
                     self.argv("cv", model="mlp", max_epochs=1)):
            with mock.patch.object(tj, "optim_step", sneaky_step):
                with self.assertRaises(tj.ValAccessError):               # not swallowed as a seed failure
                    tj.main(argv)
        self.assertFalse(self.ckpt_path("mlp", "main", 42).exists())
        self.assertEqual(list(self.dir.glob("judge_smoke_*FAILED*")), [])
        self.assertFalse(tj.val_is_locked())

    def test_cli_guards(self):
        self.write(pairs=2, n_sh=1)
        with self.assertRaises(SystemExit):                                 # ablation only for the GNN
            tj.main(self.argv("fit", model="mlp", tag="nounc", seed=42, epochs=1))
        with self.assertRaises(SystemExit):                                 # seeds are 42/123/7 only
            tj.main(self.argv("fit", model="mlp", tag="main", seed=1, epochs=1))
        with self.assertRaises(SystemExit):                                 # CV seed is 42 only
            tj.main(self.argv("cv", model="mlp", seed=7, max_epochs=1))
        with self.assertRaises(SystemExit):                                 # k3 needs the subset json
            tj.main(self.argv("fit", model="gnn", tag="k3", seed=42, epochs=1))
        # smoke data never writes to a non-smoke prefix
        argv = self.argv("subset")
        argv[argv.index("--npz_dir") + 1] = str(self.dir / "jc_smoke_npz")
        argv[argv.index("--out_prefix") + 1] = str(self.dir / "judge_full")
        with self.assertRaises(SystemExit):
            tj.main(argv)
        # a smoke run never writes into the real checkpoint dir
        argv = self.argv("fit", model="mlp", tag="main", seed=42, epochs=1)
        argv[argv.index("--ckpt_dir") + 1] = "checkpoints/judge"
        with self.assertRaises(SystemExit):
            tj.main(argv)
        self.assertEqual(list(self.dir.glob("judge_smoke_*")), [])


# --------------------------------------------------------------------------- runner (review N2 / M3 / M4)
STUB_CONDA = r'''#!/usr/bin/env bash
# stub of `conda run ... python scripts/train_judge.py ...`: logs the call, fakes outputs and exit codes.
# STUB_<model>_<tag>_s<seed>="c1,c2,..." = exit code of the n-th fit attempt (0 = success, S = checkpoint
# written, then crash before scoring).
echo "$*" >> "$STUB_LOG"
mode= model= tag=main seed= prefix= ckpt=
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) mode=$2; shift ;; --model) model=$2; shift ;; --tag) tag=$2; shift ;; --seed) seed=$2; shift ;;
    --out_prefix) prefix=$2; shift ;; --ckpt_dir) ckpt=$2; shift ;;
  esac
  shift
done
name="${model}_${tag}_s${seed}"
case "$mode" in
  subset) echo '{}' > "${prefix}_k3_subset.json" ;;
  cv) echo x > "${prefix}_cv_${model}.csv"; echo '{}' > "${prefix}_cv_${model}.json" ;;
  fit)
    n=$(grep -c -- "--mode fit --model ${model} --tag ${tag} --seed ${seed} " "$STUB_LOG")
    var="STUB_${name}"; seq=${!var:-0}; code=$(echo "$seq" | cut -d, -f"$n"); [ -z "$code" ] && code=0
    if [ "$code" = 0 ] || [ "$code" = S ]; then mkdir -p "$ckpt"; echo x > "$ckpt/judge_${name}.pt"; fi
    if [ "$code" = 0 ]; then echo x > "${prefix}_scores_${name}_val.csv"; fi
    [ "$code" = S ] && exit 1
    exit "$code" ;;
  score) echo x > "${prefix}_scores_${name}_val.csv" ;;
  status) echo "STATUS STUB" ;;
esac
exit 0
'''
GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")


@unittest.skipUnless(GIT_BASH.exists() or shutil.which("bash"), "bash not available")
class TestRunner(unittest.TestCase):
    """scripts/run_judge_train.sh with a stub `conda` first on PATH (no python, no GPU): restart skips,
    the D038 retrain-once rule on exit 3/5, no counting of other exits, scoring after a post-training crash,
    and the status file."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name)
        (self.dir / "bin").mkdir()
        stub = self.dir / "bin" / "conda"
        stub.write_bytes(STUB_CONDA.encode())
        os.chmod(stub, 0o755)
        self.log = self.dir / "calls.log"
        self.log.write_text("")
        self.prefix = (self.dir / "jt").as_posix()

    def tearDown(self):
        self._td.cleanup()

    def run_sh(self, stages, **stub):
        env = dict(os.environ, PATH=str(self.dir / "bin") + os.pathsep + os.environ.get("PATH", ""),
                   STUB_LOG=self.log.as_posix(), JT_DEVICE="cpu", JT_STAGES=stages, JT_PREFIX=self.prefix,
                   JT_CKPT_DIR=(self.dir / "ckpt").as_posix(), JT_LOG_DIR=(self.dir / "logs").as_posix(), **stub)
        bash = str(GIT_BASH) if GIT_BASH.exists() else shutil.which("bash")
        r = subprocess.run([bash, "scripts/run_judge_train.sh"], cwd=ROOT, env=env, capture_output=True, text=True,
                           timeout=300)
        return r.returncode, r.stdout + r.stderr

    def fit_calls(self, name):
        m, t, s = name.split("_")
        return self.log.read_text().count(f"--mode fit --model {m} --tag {t} --seed {s[1:]} ")

    def failures(self, name):
        f = self.dir / "logs" / f"judge_train_fit_{name}.failures"
        return len(f.read_text().splitlines()) if f.exists() else 0

    def test_runner_failure_accounting_and_restart(self):
        rc, out = self.run_sh("gnn", STUB_gnn_main_s42="3,0", STUB_gnn_main_s123="5,5", STUB_gnn_main_s7="S")
        self.assertEqual(rc, 0, out)
        self.assertEqual((self.fit_calls("gnn_main_s42"), self.failures("gnn_main_s42")), (2, 1))   # retrained once
        self.assertEqual((self.fit_calls("gnn_main_s123"), self.failures("gnn_main_s123")), (2, 2))
        self.assertIn("gnn_main_s123: SEED NOT TRAINED", out)
        self.assertEqual((self.fit_calls("gnn_main_s7"), self.failures("gnn_main_s7")), (1, 0))    # trained ...
        self.assertIn("--mode score --model gnn --tag main --seed 7", self.log.read_text())        # ... then scored
        for n in ("gnn_main_s42", "gnn_main_s7"):
            self.assertTrue(Path(f"{self.prefix}_scores_{n}_val.csv").exists())
        self.assertFalse(Path(f"{self.prefix}_scores_gnn_main_s123_val.csv").exists())
        self.assertIn("STATUS STUB", (self.dir / "logs" / "judge_train_status.txt").read_text())
        # restart: done seeds skipped, the twice-failed seed stays NOT TRAINED, nothing is re-run
        before = self.log.read_text().count("--mode fit")
        rc, out = self.run_sh("gnn")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.log.read_text().count("--mode fit"), before)
        self.assertIn("gnn_main_s123: SEED NOT TRAINED", out)
        self.assertEqual(len(list((self.dir / "logs").glob("judge_train_status*.txt"))), 4)     # rotated, kept

    def test_runner_other_exit_not_counted(self):
        """An exit other than 3/5 without a checkpoint (refusal, bad data, killed child) stops the runner and
        is never counted as a seed failure."""
        rc, out = self.run_sh("mlp", STUB_mlp_main_s42="1")
        self.assertNotEqual(rc, 0)
        self.assertIn("NOT counted", out)
        self.assertEqual(self.failures("mlp_main_s42"), 0)
        self.assertEqual(self.fit_calls("mlp_main_s42"), 1)
        self.assertEqual(self.fit_calls("mlp_main_s123"), 0)                      # stopped, no next seed


if __name__ == "__main__":
    unittest.main()
