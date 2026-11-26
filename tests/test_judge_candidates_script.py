"""
scripts/judge_candidates.py (corridor-judge plan Task 4, D038): CLI guards, the pure per-tile core, the
check gate and the tile-level resume (chunks, run identity, merge).

No CNN is loaded and no tile is read: the guards exit before any loading, and every planning test injects a
ShardJob whose tile function plans synthetic 48 x 48 tiles (grid partition, synthetic CNN maps).

Run from project root:
    conda run -n research python -m unittest tests.test_judge_candidates_script -v
"""

import argparse
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.judge_candidates import (EXIT_IDENTITY, EXIT_STOPPED, NPZ_KEYS, OUT_METRICS, VKEYS, NpzBuilder,
                                      ShardJob, compare_ref, merge_csv_tmp, merge_npz, parts_dir, plan_tile,
                                      run_plan, shard_paths, shard_state, write_csv_tmp)
from src.evaluation.cnn_maps import FULL_CKPT
from src.planning.corridor import grid_partition
from src.planning.judge_features import CAND_FEATURES, FORBIDDEN, NODE_FEATURES

PARAMS = {"risk_exp_scale": 3.0, "risk_weight": 0.6, "dist_weight": 0.25}


def _args(prefix, **kw):
    a = dict(mode="plan", set="val", num_shards=5, shard_index=0, pairs_per_tile=None, max_tiles=None,
             one_per_location=False, device="cuda", threads=0, npz_dir=None, chunk_tiles=50,
             stop_after_chunks=None, out_prefix=str(prefix))
    a.update(kw)
    return argparse.Namespace(**a)


def _tile(seed=0, H=48, W=48, n=16, stem="t", n_pairs=3):
    rng = np.random.default_rng(seed)
    pm = grid_partition((H, W), n).astype(np.int64)
    n = int(pm.max()) + 1
    p = np.clip(rng.random((H, W)), 0, 1).astype(np.float32)
    maps = {"p_full": p, "p_mc": np.clip(p + 0.01, 0, 1).astype(np.float32),
            "s_mc": (0.05 * rng.random((H, W))).astype(np.float32)}
    x = rng.random((n, 11)).astype(np.float32)
    hazard = (rng.random((H, W)) > 0.8).astype(np.uint8)
    valid = np.ones((H, W), bool)
    risk = np.where(hazard > 0, 1.0, 0.3 * rng.random((H, W))).astype(np.float32)
    from src.evaluation.path_scoring import pixel_cost_grid
    T = {"pm": pm, "n": n, "hazard": hazard, "valid": valid, "risk": risk,
         "cost_true": pixel_cost_grid(risk, valid, PARAMS), "px_m": 1.0}
    prs = [{"pair_id": f"{stem}#{k:02d}", "stem": stem, "alias": "Loc_0", "start_r": str(r0), "start_c": str(c0),
            "goal_r": str(r1), "goal_c": str(c1), "dist_px": f"{np.hypot(r1 - r0, c1 - c0):.3f}"}
           for k, (r0, c0, r1, c1) in enumerate([(2, 3, 45, 44), (40, 5, 6, 40), (10, 10, 12, 30)][:n_pairs])]
    return T, maps, x, prs


def _tiles(n_tiles=5):
    """Synthetic tiles of different sizes (9/16/25 regions, 1-3 pairs) keyed by stem."""
    return {f"s{i}": _tile(seed=i, n=(9, 16, 25)[i % 3], stem=f"s{i}", n_pairs=1 + (i * 2) % 3)
            for i in range(n_tiles)}


TILES = None


def _fake_job(fail_on=None, calls=None, extra=None):
    """ShardJob over the synthetic tiles; tile_fn records calls and can raise (an injected crash)."""
    global TILES
    if TILES is None:
        TILES = _tiles()

    def tile_fn(stem):
        if calls is not None:
            calls.append(stem)
        if stem == fail_on:
            raise RuntimeError(f"injected crash on {stem}")
        T, maps, x, prs = TILES[stem]
        out = plan_tile(T, maps, x, prs, PARAMS)
        return out, {"stem": stem, "alias": "Loc_0", "n_nodes": T["n"], "node_mean_diff": 0.0, "seconds": 1.0,
                     "n_pairs": len(prs), "n_edges": len(out["edges"]), "cnn_s": 0.1, "plans_s": 0.2,
                     "pairs_s": 0.5, "ckpt": FULL_CKPT}

    stems = sorted(TILES)
    return ShardJob(stems, {s: "Loc_0" for s in stems}, {s: [p["pair_id"] for p in TILES[s][3]] for s in stems},
                    {"Loc_0": FULL_CKPT}, tile_fn, extra if extra is not None else {"code": "v1"},
                    lambda: {"device": "cpu"})


def _read_shard(args):
    o = shard_paths(args)
    with np.load(o["npz"]) as z:
        arrs = {k: z[k] for k in z.files}
        keys = list(z.files)
    return o["outcomes"].read_bytes(), o["per_tile"].read_bytes(), arrs, keys


def _assert_same_npz(tc, a, b):
    tc.assertEqual(list(a), list(b))
    for k in a:
        tc.assertEqual(a[k].dtype, b[k].dtype, k)
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


class TestGuards(unittest.TestCase):
    def test_set_test_rejected(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "judge_candidates.py"), "--mode", "plan",
                            "--set", "test", "--out_prefix", "x_smoke"], cwd=str(ROOT), capture_output=True)
        self.assertNotEqual(r.returncode, 0)

    def test_refuses_overwrite_without_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            prefix = Path(d) / "judge_cands"
            args = _args(prefix, npz_dir=str(Path(d) / "npz"))
            paths = shard_paths(args)
            paths["outcomes"].write_text("pair_id\n")
            with self.assertRaises(SystemExit):
                run_plan(args)

    def test_refuses_overwrite_npz(self):
        with tempfile.TemporaryDirectory() as d:
            args = _args(Path(d) / "judge_cands", npz_dir=d)
            shard_paths(args)["npz"].write_bytes(b"")
            with self.assertRaises(SystemExit):
                run_plan(args)

    def test_max_tiles_needs_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                run_plan(_args(Path(d) / "judge_cands", max_tiles=2, npz_dir=d))
            with self.assertRaises(SystemExit):
                run_plan(_args(Path(d) / "judge_cands", one_per_location=True, npz_dir=d))

    def test_set_test_rejected_in_run_plan(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                run_plan(_args(Path(d) / "judge_cands_smoke", set="test", npz_dir=d))

    def test_smoke_npz_not_in_results_judge(self):
        args = _args(ROOT / "scratch_x" / "judge_cands_smoke")
        self.assertNotIn("results", shard_paths(args)["npz"].parts)
        args = _args(ROOT / "results" / "tables" / "judge_cands")
        self.assertEqual(shard_paths(args)["npz"], ROOT / "results" / "judge" / "cands_val_shard0of5.npz")


class TestPlanTile(unittest.TestCase):
    def test_shapes_and_columns(self):
        T, maps, x, prs = _tile()
        out = plan_tile(T, maps, x, prs, PARAMS)
        n, P, K = T["n"], len(prs), len(VKEYS)
        self.assertEqual(out["node_x"].shape, (n, len(NODE_FEATURES)))
        self.assertEqual(out["cand_x"].shape, (P, K, len(CAND_FEATURES)))
        self.assertEqual(len(out["cand_nodes"]), P * K)
        self.assertEqual(out["centroids"].shape, (n, 2))
        self.assertTrue((out["edges"][:, 0] < out["edges"][:, 1]).all())
        for r in out["rows"]:
            for k in VKEYS:
                for m in OUT_METRICS:
                    self.assertIn(f"{k}|{m}", r)
        for i, p in enumerate(prs):
            s = (int(p["start_r"]), int(p["start_c"]))
            self.assertEqual(out["start_node"][i], T["pm"][s])
        found_col = CAND_FEATURES.index("found")
        for i, r in enumerate(out["rows"]):
            for j, k in enumerate(VKEYS):
                self.assertEqual(out["cand_x"][i, j, found_col], r[f"{k}|found"])
                if r[f"{k}|found"] == 0:
                    self.assertEqual(r[f"{k}|success"], 0.0)

    def test_label_free_arrays_invariant_to_truth(self):
        T, maps, x, prs = _tile()
        a = plan_tile(T, maps, x, prs, PARAMS)
        T2 = dict(T)
        T2["hazard"] = 1 - T["hazard"]
        T2["valid"] = np.zeros_like(T["valid"])
        T2["risk"] = np.ones_like(T["risk"])
        T2["cost_true"] = np.full_like(T["cost_true"], 7.0)
        b = plan_tile(T2, maps, x, prs, PARAMS)
        for key in ("node_x", "cand_x", "edges", "centroids", "start_node", "goal_node"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        for u, v in zip(a["cand_nodes"], b["cand_nodes"]):
            np.testing.assert_array_equal(u, v)
        self.assertNotEqual([r[f"{VKEYS[0]}|cost_true"] for r in a["rows"]],
                            [r[f"{VKEYS[0]}|cost_true"] for r in b["rows"]])

    def test_npz_builder_csr(self):
        T, maps, x, prs = _tile()
        out = plan_tile(T, maps, x, prs, PARAMS)
        nb = NpzBuilder()
        nb.add("s0", "Loc_0", out)
        nb.add("s1", "Loc_0", out)
        z = nb.arrays()
        self.assertEqual(z["node_off"].tolist(), [0, T["n"], 2 * T["n"]])
        self.assertEqual(z["tile_idx"].tolist(), [0] * len(prs) + [1] * len(prs))
        self.assertEqual(len(z["cand_off"]), 2 * len(prs) * len(VKEYS) + 1)
        j = len(prs) * len(VKEYS) + 4                     # tile 1, candidate 4
        np.testing.assert_array_equal(z["cand_nodes"][z["cand_off"][j]:z["cand_off"][j + 1]],
                                      out["cand_nodes"][4])
        self.assertEqual(list(z["variant_keys"]), list(VKEYS))
        self.assertEqual(z["start_goal"].shape, (2 * len(prs), 4))
        for k in z:
            self.assertNotIn(k, FORBIDDEN)
            self.assertNotIn("success", k)
            self.assertNotIn("cost_true", k)


class TestFixRound1(unittest.TestCase):
    def test_smoke_only_in_prefix_name(self):                       # review L1
        from scripts.judge_candidates import _smoke
        self.assertFalse(_smoke(_args(ROOT / "smoke_dir" / "judge_cands")))
        self.assertTrue(_smoke(_args(ROOT / "x" / "judge_cands_smoke")))

    def test_full_pairs_rule(self):                                 # review M2
        from scripts.judge_candidates import full_pairs_ok
        self.assertTrue(full_pairs_ok("val", 10))
        self.assertFalse(full_pairs_ok("val", 5))
        self.assertTrue(full_pairs_ok("train", 5))
        self.assertTrue(full_pairs_ok("train", 3))
        self.assertFalse(full_pairs_ok("train", 4))
        self.assertFalse(full_pairs_ok("test", 10))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                run_plan(_args(Path(d) / "judge_cands", pairs_per_tile=7, npz_dir=d))
            with self.assertRaises(SystemExit):
                run_plan(_args(Path(d) / "judge_cands", set="train", pairs_per_tile=10, npz_dir=d))

    def _synthetic_shard(self, d, ref_success_flip=False):
        """One smoke val shard planned by run_plan (fake job, 3 chunks) + a matching (or flipped) reference."""
        import csv
        args = _args(Path(d) / "judge_cands_smoke", num_shards=1, chunk_tiles=2, pairs_per_tile=3)
        run_plan(args, job=_fake_job())
        args.mode = "check"
        with open(shard_paths(args)["outcomes"], newline="") as fh:
            rows = list(csv.DictReader(fh))
        with open(Path(d) / "ref_shard0of5_per_pair.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pair_id"] + [f"{k}|{m}" for k in VKEYS for m in ("found", "success")])
            for i, r in enumerate(rows):
                vals = []
                for k in VKEYS:
                    s = float(r[f"{k}|success"])
                    if ref_success_flip and i == 0 and k == VKEYS[0]:
                        s = 1.0 - s
                    vals += [r[f"{k}|found"], s]
                w.writerow([r["pair_id"]] + vals)
        return args

    def _run_check_with_ref(self, d, args):
        import scripts.judge_candidates as jc
        old = jc.E027_PREFIX
        jc.E027_PREFIX = str(Path(d) / "ref")
        try:
            jc.run_check(args)
        finally:
            jc.E027_PREFIX = old

    def test_check_json_only_on_pass(self):                         # review M1
        with tempfile.TemporaryDirectory() as d:
            args = self._synthetic_shard(d)
            self._run_check_with_ref(d, args)
            self.assertTrue((Path(d) / "judge_cands_smoke_val_check.json").exists())
        with tempfile.TemporaryDirectory() as d:
            args = self._synthetic_shard(d, ref_success_flip=True)
            with self.assertRaises(SystemExit):
                self._run_check_with_ref(d, args)
            self.assertFalse((Path(d) / "judge_cands_smoke_val_check.json").exists())
            self.assertEqual(len(list(Path(d).glob("judge_cands_smoke_val_check_FAILED_*.json"))), 1)


class TestResume(unittest.TestCase):
    """Tile-level resume: chunks of 2 tiles over 5 synthetic tiles -> chunks [s0 s1] [s2 s3] [s4]."""

    def _run(self, d, name, **kw):
        args = _args(Path(d) / name, num_shards=1, chunk_tiles=2, pairs_per_tile=3, **kw)
        return args

    def _reference(self, d):
        args = self._run(d, "ref_smoke")
        run_plan(args, job=_fake_job())
        return _read_shard(args)

    def test_a_interrupted_then_resumed_equals_uninterrupted(self):
        with tempfile.TemporaryDirectory() as d:
            ref = self._reference(d)
            args = self._run(d, "int_smoke")
            with self.assertRaises(RuntimeError):                       # crash inside chunk 1 (on s3)
                run_plan(args, job=_fake_job(fail_on="s3"))
            self.assertEqual(shard_state(args), "resume")
            calls = []
            run_plan(args, job=_fake_job(calls=calls))
            self.assertEqual(calls, ["s2", "s3", "s4"])                 # chunk 0 was not redone
            got = _read_shard(args)
            self.assertEqual(got[0], ref[0])                            # outcomes CSV bytes
            self.assertEqual(got[1], ref[1])                            # per_tile CSV bytes
            _assert_same_npz(self, got[2], ref[2])
            self.assertEqual(got[3], list(NPZ_KEYS))
            self.assertFalse(parts_dir(shard_paths(args)).exists())     # parts removed after verification
            self.assertEqual(shard_state(args), "done")
            # and both equal a single-pass build of all tiles (no chunking at all)
            job, nb, rows, tiles = _fake_job(), NpzBuilder(), [], []
            for s in job.stems:
                out, row = job.tile_fn(s)
                nb.add(s, "Loc_0", out)
                rows += out["rows"]
                tiles.append(row)
            _assert_same_npz(self, got[2], nb.arrays())
            self.assertEqual(got[0], write_csv_tmp(Path(d) / "mono_outcomes.csv", rows).read_bytes())
            self.assertEqual(got[1], write_csv_tmp(Path(d) / "mono_per_tile.csv", tiles).read_bytes())

    def test_b_identity_mismatch_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            args = self._run(d, "id_smoke", stop_after_chunks=1)
            with self.assertRaises(SystemExit) as cm:
                run_plan(args, job=_fake_job())
            self.assertEqual(cm.exception.code, EXIT_STOPPED)
            parts = parts_dir(shard_paths(args))
            before = sorted(f.name for f in parts.iterdir())
            for kw, extra in (({"chunk_tiles": 3}, None), ({}, {"code": "v2"}), ({"pairs_per_tile": 2}, None),
                              ({"device": "cpu"}, None)):
                a = _args(Path(d) / "id_smoke", num_shards=1, **{"chunk_tiles": 2, "pairs_per_tile": 3, **kw})
                with self.assertRaises(SystemExit) as cm:
                    run_plan(a, job=_fake_job(extra=extra))
                self.assertEqual(cm.exception.code, EXIT_IDENTITY, kw or extra)
            self.assertEqual(sorted(f.name for f in parts.iterdir()), before)   # nothing touched
            with self.assertRaises(SystemExit) as cm:                   # a different tile list also refuses
                job = _fake_job()
                job.stems = job.stems[:4]
                run_plan(self._run(d, "id_smoke"), job=job)
            self.assertEqual(cm.exception.code, EXIT_IDENTITY)

    def test_c_leftover_temp_cleaned_and_chunk_redone(self):
        with tempfile.TemporaryDirectory() as d:
            ref = self._reference(d)
            args = self._run(d, "tmp_smoke")
            with self.assertRaises(RuntimeError):
                run_plan(args, job=_fake_job(fail_on="s3"))
            parts = parts_dir(shard_paths(args))
            (parts / "c00001_outcomes.csv.tmp").write_text("garbage")    # killed during a rename
            (parts / "c00001_per_tile.csv").write_text("half")          # chunk 1 file without done marker
            calls = []
            args.stop_after_chunks = 1
            with self.assertRaises(SystemExit) as cm:
                run_plan(args, job=_fake_job(calls=calls))
            self.assertEqual(cm.exception.code, EXIT_STOPPED)
            self.assertEqual(calls, ["s2", "s3"])
            self.assertEqual(list(parts.glob("*.tmp")), [])
            self.assertTrue((parts / "c00001_done.json").exists())
            self.assertNotEqual((parts / "c00001_per_tile.csv").read_text(), "half")
            args.stop_after_chunks = None
            run_plan(args, job=_fake_job())
            got = _read_shard(args)
            self.assertEqual(got[:2], ref[:2])
            _assert_same_npz(self, got[2], ref[2])

    def test_d_merge_rebases_offsets_across_uneven_chunks(self):
        job = _fake_job()
        outs = {s: job.tile_fn(s) for s in job.stems}
        with tempfile.TemporaryDirectory() as d:
            chunks, oc_files = [], []
            for j, cs in enumerate((["s0"], ["s1", "s2", "s3"], ["s4"])):         # 1, 3 and 1 tiles
                nb, rows = NpzBuilder(), []
                for s in cs:
                    nb.add(s, "Loc_0", outs[s][0])
                    rows += outs[s][0]["rows"]
                chunks.append(nb.arrays())
                oc_files.append(write_csv_tmp(Path(d) / f"c{j}.csv", rows))
            whole, rows = NpzBuilder(), []
            for s in job.stems:
                whole.add(s, "Loc_0", outs[s][0])
                rows += outs[s][0]["rows"]
            ref = whole.arrays()
            got = merge_npz(chunks)
            _assert_same_npz(self, got, ref)
            # explicit rebasing: chunk 2 starts after the nodes / candidates / tiles of chunks 0 and 1
            n01 = len(chunks[0]["node_x"]) + len(chunks[1]["node_x"])
            self.assertEqual(int(got["node_off"][4]), n01)
            c01 = len(chunks[0]["cand_nodes"]) + len(chunks[1]["cand_nodes"])
            p01 = len(chunks[0]["pair_id"]) + len(chunks[1]["pair_id"])
            self.assertEqual(int(got["cand_off"][p01 * len(VKEYS)]), c01)
            self.assertTrue((got["tile_idx"][p01:] == 4).all())
            merged = merge_csv_tmp(Path(d) / "m.csv", oc_files).read_bytes()
            self.assertEqual(merged, write_csv_tmp(Path(d) / "all.csv", rows).read_bytes())

    def test_e_state_drives_runner(self):
        with tempfile.TemporaryDirectory() as d:
            args = self._run(d, "st_smoke", stop_after_chunks=1)
            self.assertEqual(shard_state(args), "fresh")
            with self.assertRaises(SystemExit):
                run_plan(args, job=_fake_job())
            self.assertEqual(shard_state(args), "resume")               # parts, no final file -> resume
            args.stop_after_chunks = None
            run_plan(args, job=_fake_job())
            self.assertEqual(shard_state(args), "done")
            with self.assertRaises(SystemExit):                         # a done shard refuses to rerun
                run_plan(args, job=_fake_job())
            parts_dir(shard_paths(args)).mkdir()
            self.assertEqual(shard_state(args), "done_parts_left")
            args2 = self._run(d, "st2_smoke")
            shard_paths(args2)["meta"].write_text("{}")
            self.assertEqual(shard_state(args2), "partial")
            with self.assertRaises(SystemExit):
                run_plan(args2, job=_fake_job())
        with tempfile.TemporaryDirectory() as d:                    # stop_after_chunks needs a smoke prefix
            with self.assertRaises(SystemExit):
                run_plan(_args(Path(d) / "judge_cands", stop_after_chunks=1, npz_dir=d), job=_fake_job())
        sh = (ROOT / "scripts" / "run_judge_candidates.sh").read_text()
        self.assertIn("--mode state", sh)
        for st in ("fresh", "resume", "done", "done_parts_left", "partial"):  # every state has a branch
            self.assertRegex(sh, rf"(^|[\s|(]){st}[|)]", st)


GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")
FAKE_CONDA = r'''#!/usr/bin/env bash
# fake conda for the runner test: logs the call; --mode state prints $FAKE_DIR/state_<set>_<i>;
# --mode plan exits $FAKE_PLAN_RC (default 0) and on success marks the shard done; check / -c exit 0
echo "$*" >> "$FAKE_DIR/calls.log"
mode=""; set_=""; idx=""; prev=""
for a in "$@"; do
  case "$prev" in --mode) mode=$a ;; --set) set_=$a ;; --shard_index) idx=$a ;; esac
  prev=$a
done
case "$mode" in
  state) cat "$FAKE_DIR/state_${set_}_${idx}" ;;
  plan) rc=${FAKE_PLAN_RC:-0}; if [ "$rc" = 0 ]; then echo done > "$FAKE_DIR/state_${set_}_${idx}"; fi; exit "$rc" ;;
esac
exit 0
'''


@unittest.skipUnless(GIT_BASH.exists(), "Git bash not installed")
class TestRunner(unittest.TestCase):
    """scripts/run_judge_candidates.sh driven by a fake conda (no Python planning, no CNN, no results/ writes)."""

    def _run(self, states, plan_rc=0):
        import os
        import shutil
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / "conda").write_text(FAKE_CONDA, newline="\n")
        for (s, i), st in states.items():
            (d / f"state_{s}_{i}").write_text(st + "\n", newline="\n")
        env = dict(os.environ, FAKE_DIR=d.as_posix(), FAKE_PLAN_RC=str(plan_rc), JC_SHARDS="2", JC_SETS="val",
                   JC_PREFIX=(d / "jc_smoke").as_posix(), JC_NPZ_DIR=(d / "npz").as_posix(),
                   JC_LOG_DIR=(d / "logs").as_posix(), PATH=str(d) + os.pathsep + os.environ["PATH"])
        r = subprocess.run([str(GIT_BASH), "scripts/run_judge_candidates.sh"], cwd=str(ROOT), env=env,
                           capture_output=True, text=True, timeout=120)
        calls = (d / "calls.log").read_text().splitlines() if (d / "calls.log").exists() else []
        plans = [c for c in calls if "--mode plan" in c]
        return r, plans, [c for c in calls if "--mode check" in c]

    def test_resume_shard_is_restarted_and_done_shard_skipped(self):
        r, plans, checks = self._run({("val", 0): "resume", ("val", 1): "done"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(plans), 1)
        self.assertIn("--shard_index 0", plans[0])
        self.assertIn("--chunk_tiles 50", plans[0])
        self.assertIn("resum", r.stdout)
        self.assertEqual(len(checks), 1)

    def test_identity_mismatch_stops_before_check(self):
        r, plans, checks = self._run({("val", 0): "resume", ("val", 1): "fresh"}, plan_rc=4)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(len(plans), 2)
        self.assertIn("IDENTITY MISMATCH", r.stdout)
        self.assertEqual(checks, [])

    def test_partial_shard_stops_before_launching_anything(self):
        r, plans, checks = self._run({("val", 0): "fresh", ("val", 1): "partial"})
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(plans, [])
        self.assertEqual(checks, [])


class TestCompareRef(unittest.TestCase):
    def test_nan_success_counts_as_zero_and_mismatch(self):
        ours = [{"pair_id": "a", "base|1|k1|found": 0.0, "base|1|k1|success": 0.0},
                {"pair_id": "b", "base|1|k1|found": 1.0, "base|1|k1|success": 1.0}]
        ref = {"a": {"base|1|k1|found": "0.0", "base|1|k1|success": ""},
               "b": {"base|1|k1|found": "1.0", "base|1|k1|success": "0.0"}}
        r = compare_ref(ours, ref, "base|1|k1", "base|1|k1", compare_found=True)
        self.assertEqual(r["n_compared"], 2)
        self.assertEqual(r["success_mismatch"], 1)
        self.assertEqual(r["found_mismatch"], 0)
        self.assertEqual(r["agree_frac"], 0.5)


if __name__ == "__main__":
    unittest.main()
