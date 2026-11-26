"""
Final-test guard (final-pipeline plan, Task 3): every script that could touch the test split
refuses unless --final_test is given. Nothing here reads real data (tempfile dirs only).

Run from project root:
    python -m unittest tests.test_final_test_guard -v
"""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.cnn_maps import ckpt_for_location

ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}


def _run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args],
                          cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=300)


class TestCkptGuard(unittest.TestCase):
    def test_ckpt_test_raises(self):
        with self.assertRaises(ValueError):
            ckpt_for_location("X", "test", cnn_set="recipe2")

    def test_ckpt_test_allowed(self):
        self.assertEqual(ckpt_for_location("X", "test", cnn_set="recipe2", allow_test=True),
                         "checkpoints/cnn_recipe2_s42_best.pt")

    def test_allow_test_does_not_open_other_splits(self):
        with self.assertRaises(ValueError):
            ckpt_for_location("X", "bogus", allow_test=True)


class TestCorridorGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefix = str(Path(self.tmp.name) / "smoke_guard")

    def test_corridor_test_needs_flag(self):
        for mode in ("plan", "timing", "aggregate"):
            r = _run("corridor_p0.py", "--mode", mode, "--set", "test", "--graph_dir", "x",
                     "--max_tiles", "0", "--out_prefix", self.prefix)
            self.assertEqual(r.returncode, 2, (mode, r.stderr))
            self.assertIn("--final_test", r.stderr)

    def test_corridor_test_final_needs_graph_dir(self):
        r = _run("corridor_p0.py", "--mode", "plan", "--set", "test", "--final_test",
                 "--max_tiles", "0", "--out_prefix", self.prefix)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("--graph_dir", r.stderr)

    def test_sets_test_entry(self):
        import scripts.corridor_p0 as c
        self.assertEqual(c.SETS["test"], dict(
            split="test", manifest="data/processed/tile_manifest_physical_v3_test.csv",
            pairs="results/pairs/pairs_test.csv", graph_dir=None))
        # E015 oracle check is val-only
        self.assertEqual(c.resolve_cfg("val")["split"], "val")
        self.assertNotEqual(c.resolve_cfg("test", "g")["split"], "val")

    def test_tile_ckpt_threads_allow_test(self):
        import scripts.corridor_p0 as c
        cfg = c.resolve_cfg("test", "g")
        rec = {"alias": "X"}
        with self.assertRaises(ValueError):
            c.tile_ckpt(rec, cfg, "recipe2")
        self.assertEqual(c.tile_ckpt(rec, cfg, "recipe2", allow_test=True),
                         "checkpoints/cnn_recipe2_s42_best.pt")


def _write_manifest(path, splits):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "alias", "row", "col"])
        w.writeheader()
        for i, s in enumerate(splits):
            w.writerow({"split": s, "alias": "A", "row": i, "col": 0})


class TestPrecomputeGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_precompute_test_needs_flag(self):
        m = self.dir / "m.csv"
        _write_manifest(m, ["test"])
        r = _run("precompute_graphs.py", "--cnn_ckpt", "c", "--split", "test", "--manifest", str(m),
                 "--out_dir", str(self.dir / "out"))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse((self.dir / "out").exists())

    def test_precompute_all_with_test_rows_refused(self):
        m = self.dir / "m.csv"
        _write_manifest(m, ["train", "test"])
        r = _run("precompute_graphs.py", "--cnn_ckpt", "c", "--split", "all", "--manifest", str(m),
                 "--out_dir", str(self.dir / "out"))
        self.assertEqual(r.returncode, 2, r.stderr)

    def test_precompute_all_without_test_rows_passes_guard(self):
        from scripts.precompute_graphs import _guard_final_test
        m = self.dir / "m.csv"
        _write_manifest(m, ["train", "val"])
        _guard_final_test("all", str(m), False)            # no exit
        _guard_final_test("val", str(m), False)
        with self.assertRaises(SystemExit):
            _guard_final_test("test", str(m), False)
        _guard_final_test("test", str(m), True)            # allowed with the flag


class TestBennuGuard(unittest.TestCase):
    def test_bennu_test_needs_flag(self):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "m.csv"
            _write_manifest(m, ["test"])
            r = _run("bennu_threshold_metrics.py", "--manifest", str(m), "--ckpt", "nope.pt",
                     "--out_prefix", str(Path(d) / "out"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not val-only", r.stderr)
            self.assertIn("--final_test", r.stderr)


if __name__ == "__main__":
    unittest.main()
