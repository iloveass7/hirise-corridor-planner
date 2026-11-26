"""
make_pairs.py test-split guard and graph coverage check; precompute_graphs refuses a missing CNN
checkpoint in --final_test mode (final-pipeline plan, before Task 6).

Synthetic tiles and graphs in a temp dir; nothing under data/ or results/ is touched.

Run from project root (CPU):
    CUDA_VISIBLE_DEVICES=-1 python -m unittest tests.test_make_pairs -v
"""

import csv
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
S = 128                                              # tile size of the synthetic tiles


def _run(script, args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT, env=ENV,
                          capture_output=True, text=True, timeout=300)


def _tile(d: Path, stem: str):
    """Valid, hazard-free tile with a 2x2 superpixel partition; returns the manifest row."""
    risk, valid, hazard = (np.zeros((S, S), np.float32), np.ones((S, S), np.float32), np.zeros((S, S), np.uint8))
    paths = {}
    for name, arr in (("risk", risk), ("valid", valid), ("hazard", hazard)):
        paths[name] = d / f"{stem}_{name}.npy"
        np.save(paths[name], arr)
    return paths


class TestMakePairs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _setup(self, split, stems, graph_stems):
        man = self.d / f"manifest_{split}.csv"
        with open(man, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["split", "alias", "row", "col", "risk_npy", "valid_npy",
                                               "hazard_npy", "hazard_rule"])
            w.writeheader()
            for stem in stems:
                alias, r, c = stem.rsplit("_", 2)
                p = _tile(self.d, stem)
                w.writerow(dict(split=split, alias=alias, row=r[1:], col=c[1:], risk_npy=p["risk"],
                                valid_npy=p["valid"], hazard_npy=p["hazard"], hazard_rule="physical_v3"))
        gdir = self.d / "graphs" / split
        gdir.mkdir(parents=True)
        pm = np.zeros((S, S), np.int16)
        pm[:, S // 2:] = 1
        pm[S // 2:, :] += 2
        for stem in graph_stems:
            torch.save(types.SimpleNamespace(pixel_membership=torch.from_numpy(pm)), gdir / f"{stem}.pt")
        return man

    def _pairs(self, split, man, extra=()):
        out = self.d / f"pairs_{split}.csv"
        r = _run("make_pairs.py", ["--split", split, "--manifest", str(man), "--graph_dir", str(self.d / "graphs"),
                                   "--out", str(out), "--n_per_tile", "5", "--min_dist", "40", *extra])
        return r, out

    def test_test_split_needs_final_test(self):
        man = self._setup("test", ["Site A_000001_r0_c0"], ["Site A_000001_r0_c0"])
        r, out = self._pairs("test", man)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("--final_test", r.stderr)
        self.assertFalse(out.exists())

    def test_test_split_with_final_test_writes_pairs(self):
        stems = ["Site A_000001_r0_c0", "Site B_000002_r512_c0"]
        man = self._setup("test", stems, stems)
        r, out = self._pairs("test", man, ["--final_test"])
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out) as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual({row["stem"] for row in rows}, set(stems))
        self.assertEqual(len(rows), 10)

    def test_missing_graph_exits(self):
        stems = ["Site A_000001_r0_c0", "Site B_000002_r512_c0"]
        man = self._setup("val", stems, stems[:1])
        r, out = self._pairs("val", man)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("1 tiles without a graph", r.stderr)
        self.assertIn("Site B_000002_r512_c0", r.stderr)
        self.assertFalse(out.exists())

    def test_graph_not_in_manifest_exits(self):
        man = self._setup("val", ["Site A_000001_r0_c0"], ["Site A_000001_r0_c0", "Site Z_000009_r0_c0"])
        r, out = self._pairs("val", man)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("1 graphs not in the manifest", r.stderr)
        self.assertFalse(out.exists())

    def test_rows_of_other_splits_are_ignored(self):
        man = self._setup("val", ["Site A_000001_r0_c0"], ["Site A_000001_r0_c0"])
        with open(man, "a", newline="") as fh:                # a train row with no graph: not part of val
            fh.write("train,Site T_000003,0,0,x,x,x,physical_v3\n")
        r, out = self._pairs("val", man)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(out.exists())


class TestPrecomputeMissingCkpt(unittest.TestCase):
    def test_final_test_refuses_missing_ckpt(self):
        with tempfile.TemporaryDirectory() as t:
            man = Path(t) / "m.csv"
            man.write_text("split,alias,row,col,image_npy,risk_npy,hazard_npy,valid_npy\n"
                           "test,Site A_000001,0,0,x,x,x,x\n")
            r = _run("precompute_graphs.py", ["--cnn_ckpt", str(Path(t) / "nope.pt"), "--split", "test",
                                              "--manifest", str(man), "--out_dir", str(Path(t) / "g"),
                                              "--final_test"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("never builds graphs from untrained weights", r.stderr)


if __name__ == "__main__":
    unittest.main()
