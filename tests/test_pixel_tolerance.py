"""
D052: pixel-count tolerance rules, the script guards and the launcher (DRY_RUN only). No real data.

Run from project root:
    conda run -n research python -m unittest tests.test_pixel_tolerance -v
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import pixel_tolerance as pt  # noqa: E402

BASH = next((p for p in (r"C:\Program Files\Git\bin\bash.exe",) if Path(p).exists()), "bash")


class TestRules(unittest.TestCase):
    def test_settings_are_fixed(self):
        self.assertEqual((pt.PIXEL_LIMITS, pt.SHARE_LIMITS), ((10, 20, 30), (0.10, 0.20, 0.50)))
        self.assertEqual(pt.limit_names(), ["strict", "le_10px", "le_20px", "le_30px", "le_10pct", "le_20pct", "le_50pct"])

    def test_within(self):
        h = np.array([0, 10, 11, 30, 31, 40, 200])
        n = np.array([300, 300, 300, 300, 300, 400, 400])
        w = pt.within(h, n)
        self.assertEqual(w["strict"].tolist(), [True, False, False, False, False, False, False])
        self.assertEqual(w["le_10px"].tolist(), [True, True, False, False, False, False, False])
        self.assertEqual(w["le_30px"].tolist(), [True, True, True, True, False, False, False])
        self.assertEqual(w["le_10pct"].tolist(), [True, True, True, True, False, True, False])  # 30/300 in, 31/300 out, 40/400 in
        self.assertEqual(w["le_50pct"].tolist(), [True] * 7)
        with self.assertRaises(ValueError):
            pt.within([5], [4])

    def test_route_pixels_distinct(self):
        self.assertEqual(pt.route_pixels(np.array([1, 1, 2, 2]), np.array([1, 1, 2, 3])), 3)


class TestGuards(unittest.TestCase):
    def _py(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts" / "route_pixel_tolerance.py"), *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=300)

    def test_test_needs_final_test(self):
        r = self._py("--mode", "plan", "--split", "test", "--num_shards", "5", "--out_prefix", "results/tables/smoke_guard")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--final_test", r.stderr + r.stdout)

    def test_max_tiles_needs_smoke(self):
        r = self._py("--mode", "plan", "--split", "val", "--num_shards", "1", "--max_tiles", "1",
                     "--out_prefix", "results/tables/fp_pixtol")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("smoke", r.stderr + r.stdout)

    def _dry(self, split, entry=True, val_done=False):
        with tempfile.TemporaryDirectory() as d:
            log, tab = Path(d) / "log.md", Path(d) / "tab"
            log.write_text("D051 x\n" + ("D052 x\n" if entry else ""), newline="\n")
            tab.mkdir()
            if val_done:
                for n in ("fp_pixtol_val_summary.csv", "fp_pixtol_val_readout.json"):
                    (tab / n).write_text("x")
            env = dict(os.environ, DRY_RUN="1", D052_LOG=log.as_posix(), D052_TABLES=tab.as_posix())
            return subprocess.run([BASH, "scripts/run_pixel_tolerance.sh", split], cwd=ROOT, env=env,
                                  capture_output=True, text=True, timeout=120)

    def test_launcher(self):
        self.assertEqual(self._dry("val", entry=False).returncode, 3)
        r = self._dry("test")
        self.assertEqual(r.returncode, 3)
        self.assertIn("run 'val' first", r.stderr)
        r = self._dry("val")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("--mode plan"), 5)
        self.assertNotIn("--final_test", r.stdout)
        r = self._dry("test", val_done=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("--final_test"), 6)      # 5 shards + aggregate


if __name__ == "__main__":
    unittest.main()
