"""
D049: crossings, caution zones, random-shift baseline, tolerance, and the script guards. No real data.

Run from project root:
    conda run -n research python -m unittest tests.test_caution_zones -v
"""
import sys
import unittest
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import caution_zones as cz  # noqa: E402
from src.evaluation.path_scoring import score_path  # noqa: E402


def _random_route(rng, n=300):
    rr, cc = [50], [50]
    for _ in range(n - 1):
        dr, dc = rng.integers(-1, 2), rng.integers(-1, 2)
        if dr == dc == 0:
            dr = 1
        rr.append(int(np.clip(rr[-1] + dr, 0, 199)))
        cc.append(int(np.clip(cc[-1] + dc, 0, 199)))
    return np.array(rr), np.array(cc)


class TestCrossings(unittest.TestCase):
    def test_lengths_add_up_to_score_path(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            hz = rng.random((200, 200)) < 0.2
            rr, cc = _random_route(rng)
            keep = np.r_[True, (np.diff(rr) != 0) | (np.diff(cc) != 0)]   # score_path never repeats a pixel in a row
            rr, cc = rr[keep], cc[keep]
            h = hz[rr, cc]
            _, ln = cz.crossings(rr, cc, h, 1.5)
            z = score_path(list(zip(rr, cc)), np.ones((200, 200)), hz, np.ones((200, 200), bool), 1.5)
            self.assertAlmostEqual(float(ln.sum()), z["hazard_len_m"], places=9)

    def test_known_lengths(self):
        rr, cc = np.zeros(10, int), np.arange(10)
        h = np.zeros(10, bool)
        h[3:5] = True                                         # two interior pixels: 2 half-steps inside + 1 full = 2
        rs, ln = cz.crossings(rr, cc, h, 2.0)
        self.assertEqual(rs, [(3, 5)])
        self.assertAlmostEqual(ln[0], 2.0 * 2.0)
        self.assertEqual(cz.crossings(rr, cc, np.zeros(10, bool), 1.0)[0], [])


class TestZones(unittest.TestCase):
    def test_widening(self):
        p = np.zeros(30)
        p[10] = 0.3
        self.assertEqual(cz.runs(cz.zone_mask(p, 0.25)), [(5, 16)])
        p[0] = p[29] = 0.25                                   # >= t, clipped at both ends
        self.assertEqual(cz.runs(cz.zone_mask(p, 0.25)), [(0, 16), (24, 30)])
        self.assertFalse(cz.zone_mask(p, 0.31).any())

    def test_counts(self):
        h = np.zeros(40, bool)
        h[5:8] = True
        h[30:32] = True
        f = np.zeros(40, bool)
        f[6:10] = True
        f[20:22] = True
        rs, ln = cz.crossings(np.zeros(40, int), np.arange(40), h, 2.0)
        z = cz.zone_stats(f, h, rs, ln)
        self.assertEqual((z["n_cross"], z["caught"], z["zones"], z["zones_true"], z["flag_px"]), (2, 1, 2, 1, 6))
        self.assertEqual((z["n_long"], z["long_caught"]), (1, 1))  # 3 px x 2 m = 6 m; 2 px x 2 m = 4 m
        self.assertEqual(z["all_flagged"], 0.0)
        self.assertEqual(cz.zone_stats(f, np.zeros(40, bool), [], np.zeros(0))["all_flagged"], 1.0)

    def test_random_shift_matches_brute_force(self):
        rng = np.random.default_rng(1)
        n = 60
        h, f = rng.random(n) < 0.15, rng.random(n) < 0.3
        rs, ln = cz.crossings(np.zeros(n, int), np.arange(n), h, 1.0)
        shifts = np.arange(n)
        z = cz.zone_stats(f, h, rs, ln, shifts)
        want = np.mean([sum(np.roll(f, s)[a:b].any() for a, b in rs) for s in shifts])
        self.assertAlmostEqual(z["rand_caught"], want)
        want_all = np.mean([all(np.roll(f, s)[a:b].any() for a, b in rs) for s in shifts])
        self.assertAlmostEqual(z["rand_all_flagged"], want_all)
        zr = cz.runs(f)
        want_z = np.mean([sum(any(h[(i + s) % n] for i in range(a, b)) for a, b in zr) for s in shifts])
        self.assertAlmostEqual(z["rand_zones_true"], want_z)

    def test_all_flags_catch_everything(self):
        h = np.zeros(50, bool)
        h[10:12] = True
        rs, ln = cz.crossings(np.zeros(50, int), np.arange(50), h, 1.0)
        z = cz.zone_stats(np.ones(50, bool), h, rs, ln, np.arange(50))
        self.assertEqual((z["caught"], z["rand_caught"]), (1, 1.0))

    def test_zone_table(self):
        p = np.zeros(20)
        p[8] = 0.4
        f = cz.zone_mask(p, 0.25, widen=2)
        t = cz.zone_table(f, p, p > 0, np.zeros(20, int), np.arange(20), 2.0)
        self.assertEqual(len(t), 1)
        self.assertEqual((t[0]["start_m"], t[0]["end_m"], t[0]["true_hazard_px"]), (12.0, 20.0, 1))
        self.assertAlmostEqual(t[0]["likelihood_max"], 0.4)


class TestTolerance(unittest.TestCase):
    def test_zero_is_strict_success(self):
        tot = np.array([0.0, 0.5, 5.0, 5.1, 10.0])
        self.assertEqual(cz.within_tolerance(tot, 0.0).tolist(), [True, False, False, False, False])
        self.assertEqual(cz.within_tolerance(tot, 5.0).tolist(), [True, True, True, False, False])
        self.assertEqual(cz.within_tolerance(tot, 10.0).tolist(), [True] * 5)

    def test_settings_are_fixed(self):
        self.assertEqual((cz.THRESHOLDS, cz.WIDEN_PX, cz.TOLERANCES_M), ((0.20, 0.25), 5, (0.0, 5.0, 10.0)))


class TestScriptGuards(unittest.TestCase):
    def _run(self, script, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=300)

    def test_test_split_needs_final_test(self):
        for script, extra in (("route_caution_zones.py", ["--mode", "plan", "--num_shards", "5", "--shard_index", "0"]),
                              ("final_map_metrics.py", [])):
            r = self._run(script, "--split", "test", "--out_prefix", "results/tables/smoke_guard", *extra)
            self.assertNotEqual(r.returncode, 0, script)
            self.assertIn("--final_test", r.stderr + r.stdout, script)

    def test_max_tiles_needs_smoke_prefix(self):
        r = self._run("route_caution_zones.py", "--mode", "plan", "--split", "val", "--num_shards", "1",
                      "--shard_index", "0", "--max_tiles", "1", "--out_prefix", "results/tables/fp_caution_val")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("smoke", r.stderr + r.stdout)


class TestRunner(unittest.TestCase):
    BASH = next((p for p in (r"C:\Program Files\Git\bin\bash.exe",) if Path(p).exists()), "bash")

    def _dry(self, split, entry=True, val_done=False):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log, tab = Path(d) / "log.md", Path(d) / "tab"
            log.write_text("D047 x\n" + ("D049 x\n" if entry else ""), newline="\n")
            tab.mkdir()
            if val_done:
                for n in ("fp_caution_val_summary.csv", "fp_caution_val_readout.json", "final_map_val_summary.csv"):
                    (tab / n).write_text("x")
            env = dict(os.environ, DRY_RUN="1", D049_LOG=log.as_posix(), D049_TABLES=tab.as_posix())
            return subprocess.run([self.BASH, "scripts/run_final_d049.sh", split], cwd=ROOT, env=env,
                                  capture_output=True, text=True, timeout=120)

    def test_refuses_without_entry(self):
        self.assertEqual(self._dry("val", entry=False).returncode, 3)
        self.assertEqual(self._dry("test", entry=False, val_done=True).returncode, 3)

    def test_test_needs_val_first(self):
        r = self._dry("test", val_done=False)
        self.assertEqual(r.returncode, 3)
        self.assertIn("run 'val' first", r.stderr)

    def test_dry_runs_list_commands(self):
        r = self._dry("val")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("--final_test", r.stdout)
        self.assertEqual(r.stdout.count("--mode plan"), 5)
        r = self._dry("test", val_done=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("--final_test"), 7)     # map, 5 shards, aggregate


if __name__ == "__main__":
    unittest.main()
