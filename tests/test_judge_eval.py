"""Tests for scripts/judge_eval.py (corridor-judge plan Task 7, D038)."""
import csv
import glob
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.judge_eval import (KEYS, Pooled, choose_with_fallback, fixed_best, judge_verdict,  # noqa: E402
                                rival_pick, seed_average, timing_stems, truth_rank)


def _row(found, success, keys=("a", "b", "c")):
    r = {}
    for k, f, s in zip(keys, found, success):
        r.update({f"{k}|found": f, f"{k}|success": s, f"{k}|hazard_len_m": 0.0 if s else 3.0,
                  f"{k}|cost_true": 10.0})
    return r


PX = {"base|1|px|found": 1, "base|1|px|success": 1, "base|1|px|hazard_len_m": 0.0, "base|1|px|cost_true": 9.0}
PX_NOT_FOUND = {"base|1|px|found": 0, "base|1|px|success": "", "base|1|px|hazard_len_m": "",
                "base|1|px|cost_true": ""}


class TestJudgeEval(unittest.TestCase):
    def test_choose_with_fallback(self):
        row = _row(found=[1, 1, 0], success=[1, 0, 1])
        out, route = choose_with_fallback([2, 0], row, ["a", "b", "c"], PX)
        self.assertEqual((out["pick"], route), ("a", "next"))
        out, route = choose_with_fallback([], row, ["a", "b", "c"], PX)
        self.assertEqual((out["pick"], route, out["success"]), ("base|1|px", "full_tile", 1.0))
        # a not-found candidate never yields success, even if its stored success says 1
        out, route = choose_with_fallback([2], row, ["a", "b", "c"], PX_NOT_FOUND)
        self.assertEqual((out["success"], route, out["found"]), (0.0, "full_tile", 0.0))

    def test_rival_tiebreak(self):
        self.assertEqual(rival_pick(np.array([5, 3, 3]), np.array([1, 1, 1], bool)), [1, 2, 0])
        self.assertEqual(rival_pick(np.array([1, 3]), np.array([0, 1], bool)), [1])
        self.assertEqual(rival_pick(np.array([np.nan, 2.0]), np.array([1, 1], bool)), [1, 0])
        self.assertEqual(rival_pick(np.array([1.0]), np.array([0], bool)), [])

    def test_pass_rule(self):
        self.assertEqual(judge_verdict(0.025, 0.001, 0.01, 0.002), "judge_pass")
        self.assertEqual(judge_verdict(0.019, 0.01, 0.01, 0.01), "judge_fail")
        self.assertEqual(judge_verdict(0.03, 0.0, 0.01, 0.01), "judge_fail")      # strict CI bound
        self.assertEqual(judge_verdict(0.03, 0.01, 0.0, 0.01), "judge_fail")      # strict rival delta
        self.assertEqual(judge_verdict(0.02, 0.01, 0.01, 0.01), "judge_pass")     # +0.02 is non-strict

    def test_seed_average(self):
        per_seed = np.array([[1, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0]], float)
        avg = seed_average(per_seed)
        self.assertAlmostEqual(avg[0], 2 / 3)
        self.assertAlmostEqual(avg.mean(), per_seed.mean(axis=1).mean())

    def test_fixed_best_and_truth_rank(self):
        self.assertEqual(fixed_best(np.array([[1, 1, 0], [0, 1, 1]], float)), 1)
        self.assertEqual(fixed_best(np.array([[1, 1], [0, 0]], float)), 0)       # tie -> lower index
        self.assertEqual(truth_rank(np.array([0, 1, 1]), np.array([1, 0, 1], bool)), [2, 0])

    def test_pooled_matches_pair_pooled_mean(self):
        v = np.array([1, 0, 1, 1, 0, np.nan])
        loc = np.array([0, 0, 1, 1, 1, 1])
        W = np.array([[1.0, 1.0], [2.0, 0.0]])
        st = Pooled(v, loc, 2, W)
        self.assertAlmostEqual(st.mean, 3 / 5)
        np.testing.assert_allclose(st.boot, [3 / 5, 1 / 2])
        np.testing.assert_allclose(st.per_loc, [0.5, 2 / 3])

    def test_timing_stems_match_e026_rule(self):
        by = {"B": [f"B_{i:03d}" for i in range(80)][::-1], "A": [f"A_{i:03d}" for i in range(30)]}
        got = timing_stems(by, per_location=50)
        self.assertEqual(len(got), 30 + 50)                       # min(per_location, n) per location
        self.assertEqual(got, timing_stems(by, per_location=50))  # deterministic
        rng = np.random.default_rng(0)                            # corridor_p0.run_timing: sorted aliases, sorted stems
        exp = []
        for a in ("A", "B"):
            st = sorted(by[a])
            exp += [st[i] for i in rng.choice(len(st), size=min(50, len(st)), replace=False)]
        self.assertEqual(got, exp)
        self.assertEqual(set(got[:30]), set(by["A"]))

    def test_ceiling11_le_ceiling21(self):
        files = sorted(glob.glob(str(ROOT / "results/tables/riskaverse_p1_val_shard0of5_per_pair.csv")))
        if not files:
            self.skipTest("E027 shard 0 not available")
        rows = []
        with open(files[0], newline="") as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                if i >= 200:
                    break
                rows.append(r)
        k1_21 = [c[:-len("|success")] for c in rows[0] if c.endswith("|k1|success")]
        self.assertEqual(len(k1_21), 21)
        self.assertTrue(set(KEYS) <= set(k1_21))

        def s(r, k):
            return 1.0 if r[f"{k}|found"] in ("1", "1.0") and r[f"{k}|success"] in ("1", "1.0") else 0.0
        for r in rows:
            b11 = max(s(r, k) for k in KEYS)
            b21 = max(s(r, k) for k in k1_21)
            self.assertLessEqual(b11, b21)
            self.assertGreaterEqual(b11, s(r, "base|1|k1"))


if __name__ == "__main__":
    unittest.main()
