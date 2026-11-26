"""
Descriptive readout of corridor runs (scripts/pipeline_readout.py; final-pipeline plan Task 4).

Synthetic per-pair csvs (3 locations x 4 pairs, 2 runs) named exactly as corridor_p0 writes them.

Run from project root:
    python -m unittest tests.test_pipeline_readout -v
"""

import contextlib
import csv
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.pipeline_readout as pr

METRICS = ["found", "success", "success_strict", "cost_true", "rel_regret", "hazard_len_m",
           "length_ratio", "area_px", "expansions", "search_s", "length_m"]
LOCS = ["Loc A_000001", "Loc B_000002", "Loc C_000003"]
NAN = float("nan")
# per location: sp_k1 success of the 4 pairs (nan = path not found) for run "a"
SUCC_A = {LOCS[0]: [1, 1, 0, NAN], LOCS[1]: [1, 1, 1, 1], LOCS[2]: [0, 0, 1, NAN]}
SUCC_B = {a: [1, 1, 1, 1] for a in LOCS}


def make_rows(succ, cost_sp=1.2, cost_oracle=1.0, rel_regret=9.0, skip=()):
    rows = []
    for a in LOCS:
        for j in range(4):
            pid = f"{a}_r0_c0#{j:02d}"
            if pid in skip:
                continue
            row = {"pair_id": pid, "stem": f"{a}_r0_c0", "alias": a, "split": "val",
                   "difficulty": "easy" if j % 2 else "hard", "n_regions": 10, "n_grid_cells": 12}
            for key in ("oracle", "px", "sp_k1"):
                s = 1.0 if key != "sp_k1" else float(succ[a][j])
                found = 0.0 if math.isnan(s) else 1.0
                vals = {m: NAN for m in METRICS}
                vals["found"] = found
                if found:
                    vals.update(success=s, success_strict=s, hazard_len_m=0.0, area_px=100.0,
                                expansions=50.0, search_s=0.01, length_ratio=1.1, length_m=100.0 + j,
                                cost_true=cost_oracle if key == "oracle" else cost_sp,
                                rel_regret=0.0 if key == "oracle" else rel_regret)
                row.update({f"{key}|{m}": v for m, v in vals.items()})
            row.update(cost_family="base", cost_knob=1.0, setting_name="base", graph_dir="g", cnn_set="e019",
                       cnn_ckpt_sha256="x", budget_scale=1.0, allocation="adaptive")
            rows.append(row)
    return rows


def write_rows(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def by(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(out) == 1, (kw, len(out))
    return out[0]


class ReadoutCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        write_rows(self.d / "runa_val_shard0of1_per_pair.csv", make_rows(SUCC_A))
        b = make_rows(SUCC_B)
        write_rows(self.d / "runb_val_shard0of2_per_pair.csv", b[:5])      # two shards
        write_rows(self.d / "runb_val_shard1of2_per_pair.csv", b[5:])
        self.out = str(self.d / "out" / "fp_readout_val_t")

    def tearDown(self):
        self.tmp.cleanup()

    def run_readout(self, runs=None, extra=(), out=None):
        runs = runs or f"a={self.d / 'runa'},b={self.d / 'runb'}"
        argv = ["--runs", runs, "--reference", "a", "--split", "val", "--out_prefix", out or self.out,
                "--n_boot", "200", "--boot_seed", "0", *extra]
        with contextlib.redirect_stdout(io.StringIO()):
            pr.main(argv)
        return json.loads(Path(f"{out or self.out}_readout.json").read_text())


class TestReadout(ReadoutCase):
    def test_pooled_and_location_mean(self):
        js = self.run_readout()
        r = by(js["summary"], run="a", key="sp_k1", scope="all")
        self.assertEqual(r["n_pairs"], 12)
        self.assertAlmostEqual(r["found_rate"], 10 / 12)
        self.assertAlmostEqual(r["success_pooled"], 7 / 10)                    # (2+4+1)/(3+4+3)
        self.assertAlmostEqual(r["success_location_mean"], (2 / 3 + 1 + 1 / 3) / 3)
        self.assertLessEqual(r["success_pooled_ci_lo"], r["success_pooled"])
        self.assertGreaterEqual(r["success_pooled_ci_hi"], r["success_pooled"])
        rb = by(js["summary"], run="b", key="sp_k1", scope="all")
        self.assertAlmostEqual(rb["delta_success_vs_ref_pooled"], 1.0 - 0.7)
        self.assertAlmostEqual(rb["delta_success_vs_ref_location_mean"], 1.0 - 2 / 3)
        self.assertEqual(rb["n_loc_higher_vs_ref"], 2)                        # Loc B ties
        pl = by(js["per_location"], run="a", key="sp_k1", location=LOCS[0])
        self.assertAlmostEqual(pl["success_pooled"], 2 / 3)
        self.assertEqual(pl["n_pairs"], 4)
        # the csv carries the same rows
        with open(f"{self.out}_summary.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 2 * 3 * 2)                               # runs x keys x scopes
        self.assertAlmostEqual(float(by(rows, run="a", key="sp_k1", scope="all")["success_pooled"]), 0.7)

    def test_paired_delta_ci_zero_for_identical(self):
        js = self.run_readout(runs=f"a={self.d / 'runa'},a2={self.d / 'runa'}")
        for run in ("a", "a2"):
            r = by(js["summary"], run=run, key="sp_k1", scope="all")
            for f in ("pooled", "location_mean"):
                self.assertEqual(r[f"delta_success_vs_ref_{f}"], 0.0)
                self.assertEqual(r[f"delta_success_vs_ref_{f}_ci_lo"], 0.0)
                self.assertEqual(r[f"delta_success_vs_ref_{f}_ci_hi"], 0.0)
            self.assertEqual(r["n_loc_higher_vs_ref"], 0)

    def test_drop_locations_scope(self):
        js = self.run_readout(extra=["--drop_locations", f"{LOCS[1]},Not There_999999"])
        r = by(js["summary"], run="a", key="sp_k1", scope="without_dropped")
        self.assertEqual(r["n_pairs"], 8)
        self.assertAlmostEqual(r["success_pooled"], 3 / 6)                    # (2+1)/(3+3)
        self.assertAlmostEqual(r["success_location_mean"], (2 / 3 + 1 / 3) / 2)
        self.assertEqual(js["scopes"]["without_dropped"]["locations"], [LOCS[0], LOCS[2]])
        self.assertEqual(js["scopes"]["all"]["locations"], LOCS)
        self.assertTrue(any("Not There_999999" in w for w in js["warnings"]))
        self.assertAlmostEqual(by(js["summary"], run="a", key="sp_k1", scope="all")["success_pooled"], 0.7)

    def test_pair_set_mismatch_exits(self):
        write_rows(self.d / "runc_val_shard0of1_per_pair.csv", make_rows(SUCC_B, skip={f"{LOCS[2]}_r0_c0#03"}))
        err = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
            self.run_readout(runs=f"a={self.d / 'runa'},c={self.d / 'runc'}")
        self.assertFalse(Path(f"{self.out}_summary.csv").exists())

    def test_regret_definition(self):
        js = self.run_readout()
        r = by(js["summary"], run="b", key="sp_k1", scope="all")
        self.assertAlmostEqual(r["regret_median"], 0.2)                      # 1.2 / 1.0 - 1, not rel_regret 9
        self.assertAlmostEqual(by(js["summary"], run="b", key="oracle", scope="all")["regret_median"], 0.0)
        self.assertAlmostEqual(r["path_len_median_m"], 101.5)
        self.assertAlmostEqual(r["length_ratio_median"], 1.1)

    def test_no_verdict_fields(self):
        js = self.run_readout(extra=["--drop_locations", LOCS[1]])
        bad = []

        def walk(o, path=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if any(s in str(k).lower() for s in ("verdict", "pass", "fail", "label")):
                        bad.append(f"{path}/{k}")
                    walk(v, f"{path}/{k}")
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    walk(v, f"{path}[{i}]")

        walk(js)
        self.assertEqual(bad, [])
        self.assertIn("no thresholds or verdicts", js["note"].lower())
        self.assertEqual(js["bootstrap"]["n_boot"], 200)
        self.assertTrue(all(len(f["sha256"]) == 64 for run in js["runs"].values() for f in run["files"]))

    def test_refuses_overwrite(self):
        Path(self.out).parent.mkdir(parents=True)
        Path(f"{self.out}_cost.csv").write_text("keep")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_readout()
        self.assertEqual(Path(f"{self.out}_cost.csv").read_text(), "keep")
        self.assertFalse(Path(f"{self.out}_summary.csv").exists())
        self.assertFalse(Path(f"{self.out}_readout.json").exists())

    def test_missing_shard_exits(self):
        (self.d / "runb_val_shard1of2_per_pair.csv").unlink()
        err = io.StringIO()
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err):
            self.run_readout()
        self.assertIn("shard", str(cm.exception.code))

    def test_cost_table(self):
        gs = self.d / "graph_stats_val.csv"
        write_rows(gs, [{"stem": f"t{i}", "split": "val", "n_nodes": n, "n_edges": 3 * n, "cnn_seconds": 0.1,
                         "slic_seconds": 0.2, "graph_seconds": 0.3, "budget_scale": 1.0, "allocation": "adaptive"}
                        for i, n in enumerate((128, 256, 512, 1024))])
        tj = self.d / "t_timing.json"
        tj.write_text(json.dumps({"median_s": {"cnn_s": 0.01, "graph_build_s": 0.4, "coarse_graph_s": 0.03,
                                               "coarse_search_s": 0.001, "corridor_k1_s": 0.007,
                                               "px_full_s": 0.035}, "setting": {"cost_family": "base"}}))
        js = self.run_readout(extra=["--graph_stats", f"a={gs}", "--timing", f"a={tj}"])
        ca = by(js["cost"], run="a")
        self.assertAlmostEqual(ca["n_nodes_median"], 384.0)
        self.assertAlmostEqual(ca["pixels_per_node_median"], (262144 / 256 + 262144 / 512) / 2)
        self.assertAlmostEqual(ca["pipeline_s"], 0.01 + 0.4 + 0.03 + 0.001 + 0.007)
        self.assertIsNone(ca["astar_full_s"])                                # absent -> null in json
        self.assertIsNone(ca["pipeline_lean_s"])                            # no segment_s in this json
        cb = by(js["cost"], run="b")
        self.assertIsNone(cb["pipeline_s"])
        for c in ("graph_stats_uniform_slic_seconds_median", "match_ratio_median", "match_ratio_min",
                  "match_ratio_max"):
            self.assertIsNone(ca[c])                                         # columns absent -> NaN
            self.assertIsNone(cb[c])

    def test_cost_lean_pipeline(self):
        tj = self.d / "lean_timing.json"
        tj.write_text(json.dumps({"median_s": {"cnn_s": 0.01, "graph_build_s": 0.4, "segment_s": 0.12,
                                               "coarse_graph_s": 0.03, "coarse_search_s": 0.001,
                                               "corridor_k1_s": 0.007, "px_full_s": 0.035},
                                  "setting": {"cost_family": "base"}}))
        js = self.run_readout(extra=["--timing", f"a={tj}"])
        ca = by(js["cost"], run="a")
        self.assertAlmostEqual(ca["segment_s"], 0.12)
        self.assertAlmostEqual(ca["pipeline_lean_s"], 0.01 + 0.12 + 0.03 + 0.001 + 0.007)
        self.assertAlmostEqual(ca["pipeline_s"], 0.01 + 0.4 + 0.03 + 0.001 + 0.007)   # full build kept as before
        self.assertIsNone(by(js["cost"], run="b")["pipeline_lean_s"])
        self.assertIn("pipeline_lean_s", js["definitions"])

    def test_cost_match_ratio_and_uniform_seconds(self):
        gs_un = self.d / "graph_stats_un.csv"
        # (n_nodes, n_nodes_adaptive_matched, uniform_slic_seconds) per tile
        tiles = ((90, 100, 0.10), (100, 100, 0.30), (103, 100, 0.20), (190, 200, ""))
        write_rows(gs_un, [{"stem": f"t{i}", "split": "val", "n_nodes": n, "n_nodes_adaptive_matched": m,
                            "slic_seconds": 0.5, "allocation": "uniform_matched", "uniform_slic_seconds": u}
                           for i, (n, m, u) in enumerate(tiles)])
        gs_ad = self.d / "graph_stats_ad.csv"
        write_rows(gs_ad, [{"stem": f"t{i}", "split": "val", "n_nodes": m, "n_nodes_adaptive_matched": m,
                            "slic_seconds": 0.2, "allocation": "adaptive"} for i, (_, m, _) in enumerate(tiles)])
        js = self.run_readout(extra=["--graph_stats", f"a={gs_ad},b={gs_un}"])
        cb = by(js["cost"], run="b")
        # ratios 0.90, 1.00, 1.03, 0.95 -> median (0.95 + 1.00) / 2
        self.assertAlmostEqual(cb["match_ratio_median"], 0.975)
        self.assertAlmostEqual(cb["match_ratio_min"], 0.90)
        self.assertAlmostEqual(cb["match_ratio_max"], 1.03)
        self.assertAlmostEqual(cb["graph_stats_uniform_slic_seconds_median"], 0.20)   # empty cell skipped
        self.assertAlmostEqual(cb["graph_stats_slic_seconds_median"], 0.5)
        ca = by(js["cost"], run="a")
        self.assertEqual((ca["match_ratio_median"], ca["match_ratio_min"], ca["match_ratio_max"]), (1.0, 1.0, 1.0))
        self.assertIsNone(ca["graph_stats_uniform_slic_seconds_median"])
        for k in ("uniform_matched_timing", "match_ratio", "wilcoxon_floor",
                  "graph_stats_uniform_slic_seconds_median"):
            self.assertIn(k, js["definitions"])
        with open(f"{self.out}_cost.csv", newline="") as fh:
            header = next(csv.reader(fh))
        self.assertEqual(header[:len(pr.COST_COLS) - 6], pr.COST_COLS[:-6])
        self.assertEqual(header[-6:], ["graph_stats_uniform_slic_seconds_median", "match_ratio_median",
                                       "match_ratio_min", "match_ratio_max", "segment_s", "pipeline_lean_s"])


if __name__ == "__main__":
    unittest.main()
