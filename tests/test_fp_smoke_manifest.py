"""
Final-pipeline val runner helpers (final-pipeline plan Task 5):
- corridor_p0.timing_stems / plan_stems: pure refactor of the inline stem selection;
- scripts/fp_smoke_manifest.py: smoke manifest subset = union of corridor-smoke and timing-smoke stems;
- scripts/fp_merge_graph_stats.py: one combined graph-stats csv from a (resumed) build.

Run from project root (CPU):
    CUDA_VISIBLE_DEVICES=-1 python -m unittest tests.test_fp_smoke_manifest -v
"""

import csv
import sys
import tempfile
import types
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scripts.corridor_p0 as cp
import scripts.fp_merge_graph_stats as mg
import scripts.fp_smoke_manifest as sm

ALIASES = ["Canyon Walls_059382", "Craters_000001", "Dunes_000002", "Polar_000003"]


def _pairs(n_tiles=(9, 3, 12, 1), per_tile=2):
    """Synthetic pairs dict as corridor_p0.read_set returns it (stem -> list of pair rows)."""
    pairs = defaultdict(list)
    for a, n in zip(ALIASES, n_tiles):
        for t in range(n):
            stem = f"{a}_r{256 * t}_c{512 * (t % 3)}"
            for k in range(per_tile):
                pairs[stem].append({"pair_id": f"{stem}#{k:02d}", "stem": stem, "alias": a})
    return pairs


def _old_timing_selection(pairs, per_location, max_tiles):
    """The inline selection of corridor_p0.run_timing before the refactor (copied verbatim)."""
    by_loc = defaultdict(list)
    for stem in sorted(pairs):
        by_loc[pairs[stem][0]["alias"]].append(stem)
    rng = np.random.default_rng(0)
    chosen = []
    for a in sorted(by_loc):
        st = by_loc[a]
        chosen += [st[i] for i in rng.choice(len(st), size=min(per_location, len(st)), replace=False)]
    if max_tiles is not None:
        chosen = chosen[:max_tiles]
    return chosen


def _write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


class TestStemHelpers(unittest.TestCase):
    def test_timing_stems_identical_to_inline(self):
        pairs = _pairs()
        for per_loc in (1, 2, 5, 50):
            for mt in (None, 1, 3, 7, 100):
                self.assertEqual(cp.timing_stems(pairs, per_loc, mt), _old_timing_selection(pairs, per_loc, mt),
                                 (per_loc, mt))

    def test_plan_stems_identical_to_inline(self):
        pairs = _pairs()
        for n, i in ((1, 0), (5, 0), (5, 3), (2, 1)):
            for mt in (None, 2, 7):
                old = sorted(pairs)[i::n]
                old = old[:mt] if mt is not None else old
                self.assertEqual(cp.plan_stems(pairs, n, i, mt), old, (n, i, mt))


class TestSmokeManifest(unittest.TestCase):
    def _fixture(self, d):
        pairs = _pairs()
        man_rows = []
        for stem in reversed(sorted(pairs)):                       # manifest order != sorted order
            alias, _, rc = stem.rpartition("_r")
            row, _, col = rc.partition("_c")
            man_rows.append({"split": "val", "alias": alias, "row": row, "col": col,
                             "image_npy": f"x/{stem}.npy", "pixel_size_m": "1.0"})
        man = Path(d) / "manifest.csv"
        _write_csv(man, man_rows)
        prs = Path(d) / "pairs.csv"
        _write_csv(prs, [p for s in sorted(pairs) for p in pairs[s]])
        return pairs, man, man_rows, prs

    def test_subset_is_union_of_corridor_and_timing_stems(self):
        with tempfile.TemporaryDirectory() as d:
            pairs, man, man_rows, prs = self._fixture(d)
            out = Path(d) / "smoke_manifest.csv"
            sm.main(["--set", "val", "--manifest", str(man), "--pairs", str(prs), "--out", str(out),
                     "--corridor_max_tiles", "3", "--timing_per_location", "1", "--timing_max_tiles", "3"])
            got = _read_csv(out)
            corridor = sorted(pairs)[:3]
            timing = _old_timing_selection(pairs, 1, 3)
            want = set(corridor) | set(timing)
            got_stems = [f"{r['alias']}_r{r['row']}_c{r['col']}" for r in got]
            self.assertEqual(set(got_stems), want)
            self.assertEqual(len(got_stems), len(want))
            self.assertGreater(len(want), 3)                       # the two selections really differ here
            self.assertEqual(list(got[0]), list(man_rows[0]))      # all manifest columns, same order
            order = [f"{r['alias']}_r{r['row']}_c{r['col']}" for r in man_rows]
            self.assertEqual(got_stems, [s for s in order if s in want])   # manifest row order kept

    def test_refuses_path_without_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            _, man, _, prs = self._fixture(d)
            out = Path(d) / "manifest_subset.csv"
            with self.assertRaises(SystemExit):
                sm.main(["--set", "val", "--manifest", str(man), "--pairs", str(prs), "--out", str(out)])
            self.assertFalse(out.exists())


class TestMergeGraphStats(unittest.TestCase):
    def _build(self, d, stems, csv_parts, pt_only=()):
        gdir = Path(d) / "g"
        (gdir / "val").mkdir(parents=True)
        for s in stems:
            torch.save(types.SimpleNamespace(graph_stats={"num_nodes": 7, "n_nodes": 7, "tier": {"a": 1},
                                                          "budget_scale": 1.0}),
                       str(gdir / "val" / f"{s}.pt"))
        names = ["graph_stats_val.csv"] + [f"graph_stats_val_resume{i}.csv" for i in range(1, len(csv_parts))]
        for name, (fields, rows) in zip(names, csv_parts):
            _write_csv(gdir / name, rows, fields)
        man = Path(d) / "m.csv"
        _write_csv(man, [{"split": "val", "alias": s.rpartition("_r")[0], "row": s.rpartition("_r")[2].split("_c")[0],
                          "col": s.rpartition("_c")[2]} for s in stems])
        return gdir, man

    def test_union_of_resumed_csvs_and_pt_fill(self):
        stems = ["A_1_r0_c0", "A_1_r0_c256", "B_2_r256_c0", "B_2_r512_c0"]
        part1 = (["num_nodes", "stem", "split", "n_nodes"],
                 [{"num_nodes": 5, "stem": stems[0], "split": "val", "n_nodes": 5}])
        part2 = (["num_nodes", "stem", "split", "n_nodes", "extra"],
                 [{"num_nodes": 6, "stem": stems[1], "split": "val", "n_nodes": 6, "extra": "x"},
                  {"num_nodes": 8, "stem": stems[2], "split": "val", "n_nodes": 8, "extra": "y"}])
        with tempfile.TemporaryDirectory() as d:
            gdir, man = self._build(d, stems, [part1, part2])
            out = gdir / "graph_stats_val_combined.csv"
            mg.main(["--graph_dir", str(gdir), "--split", "val", "--manifest", str(man), "--out", str(out)])
            rows = _read_csv(out)
            self.assertEqual(list(rows[0])[:4], ["num_nodes", "stem", "split", "n_nodes"])   # header from first
            by = {r["stem"]: r for r in rows}
            self.assertEqual(set(by), set(stems))
            self.assertEqual(by[stems[0]]["n_nodes"], "5")
            self.assertEqual(by[stems[2]]["extra"], "y")
            self.assertEqual(by[stems[3]]["n_nodes"], "7")                                    # filled from the .pt
            self.assertEqual(by[stems[3]]["stats_source"], "pt")
            self.assertEqual(by[stems[3]]["tier_a"], "1")                                      # flattened as precompute
            self.assertEqual(by[stems[0]]["stats_source"], "csv")
            mg.main(["--graph_dir", str(gdir), "--split", "val", "--manifest", str(man), "--out", str(out)])

    def test_missing_graph_exits(self):
        stems = ["A_1_r0_c0", "A_1_r0_c256"]
        part1 = (["stem", "split", "n_nodes"], [{"stem": stems[0], "split": "val", "n_nodes": 5}])
        with tempfile.TemporaryDirectory() as d:
            gdir, man = self._build(d, stems, [part1])
            (gdir / "val" / f"{stems[1]}.pt").unlink()
            out = gdir / "graph_stats_val_combined.csv"
            with self.assertRaises(SystemExit):
                mg.main(["--graph_dir", str(gdir), "--split", "val", "--manifest", str(man), "--out", str(out)])
            self.assertFalse(out.exists())

    def test_refuses_to_overwrite_different_content(self):
        stems = ["A_1_r0_c0"]
        part1 = (["stem", "split", "n_nodes"], [{"stem": stems[0], "split": "val", "n_nodes": 5}])
        with tempfile.TemporaryDirectory() as d:
            gdir, man = self._build(d, stems, [part1])
            out = gdir / "graph_stats_val_combined.csv"
            out.write_text("something else\n")
            with self.assertRaises(SystemExit):
                mg.main(["--graph_dir", str(gdir), "--split", "val", "--manifest", str(man), "--out", str(out)])
            self.assertEqual(out.read_text(), "something else\n")


if __name__ == "__main__":
    unittest.main()
