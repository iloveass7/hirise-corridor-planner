"""Tests for scripts/hazard_buffer.py (idea A, D041): resume guards, merge checks, picks and the summary."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.hazard_buffer import (EXIT_IDENTITY, NONE_KEY, VARIANT_KEYS, chunk_done, location_tables,  # noqa: E402
                                   make_picks, merge, open_parts, set_paths, set_summary, write_chunk)


def _pairs(stems, n=2):
    return {s: [{"pair_id": f"{s}#{k:02d}", "stem": s, "alias": s.split("_")[0]} for k in range(n)] for s in stems}


def _rows_tiles(stems, pairs, succ_of=lambda key, s, k: 0.0, cov_of=lambda key, alias: 0.0):
    rows, tiles = [], []
    for s in stems:
        for k, p in enumerate(pairs[s]):
            r = {"pair_id": p["pair_id"], "stem": s, "alias": p["alias"], "oracle|success": 1.0, "oracle|cost_true": 10.0}
            for key in VARIANT_KEYS:
                r.update({f"{key}|found": 1.0, f"{key}|success": succ_of(key, s, k), f"{key}|hazard_len_m": 0.0,
                          f"{key}|rel_regret": 0.1})
            rows.append(r)
        alias = pairs[s][0]["alias"]
        for key in VARIANT_KEYS:
            cov = cov_of(key, alias)
            mk = 0 if key == NONE_KEY else 10 * (1 + VARIANT_KEYS.index(key))
            tiles.append({"stem": s, "alias": alias, "key": key, "n_cov": round(100 * cov), "n_haz": 100,
                          "n_marked": mk, "n_valid": 1000})
    return rows, tiles


class TestResume(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_identity_guard(self):
        parts = self.tmp / "x_val_parts"
        open_parts(parts, {"a": 1, "b": [1, 2]})
        open_parts(parts, {"a": 1, "b": [1, 2]})                 # same identity: fine
        with self.assertRaises(SystemExit) as cm:
            open_parts(parts, {"a": 2, "b": [1, 2]})
        self.assertEqual(cm.exception.code, EXIT_IDENTITY)

    def test_chunks_and_merge(self):
        outs = set_paths(self.tmp / "hb_smoke", "val")
        outs["parts"].mkdir(parents=True)
        stems = ["A_1", "A_2", "B_1"]
        pairs = _pairs(stems)
        chunks = [stems[:2], stems[2:]]
        self.assertFalse(chunk_done(outs["parts"], 0, chunks[0]))
        for j, ch in enumerate(chunks):
            r, t = _rows_tiles(ch, pairs)
            write_chunk(outs["parts"], j, ch, r, t, 1.0)
        self.assertTrue(chunk_done(outs["parts"], 0, chunks[0]))
        with self.assertRaises(SystemExit):                     # marker for other tiles: stop, never mix
            chunk_done(outs["parts"], 0, ["A_1"])
        info = merge(outs, chunks, pairs)
        self.assertEqual(info, {"n_pairs": 6, "n_tiles": 3})
        self.assertTrue(outs["per_pair"].exists() and outs["per_tile"].exists())

    def test_merge_refuses_missing_pairs(self):
        outs = set_paths(self.tmp / "hb_smoke", "val")
        outs["parts"].mkdir(parents=True)
        stems = ["A_1"]
        pairs = _pairs(stems)
        r, t = _rows_tiles(stems, pairs)
        write_chunk(outs["parts"], 0, stems, r[:1], t, 1.0)
        with self.assertRaises(SystemExit):
            merge(outs, [stems], pairs)
        self.assertFalse(outs["per_pair"].exists())


class TestAggregate(unittest.TestCase):
    def test_location_tables_and_picks(self):
        locs = [f"L{i:02d}" for i in range(26)]
        stems = [f"{a}_t" for a in locs]
        pairs = _pairs(stems)
        best = "buf|0.5|4"
        cov = lambda key, alias: (0.0 if key == NONE_KEY  # noqa: E731
                                  else min(1.0, 0.05 * (1 + VARIANT_KEYS.index(key)) + 0.01 * int(alias[1:])))
        rows, tiles = _rows_tiles(stems, pairs, succ_of=lambda key, s, k: float(key == best), cov_of=cov)
        tiles = [{k: str(v) for k, v in t.items()} for t in tiles]   # as read back from CSV
        rows = [{k: str(v) for k, v in r.items()} for r in rows]
        lt, c, mk, mk_pool = location_tables(tiles)
        self.assertEqual(lt, locs)
        self.assertAlmostEqual(mk_pool[NONE_KEY], 0.0)
        picks = make_picks(rows, tiles)
        self.assertEqual(picks["P_best"], best)
        # coverage of variant index i at location j = 0.05 (i + 1) + 0.01 j; k = 2 -> j = 1
        p = picks["P_cal"]["0.5"]
        self.assertEqual((p["n"], p["k"]), (26, 2))
        need = next(k for k in VARIANT_KEYS[1:] if 0.05 * (1 + VARIANT_KEYS.index(k)) + 0.01 >= 0.5 - 1e-9)
        self.assertEqual(p["pick"], need)                           # smallest marked among admissible
        self.assertIsNone(picks["P_cal"]["0.9"]["pick"])            # max k-th coverage 0.66 < 0.9
        sm, pl = set_summary(rows, tiles, picks, n_boot=50)
        row = {r["key"]: r for r in sm}
        self.assertAlmostEqual(row[best]["success"], 1.0)
        self.assertAlmostEqual(row[best]["delta_vs_none"], 1.0)
        self.assertIn("P_best", row[best]["pick"])
        self.assertEqual(len(pl), 26 * len(VARIANT_KEYS))
        self.assertEqual(row[NONE_KEY]["n_loc_coverage_ge_0.5"], 0)


if __name__ == "__main__":
    unittest.main()
