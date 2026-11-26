"""
Corridor primitives (src/planning/corridor.py; corridor P0 plan Task 2, D026).

Run from project root:
    python -m unittest tests.test_corridor -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.path_scoring import rasterize_polyline
from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, grid_partition,
                                   mcp_search, polyline)
from src.planning.grid_astar import grid_mcp
from scripts.corridor_p0 import SETS, build_parser, load_tile, resolve_cfg, tile_ckpt


class TestMcpSearch(unittest.TestCase):
    def test_mcp_matches_grid_mcp(self):
        cost = np.random.default_rng(0).uniform(0.1, 2.0, (40, 40))
        res = mcp_search(cost, (2, 3), (37, 35))
        _, ref = grid_mcp(cost, (2, 3), (37, 35))
        self.assertAlmostEqual(res.cost, ref, delta=1e-9)
        self.assertEqual(res.path[0], (2, 3))
        self.assertEqual(res.path[-1], (37, 35))
        self.assertGreater(res.expansions, 0)

    def test_mask_blocks_and_counts(self):
        cost = np.ones((20, 20))
        mask = np.ones((20, 20), bool)
        mask[:, 10] = False
        mask[15, 10] = True                       # the only gap in the wall
        res = mcp_search(cost, (2, 2), (2, 18), mask)
        self.assertIn((15, 10), res.path)
        self.assertTrue(all(mask[r, c] for r, c in res.path))
        self.assertLessEqual(res.expansions, int(mask.sum()))
        full = mcp_search(cost, (2, 2), (2, 18))
        narrow = mcp_search(cost, (2, 2), (2, 18), np.zeros((20, 20), bool) | (np.arange(20) == 2)[:, None])
        self.assertGreaterEqual(full.expansions, narrow.expansions)

    def test_mask_unreachable_returns_none(self):
        mask = np.zeros((10, 10), bool)
        mask[0:3, 0:3] = True
        res = mcp_search(np.ones((10, 10)), (1, 1), (8, 8), mask)
        self.assertIsNone(res.path)
        self.assertTrue(math.isinf(res.cost))


class TestCoarse(unittest.TestCase):
    def test_coarse_same_region(self):
        pm = np.zeros((10, 10), np.int64)
        pm[:, 5:] = 1
        cg = build_coarse_graph(pm, np.ones((10, 10)))
        self.assertEqual(coarse_path(cg, (1, 1), (8, 3)), [0])
        m = corridor_mask(pm, cg.nbr, {0}, 0)
        self.assertTrue(m[1, 1] and m[8, 3])
        self.assertFalse(m[:, 5:].any())

    def test_corridor_contains_polyline(self):
        pm = grid_partition((64, 64), 16)
        cost = np.random.default_rng(1).uniform(0.1, 1.0, (64, 64))
        cg = build_coarse_graph(pm, cost)
        s, g = (3, 4), (60, 58)
        nodes = coarse_path(cg, s, g)
        self.assertEqual(nodes[0], pm[s])
        self.assertEqual(nodes[-1], pm[g])
        rr, cc = rasterize_polyline(polyline(cg, nodes, s, g))
        seed = set(np.unique(pm[rr, cc]).tolist())
        sizes = []
        for k in (0, 1, 2):
            m = corridor_mask(pm, cg.nbr, seed, k)
            self.assertTrue(m[rr, cc].all())
            sizes.append(int(m.sum()))
        self.assertEqual(sizes, sorted(sizes))
        self.assertIsNotNone(mcp_search(cost, s, g, corridor_mask(pm, cg.nbr, seed, 0)).path)

    def test_centroids_inside_region(self):
        pm = np.zeros((9, 9), np.int64)       # region 1 = L-shape whose mean lies in region 0
        pm[0, :] = 1
        pm[:, 0] = 1
        cg = build_coarse_graph(pm, np.ones((9, 9)))
        for n, (r, c) in enumerate(cg.centroids):
            self.assertEqual(pm[r, c], n)


class TestGridPartition(unittest.TestCase):
    def test_grid_partition_labels(self):
        pm = grid_partition((512, 512), 197)
        n = int(pm.max()) + 1
        self.assertEqual(set(np.unique(pm).tolist()), set(range(n)))
        self.assertLess(abs(n - 197), 0.2 * 197)
        pm2 = grid_partition((10, 7), 5)
        n2 = int(pm2.max()) + 1
        self.assertEqual(set(np.unique(pm2).tolist()), set(range(n2)))
        self.assertEqual(pm2.dtype, np.int64)


class _StubGraph:                                               # minimal stand-in for a stored graph
    graph_stats = {"use_target_for_slic": False}


class TestCnnSetPlumbing(unittest.TestCase):
    """D043: --cnn_set / --graph_dir reach load_tile; the defaults reproduce E019."""

    def test_cli_defaults(self):
        a = build_parser().parse_args(["--mode", "plan", "--out_prefix", "x"])
        self.assertEqual(a.cnn_set, "e019")
        self.assertIsNone(a.graph_dir)
        a = build_parser().parse_args(["--mode", "plan", "--out_prefix", "x",
                                       "--cnn_set", "recipe2", "--graph_dir", "data/processed/graphs_recipe2"])
        self.assertEqual((a.cnn_set, a.graph_dir), ("recipe2", "data/processed/graphs_recipe2"))
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["--mode", "plan", "--out_prefix", "x", "--cnn_set", "nope"])

    def test_resolve_cfg(self):
        self.assertEqual(resolve_cfg("val"), SETS["val"])
        cfg = resolve_cfg("val", "data/processed/graphs_recipe2")
        self.assertEqual(cfg["graph_dir"], "data/processed/graphs_recipe2")
        self.assertNotEqual(SETS["val"]["graph_dir"], "data/processed/graphs_recipe2")   # SETS not mutated
        self.assertEqual({k: v for k, v in cfg.items() if k != "graph_dir"},
                         {k: v for k, v in SETS["val"].items() if k != "graph_dir"})

    def test_tile_ckpt(self):
        rec = {"alias": "Craters_017719"}
        self.assertEqual(tile_ckpt(rec, SETS["val"]), "checkpoints/cnn_v3clean_s42_best.pt")
        self.assertEqual(tile_ckpt(rec, SETS["val"], "recipe2"), "checkpoints/cnn_recipe2_s42_best.pt")
        self.assertEqual(tile_ckpt({"alias": "Craters_003125"}, SETS["train"], "recipe2"),
                         "checkpoints/cnn_recipe2_oof_f0_s42_best.pt")

    def test_load_tile_asks_mapper_for_the_set_ckpt(self):
        import tempfile
        import torch

        class Stop(Exception):
            pass

        class FakeMapper:
            def __init__(self):
                self.asked = []

            def prob(self, image, ckpt):
                self.asked.append(ckpt)
                raise Stop

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "val").mkdir()
            risk, valid, haz, img = (np.zeros((4, 4), np.float32), np.ones((4, 4), bool),
                                     np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.float32))
            for n, a in (("risk", risk), ("valid", valid), ("haz", haz), ("img", img)):
                np.save(td / f"{n}.npy", a)
            rec = {"alias": "Craters_017719", "risk_npy": str(td / "risk.npy"), "valid_npy": str(td / "valid.npy"),
                   "hazard_npy": str(td / "haz.npy"), "image_npy": str(td / "img.npy")}

            torch.save(_StubGraph(), str(td / "val" / "t0.pt"))
            cfg = dict(SETS["val"], graph_dir=str(td))
            for cnn_set, want in ((None, "checkpoints/cnn_v3clean_s42_best.pt"),
                                  ("recipe2", "checkpoints/cnn_recipe2_s42_best.pt")):
                m = FakeMapper()
                with self.assertRaises(Stop):
                    if cnn_set is None:
                        load_tile(cfg, rec, "t0", m, None)      # default must stay E019
                    else:
                        load_tile(cfg, rec, "t0", m, None, cnn_set)
                self.assertEqual(m.asked, [want])


if __name__ == "__main__":
    unittest.main()
