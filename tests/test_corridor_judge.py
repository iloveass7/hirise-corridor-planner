"""
Corridor-judge dataset, scorers and listwise loss (corridor-judge plan Task 5, D038).

CPU only. No CNN, no tile and no real candidate npz is read: the data tests write small synthetic shards in
the Task 4 format (scripts/judge_candidates.py NpzBuilder + outcome_row columns) into a temp dir. Only the
two alias lists are read from the repo (data/processed/tile_manifest_physical_v3_val.csv and
results/tables/oof_cnn_folds.csv), never modified.

Run from project root:
    conda run -n research python -m unittest tests.test_corridor_judge -v
"""

import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from torch_geometric.data import Batch
from torch_geometric.nn import GATv2Conv

from src.data.judge_dataset import JudgeData, Standardiser, check_schema, val_aliases
from src.models.corridor_judge import (GnnJudge, PooledMLPJudge, informative, listwise_loss,
                                       rank_found)
from src.planning.judge_candidates import JUDGE_VARIANTS, variant_key
from src.planning.judge_features import CAND_FEATURES, NODE_FEATURES, UNC_CAND, UNC_NODE

torch.set_num_threads(1)
KEYS = [variant_key(f, k) for f, k in JUDGE_VARIANTS]
K0, FN, FC = len(KEYS), len(NODE_FEATURES), len(CAND_FEATURES)
METRICS = ("found", "success", "cost_true", "hazard_len_m", "length_px", "cnn_cost")
VAL_ALIASES = sorted(val_aliases())
with open(ROOT / "results" / "tables" / "oof_cnn_folds.csv", newline="") as _f:
    TRAIN_ALIASES = sorted(r["alias"] for r in csv.DictReader(_f))


# --------------------------------------------------------------------------- synthetic Task 4 shards
def _tile(rng, n_pairs, none_found=()):
    """One synthetic tile: node_x, chain + chord edges, centroids, and n_pairs pairs of 11 candidates
    (pairs listed in none_found have no found candidate)."""
    n = int(rng.integers(7, 12))
    node_x = rng.normal(size=(n, FN)).astype(np.float32)
    e = [(j, j + 1) for j in range(n - 1)] + [(0, 2), (1, 4), (3, n - 1)]
    edges = np.array(sorted(set(e)), np.int32)
    cen = rng.integers(0, 512, size=(n, 2)).astype(np.int32)
    pairs = []
    for j in range(n_pairs):
        found = rng.random(K0) > 0.25
        found[0] = True
        if j in none_found:
            found[:] = False
        cnodes = []
        for k in range(K0):
            if found[k]:
                mid = rng.choice(np.arange(1, n - 1), size=int(rng.integers(1, n - 2)), replace=False)
                cnodes.append(np.unique(np.concatenate([[0, n - 1], mid])).astype(np.int32))
            else:
                cnodes.append(np.zeros(0, np.int32))
        cx = rng.normal(size=(K0, FC)).astype(np.float32)
        cx[:, CAND_FEATURES.index("found")] = found
        for k in range(K0):
            cx[k, [CAND_FEATURES.index(f"var:{kk}") for kk in KEYS]] = 0.0
            cx[k, CAND_FEATURES.index(f"var:{KEYS[k]}")] = 1.0
        success = found & (rng.random(K0) > 0.5)
        sg = rng.integers(0, 512, size=4)
        pairs.append(dict(found=found, success=success, cnodes=cnodes, cx=cx, sg=sg))
    return dict(n=n, node_x=node_x, edges=edges, cen=cen, pairs=pairs)


def write_shard(npz_dir, prefix, set_name, i, n_sh, tiles, seed, row_order=None, tamper=None, none_found=()):
    """Write cands_<set>_shard{i}of{n}.npz and <prefix>_<set>_shard{i}of{n}_outcomes.csv (Task 4 format).

    tiles: list of (stem, alias, n_pairs). Returns the per-tile synthetic dicts.
    """
    rng = np.random.default_rng(seed)
    syn = [(stem, alias, _tile(rng, npairs, none_found)) for stem, alias, npairs in tiles]
    node_x, edges, cen, pid, tidx, sg, sn, gn, cx, cn, rows = [], [], [], [], [], [], [], [], [], [], []
    for t, (stem, alias, T) in enumerate(syn):
        node_x.append(T["node_x"])
        edges.append(T["edges"])
        cen.append(T["cen"])
        for j, p in enumerate(T["pairs"]):
            pair_id = f"{stem}#{j:02d}"
            pid.append(pair_id)
            tidx.append(t)
            sg.append(p["sg"])
            sn.append(0)
            gn.append(T["n"] - 1)
            cx.append(p["cx"])
            cn += p["cnodes"]
            row = {"pair_id": pair_id, "stem": stem, "alias": alias, "dist_px": 100.0}
            for k, key in enumerate(KEYS):
                f = bool(p["found"][k])
                row.update({f"{key}|found": float(f), f"{key}|success": float(p["success"][k]),
                            f"{key}|cost_true": 1.0 if f else math.nan,
                            f"{key}|hazard_len_m": 0.0 if f else math.nan,
                            f"{key}|length_px": 50.0 if f else math.nan,
                            f"{key}|cnn_cost": 2.0 if f else math.nan})
            rows.append(row)
    off = lambda c: np.concatenate([[0], np.cumsum(c)]).astype(np.int64)  # noqa: E731
    arrays = {
        "pair_id": np.array(pid, dtype=str), "tile_idx": np.array(tidx, np.int32),
        "tile_stem": np.array([s for s, _, _ in syn], dtype=str),
        "tile_alias": np.array([a for _, a, _ in syn], dtype=str),
        "node_off": off([T["n"] for _, _, T in syn]), "node_x": np.concatenate(node_x).astype(np.float32),
        "edge_off": off([len(e) for e in edges]), "edge_pairs": np.concatenate(edges).astype(np.int32),
        "centroids": np.concatenate(cen).astype(np.int32), "start_goal": np.array(sg, np.int32).reshape(-1, 4),
        "start_node": np.array(sn, np.int32), "goal_node": np.array(gn, np.int32),
        "cand_off": off([len(c) for c in cn]), "cand_nodes": np.concatenate(cn).astype(np.int32),
        "cand_x": np.stack(cx).astype(np.float32), "variant_keys": np.array(KEYS, dtype=str),
        "node_names": np.array(NODE_FEATURES, dtype=str), "cand_names": np.array(CAND_FEATURES, dtype=str)}
    if tamper:
        tamper(arrays, rows)
    Path(npz_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(npz_dir) / f"cands_{set_name}_shard{i}of{n_sh}.npz", **arrays)
    order = row_order(len(rows)) if row_order else range(len(rows))
    with open(f"{prefix}_{set_name}_shard{i}of{n_sh}_outcomes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([rows[r] for r in order])
    return syn


class _Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name)
        self.npz = self.dir / "npz"
        self.prefix = str(self.dir / "jc")

    def tearDown(self):
        self._td.cleanup()

    def load(self, set_name, **kw):
        return JudgeData(set_name, npz_dir=self.npz, outcomes_prefix=self.prefix, **kw)

    def write_set(self, set_name, aliases, n_sh=2, seed=0, pairs=3, **kw):
        out = []
        for i in range(n_sh):
            tiles = [(f"{a}_r{i}_c{j}", a, pairs) for j, a in enumerate(aliases)]
            out.append(write_shard(self.npz, self.prefix, set_name, i, n_sh, tiles, seed + i, **kw))
        return out


# --------------------------------------------------------------------------- loss and ranking
class TestLoss(unittest.TestCase):
    def test_listwise_loss_value(self):
        loss = listwise_loss(torch.zeros(1, 3), torch.tensor([[1.0, 0.0, 1.0]]), torch.ones(1, 3, dtype=torch.bool))
        self.assertAlmostEqual(float(loss), math.log(3.0), delta=1e-6)

    def test_uninformative_rows_excluded(self):
        logits = torch.randn(3, 4, requires_grad=True)
        success = torch.tensor([[0.0, 0, 0, 0], [1.0, 1, 1, 1], [1.0, 1, 0, 0]])
        found = torch.tensor([[True] * 4, [True] * 4, [True, True, False, False]])   # row 3: all FOUND succeed
        self.assertEqual(informative(success, found).tolist(), [False, False, False])
        loss = listwise_loss(logits, success, found)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss), 0.0)
        loss.backward()                                    # differentiable, zero gradient
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))
        none_found = listwise_loss(torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1, 3, dtype=torch.bool))
        self.assertEqual(float(none_found), 0.0)

    def test_not_found_masked(self):
        logits = torch.tensor([[0.0, 100.0, 0.0]], requires_grad=True)
        success = torch.tensor([[1.0, 0.0, 0.0]])
        found = torch.tensor([[True, False, True]])
        loss = listwise_loss(logits, success, found)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss), math.log(2.0), delta=1e-6)   # the 100 logit is masked out
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[0, 1]), 0.0)
        r = rank_found(np.array([0.0, 100.0, 0.0]), np.array([True, False, True]))
        self.assertNotIn(1, r)
        self.assertEqual(r, [0, 2])

    def test_rank_found_ties_and_empty(self):
        self.assertEqual(rank_found(np.array([1.0, 1.0, 0.0]), np.ones(3, bool)), [0, 1, 2])
        self.assertEqual(rank_found(np.array([1.0, 1.0, 0.0]), np.zeros(3, bool)), [])
        self.assertEqual(rank_found(np.array([0.0, 2.0, 2.0, 5.0]), np.array([1, 1, 1, 0], bool)), [1, 2, 0])
        with self.assertRaises(ValueError):                 # review L2: K mismatch is never silent
            rank_found(np.array([1.0, 2.0, 3.0]), np.array([True, True]))


# --------------------------------------------------------------------------- models
def _synthetic_pairs(n_pairs=4):
    with tempfile.TemporaryDirectory() as td:
        write_shard(Path(td) / "npz", str(Path(td) / "jc"), "train", 0, 1,
                    [(f"{TRAIN_ALIASES[0]}_r0_c0", TRAIN_ALIASES[0], n_pairs)], seed=3)
        d = JudgeData("train", npz_dir=Path(td) / "npz", outcomes_prefix=str(Path(td) / "jc"))
    return d


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _synthetic_pairs(4)

    def _gnn(self):
        torch.manual_seed(0)
        g = self.d.pair_graph(0)
        return GnnJudge(fn_in=g.x.shape[1], fc=self.d.cand_x.shape[2])

    def test_output_shapes(self):
        d = self.d
        self.assertEqual(d.cand_x.shape, (4, K0, FC))
        cx = torch.from_numpy(d.cand_x)
        pooled = torch.from_numpy(np.stack([d.pooled(i) for i in range(4)]))
        self.assertEqual(tuple(pooled.shape), (4, K0, 2 * FN))
        mlp = PooledMLPJudge(fc=FC, fn=FN)
        self.assertEqual(tuple(mlp(cx, pooled).shape), (4, K0))
        batch = Batch.from_data_list([d.pair_graph(i) for i in range(4)])
        self.assertEqual(tuple(batch.cand_x.shape), (4, K0, FC))
        out = self._gnn()(batch)
        self.assertEqual(tuple(out.shape), (4, K0))
        self.assertTrue(torch.isfinite(out).all())

    def test_gnn_self_loops(self):
        m = GnnJudge(fn_in=FN + 4 + K0, fc=FC)
        convs = [mod for mod in m.modules() if isinstance(mod, GATv2Conv)]
        self.assertEqual(len(convs), 2)
        for c in convs:
            self.assertIs(c.add_self_loops, True)
            self.assertIs(c.concat, False)

    def test_gnn_node_permutation_invariant(self):
        m = self._gnn().eval()
        g = self.d.pair_graph(1)
        n = g.num_nodes
        perm = torch.from_numpy(np.random.default_rng(5).permutation(n))      # new node j = old perm[j]
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(n)
        g2 = g.clone()
        g2.x = g.x[perm]
        g2.edge_index = inv[g.edge_index]
        g2.cand_nodes = inv[g.cand_nodes]
        with torch.no_grad():
            a = m(Batch.from_data_list([g]))
            b = m(Batch.from_data_list([g2]))
        self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_all_not_found_pair_kept_and_harmless(self):
        """D038: an all-not-found pair stays in the data (fallback in Task 7); its graph is empty, the GNN
        still gives finite logits, the loss ignores it and rank_found returns []."""
        with tempfile.TemporaryDirectory() as td:
            write_shard(Path(td) / "npz", str(Path(td) / "jc"), "train", 0, 1,
                        [(f"{TRAIN_ALIASES[0]}_r0_c0", TRAIN_ALIASES[0], 3)], seed=4, none_found=(1,))
            d = JudgeData("train", npz_dir=Path(td) / "npz", outcomes_prefix=str(Path(td) / "jc"))
        self.assertEqual(len(d), 3)
        self.assertFalse(d.found[1].any())
        g = d.pair_graph(1)
        self.assertEqual(g.num_nodes, 0)
        self.assertTrue(np.all(d.pooled(1) == 0))
        torch.manual_seed(0)
        m = GnnJudge(fn_in=d.pair_graph(0).x.shape[1], fc=d.cand_x.shape[2]).eval()
        with torch.no_grad():
            out = m(Batch.from_data_list([d.pair_graph(i) for i in range(3)]))
            single0 = m(Batch.from_data_list([d.pair_graph(0)]))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float((out[0] - single0[0]).abs().max()), 1e-5)
        self.assertFalse(bool(informative(torch.from_numpy(d.success), torch.from_numpy(d.found))[1]))
        self.assertEqual(rank_found(out[1].numpy(), d.found[1]), [])

    def test_gnn_batch_equals_single(self):
        """Batching increments cand_nodes / cand_ptr correctly: batched logits = per-graph logits."""
        m = self._gnn().eval()
        gs = [self.d.pair_graph(i) for i in range(4)]
        batch = Batch.from_data_list(gs)
        # absolute cand_ptr offsets (review L1): each graph's block starts after the earlier graphs' cand_nodes
        starts = np.concatenate([[0], np.cumsum([g.cand_nodes.numel() for g in gs])[:-1]])
        np.testing.assert_array_equal(batch.cand_ptr.view(4, K0 + 1)[:, 0].numpy(), starts)
        self.assertEqual(int(batch.cand_ptr[-1]), batch.cand_nodes.numel())
        node_starts = np.concatenate([[0], np.cumsum([g.num_nodes for g in gs])[:-1]])
        for b, g in enumerate(gs):
            p = batch.cand_ptr.view(4, K0 + 1)[b]
            np.testing.assert_array_equal(batch.cand_nodes[p[0]:p[-1]].numpy(), g.cand_nodes.numpy() + node_starts[b])
        with torch.no_grad():
            full = m(batch)
            single = torch.cat([m(Batch.from_data_list([g])) for g in gs])
        self.assertLess(float((full - single).abs().max()), 1e-5)


# --------------------------------------------------------------------------- data
class TestData(_Tmp):
    def test_split_schema_mismatch_raises(self):
        from types import SimpleNamespace
        a = SimpleNamespace(variant_keys=list(KEYS), cand_names=list(CAND_FEATURES), node_names=list(NODE_FEATURES))
        b = SimpleNamespace(variant_keys=list(KEYS), cand_names=list(CAND_FEATURES), node_names=list(NODE_FEATURES))
        check_schema(a, b)
        sw = list(CAND_FEATURES)
        sw[1], sw[2] = sw[2], sw[1]
        b.cand_names = sw
        with self.assertRaises(ValueError):
            check_schema(a, b)
        b.cand_names, b.variant_keys = list(CAND_FEATURES), list(reversed(KEYS))
        with self.assertRaises(ValueError):
            check_schema(a, b)

    def test_train_set_has_no_val_location(self):
        self.write_set("train", TRAIN_ALIASES[:3])
        self.write_set("val", VAL_ALIASES[:2], seed=10)
        tr, va = self.load("train"), self.load("val")
        self.assertEqual(set(tr.aliases) & set(VAL_ALIASES), set())
        self.assertEqual(set(tr.aliases), set(TRAIN_ALIASES[:3]))
        self.assertTrue(set(va.aliases) <= set(VAL_ALIASES))
        check_schema(tr, va)
        for bad in ("test", "TEST", "train_oof"):
            with self.assertRaises(ValueError):
                self.load(bad)

    def test_val_alias_in_train_shard_raises(self):
        self.write_set("train", [TRAIN_ALIASES[0], VAL_ALIASES[0]])
        with self.assertRaisesRegex(ValueError, "val"):
            self.load("train")

    def test_incomplete_or_mixed_shards_raise(self):
        self.write_set("train", TRAIN_ALIASES[:1], n_sh=3)
        (self.npz / "cands_train_shard1of3.npz").unlink()
        with self.assertRaises(ValueError):
            self.load("train")
        self.write_set("val", VAL_ALIASES[:1], n_sh=2)
        write_shard(self.npz, self.prefix, "val", 0, 5, [("x_r0_c0", VAL_ALIASES[0], 2)], seed=1)
        with self.assertRaises(ValueError):
            self.load("val")
        with self.assertRaises(ValueError):                 # no shards at all
            JudgeData("train", npz_dir=self.dir / "empty", outcomes_prefix=str(self.dir / "none"))

    def test_outcomes_joined_by_pair_id(self):
        syn = self.write_set("train", TRAIN_ALIASES[:2], n_sh=1, pairs=4,
                             row_order=lambda n: list(reversed(range(n))))[0]
        d = self.load("train")
        want_s = np.array([p["success"] for _, _, T in syn for p in T["pairs"]], np.float32)
        want_f = np.array([p["found"] for _, _, T in syn for p in T["pairs"]], bool)
        self.assertEqual(d.success.dtype, np.float32)
        self.assertEqual(d.found.dtype, np.bool_)
        np.testing.assert_array_equal(d.success, want_s)
        np.testing.assert_array_equal(d.found, want_f)
        self.assertEqual(list(d.aliases), [a for _, a, T in syn for _ in T["pairs"]])

    def test_outcome_found_mismatch_raises(self):
        def flip(arrays, rows):
            rows[0][f"{KEYS[0]}|found"] = 0.0
            rows[0][f"{KEYS[0]}|success"] = 0.0
        write_shard(self.npz, self.prefix, "train", 0, 1, [("a_r0_c0", TRAIN_ALIASES[0], 2)], 0, tamper=flip)
        with self.assertRaises(ValueError):
            self.load("train")

    def test_node_ids_out_of_tile_raise(self):
        """Review L3: cand_nodes / start_node / goal_node must lie in [0, n_nodes(tile))."""
        def neg_cand(arrays, rows):
            arrays["cand_nodes"][0] = -1

        def big_cand(arrays, rows):
            arrays["cand_nodes"][0] = arrays["node_off"][1]          # = n_nodes of tile 0

        def big_goal(arrays, rows):
            arrays["goal_node"][0] = arrays["node_off"][1]

        for k, tamper in enumerate((neg_cand, big_cand, big_goal)):
            npz, pre = self.dir / f"n{k}", str(self.dir / f"p{k}")
            write_shard(npz, pre, "train", 0, 1, [("a_r0_c0", TRAIN_ALIASES[0], 2)], 0, tamper=tamper)
            with self.assertRaisesRegex(ValueError, "out of"):
                JudgeData("train", npz_dir=npz, outcomes_prefix=pre)

    def test_pair_graph_fields(self):
        syn = self.write_set("train", TRAIN_ALIASES[:1], n_sh=1, pairs=2)[0]
        d = self.load("train")
        T = syn[0][2]
        p = T["pairs"][1]
        g = d.pair_graph(1)
        union = np.unique(np.concatenate(p["cnodes"]))
        self.assertEqual(g.num_nodes, len(union))
        self.assertEqual(tuple(g.x.shape), (len(union), FN + 4 + K0))
        np.testing.assert_allclose(g.x[:, :FN].numpy(), T["node_x"][union])
        self.assertEqual(float(g.x[0, FN]), 1.0)                         # is_start (node 0 is in every corridor)
        self.assertEqual(float(g.x[-1, FN + 1]), 1.0)                    # is_goal (node n-1)
        ptr = g.cand_ptr.numpy()
        self.assertEqual(len(ptr), K0 + 1)
        for k in range(K0):
            got = union[g.cand_nodes[ptr[k]:ptr[k + 1]].numpy()]
            np.testing.assert_array_equal(np.sort(got), np.sort(p["cnodes"][k]))
            np.testing.assert_array_equal(g.x[:, FN + 4 + k].numpy(), np.isin(union, p["cnodes"][k]).astype(np.float32))
        ei = union[g.edge_index.numpy()]
        und = {tuple(e) for e in T["edges"].tolist() if e[0] in union and e[1] in union}
        self.assertEqual({(a, b) for a, b in ei.T.tolist()}, und | {(b, a) for a, b in und})
        self.assertEqual(g.edge_index.shape[1], 2 * len(und))
        np.testing.assert_array_equal(g.success.numpy(), p["success"].astype(np.float32))
        np.testing.assert_array_equal(g.found.numpy(), p["found"])
        pooled = d.pooled(1)
        k = 0
        nodes = T["node_x"][p["cnodes"][k]]
        np.testing.assert_allclose(pooled[k], np.concatenate([nodes.mean(0), nodes.max(0)]), rtol=1e-6)
        nf = int(np.flatnonzero(~p["found"])[0]) if (~p["found"]).any() else None
        if nf is not None:
            self.assertTrue(np.all(pooled[nf] == 0))

    def test_variants_and_drop_unc(self):
        self.write_set("train", TRAIN_ALIASES[:1], n_sh=1, pairs=3)
        full = self.load("train")
        sub = [KEYS[6], KEYS[0], KEYS[2]]
        d = self.load("train", variants=sub, drop_unc=True)
        self.assertEqual(d.variant_keys, [KEYS[0], KEYS[2], KEYS[6]])          # canonical order
        self.assertEqual(d.success.shape, (3, 3))
        np.testing.assert_array_equal(d.success, full.success[:, [0, 2, 6]])
        for c in UNC_CAND:
            self.assertNotIn(c, d.cand_names)
        for c in UNC_NODE:
            self.assertNotIn(c, d.node_names)
        self.assertNotIn(f"var:{KEYS[1]}", d.cand_names)
        self.assertEqual(len(d.cand_names), FC - 8 - 2)                         # review L4: 24 - 8 var - 2 unc
        self.assertEqual(len(d.node_names), FN - 2)
        self.assertEqual(len(UNC_CAND), 2)
        self.assertEqual(len(UNC_NODE), 2)
        self.assertEqual(d.cand_x.shape, (3, 3, len(d.cand_names)))
        self.assertEqual(d.pooled(0).shape, (3, 2 * (FN - len(UNC_NODE))))
        self.assertEqual(d.pair_graph(0).x.shape[1], FN - len(UNC_NODE) + 4 + 3)
        with self.assertRaises(ValueError):
            check_schema(full, d)
        with self.assertRaises(ValueError):
            self.load("train", variants=["nope|1|k1"])

    def test_standardiser_train_only(self):
        self.write_set("train", TRAIN_ALIASES[:2], n_sh=1, seed=1)
        self.write_set("val", VAL_ALIASES[:1], n_sh=1, seed=7)
        a, b = self.load("train"), self.load("val")
        a_node_mean = a.node_x.astype(np.float64).mean(0)
        a_cand_mean = a.cand_x.reshape(-1, a.cand_x.shape[2]).astype(np.float64).mean(0)
        st = Standardiser().fit(a)
        np.testing.assert_allclose(st.node_mean, a_node_mean, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(st.cand_mean, a_cand_mean, rtol=1e-6, atol=1e-7)
        before = {k: np.array(v, copy=True) for k, v in st.state_dict().items() if k.endswith(("mean", "std"))}
        b_raw = b.cand_x.copy()
        st.apply(b)
        for k, v in st.state_dict().items():
            if k in before:
                np.testing.assert_array_equal(np.asarray(v), before[k])
        np.testing.assert_allclose(b.cand_x, (b_raw - st.cand_mean) / st.cand_std, rtol=1e-5, atol=1e-6)
        with self.assertRaises(ValueError):                 # never twice
            st.apply(b)
        st2 = Standardiser().load_state_dict(st.state_dict())
        np.testing.assert_array_equal(st2.node_std, st.node_std)
        # a fit on a subset uses only that subset's pairs and tiles
        sub = a.subset(np.flatnonzero(a.aliases == TRAIN_ALIASES[0]))
        st3 = Standardiser().fit(sub)
        np.testing.assert_allclose(st3.cand_mean, sub.cand_x.reshape(-1, FC).astype(np.float64).mean(0), rtol=1e-6,
                                   atol=1e-7)
        # node statistics only from the subset's tiles (review M1: subset shares the full node_x)
        t = np.unique(sub.tile_idx)
        self.assertLess(len(t), len(a.node_off) - 1)
        rows = np.concatenate([np.arange(sub.node_off[i], sub.node_off[i + 1]) for i in t])
        np.testing.assert_allclose(st3.node_mean, sub.node_x[rows].astype(np.float64).mean(0), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(st3.node_std, sub.node_x[rows].astype(np.float64).std(0), rtol=1e-6, atol=1e-7)
        self.assertFalse(np.allclose(st3.node_mean, a.node_x.astype(np.float64).mean(0)))


if __name__ == "__main__":
    unittest.main()
