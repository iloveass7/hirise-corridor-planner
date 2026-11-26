"""
corridor_p0.py — Corridor P0 tests on the CNN-PREDICTED map (design and rules D026; plan
docs/superpowers/plans/2026-10-16-corridor-p0-tests.md).

Modes
  plan       every planner on every start–goal pair of one set (val: graphs_v3cnn + pipeline CNN;
             train: graphs_v3cnn_oof + the OOF fold CNN that never saw the location), every path
             scored on the TRUE map → <prefix>_<set>_shard<i>of<n>_per_pair.csv / _per_tile.csv
  aggregate  location-bootstrap summary for val7 / train26 / all33 and the D026 verdicts
             → <prefix>_summary.csv, _per_location.csv, _verdict.json
  timing     per-stage wall time on 350 pairs of --set (default val; P0c) → <prefix>_timing.csv / .json
             (today's stage names + canonical *_s fields, setting, busy check)

Planner keys (D026): oracle (true cost, full tile); true_k0/1/2 (k-ring corridor, true cost);
px (CNN cost, full tile; P0a); sp_path (superpixel polyline, CNN cost); sp_k0/1/2 (P0b);
oc_k0/1 (k-ring around the superpixels of the TRUE oracle path, CNN cost inside; P0d);
grid_k0/1/2 (uniform grid with the tile's region count; P0e).

Planning on the predicted map uses no DEM array: cost = pixel_cost_grid(prob, isfinite(prob)).

Cost settings (final-pipeline plan Task 2): --cost_family {base,scale,ucb_mc} / --cost_knob choose
the planning cost of px, sp_*, grid_*, oc_* via cost_pred_for (src/planning/risk_costs.py); the
oracle and true_* keep the TRUE cost. base / 1.0 (default) is today's cost bit for bit. Every row
and the shard meta (<prefix>_..._meta.json) record the setting, graph dir, CNN set + checkpoint
sha256 and the graphs' budget_scale / allocation. --keys computes only the listed planner keys
(the oracle is always searched internally for regret). Timing mode refuses to run while another
python GPU / pipeline job is alive (unless --force_timing) and records the check in its json.

Run from project root:
    python scripts/corridor_p0.py --mode plan --set val --num_shards 5 --shard_index 0 \
        --out_prefix results/tables/corridor_p0
    python scripts/corridor_p0.py --mode aggregate --out_prefix results/tables/corridor_p0
    python scripts/corridor_p0.py --mode timing --out_prefix results/tables/corridor_p0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.cnn_maps import CNN_SETS, CnnMapper, ckpt_for_location, cnn_input_image
from src.evaluation.path_scoring import pixel_cost_grid, score_path
from src.planning.astar import load_planning_config
from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, grid_partition,
                                   mcp_search, polyline, regions_on_points)
from src.planning.risk_costs import cautious_cost, risk_map, scale_mult

SETS = {
    "val": dict(split="val", manifest="data/processed/tile_manifest_physical_v3_val.csv",
                pairs="results/pairs/pairs_val.csv", graph_dir="data/processed/graphs_v3cnn"),
    "train": dict(split="train", manifest="data/processed/tile_manifest_physical_v3_train.csv",
                    pairs="results/pairs/pairs_train_oof_p0.csv", graph_dir="data/processed/graphs_v3cnn_oof"),
    # final test only (--final_test); graph_dir has no default and must come from --graph_dir
    "test": dict(split="test", manifest="data/processed/tile_manifest_physical_v3_test.csv",
                 pairs="results/pairs/pairs_test.csv", graph_dir=None),
}
REF_ORACLE = "results/tables/phase2_val_per_pair.csv"      # val oracle costs (E015) for a check
COARSE = ("true", "sp", "grid")
KS = (0, 1, 2)
KEYS = (["oracle", "px", "sp_path"] + [f"{p}_k{k}" for p in COARSE for k in KS] + ["oc_k0", "oc_k1"])
METRICS = ["found", "success", "success_strict", "cost_true", "rel_regret", "hazard_len_m",
           "length_ratio", "area_px", "expansions", "search_s", "length_m"]   # length_m appended last (R1)
MISREGISTERED, POLAR = "Canyon Walls_059382", "Polar_057851"
COST_FAMILIES = ("base", "scale", "ucb_mc")
MC_PASSES, MC_SEED = 10, 0                                # ucb_mc: MC-dropout passes (as E032)
BUSY_CMDLINE = re.compile(r"precompute_graphs|corridor_p0|train_")

# D026 thresholds (owner-approved 2026-10-16)
Q1_H_MIN = 0.05
Q2_MARGIN, Q2_CI_MIN = -0.01, -0.02
Q3A_MIN, Q3A_MIN_LOCS = 0.03, 5
Q3B_MARGIN, Q3B_AREA = 0.01, 0.6
Q4_SPEEDUP, Q4_BREAKEVEN = 3.0, 20.0
Q5_SUCC, Q5_AREA_LO, Q5_AREA_HI = 0.01, 0.9, 1.1
NODE_MEAN_TOL = 1e-3


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- per tile
def tile_ckpt(rec, cfg, cnn_set="e019", allow_test=False):
    """Leak-safe CNN checkpoint of this tile's location in the chosen CNN set (D043)."""
    return ckpt_for_location(rec["alias"], cfg["split"], cnn_set=cnn_set, allow_test=allow_test)


def resolve_cfg(set_name, graph_dir=None, manifest=None, pairs=None):
    """SETS entry; ``graph_dir`` (CLI --graph_dir) overrides its stored-graph directory."""
    cfg = dict(SETS[set_name])
    if graph_dir:
        cfg["graph_dir"] = graph_dir
    if manifest:
        cfg["manifest"] = manifest
    if pairs:
        cfg["pairs"] = pairs
    return cfg


def cost_pred_for(T, mapper, ckpt, family, knob, params, mc=None):
    """Planning cost of one cost setting on the CNN map (D028 families via risk_costs).

    base / scale : cautious_cost(T["prob"], params, scale_mult(family, knob)); base, 1.0 equals
                   pixel_cost_grid(prob, isfinite(prob), params) bit for bit (today's cost_pred).
    ucb_mc       : MC-dropout stack (mapper.prob_mc(T["cnn_image"], ckpt, n=10, seed=0), or ``mc`` if
                   given) -> p_mc = mean, s_mc = std over passes; cautious_cost(risk_map("ucb_mc",
                   {p_mc, s_mc}, knob), params, 1.0).
    """
    if family in ("base", "scale"):
        return cautious_cost(T["prob"], params, scale_mult(family, knob))
    if family == "ucb_mc":
        if mc is None:
            mc = mapper.prob_mc(T.get("cnn_image", T["image"]), ckpt, n=MC_PASSES, seed=MC_SEED)
        maps = {"p_mc": mc.mean(0), "s_mc": mc.std(0)}
        return cautious_cost(risk_map("ucb_mc", maps, knob), params, 1.0)
    raise ValueError(f"cost family {family!r} not in {COST_FAMILIES}")


def is_default_setting(family, knob):
    return family == "base" and float(knob) == 1.0


@lru_cache(maxsize=None)
def ckpt_sha256(ckpt):
    """sha256 of a checkpoint file (cached per path)."""
    h = hashlib.sha256()
    with open(_abs(ckpt), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def graph_setting(graph_stats):
    """(budget_scale, allocation, defaulted) of a stored graph; graphs built before Task 1 lack the
    keys -> 1.0 / "adaptive" (defaulted=True)."""
    gs = graph_stats or {}
    defaulted = "budget_scale" not in gs or "allocation" not in gs
    return float(gs.get("budget_scale", 1.0)), str(gs.get("allocation", "adaptive")), defaulted


def load_tile(cfg, rec, stem, mapper, params, cnn_set="e019", cost_family="base", cost_knob=1.0,
              allow_test=False):
    d = torch.load(str(_abs(cfg["graph_dir"]) / cfg["split"] / f"{stem}.pt"), weights_only=False)
    if (d.graph_stats or {}).get("use_target_for_slic") is not False:
        sys.exit(f"{stem}: graph not built leak-free (D017)")
    risk = np.load(rec["risk_npy"]).astype(np.float32)
    valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
    hazard = np.load(rec["hazard_npy"])
    image = np.load(rec["image_npy"]).astype(np.float32)
    cnn_image = cnn_input_image(rec, cfg["split"], cnn_set)    # 512 px image, or the 1024 px native tile
    ckpt = tile_ckpt(rec, cfg, cnn_set, allow_test)
    prob = mapper.prob(cnn_image, ckpt)
    pm = d.pixel_membership.numpy().astype(np.int64)
    n = int(pm.max()) + 1
    mean = np.bincount(pm.ravel(), prob.astype(np.float64).ravel(), n) / np.bincount(pm.ravel(), minlength=n)
    diff = float(np.abs(mean - d.x[:, 5].numpy()).max())
    if diff > NODE_MEAN_TOL:
        sys.exit(f"{stem}: CNN map does not reproduce stored node means (max |Δ| {diff:.2e})")
    T = dict(pm=pm, n=n, prob=prob, hazard=hazard, valid=valid, image=image, cnn_image=cnn_image,
             cost_true=pixel_cost_grid(risk, valid, params),
             cost_pred=pixel_cost_grid(prob, np.isfinite(prob), params),
             px_m=float(rec.get("pixel_size_m") or 1.0), node_mean_diff=diff,
             ckpt=ckpt, graph_stats=dict(d.graph_stats or {}))
    if not is_default_setting(cost_family, cost_knob):     # after the node-mean check on the plain map
        T["cost_pred"] = cost_pred_for(T, mapper, ckpt, cost_family, cost_knob, params)
    return T


def score(row, key, path, T, c_or, len_or, area, exp, secs):
    if path is None:
        row.update({f"{key}|{m}": float("nan") for m in METRICS})
        row[f"{key}|found"] = 0.0
        return None
    s = score_path(path, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
    row.update({f"{key}|found": 1.0, f"{key}|success": s["success"],
                f"{key}|success_strict": s["success_strict"], f"{key}|cost_true": s["cost"],
                f"{key}|rel_regret": (s["cost"] - c_or) / c_or if c_or else float("nan"),
                f"{key}|hazard_len_m": s["hazard_len_m"],
                f"{key}|length_ratio": s["length_px"] / len_or if len_or else float("nan"),
                f"{key}|area_px": area, f"{key}|expansions": exp, f"{key}|search_s": secs,
                f"{key}|length_m": s["length_px"] * T["px_m"]})
    return s


def parse_keys(text):
    """--keys "a,b,c" -> list of planner keys (None -> all keys); unknown keys exit."""
    if text is None:
        return None
    keys = [k.strip() for k in text.split(",") if k.strip()]
    bad = [k for k in keys if k not in KEYS]
    if bad or not keys:
        sys.exit(f"--keys: unknown or empty planner keys {bad} (choose from {KEYS})")
    return keys


def coarse_needed(keys):
    """(coarse graphs to build, coarse graphs to search) for the requested planner keys, in COARSE
    order; oc_k* only need the superpixel adjacency (the "sp" graph is built, not searched)."""
    if keys is None:
        return COARSE, COARSE
    sel = set(keys)
    search = tuple(p for p in COARSE if any(f"{p}_k{k}" in sel for k in KS) or (p == "sp" and "sp_path" in sel))
    build = tuple(p for p in COARSE if p in search or (p == "sp" and sel & {"oc_k0", "oc_k1"}))
    return build, search


def plan_pair(T, cgs, s, g, keys=None, oracle_out=None):
    """Planners for one pair → row dict (without pair metadata). ``keys`` None = all keys (today's
    row exactly); otherwise only the listed keys (+ the coarse-level columns of the coarse graphs
    they search). The oracle is always searched: every key's regret needs its cost; its true cost
    goes to ``oracle_out["cost"]`` when a dict is given."""
    sel = set(KEYS) if keys is None else set(keys)
    _, search = coarse_needed(None if keys is None else sorted(sel))
    row = {}
    H, W = T["pm"].shape
    o = mcp_search(T["cost_true"], s, g)
    so = score_path(o.path, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
    c_or, len_or = so["cost"], so["length_px"]
    if oracle_out is not None:
        oracle_out["cost"] = c_or
    score(row if "oracle" in sel else {}, "oracle", o.path, T, c_or, len_or, H * W, o.expansions, o.seconds)
    if "px" in sel:
        px = mcp_search(T["cost_pred"], s, g)
        spx = score(row, "px", px.path, T, c_or, len_or, H * W, px.expansions, px.seconds)
        row["px|haz_mean_prob"] = float("nan")
        if spx is not None and spx["success"] == 0.0:
            rr, cc = np.array(px.path).T
            hz = (T["hazard"][rr, cc] > 0) & T["valid"][rr, cc]
            row["px|haz_mean_prob"] = float(T["prob"][rr[hz], cc[hz]].mean())
    for name, cg, cost in cgs:
        if name not in search:
            continue
        ks = [k for k in KS if f"{name}_k{k}" in sel]
        t0 = time.perf_counter()
        nodes = coarse_path(cg, s, g)
        t_c = time.perf_counter() - t0
        row[f"{name}|coarse_s"] = t_c
        if nodes is None:
            for k in ks:
                score(row, f"{name}_k{k}", None, T, c_or, len_or, 0, 0, 0)
            continue
        pts = polyline(cg, nodes, s, g)
        row[f"{name}|n_hops"] = len(nodes) - 1
        if name == "sp" and "sp_path" in sel:
            score(row, "sp_path", pts, T, c_or, len_or, float("nan"), float("nan"), t_c)
        seed = regions_on_points(cg.pm, pts)
        for k in ks:
            m = corridor_mask(cg.pm, cg.nbr, seed, k)
            r = mcp_search(cost, s, g, m)
            score(row, f"{name}_k{k}", r.path, T, c_or, len_or, int(m.sum()), r.expansions, r.seconds)
    ks_oc = [k for k in (0, 1) if f"oc_k{k}" in sel]
    if ks_oc:
        rr, cc = np.array(o.path).T
        seed = set(np.unique(T["pm"][rr, cc]).tolist())
        nbr = {name: cg for name, cg, _ in cgs}["sp"].nbr  # superpixel adjacency
        for k in ks_oc:
            m = corridor_mask(T["pm"], nbr, seed, k)
            r = mcp_search(T["cost_pred"], s, g, m)
            score(row, f"oc_k{k}", r.path, T, c_or, len_or, int(m.sum()), r.expansions, r.seconds)
    return row


def build_coarse(T, names=COARSE):
    """Coarse graphs ``names`` (subset of COARSE, kept in COARSE order) of one tile."""
    out = []
    if "true" in names:
        out.append(("true", build_coarse_graph(T["pm"], T["cost_true"])))
    if "sp" in names:
        out.append(("sp", build_coarse_graph(T["pm"], T["cost_pred"])))
    if "grid" in names:
        out.append(("grid", build_coarse_graph(grid_partition(T["pm"].shape, T["n"]), T["cost_pred"])))
    return out


def n_grid_cells(T, cgs):
    cgd = {name: cg for name, cg, _ in cgs}
    pm_grid = cgd["grid"].pm if "grid" in cgd else grid_partition(T["pm"].shape, T["n"])
    return int(pm_grid.max()) + 1


def read_set(cfg):
    with open(_abs(cfg["manifest"])) as f:
        man = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}
    pairs = defaultdict(list)
    with open(_abs(cfg["pairs"])) as f:
        for r in csv.DictReader(f):
            pairs[r["stem"]].append(r)
    return man, pairs


def plan_stems(pairs, num_shards, shard_index, max_tiles=None):
    """Tiles of one plan-mode shard: sorted stems [shard_index::num_shards], then the first max_tiles."""
    stems = sorted(pairs)[shard_index::num_shards]
    if max_tiles is not None:
        stems = stems[:max_tiles]
    return stems


def timing_stems(pairs, per_location, max_tiles=None):
    """Timing-mode tiles: per location (sorted aliases) up to per_location stems drawn without replacement
    by one default_rng(0) shared over locations, then the first max_tiles."""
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


def run_plan(args):
    cfg = resolve_cfg(args.set, args.graph_dir, args.manifest, args.pairs)
    prefix = f"{args.out_prefix}_{args.set}_shard{args.shard_index}of{args.num_shards}"
    out = Path(f"{prefix}_per_pair.csv")
    if out.exists() and "smoke" not in args.out_prefix:
        sys.exit(f"Refusing to overwrite {out}")
    if args.max_tiles is not None and "smoke" not in args.out_prefix:
        sys.exit("--max_tiles needs 'smoke' in --out_prefix")
    params = load_planning_config()
    man, pairs = read_set(cfg)
    ref = {}
    if cfg["split"] == "val":
        with open(_abs(REF_ORACLE)) as f:
            ref = {r["pair_id"]: float(r["oracle|cost"]) for r in csv.DictReader(f)}
    stems = plan_stems(pairs, args.num_shards, args.shard_index, args.max_tiles)
    keys = parse_keys(args.keys)
    build, _ = coarse_needed(keys)
    mapper = CnnMapper()
    rows, tiles = [], []
    setting, ckpts, graph_set = None, {}, None
    t_start = time.time()
    for t_idx, stem in enumerate(stems):
        rec = man[stem]
        T = load_tile(cfg, rec, stem, mapper, params, args.cnn_set, args.cost_family, args.cost_knob,
                      allow_test=args.final_test)
        bs, alloc, defaulted = graph_setting(T["graph_stats"])
        if graph_set is None:                                  # read from the first graph
            graph_set = (bs, alloc, defaulted)
        elif (bs, alloc) != graph_set[:2]:
            sys.exit(f"{stem}: graph budget_scale/allocation {(bs, alloc)} != first graph's {graph_set[:2]}")
        ckpts[T["ckpt"]] = ckpt_sha256(T["ckpt"])
        if setting is None:
            setting = run_setting(args, cfg, graph_set)
        cgs = [(name, cg, T["cost_true"] if name == "true" else T["cost_pred"]) for name, cg in build_coarse(T, build)]
        n_grid = n_grid_cells(T, cgs)
        for p in pairs[stem]:
            s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            row = {"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"], "split": cfg["split"],
                   "difficulty": p["difficulty"], "n_regions": T["n"],
                   "n_grid_cells": n_grid}
            oracle = {}
            row.update(plan_pair(T, cgs, s, g, keys, oracle))
            if ref:                                            # E015 check (oracle is searched for every key set)
                rc = ref[p["pair_id"]]
                if abs(oracle["cost"] - rc) > 1e-9 * max(rc, 1e-12):
                    sys.exit(f"{p['pair_id']}: oracle cost {oracle['cost']} != E015 {rc}")
            row.update(setting)
            row["cnn_ckpt_sha256"] = ckpts[T["ckpt"]]
            rows.append(row)
        tiles.append({"stem": stem, "alias": rec["alias"], "split": cfg["split"], "n_regions": T["n"],
                      "n_grid_cells": n_grid, "node_mean_diff": T["node_mean_diff"],
                      "n_pairs": len(pairs[stem]), **setting, "cnn_ckpt_sha256": ckpts[T["ckpt"]]})
        if (t_idx + 1) % 25 == 0 or t_idx + 1 == len(stems):
            el = time.time() - t_start
            print(f"{t_idx + 1}/{len(stems)} tiles | {el / 60:.1f} min | ETA "
                  f"{el / (t_idx + 1) * (len(stems) - t_idx - 1) / 60:.1f} min", flush=True)
    write_csv(f"{prefix}_per_pair.csv", rows)
    write_csv(f"{prefix}_per_tile.csv", tiles)
    meta = {**(setting or run_setting(args, cfg, (1.0, "adaptive", True))),
            "budget_scale_allocation_defaulted": bool(graph_set[2]) if graph_set else None,
            "cnn_ckpt_sha256": ckpts, "keys": keys if keys is not None else list(KEYS),
            "keys_flag": args.keys, "set": args.set, "split": cfg["split"], "manifest": cfg["manifest"],
            "pairs": cfg["pairs"], "num_shards": args.num_shards, "shard_index": args.shard_index,
            "max_tiles": args.max_tiles, "n_tiles": len(stems), "n_pairs": len(rows),
            "wall_s": time.time() - t_start, "argv": sys.argv,
            "env": {"python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "device": str(mapper.device),
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    Path(f"{prefix}_meta.json").write_text(json.dumps(meta, indent=2))


def run_setting(args, cfg, graph_set):
    """Per-row / meta provenance of one run (cost setting, graphs, CNN set)."""
    bs, alloc, _ = graph_set
    return {"cost_family": args.cost_family, "cost_knob": float(args.cost_knob), "setting_name": args.setting_name,
            "graph_dir": str(cfg["graph_dir"]), "cnn_set": args.cnn_set, "budget_scale": bs, "allocation": alloc}


# --------------------------------------------------------------------------- aggregate
def _f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", "nan", None) else float("nan")


class LocStats:
    """Per-location sums of one metric; pooled (pair-weighted) mean and location bootstrap."""

    def __init__(self, rows, key, locs, W):
        lid = {a: i for i, a in enumerate(locs)}
        v = np.array([_f(r, key) for r in rows])
        loc = np.array([lid[r["alias"]] for r in rows], dtype=np.int64)
        ok = np.isfinite(v)
        self.s = np.bincount(loc[ok], v[ok], len(locs))
        self.c = np.bincount(loc[ok], minlength=len(locs)).astype(float)
        self.W = W

    @property
    def mean(self):
        return float(self.s.sum() / max(self.c.sum(), 1))

    @property
    def boot(self):
        return (self.W @ self.s) / np.maximum(self.W @ self.c, 1)

    @property
    def per_loc(self):
        return self.s / np.maximum(self.c, 1)


def evaluate_set(rows, timing):
    from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p
    locs = sorted({r["alias"] for r in rows})
    W = boot_weights(len(locs), 2000, np.random.default_rng(0))
    S = {k: LocStats(rows, f"{k}|success", locs, W) for k in KEYS}
    area = {k: float(np.nanmedian([_f(r, f"{k}|area_px") for r in rows])) for k in KEYS}

    def diff(a, b):
        d = S[a].boot - S[b].boot
        lo, hi = ci(d)
        pl = S[a].per_loc - S[b].per_loc
        return {"value": S[a].mean - S[b].mean, "ci_lo": lo, "ci_hi": hi,
                "n_loc_positive": int((pl > 0).sum()), "n_loc": len(locs), "wilcoxon_p": wilcoxon_p(pl)}

    v = {"locations": locs, "n_pairs": len(rows)}
    H = S["oracle"].boot - S["px"].boot
    v["Q1"] = {"S_or": S["oracle"].mean, "S_px": S["px"].mean, "H": S["oracle"].mean - S["px"].mean,
               "ci_lo": ci(H)[0], "ci_hi": ci(H)[1]}
    v["Q1"]["label"] = "headroom_small" if v["Q1"]["H"] < Q1_H_MIN else "headroom_open"
    q2 = diff("sp_k1", "px")
    q2["label"] = "kring_sufficient" if (q2["value"] >= Q2_MARGIN and q2["ci_lo"] >= Q2_CI_MIN) else "kring_loses"
    v["Q2"] = q2
    best_oc = max(("oc_k0", "oc_k1"), key=lambda k: S[k].mean)
    best_k = max((f"sp_k{k}" for k in KS), key=lambda k: S[k].mean)
    q3a = diff(best_oc, best_k)
    q3a.update({"best_oc": best_oc, "best_kring": best_k})
    v["Q3a"] = q3a                                         # label set by caller (needs val7 count)
    s0, s1, soc0 = S["sp_k0"].mean, S["sp_k1"].mean, S["oc_k0"].mean
    a_ratio = area["oc_k0"] / area["sp_k1"] if area["sp_k1"] else float("nan")
    v["Q3b"] = {"S_0": s0, "S_1": s1, "S_oc0": soc0, "A_oc0": area["oc_k0"], "A_1": area["sp_k1"],
                "area_ratio": a_ratio,
                "label": "r1_efficiency_room" if (s0 < s1 - Q3B_MARGIN and soc0 >= s1 - Q3B_MARGIN
                                                  and a_ratio <= Q3B_AREA) else "none"}
    q5 = diff("sp_k1", "grid_k1")
    q5["area_ratio"] = area["sp_k1"] / area["grid_k1"] if area["grid_k1"] else float("nan")
    if abs(q5["value"]) < Q5_SUCC and Q5_AREA_LO <= q5["area_ratio"] <= Q5_AREA_HI:
        q5["label"] = "grid_equivalent"
    else:
        q5["label"] = "superpixel_better" if q5["value"] > 0 else "grid_better"
    v["Q5"] = q5
    if timing:
        v["Q4"] = timing
    table = []
    for k in KEYS:
        b = S[k].boot
        lo, hi = ci(b)
        table.append({"method": k, "success": S[k].mean, "ci_lo": lo, "ci_hi": hi,
                      "success_strict": LocStats(rows, f"{k}|success_strict", locs, W).mean,
                      "rel_regret_median": float(np.nanmedian([_f(r, f"{k}|rel_regret") for r in rows])),
                      "rel_regret_p90": float(np.nanquantile([_f(r, f"{k}|rel_regret") for r in rows], 0.9)),
                      "hazard_len_m_mean": LocStats(rows, f"{k}|hazard_len_m", locs, W).mean,
                      "length_ratio_median": float(np.nanmedian([_f(r, f"{k}|length_ratio") for r in rows])),
                      "area_share_median": area[k] / (512 * 512),
                      "expansions_median": float(np.nanmedian([_f(r, f"{k}|expansions") for r in rows])),
                      "search_ms_median": 1000 * float(np.nanmedian([_f(r, f"{k}|search_s") for r in rows])),
                      "found": LocStats(rows, f"{k}|found", locs, W).mean, "n_pairs": len(rows)})
    per_loc = [{"location": a, **{k: float(S[k].per_loc[i]) for k in KEYS}} for i, a in enumerate(locs)]
    return v, table, per_loc


def timing_q4(prefix):
    p = Path(f"{prefix}_timing.json")
    if not p.exists():
        return None
    t = json.loads(p.read_text())["median_s"]
    denom = t["px_full"] - t["coarse_search"] - t["corridor_k1"]
    speed = t["px_full"] / (t["coarse_search"] + t["corridor_k1"])
    nstar = t["graph_build_noCNN"] / denom if denom > 0 else float("inf")
    nstar_cons = (t["graph_build_noCNN"] + t["coarse_graph"]) / denom if denom > 0 else float("inf")
    return {"speedup": speed, "break_even_queries": nstar, "break_even_incl_coarse_graph": nstar_cons,
            "label": "efficiency_claim" if (speed >= Q4_SPEEDUP and nstar <= Q4_BREAKEVEN) else "no_efficiency_claim"}


def run_aggregate(args):
    import warnings
    warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)   # sp_path has no area/expansions
    prefix = args.out_prefix
    outs = [Path(f"{prefix}_{s}") for s in ("summary.csv", "per_location.csv", "verdict.json")]
    if any(p.exists() for p in outs) and not args.overwrite_aggregate:
        sys.exit(f"Refusing to overwrite {prefix}_summary/per_location/verdict (use --overwrite_aggregate "
                 "only to add the timing verdict)")
    rows = []
    for f in sorted(Path(prefix).parent.glob(f"{Path(prefix).name}_*_shard*_per_pair.csv")):
        rows += list(csv.DictReader(open(f)))
    by_set = {"val7": [r for r in rows if r["split"] == "val"],
              "train26": [r for r in rows if r["split"] == "train"]}
    by_set["all33"] = by_set["val7"] + by_set["train26"]
    timing = timing_q4(prefix)
    verdict, summary, per_loc_rows = {"thresholds": {k: v for k, v in globals().items() if k[:2] in ("Q1", "Q2", "Q3", "Q4", "Q5")}}, [], []
    subsets = {"all": lambda r: True, "easy": lambda r: r["difficulty"] == "easy",
               "hard": lambda r: r["difficulty"] == "hard",
               "no_canyon_walls": lambda r: r["alias"] != MISREGISTERED, "polar_only": lambda r: r["alias"] == POLAR}
    for name, rs in by_set.items():
        if not rs:
            continue
        for sub, f in subsets.items():
            sel = [r for r in rs if f(r)]
            if not sel:
                continue
            v, table, per_loc = evaluate_set(sel, timing)
            summary += [{"set": name, "subset": sub, **t} for t in table]
            if sub == "all":
                verdict[name] = v
                per_loc_rows += [{"set": name, **p} for p in per_loc]
    val7 = verdict.get("val7")
    for name in ("all33", "val7", "train26"):
        v = verdict.get(name)
        if not v:
            continue
        q = v["Q3a"]
        n_pos_val = val7["Q3a"]["n_loc_positive"] if val7 else 0
        q["n_val_loc_positive"] = n_pos_val
        q["label"] = "r1_accuracy_room" if (q["value"] >= Q3A_MIN and q["ci_lo"] > 0
                                            and n_pos_val >= Q3A_MIN_LOCS) else "none"
    if "all33" in verdict and val7:
        a = verdict["all33"]
        agree = {qq: bool(np.sign(a[qq]["value"]) == np.sign(val7[qq]["value"])) for qq in ("Q2", "Q3a", "Q5")}
        agree["Q1"] = bool(np.sign(a["Q1"]["H"]) == np.sign(val7["Q1"]["H"]))
        agree["Q3b"] = a["Q3b"]["label"] == val7["Q3b"]["label"]
        verdict["val7_sign_agreement"] = agree
        verdict["final"] = {qq: (a[qq]["label"] if agree.get(qq, True) else "unstable")
                            for qq in ("Q1", "Q2", "Q3a", "Q3b", "Q5")}
        if timing:
            verdict["final"]["Q4"] = timing["label"]
    Path(f"{prefix}_verdict.json").write_text(json.dumps(verdict, indent=2, default=float))
    write_csv(f"{prefix}_summary.csv", summary)
    write_csv(f"{prefix}_per_location.csv", per_loc_rows)
    print(json.dumps(verdict.get("final", {}), indent=2))


# --------------------------------------------------------------------------- timing
def _process_probe():
    """Raw machine state for the timing busy check: nvidia-smi compute apps, all processes
    (pid, name, command line) via psutil, CPU load over 1 s. Module-level so tests can replace it."""
    import psutil
    gpu_apps, err = [], None
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            err = f"nvidia-smi rc {out.returncode}: {out.stderr.strip()[:300]}"
        for line in out.stdout.splitlines():
            if not line.strip():
                continue
            pid_s, _, name = line.partition(",")
            try:
                pid = int(pid_s.strip())
            except ValueError:
                pid = None
            gpu_apps.append({"pid": pid, "name": name.strip()})
    except (OSError, subprocess.SubprocessError) as e:
        err = f"nvidia-smi failed: {e!r}"
    procs = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        info = p.info
        procs.append({"pid": info["pid"], "name": info.get("name") or "",
                      "cmdline": " ".join(info.get("cmdline") or [])})
    return {"gpu_apps": gpu_apps, "procs": procs, "cpu_percent": psutil.cpu_percent(interval=1.0),
            "nvidia_smi_error": err}


def _self_chain():
    """PIDs of this process and all its ancestors (conda run wrappers are python processes too)."""
    pids = {os.getpid()}
    try:
        import psutil
        pids |= {a.pid for a in psutil.Process(os.getpid()).parents()}
    except Exception:                                      # noqa: BLE001 — best effort, own PID always kept
        pass
    return pids


def busy_check():
    """Another python process on the GPU (nvidia-smi; on Windows it also lists GUI apps, so only
    names containing "python" count) or another pipeline job (python with precompute_graphs /
    corridor_p0 / train_ in its command line), excluding this process and its ancestors."""
    probe = _process_probe()
    excl = _self_chain()
    gpu_py = [a for a in probe["gpu_apps"] if "python" in (a.get("name") or "").lower() and a.get("pid") not in excl]
    jobs = [p for p in probe["procs"] if "python" in (p.get("name") or "").lower() and p.get("pid") not in excl
            and BUSY_CMDLINE.search(p.get("cmdline") or "")]
    reasons = ([f"python GPU process pid {a['pid']} {a['name']}" for a in gpu_py]
               + [f"python job pid {p['pid']}: {p['cmdline'][:200]}" for p in jobs])
    return {"busy": bool(reasons), "reasons": reasons, "gpu_python_others": gpu_py, "python_job_others": jobs,
            "gpu_compute_apps": probe["gpu_apps"], "nvidia_smi_error": probe.get("nvidia_smi_error"),
            "cpu_percent_1s": probe.get("cpu_percent"), "n_processes": len(probe["procs"]),
            "excluded_pids": sorted(excl), "cmdline_pattern": BUSY_CMDLINE.pattern,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def timing_preflight(args):
    """Busy check at the start of timing mode; refuses (SystemExit) on a busy machine unless
    --force_timing. Returns the check (written into the timing json)."""
    chk = busy_check()
    chk["forced"] = bool(args.force_timing)
    if chk["busy"] and not args.force_timing:
        sys.exit("timing refused, machine busy: " + "; ".join(chk["reasons"])
                 + " (use --force_timing to time anyway; the check is recorded in the json)")
    return chk


def _synced(out):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out


# canonical name -> existing stage measured identically (R2: mapped, not timed twice)
CANONICAL = {"graph_build_s": "graph_build_noCNN", "coarse_graph_s": "coarse_graph",
             "coarse_search_s": "coarse_search", "corridor_k1_s": "corridor_k1", "px_full_s": "px_full",
             "segment_s": "segment_only"}


def partition_kwargs(gcfg, budget_scale, allocation):
    """Partition arguments shared by build_graph and segment_only, so both see exactly the same values."""
    return dict(flat_threshold=float(gcfg.get("flat_threshold", 0.25)),
                hazard_threshold=float(gcfg.get("hazard_threshold", 0.60)),
                allocation_mode=gcfg.get("allocation_mode", "continuous"), gamma=gcfg.get("gamma", 1.5),
                n_min=gcfg.get("n_min", 1), n_max=gcfg.get("n_max", 4),
                compactness=gcfg.get("compactness", 10.0), budget_scale=budget_scale, allocation=allocation)


def segment_only(image, prob, pkw):
    """The superpixel partition alone: the adaptive_slic_segmentation call build_graph makes (driven by the CNN map,
    leak-free), without the 11 GNN node features and KNN edges build_graph adds. The corridor planner only reads the
    partition; build_coarse_graph derives its own region adjacency from it (owner 2026-11-07: lean pipeline)."""
    from src.graph.adaptive_slic import adaptive_slic_segmentation
    labels, _, _ = adaptive_slic_segmentation(prob, image, **pkw)
    return np.asarray(labels, np.int64)


def run_timing(args):
    from src.graph.graph_builder import build_graph
    from src.planning.astar_effort import astar_count          # the E030 engine (scripts/astar_p0c.py)
    import yaml
    prefix = args.out_prefix
    if Path(f"{prefix}_timing.json").exists():
        sys.exit("Refusing to overwrite timing outputs")
    checks = timing_preflight(args)
    cfg = resolve_cfg(args.set, args.graph_dir, args.manifest, args.pairs)
    params = load_planning_config()
    gcfg = (yaml.safe_load(open(_abs("configs/gnn.yaml"))) or {}).get("graph", {})
    man, pairs = read_set(cfg)
    chosen = timing_stems(pairs, args.timing_per_location, args.max_tiles)
    d0 = torch.load(str(_abs(cfg["graph_dir"]) / cfg["split"] / f"{chosen[0]}.pt"), weights_only=False)
    graph_set = graph_setting(d0.graph_stats)                  # budget_scale / allocation of the first graph
    budget_scale, allocation, _ = graph_set
    gpu = CnnMapper("cuda") if torch.cuda.is_available() else None
    torch.set_num_threads(1)
    cpu = CnnMapper("cpu")
    run_mapper = gpu or cpu                                    # the run's device (plan mode: CnnMapper() = auto)
    stages = ["cnn_gpu", "cnn_cpu", "graph_build_noCNN", "coarse_graph", "coarse_search",
              "corridor_k0", "corridor_k1", "corridor_k2", "px_full", "segment_only"]
    pkw = partition_kwargs(gcfg, budget_scale, allocation)
    seg_same = 0
    rec_t = {k: [] for k in stages}
    extra = {"astar_full_s": []}
    if args.cost_family == "ucb_mc":
        extra["cnn_mc_s"] = []
    ckpts = {}

    def med(fn, reps=args.repeats):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            out = fn()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts)), out

    first = True
    for stem in chosen:
        rec = man[stem]
        image = np.load(rec["image_npy"]).astype(np.float32)       # 512 px: SLIC / graph build / segment_only
        cnn_image = cnn_input_image(rec, cfg["split"], args.cnn_set)   # the CNN input
        ck = tile_ckpt(rec, cfg, args.cnn_set, args.final_test)
        ckpts[ck] = ckpt_sha256(ck)
        if first:                                          # warm-up (model load, CUDA init)
            if gpu:
                _synced(gpu.prob(cnn_image, ck))
            cpu.prob(cnn_image, ck)
            first = False
        if gpu:
            t, prob = med(lambda: _synced(gpu.prob(cnn_image, ck)))
            rec_t["cnn_gpu"].append(t)
        t, prob = med(lambda: cpu.prob(cnn_image, ck))
        rec_t["cnn_cpu"].append(t)
        t, data = med(lambda: build_graph(image=image, h_learned=prob, risk_target=None, K=int(gcfg.get("K", 5)),
                                          use_target_for_slic=False, **pkw))
        rec_t["graph_build_noCNN"].append(t)
        pm = data.pixel_membership.numpy().astype(np.int64)
        t, seg = med(lambda: segment_only(image, prob, pkw))
        rec_t["segment_only"].append(t)
        seg_same += int(np.array_equal(seg, pm))
        mc = None
        if args.cost_family == "ucb_mc":
            t, mc = med(lambda: _synced(run_mapper.prob_mc(cnn_image, ck, n=MC_PASSES, seed=MC_SEED)))
            extra["cnn_mc_s"].append(t)
        cost = cost_pred_for({"prob": prob, "image": image, "cnn_image": cnn_image}, run_mapper, ck,
                             args.cost_family, args.cost_knob, params, mc=mc)
        t, cg = med(lambda: build_coarse_graph(pm, cost))
        rec_t["coarse_graph"].append(t)
        p = pairs[stem][0]
        s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        t, nodes = med(lambda: coarse_path(cg, s, g))
        rec_t["coarse_search"].append(t)
        pts = polyline(cg, nodes, s, g)
        for k in KS:
            t, _ = med(lambda: mcp_search(cost, s, g, corridor_mask(pm, cg.nbr, regions_on_points(pm, pts), k)))
            rec_t[f"corridor_k{k}"].append(t)
        t, _ = med(lambda: mcp_search(cost, s, g))
        rec_t["px_full"].append(t)
        extra["astar_full_s"].append(float(np.median([astar_count(cost, s, g, use_h=True)[2]
                                                      for _ in range(args.repeats)])))
    canon = {"cnn_s": rec_t["cnn_gpu"] if gpu else rec_t["cnn_cpu"],
             **{c: rec_t[st] for c, st in CANONICAL.items()}, **extra}

    def stat_row(k, v):
        return {"stage": k, "median_s": float(np.median(v)) if v else float("nan"),
                "p90_s": float(np.quantile(v, 0.9)) if v else float("nan"), "n": len(v)}

    rows = [stat_row(k, v) for k, v in rec_t.items()]
    canon_rows = [stat_row(k, v) for k, v in canon.items()]
    write_csv(f"{prefix}_timing.csv", rows + canon_rows)
    env = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "n_tiles": len(chosen), "repeats": args.repeats, "cpu_threads_cnn": 1}
    canonical_def = {
        "cnn_s": (f"{'cnn_gpu' if gpu else 'cnn_cpu'}: one CnnMapper.prob on the run's device "
                  f"({run_mapper.device}), cuda-synchronized, median of repeats"),
        **{c: f"same measurement as stage {st}" for c, st in CANONICAL.items()},
        "graph_build_s_note": f"build_graph without the CNN, budget_scale={budget_scale}, allocation={allocation}",
        "segment_s_note": ("partition only (segment_only = the adaptive_slic_segmentation call build_graph makes), "
                           "no GNN node features or KNN edges; the corridor reads only the partition"),
        "astar_full_s": ("src.planning.astar_effort.astar_count(cost, s, g, use_h=True) on the full tile = the E030 "
                         "engine scripts/astar_p0c.py times (py_astar_full); seconds = search loop only, setup "
                         "excluded; median of repeats; no separate warm-up call"),
        "cost": (f"cost_pred_for(family={args.cost_family}, knob={args.cost_knob}) on the cnn_cpu map "
                 "(base/1.0 = pixel_cost_grid(prob, isfinite(prob)), as before)")}
    if "cnn_mc_s" in extra:
        canonical_def["cnn_mc_s"] = (f"{MC_PASSES}-pass CnnMapper.prob_mc (seed {MC_SEED}) on {run_mapper.device}, "
                                     "cuda-synchronized, median of repeats; ucb_mc also needs cnn_s (graph map)")
    setting = {**run_setting(args, cfg, graph_set), "budget_scale_allocation_defaulted": graph_set[2],
               "cnn_ckpt_sha256": ckpts, "set": args.set}
    Path(f"{prefix}_timing.json").write_text(json.dumps(
        {"median_s": {r["stage"]: r["median_s"] for r in rows + canon_rows}, "env": env,
         "canonical": canonical_def, "setting": setting, "busy_check": checks,
         "segment_only_check": {"tiles": len(chosen), "partition_equal_to_build_graph": seg_same}}, indent=2))
    if seg_same != len(chosen):
        print(f"WARNING: segment_only partition differs from build_graph on {len(chosen) - seg_same} of "
              f"{len(chosen)} timed tiles; segment_s does not time the same partition", flush=True)
    for r in rows + canon_rows:
        print(f"{r['stage']:>20s}  median {1000 * r['median_s']:9.2f} ms  p90 {1000 * r['p90_s']:9.2f} ms  n {r['n']}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["plan", "aggregate", "timing"])
    ap.add_argument("--set", choices=list(SETS), default="val")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke: first N tiles (prefix must contain smoke)")
    ap.add_argument("--timing_per_location", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--overwrite_aggregate", action="store_true")
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--cnn_set", choices=list(CNN_SETS), default="e019",
                    help="CNN checkpoints used for the maps (D043); a non-default set needs matching --graph_dir")
    ap.add_argument("--graph_dir", default=None,
                    help="stored-graph dir (default: the --set entry's graph_dir, i.e. the E019 graphs)")
    ap.add_argument("--manifest", default=None, help="override split manifest for isolated evaluations")
    ap.add_argument("--pairs", default=None, help="override start/goal pair CSV for isolated evaluations")
    ap.add_argument("--cost_family", choices=list(COST_FAMILIES), default="base",
                    help="planning cost on the CNN map (cost_pred_for); base + knob 1.0 = today's cost")
    ap.add_argument("--cost_knob", type=float, default=1.0,
                    help="scale: risk_exp_scale multiplier; ucb_mc: kappa on the MC-dropout std")
    ap.add_argument("--setting_name", default="base", help="label written into rows and meta (e.g. base, unc)")
    ap.add_argument("--keys", default=None,
                    help="comma list of planner keys to compute (default: all keys), e.g. oracle,px,sp_k1,grid_k1")
    ap.add_argument("--final_test", action="store_true",
                    help="allow --set test (the single final run); without it --set test exits 2")
    ap.add_argument("--force_timing", action="store_true",
                    help="timing mode: time even when another python GPU / pipeline job is running")
    return ap


def main():
    args = build_parser().parse_args()
    if args.set == "test":                                    # before any file is read, every mode
        if not args.final_test:
            print("--set test is the final test split: refused without --final_test", file=sys.stderr)
            sys.exit(2)
        if not args.graph_dir:
            print("--set test --final_test needs --graph_dir (SETS['test'] has no default graph dir)",
                  file=sys.stderr)
            sys.exit(2)
    if args.cost_family == "base" and args.cost_knob != 1.0:
        sys.exit("--cost_family base takes --cost_knob 1.0 (use --cost_family scale for other multipliers)")
    args.out_prefix = str(_abs(args.out_prefix))
    {"plan": run_plan, "aggregate": run_aggregate, "timing": run_timing}[args.mode](args)


if __name__ == "__main__":
    main()
