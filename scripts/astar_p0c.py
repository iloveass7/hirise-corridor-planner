"""
astar_p0c.py — Pixel A* baseline for the corridor efficiency claim (rule D034; plan
docs/superpowers/plans/2026-10-16-astar-baseline.md; numbers E030, verdict D035).

VAL ONLY (the E026 set, 76,400 pairs). Planning cost = E026 cost_pred (CNN probability through
pixel_cost_grid); corridors are the E026 "sp" corridors (superpixel path on cost_pred -> polyline ->
regions_on_points -> corridor_mask, k = 0 and 1), rebuilt with the same corridor_p0 / corridor code.

Modes
  count   exact search-effort brackets per pair (src.planning.astar_effort.effort) on the full tile
          (X = full), the 0-ring (k0) and the 1-ring (k1) corridor:
          X|C, X|dij (Dijkstra expansions, E026 definition), X|astar_lo, X|astar_hi
          -> <prefix>_val_shard<i>of<n>_per_pair.csv
  timing  same-engine wall time (pure-Python heap engine, src.planning.astar_effort.astar_count) on the
          350 E026 timing pairs (default_rng(0), 50 per location, first pair of each chosen tile):
          h off (full tile) / h on (full tile) / h on (1-ring, corridor-mask build + search), median of
          3 repeats -> <prefix>_timing.csv / _timing.json (+ _timing_pairs.csv per-pair detail).
          `seconds` of astar_count is the search loop only (setup excluded, controller ruling 9); the
          *_wall stages additionally include the engine's setup (heuristic table, list conversions).

  aggregate  D034 rule applied to the shards + timing: R = full|astar_hi / k1|astar_hi per pair, pooled and
          per-location medians, location-bootstrap CI, A1 label, A2-A4 -> <prefix>_summary.csv /
          _per_location.csv / _verdict.json (NaN/inf/zero pairs are counted per location, never dropped silently)

Run from project root:
    python scripts/astar_p0c.py --mode count --num_shards 5 --shard_index 0 --out_prefix results/tables/astar_p0c
    python scripts/astar_p0c.py --mode timing --out_prefix results/tables/astar_p0c
    python scripts/astar_p0c.py --mode aggregate --num_shards 5 --out_prefix results/tables/astar_p0c
Smoke / partial runs need "smoke" in --out_prefix. Existing outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.corridor_p0 import SETS, _abs, load_tile, read_set, write_csv          # noqa: E402
from src.evaluation.cnn_maps import CnnMapper                                       # noqa: E402
from src.planning.astar import load_planning_config                                 # noqa: E402
from src.planning.astar_effort import astar_count, effort                           # noqa: E402
from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask,  # noqa: E402
                                   polyline, regions_on_points)

KS = (0, 1)
EFFORT_KEYS = ("C", "dij", "astar_lo", "astar_hi")
TIMING_PER_LOCATION, TIMING_REPEATS = 50, 3


def _guard(args):
    if args.set != "val":
        sys.exit("astar_p0c runs on val only (D034)")
    standard = (args.max_tiles is None and args.timing_per_location == TIMING_PER_LOCATION
                and args.repeats == TIMING_REPEATS)
    if not standard and "smoke" not in args.out_prefix:
        sys.exit("--max_tiles / non-default --timing_per_location / --repeats need 'smoke' in --out_prefix")


def _no_overwrite(paths, prefix):
    for p in paths:
        if Path(p).exists() and "smoke" not in prefix:
            sys.exit(f"Refusing to overwrite {p}")


def _effort_cols(row, name, e):
    for k in EFFORT_KEYS:
        row[f"{name}|{k}"] = e[k]


# --------------------------------------------------------------------------- count
def run_count(args):
    _guard(args)
    prefix = f"{args.out_prefix}_val_shard{args.shard_index}of{args.num_shards}"
    out = Path(f"{prefix}_per_pair.csv")
    _no_overwrite([out], args.out_prefix)
    cfg = SETS["val"]
    params = load_planning_config()
    man, pairs = read_set(cfg)
    stems = sorted(pairs)[args.shard_index::args.num_shards]          # same split as E026 plan mode
    if args.max_tiles is not None:
        stems = stems[:args.max_tiles]
    mapper = CnnMapper()
    rows, t_start = [], time.time()
    nan = {k: float("nan") for k in EFFORT_KEYS}
    for t_idx, stem in enumerate(stems):
        T = load_tile(cfg, man[stem], stem, mapper, params)
        cost = T["cost_pred"]
        cg = build_coarse_graph(T["pm"], cost)                         # == build_coarse(T)[1] ("sp")
        for p in pairs[stem]:
            s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            row = {"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"]}
            _effort_cols(row, "full", effort(cost, s, g))
            nodes = coarse_path(cg, s, g)
            if nodes is None:                                          # no superpixel path: no corridor
                for k in KS:
                    _effort_cols(row, f"k{k}", nan)
            else:
                seed = regions_on_points(cg.pm, polyline(cg, nodes, s, g))
                for k in KS:
                    _effort_cols(row, f"k{k}", effort(cost, s, g, corridor_mask(cg.pm, cg.nbr, seed, k)))
            rows.append(row)
        if (t_idx + 1) % 25 == 0 or t_idx + 1 == len(stems):
            el = time.time() - t_start
            print(f"{t_idx + 1}/{len(stems)} tiles | {el / 60:.1f} min | ETA "
                  f"{el / (t_idx + 1) * (len(stems) - t_idx - 1) / 60:.1f} min", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, rows)
    print(f"wrote {out} ({len(rows)} pairs, {len(stems)} tiles)")


# --------------------------------------------------------------------------- timing
def timing_pairs(pairs, per_location):
    """E026 run_timing selection, verbatim: default_rng(0), per_location tiles per location,
    first pair of each chosen tile."""
    by_loc = defaultdict(list)
    for stem in sorted(pairs):
        by_loc[pairs[stem][0]["alias"]].append(stem)
    rng = np.random.default_rng(0)
    chosen = []
    for a in sorted(by_loc):
        st = by_loc[a]
        chosen += [st[i] for i in rng.choice(len(st), size=min(per_location, len(st)), replace=False)]
    return chosen


def run_timing(args):
    _guard(args)
    prefix = args.out_prefix
    outs = [f"{prefix}_timing.csv", f"{prefix}_timing.json", f"{prefix}_timing_pairs.csv"]
    _no_overwrite(outs, prefix)
    cfg = SETS["val"]
    params = load_planning_config()
    man, pairs = read_set(cfg)
    chosen = timing_pairs(pairs, args.timing_per_location)
    if args.max_tiles is not None:
        chosen = chosen[:args.max_tiles]
    mapper = CnnMapper()
    stages = ["py_dij_full", "py_astar_full", "py_astar_k1_mask", "py_astar_k1_search", "py_astar_k1",
              "py_dij_full_wall", "py_astar_full_wall", "py_astar_k1_wall"]
    rec_t = {k: [] for k in stages}
    detail = []

    def med(fn):                                                      # fn() -> dict of seconds + extras
        outs_ = [fn() for _ in range(args.repeats)]
        return {k: float(np.median([o[k] for o in outs_])) for k in outs_[0] if k.endswith("_s")}, outs_[-1]

    for stem in chosen:
        T = load_tile(cfg, man[stem], stem, mapper, params)
        cost, pm = T["cost_pred"], T["pm"]
        cg = build_coarse_graph(pm, cost)
        p = pairs[stem][0]
        s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        nodes = coarse_path(cg, s, g)
        if nodes is None:
            print(f"{p['pair_id']}: no superpixel path, skipped", flush=True)
            continue
        pts = polyline(cg, nodes, s, g)

        def one(use_h, masked):
            w0 = time.perf_counter()
            m = None
            t_mask = 0.0
            if masked:
                m = corridor_mask(pm, cg.nbr, regions_on_points(pm, pts), 1)
                t_mask = time.perf_counter() - w0
            C, n, secs = astar_count(cost, s, g, m, use_h=use_h)
            return {"mask_s": t_mask, "search_s": secs, "wall_s": time.perf_counter() - w0,
                    "C": C, "n": n}

        astar_count(cost, s, g)                                       # warm-up (not recorded)
        d, dl = med(lambda: one(False, False))
        a, al = med(lambda: one(True, False))
        k, kl = med(lambda: one(True, True))
        # untimed cross-check of the engine against the exact bracket (full and 1-ring)
        ef = effort(cost, s, g)
        mk = corridor_mask(pm, cg.nbr, regions_on_points(pm, pts), 1)
        ek = effort(cost, s, g, mk)
        for nm, e, r in (("full", ef, al), ("k1", ek, kl)):
            if not (e["astar_lo"] <= r["n"] <= e["astar_hi"]) or abs(r["C"] - e["C"]) > 1e-9 * e["C"]:
                sys.exit(f"{p['pair_id']}: engine A* {nm} expansions {r['n']} / C {r['C']} outside "
                         f"bracket [{e['astar_lo']}, {e['astar_hi']}] / C {e['C']}")
        rec_t["py_dij_full"].append(d["search_s"])
        rec_t["py_astar_full"].append(a["search_s"])
        rec_t["py_astar_k1_mask"].append(k["mask_s"])
        rec_t["py_astar_k1_search"].append(k["search_s"])
        rec_t["py_astar_k1"].append(k["mask_s"] + k["search_s"])
        rec_t["py_dij_full_wall"].append(d["wall_s"])
        rec_t["py_astar_full_wall"].append(a["wall_s"])
        rec_t["py_astar_k1_wall"].append(k["wall_s"])
        detail.append({"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"],
                       "py_dij_full_s": d["search_s"], "py_astar_full_s": a["search_s"],
                       "py_astar_k1_mask_s": k["mask_s"], "py_astar_k1_search_s": k["search_s"],
                       "py_dij_full_wall_s": d["wall_s"], "py_astar_full_wall_s": a["wall_s"],
                       "py_astar_k1_wall_s": k["wall_s"],
                       "dij_full_engine_n": dl["n"], "astar_full_engine_n": al["n"], "astar_k1_engine_n": kl["n"],
                       "full|C": ef["C"], "full|dij": ef["dij"], "full|astar_lo": ef["astar_lo"],
                       "full|astar_hi": ef["astar_hi"], "k1|C": ek["C"], "k1|dij": ek["dij"],
                       "k1|astar_lo": ek["astar_lo"], "k1|astar_hi": ek["astar_hi"], "mask_px": int(mk.sum())})
        print(f"{len(detail)}/{len(chosen)} {p['pair_id']}: dij {d['search_s']:.3f}s astar {a['search_s']:.3f}s "
              f"k1 {k['mask_s'] + k['search_s']:.3f}s", flush=True)
    rows = [{"stage": k, "median_s": float(np.median(v)) if v else float("nan"),
             "p90_s": float(np.quantile(v, 0.9)) if v else float("nan"), "n": len(v)} for k, v in rec_t.items()]
    Path(outs[0]).parent.mkdir(parents=True, exist_ok=True)
    write_csv(outs[0], rows)
    write_csv(outs[2], detail)
    import numpy
    import scipy
    import skimage
    env = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
           "skimage": skimage.__version__, "cpu": platform.processor(), "machine": platform.machine(),
           "platform": platform.platform(), "logical_cpus": os.cpu_count(), "n_pairs": len(detail),
           "repeats": args.repeats, "selection": "default_rng(0), 50 per location, first pair of each chosen tile",
           "engine": "src.planning.astar_effort.astar_count (pure-Python heap, 8-neighbour, octile heuristic "
                     "c_lo*octile); seconds = search loop only (setup excluded, ruling 9)",
           "k1_definition": "py_astar_k1 = corridor-mask build (regions_on_points + corridor_mask, k=1) + search; "
                            "coarse-graph search and graph build are separate (E026 stages)"}
    Path(outs[1]).write_text(json.dumps({"median_s": {r["stage"]: r["median_s"] for r in rows}, "env": env},
                                        indent=2))
    for r in rows:
        print(f"{r['stage']:>22s}  median {1000 * r['median_s']:10.2f} ms  p90 {1000 * r['p90_s']:10.2f} ms  n {r['n']}")


# --------------------------------------------------------------------------- aggregate
# Rule constants, D034 (bar fixed before any run; no other threshold may change the decision)
BAR_R, MIN_LOCS, N_LOCS = 2.0, 6, 7
LABEL_CLAIM, LABEL_NO_CLAIM = "astar_efficiency_claim", "no_astar_efficiency_claim"
N_PAIRS_VAL = 76400
TAU_S_PER_EXP = 38.26e-3 / 171e3        # D034 A3: E026 MCP seconds per Dijkstra expansion (px_full / px expansions)


def pair_ratio(num, den):
    """Per-pair ratio num/den. Returns (ratio, valid); invalid (NaN/inf/<=0 in either) -> NaN, never dropped silently."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    valid = np.isfinite(num) & np.isfinite(den) & (num > 0) & (den > 0)
    r = np.full(num.shape, np.nan)
    r[valid] = num[valid] / den[valid]
    return r, valid


def location_medians(values, loc_idx, n_loc):
    """Median of the finite values per location (NaN if a location has none)."""
    values, loc_idx = np.asarray(values, float), np.asarray(loc_idx)
    out = np.full(n_loc, np.nan)
    for i in range(n_loc):
        v = values[(loc_idx == i) & np.isfinite(values)]
        if v.size:
            out[i] = np.median(v)
    return out


def a1_label(pooled_median, loc_medians, bar=BAR_R, min_locs=MIN_LOCS, n_locs=N_LOCS):
    """D034 A1: pooled median R >= bar AND per-location median R >= bar at >= min_locs of n_locs locations.
    Comparisons are exact (>=); a NaN location median counts as not passing. Returns (label, n_locations_passing)."""
    lm = np.asarray(loc_medians, float)
    if lm.size != n_locs:
        raise ValueError(f"D034 needs {n_locs} locations, got {lm.size}")
    n_ge = int(np.sum(np.isfinite(lm) & (lm >= bar)))
    ok = bool(np.isfinite(pooled_median) and pooled_median >= bar and n_ge >= min_locs)
    return (LABEL_CLAIM if ok else LABEL_NO_CLAIM), n_ge


def exclusion_counts(full_hi, k1_hi, loc_idx, n_loc):
    """Per-location accounting for the primary ratio R = full_hi / k1_hi: why a pair is excluded."""
    full_hi, k1_hi, loc_idx = np.asarray(full_hi, float), np.asarray(k1_hi, float), np.asarray(loc_idx)
    rows = []
    for i in range(n_loc):
        m = loc_idx == i
        f, k = full_hi[m], k1_hi[m]
        valid = np.isfinite(f) & np.isfinite(k) & (f > 0) & (k > 0)
        rows.append({"n_pairs": int(m.sum()), "n_valid": int(valid.sum()), "n_excluded": int((~valid).sum()),
                     "n_k1_nan": int(np.isnan(k).sum()), "n_full_nan": int(np.isnan(f).sum()),
                     "n_inf": int((np.isinf(f) | np.isinf(k)).sum()),
                     "n_zero_or_neg": int(((np.isfinite(f) & (f <= 0)) | (np.isfinite(k) & (k <= 0))).sum())})
    return rows


def weighted_median_sorted(sorted_vals, w):
    """Lower weighted median (smallest value whose cumulative weight reaches half) for each row of weights w
    (rows = resamples, columns aligned with sorted_vals)."""
    cs = np.cumsum(w, axis=1)
    idx = (cs >= 0.5 * cs[:, -1:]).argmax(axis=1)
    return sorted_vals[idx]


def location_bootstrap_median(values, loc_idx, n_loc, n_boot=2000, seed=0, batch=100):
    """Location-bootstrap distribution of the POOLED (pair-level) median: locations are resampled with replacement,
    every pair of a drawn location carries its multiplicity (weighted lower median). 2,000 draws, default_rng(0)
    via scripts.evaluate_dem_v2.boot_weights (E026/E029 convention). Non-finite values are excluded."""
    from scripts.evaluate_dem_v2 import boot_weights
    values, loc_idx = np.asarray(values, float), np.asarray(loc_idx)
    m = np.isfinite(values)
    values, loc_idx = values[m], loc_idx[m]
    order = np.argsort(values, kind="stable")
    sv, sl = values[order], loc_idx[order]
    W = boot_weights(n_loc, n_boot, np.random.default_rng(seed))
    out = [weighted_median_sorted(sv, W[b:b + batch][:, sl]) for b in range(0, n_boot, batch)]
    return np.concatenate(out)


def break_even_A3(t_build, t_coarse, t_mask, astar_full, astar_k1, tau=TAU_S_PER_EXP):
    """D034 A3 (a MODEL, not a measurement): N*_A = t_build / (tau*astar_full - t_coarse - tau*astar_k1 - t_mask).
    Returns (N*, per_query_saving_s); N* is inf when the saving is <= 0 (no break-even)."""
    saving = tau * astar_full - t_coarse - tau * astar_k1 - t_mask
    return (float(t_build / saving) if saving > 0 else float("inf")), float(saving)


def _ci(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a.size else (float("nan"), float("nan"))


def _load_shards(prefix, n_shards):
    import pandas as pd
    parts = []
    for i in range(n_shards):
        p = Path(f"{prefix}_val_shard{i}of{n_shards}_per_pair.csv")
        if not p.exists():
            sys.exit(f"missing shard {p}")
        parts.append(pd.read_csv(p))
    return pd.concat(parts, ignore_index=True)


def run_aggregate(args):
    import pandas as pd
    prefix = args.out_prefix
    smoke = "smoke" in prefix
    outs = [f"{prefix}_summary.csv", f"{prefix}_per_location.csv", f"{prefix}_verdict.json"]
    _no_overwrite(outs, prefix)
    df = _load_shards(prefix, args.num_shards)
    if df["pair_id"].duplicated().any():
        sys.exit("duplicate pair_id across shards")
    if len(df) != N_PAIRS_VAL and not smoke:
        sys.exit(f"expected {N_PAIRS_VAL} pairs, got {len(df)}")
    aliases = sorted(df["alias"].unique())
    if len(aliases) != N_LOCS:
        sys.exit(f"expected {N_LOCS} locations, got {len(aliases)}: {aliases}")
    loc_idx = df["alias"].map({a: i for i, a in enumerate(aliases)}).to_numpy()

    def col(name):
        return df[name].to_numpy(float)

    R, vR = pair_ratio(col("full|astar_hi"), col("k1|astar_hi"))
    R_lo, vLo = pair_ratio(col("full|astar_lo"), col("k1|astar_lo"))
    R_dij, vDij = pair_ratio(col("full|dij"), col("k1|dij"))
    R_k0, vK0 = pair_ratio(col("full|astar_hi"), col("k0|astar_hi"))
    A4, vA4 = pair_ratio(col("full|dij"), col("full|astar_hi"))
    ratios = {"R": R, "R_lo": R_lo, "R_dij": R_dij, "R_k0": R_k0, "A4": A4}

    pooled = {k: float(np.median(v[np.isfinite(v)])) for k, v in ratios.items()}
    boot = {k: location_bootstrap_median(v, loc_idx, N_LOCS, n_boot=args.n_boot) for k, v in ratios.items()}
    ci_ = {k: _ci(b) for k, b in boot.items()}
    loc_med = {k: location_medians(v, loc_idx, N_LOCS) for k, v in ratios.items()}
    label, n_ge = a1_label(pooled["R"], loc_med["R"])
    excl = exclusion_counts(col("full|astar_hi"), col("k1|astar_hi"), loc_idx, N_LOCS)

    # effort table (medians over the pairs valid for R, so every column is on the same pairs)
    eff_cols = [f"{x}|{k}" for x in ("full", "k0", "k1") for k in ("dij", "astar_lo", "astar_hi")]
    eff_pooled = {c: float(np.nanmedian(np.where(vR, col(c), np.nan))) for c in eff_cols}
    eff_loc = {c: location_medians(np.where(vR, col(c), np.nan), loc_idx, N_LOCS) for c in eff_cols}

    # timing (A2) and the A3 model
    tj = json.loads(Path(f"{prefix}_timing.json").read_text())["median_s"]
    tp = pd.read_csv(f"{prefix}_timing_pairs.csv")
    a2 = {"py_dij_full_s": tj["py_dij_full"], "py_astar_full_s": tj["py_astar_full"],
          "py_astar_k1_incl_mask_s": tj["py_astar_k1"], "py_astar_k1_mask_s": tj["py_astar_k1_mask"],
          "dij_over_astar_full": tj["py_dij_full"] / tj["py_astar_full"],
          "astar_full_over_astar_k1": tj["py_astar_full"] / tj["py_astar_k1"],
          "dij_over_astar_k1": tj["py_dij_full"] / tj["py_astar_k1"],
          "wall_dij_over_astar_full": tj["py_dij_full_wall"] / tj["py_astar_full_wall"],
          "wall_astar_full_over_astar_k1": tj["py_astar_full_wall"] / tj["py_astar_k1_wall"],
          "n_timing_pairs": int(len(tp))}
    a2["median_per_pair_astar_full_over_astar_k1"] = float(
        (tp["py_astar_full_s"] / (tp["py_astar_k1_mask_s"] + tp["py_astar_k1_search_s"])).median())
    a2["median_per_pair_dij_over_astar_full"] = float((tp["py_dij_full_s"] / tp["py_astar_full_s"]).median())
    # the timing pairs' counts must equal the shard counts for the same pair_id
    mt = tp.merge(df, on="pair_id", suffixes=("_t", ""))
    t_mismatch = {c: int((mt[f"{c}_t"] != mt[c]).sum()) for c in
                  ("full|dij", "full|astar_hi", "k1|dij", "k1|astar_hi")}
    t_mismatch["n_compared"] = int(len(mt))

    e026 = json.loads(Path(args.e026_timing).read_text())["median_s"]
    A3_inputs = {"t_build_noCNN_s": e026["graph_build_noCNN"], "t_coarse_s": e026["coarse_search"],
                 "t_coarse_incl_graph_s": e026["coarse_graph"] + e026["coarse_search"],
                 "t_mask_s": tj["py_astar_k1_mask"], "tau_s_per_expansion": TAU_S_PER_EXP,
                 "astar_full_hi_median": eff_pooled["full|astar_hi"], "astar_k1_hi_median": eff_pooled["k1|astar_hi"]}
    n_star, saving = break_even_A3(A3_inputs["t_build_noCNN_s"], A3_inputs["t_coarse_s"], A3_inputs["t_mask_s"],
                                   A3_inputs["astar_full_hi_median"], A3_inputs["astar_k1_hi_median"])
    n_star_g, saving_g = break_even_A3(A3_inputs["t_build_noCNN_s"], A3_inputs["t_coarse_incl_graph_s"],
                                       A3_inputs["t_mask_s"], A3_inputs["astar_full_hi_median"],
                                       A3_inputs["astar_k1_hi_median"])
    # E026 consistency (exact Dijkstra expansion counts; E026 stores no planning-cost column, only cost_true)
    e026_check = None
    if Path(f"{args.e026_prefix}_val_shard0of5_per_pair.csv").exists():
        e = pd.concat([pd.read_csv(f"{args.e026_prefix}_val_shard{i}of5_per_pair.csv",
                                   usecols=["pair_id", "px|found", "px|expansions", "sp_k1|found", "sp_k1|expansions"])
                       for i in range(5)], ignore_index=True)
        mm = df.merge(e, on="pair_id", how="inner")
        d_full = mm["full|dij"] - mm["px|expansions"]
        d_k1 = mm["k1|dij"] - mm["sp_k1|expansions"]
        e026_check = {"n_compared": int(len(mm)), "n_not_in_e026": int(len(df) - len(mm)),
                      "full_dij_vs_px_expansions_mismatch": int((d_full != 0).sum()),
                      "full_dij_vs_px_expansions_max_abs_diff": float(d_full.abs().max()),
                      "k1_dij_vs_sp_k1_expansions_mismatch": int((d_k1 != 0).sum()),
                      "k1_dij_vs_sp_k1_expansions_nan": int(d_k1.isna().sum()),
                      "k1_dij_vs_sp_k1_expansions_max_abs_diff": float(d_k1.abs().max()),
                      "e026_sp_k1_not_found": int((mm["sp_k1|found"] != 1).sum()),
                      "e026_px_not_found": int((mm["px|found"] != 1).sum())}

    verdict = {
        "label": label, "rule": f"D034 A1: pooled median R >= {BAR_R} AND per-location median R >= {BAR_R} at >= "
                                f"{MIN_LOCS}/{N_LOCS} locations; R = full|astar_hi / k1|astar_hi",
        "pooled_median_R": pooled["R"], "pooled_median_R_ci95_location_bootstrap": ci_["R"],
        "n_locations_ge_bar": n_ge, "n_locations": N_LOCS,
        "per_location_median_R": dict(zip(aliases, map(float, loc_med["R"]))),
        "pooled_median_R_lo": pooled["R_lo"], "pooled_median_R_lo_ci95": ci_["R_lo"],
        "n_locations_ge_bar_R_lo": int(np.sum(np.nan_to_num(loc_med["R_lo"], nan=-1) >= BAR_R)),
        "pooled_median_R_dij": pooled["R_dij"], "pooled_median_R_dij_ci95": ci_["R_dij"],
        "pooled_median_R_k0": pooled["R_k0"], "pooled_median_R_k0_ci95": ci_["R_k0"],
        "A4_median_dij_full_over_astar_full_hi": pooled["A4"], "A4_ci95": ci_["A4"],
        "share_pairs_R_ge_bar": float(np.mean(R[vR] >= BAR_R)),
        "effort_median_over_valid_pairs": eff_pooled,
        "n_pairs": int(len(df)), "n_valid_R": int(vR.sum()), "n_excluded_R": int((~vR).sum()),
        "excluded_per_location": dict(zip(aliases, excl)),
        "n_valid_R_lo": int(vLo.sum()), "n_valid_R_dij": int(vDij.sum()), "n_valid_R_k0": int(vK0.sum()),
        "n_valid_A4": int(vA4.sum()),
        "A2_same_engine_time": a2, "timing_pairs_vs_shards_mismatch": t_mismatch,
        "A3_model_NOT_A_MEASUREMENT": {"inputs": A3_inputs, "N_star": (n_star if np.isfinite(n_star) else None),
                                       "per_query_saving_s": saving,
                                       "N_star_if_coarse_graph_build_counted_per_query": (n_star_g if np.isfinite(n_star_g) else None),
                                       "per_query_saving_incl_graph_s": saving_g},
        "e026_consistency": e026_check,
        "bootstrap": {"n_boot": args.n_boot, "seed": 0, "unit": "location (7), pooled pair-level weighted lower median",
                      "helper": "scripts.evaluate_dem_v2.boot_weights"},
        "smoke": smoke}
    Path(outs[0]).parent.mkdir(parents=True, exist_ok=True)
    rows = [{"measure": f"pooled_median_{k}", "value": pooled[k], "ci_lo": ci_[k][0], "ci_hi": ci_[k][1],
             "n_valid": int(np.isfinite(ratios[k]).sum())} for k in ratios]
    rows += [{"measure": f"median_{c}", "value": v, "n_valid": int(vR.sum())} for c, v in eff_pooled.items()]
    rows += [{"measure": f"A2_{k}", "value": v} for k, v in a2.items()]
    rows += [{"measure": "A3_N_star_MODEL", "value": n_star}, {"measure": "A3_per_query_saving_s", "value": saving}]
    write_csv(outs[0], rows)
    loc_rows = []
    for i, a in enumerate(aliases):
        r = {"alias": a, **excl[i]}
        for k in ratios:
            r[f"median_{k}"] = float(loc_med[k][i])
        r["R_ge_bar"] = bool(np.isfinite(loc_med["R"][i]) and loc_med["R"][i] >= BAR_R)
        for c in eff_cols:
            r[f"median_{c}"] = float(eff_loc[c][i])
        loc_rows.append(r)
    write_csv(outs[1], loc_rows)
    Path(outs[2]).write_text(json.dumps(verdict, indent=2))
    print(f"LABEL {label} | pooled median R {pooled['R']:.4f} {ci_['R']} | locations >= {BAR_R}: {n_ge}/{N_LOCS} | "
          f"excluded {int((~vR).sum())}/{len(df)}")
    for a, m in zip(aliases, loc_med["R"]):
        print(f"  {a:28s} median R {m:.4f}")
    print(f"wrote {outs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["count", "timing", "aggregate"])
    ap.add_argument("--set", default="val", help="val only (D034)")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke: first N tiles (prefix must contain smoke)")
    ap.add_argument("--timing_per_location", type=int, default=TIMING_PER_LOCATION)
    ap.add_argument("--repeats", type=int, default=TIMING_REPEATS)
    ap.add_argument("--n_boot", type=int, default=2000, help="aggregate: location-bootstrap draws")
    ap.add_argument("--e026_prefix", default="results/tables/corridor_p0", help="aggregate: E026 per-pair tables")
    ap.add_argument("--e026_timing", default="results/tables/corridor_p0_timing.json",
                    help="aggregate: E026 timing medians (A3 inputs)")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    args.out_prefix = str(_abs(args.out_prefix))
    args.e026_prefix, args.e026_timing = str(_abs(args.e026_prefix)), str(_abs(args.e026_timing))
    {"count": run_count, "timing": run_timing, "aggregate": run_aggregate}[args.mode](args)


if __name__ == "__main__":
    main()
