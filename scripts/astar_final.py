"""
astar_final.py — Compiled pixel A* vs the corridor on the FINAL system (D050; E054 val, E055 test).

CNN A (--cnn_set recipe2), graphs_A_ad_s0p5, setting base; coarse route and 1-ring corridor from the same code
as sp_k1. Engine: src/planning/astar_c.c. Modes:
  count      every pair: A* expansions, full tile and corridor + the D050 checks against the stored E045/E033 runs
  timing     the E033 timing selection, 3 repeats, one process
  aggregate  descriptive tables (no thresholds, no verdicts)

Run from project root (conda env research):
    python scripts/astar_final.py --mode count --set val --num_shards 10 --shard_index 0 --out_prefix results/tables/astar_final
    python scripts/astar_final.py --mode timing --set val --out_prefix results/tables/astar_final
    python scripts/astar_final.py --mode aggregate --set val --num_shards 10 --out_prefix results/tables/astar_final
--set test needs --final_test. Smoke runs (--max_tiles) need "smoke" in --out_prefix. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.corridor_p0 import (_abs, busy_check, ckpt_sha256, graph_setting, load_tile, partition_kwargs,  # noqa: E402
                                 read_set, resolve_cfg, segment_only, timing_stems, write_csv)
from src.evaluation.cnn_maps import CnnMapper                                                    # noqa: E402
from src.planning.astar import load_planning_config                                              # noqa: E402
from src.planning.astar_c import GCC_FALLBACK, GCC_FLAGS, SRC, build, csearch                                  # noqa: E402
from src.planning.astar_effort import effort                                                     # noqa: E402
from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, mcp_search,   # noqa: E402
                                   polyline, regions_on_points)

GDIR = "data/processed/graphs_A_ad_s0p5"
CNN_SET = "recipe2"
CKPT_SHA256 = "f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42"
N_PAIRS = {"val": 76400, "test": 194820}
DROP = {"val": ["Canyon Walls_059382"], "test": ["Canyon Walls_074900", "Valleys_029246"]}
REL = 1e-9


def stored(set_name):
    """pair_id -> stored sp_k1 area, px and sp_k1 Dijkstra expansions of the E045 (val) / E033 (test) base run."""
    import pandas as pd
    cols = ["pair_id", "sp_k1|found", "sp_k1|area_px", "px|expansions", "sp_k1|expansions"]
    d = pd.concat([pd.read_csv(_abs(f"results/tables/fp_{set_name}_ad_s0p5_base_{set_name}_shard{i}of5_per_pair.csv"),
                               usecols=cols) for i in range(5)], ignore_index=True)
    if len(d) != N_PAIRS[set_name] or d.pair_id.duplicated().any():
        sys.exit(f"stored {set_name} run: {len(d)} pairs, expected {N_PAIRS[set_name]} unique")
    return d.set_index("pair_id")


def gcc_version():
    try:
        return subprocess.run([shutil.which("gcc") or GCC_FALLBACK, "--version"], capture_output=True,
                              text=True).stdout.splitlines()[:1]
    except OSError as e:
        return [f"unavailable: {e}"]


def guard(args):
    if args.set == "test" and not args.final_test:
        sys.exit("--set test is refused without --final_test (D050)")
    if args.max_tiles is not None and "smoke" not in args.out_prefix:
        sys.exit("--max_tiles needs 'smoke' in --out_prefix")


def open_set(args):
    cfg = resolve_cfg(args.set, GDIR)
    man, pairs = read_set(cfg)
    return cfg, man, pairs, load_planning_config()


def check(cond, msg):
    if not cond:
        sys.exit(f"CHECK FAILED: {msg}")


def corridor_of(cg, s, g):
    nodes = coarse_path(cg, s, g)
    check(nodes is not None, "no coarse route (D050 expects found = 1 everywhere)")
    return nodes, polyline(cg, nodes, s, g)


def run_count(args):
    guard(args)
    out = Path(f"{args.out_prefix}_{args.set}_shard{args.shard_index}of{args.num_shards}_per_pair.csv")
    if out.exists() and "smoke" not in args.out_prefix:
        sys.exit(f"Refusing to overwrite {out}")
    cfg, man, pairs, params = open_set(args)
    ref = stored(args.set)
    stems = sorted(pairs)[args.shard_index::args.num_shards]
    if args.max_tiles is not None:
        stems = stems[:args.max_tiles]
    mapper, rows, t0 = CnnMapper(), [], time.time()
    for i, stem in enumerate(stems):
        T = load_tile(cfg, man[stem], stem, mapper, params, cnn_set=CNN_SET, allow_test=args.final_test)
        if i == 0:
            check(ckpt_sha256(T["ckpt"]) == CKPT_SHA256, f"checkpoint {T['ckpt']} is not CNN A")
            check(graph_setting(T["graph_stats"])[:2] == (0.5, "adaptive"), "graph setting")
        cost, cg = T["cost_pred"], build_coarse_graph(T["pm"], T["cost_pred"])
        for j, p in enumerate(pairs[stem]):
            pid = p["pair_id"]
            s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            _, pts = corridor_of(cg, s, g)
            m = corridor_mask(cg.pm, cg.nbr, regions_on_points(cg.pm, pts), 1)
            r = ref.loc[pid]
            check(int(m.sum()) == int(r["sp_k1|area_px"]), f"{pid}: corridor {int(m.sum())} px, stored {r['sp_k1|area_px']}")
            a, k = csearch(cost, s, g), csearch(cost, s, g, m)
            check(math.isfinite(k.cost) and k.cost >= a.cost * (1 - REL), f"{pid}: corridor cost {k.cost} < full {a.cost}")
            if j == 0:
                for nm, c, mm, dkey in (("full", a, None, "px|expansions"), ("k1", k, m, "sp_k1|expansions")):
                    e = effort(cost, s, g, mm)
                    check(abs(c.cost - e["C"]) <= REL * e["C"], f"{pid} {nm}: C cost {c.cost} vs MCP {e['C']}")
                    check(e["astar_lo"] <= c.expansions <= e["astar_hi"],
                          f"{pid} {nm}: {c.expansions} outside [{e['astar_lo']}, {e['astar_hi']}]")
                    check(mcp_search(cost, s, g, mm).expansions == int(r[dkey]), f"{pid} {nm}: Dijkstra count != stored")
            rows.append({"pair_id": pid, "stem": stem, "alias": p["alias"], "astar_full": a.expansions,
                         "astar_k1": k.expansions, "cost_full": a.cost, "cost_k1": k.cost,
                         "dij_full": int(r["px|expansions"]), "dij_k1": int(r["sp_k1|expansions"]),
                         "area_k1": int(m.sum())})
        if (i + 1) % 25 == 0 or i + 1 == len(stems):
            el = time.time() - t0
            print(f"{i + 1}/{len(stems)} tiles | {el / 60:.1f} min | ETA {el / (i + 1) * (len(stems) - i - 1) / 60:.1f} min", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    write_csv(tmp, rows)
    os.replace(tmp, out)
    print(f"wrote {out} ({len(rows)} pairs, {len(stems)} tiles); all checks passed")


def run_timing(args):
    import yaml
    guard(args)
    prefix = f"{args.out_prefix}_{args.set}"
    if Path(f"{prefix}_timing.json").exists() and "smoke" not in prefix:
        sys.exit("Refusing to overwrite timing outputs")
    chk = busy_check()
    if chk["busy"] and not args.force_timing:
        sys.exit("timing refused, machine busy: " + "; ".join(chk["reasons"]))
    cfg, man, pairs, params = open_set(args)
    gcfg = (yaml.safe_load(open(_abs("configs/gnn.yaml"))) or {}).get("graph", {})
    pkw = partition_kwargs(gcfg, 0.5, "adaptive")
    chosen = timing_stems(pairs, 50, args.max_tiles)
    mapper, detail, seg_same = CnnMapper(), [], 0

    def med(fn):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            out = fn()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts)), out

    for i, stem in enumerate(chosen):
        T = load_tile(cfg, man[stem], stem, mapper, params, cnn_set=CNN_SET, allow_test=args.final_test)
        cost, pm = T["cost_pred"], T["pm"]
        p = pairs[stem][0]
        s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        row = {"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"]}
        row["partition_s"], seg = med(lambda: segment_only(T["image"], T["prob"], pkw))
        seg_same += int(np.array_equal(seg, pm))
        row["coarse_graph_s"], cg = med(lambda: build_coarse_graph(pm, cost))
        row["coarse_search_s"], nodes = med(lambda: coarse_path(cg, s, g))
        pts = polyline(cg, nodes, s, g)

        def mask():
            return corridor_mask(pm, cg.nbr, regions_on_points(pm, pts), 1)

        csearch(cost, s, g); mcp_search(cost, s, g)                       # warm-up, not recorded
        row["mask_s"], m = med(mask)
        for nm, h in (("astar", True), ("dij", False)):
            row[f"c_{nm}_full_s"], a = med(lambda: csearch(cost, s, g, use_h=h))
            row[f"c_{nm}_k1_s"], k = med(lambda: csearch(cost, s, g, mask(), use_h=h))   # mask + crop + search
            row[f"c_{nm}_full_n"], row[f"c_{nm}_k1_n"] = a.expansions, k.expansions
        row["mcp_full_s"], _ = med(lambda: mcp_search(cost, s, g))
        row["mcp_k1_s"], _ = med(lambda: mcp_search(cost, s, g, mask()))
        detail.append(row)
        if (i + 1) % 25 == 0 or i + 1 == len(chosen):
            print(f"{i + 1}/{len(chosen)} tiles", flush=True)
    write_csv(f"{prefix}_timing_pairs.csv", detail)
    stages = [k for k in detail[0] if k.endswith("_s")]
    env = {"python": platform.python_version(), "numpy": np.__version__, "cpu": platform.processor(),
           "gcc": gcc_version(),
           "gcc_flags": GCC_FLAGS, "dll": build().name, "src": str(SRC), "n_tiles": len(detail), "repeats": 3,
           "selection": "corridor_p0.timing_stems (E033): default_rng(0), 50 per location, first pair of each tile",
           "k1": "mask build (regions_on_points + corridor_mask) + crop + search", "busy_check": chk,
           "partition_equal_to_stored": seg_same}
    Path(f"{prefix}_timing.json").write_text(json.dumps(
        {"median_s": {k: float(np.median([r[k] for r in detail])) for k in stages},
         "p90_s": {k: float(np.quantile([r[k] for r in detail], 0.9)) for k in stages}, "env": env}, indent=2, default=str))
    for k in stages:
        print(f"{k:>18s} median {1000 * np.median([r[k] for r in detail]):9.3f} ms")


def boot_median(values, loc, n_boot=2000):
    """Site-bootstrap CI of the pooled median (E030 helper: weighted lower median)."""
    from scripts.astar_p0c import location_bootstrap_median
    names, idx = np.unique(np.asarray(loc), return_inverse=True)
    b = location_bootstrap_median(values, idx, len(names), n_boot=n_boot, batch=50)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def break_even(once, t_base, t_per):
    sav = t_base - t_per
    return (math.ceil(once / sav) if sav > 0 else None), sav


def run_aggregate(args):
    import pandas as pd
    guard(args)
    prefix = f"{args.out_prefix}_{args.set}"
    smoke = "smoke" in prefix
    outs = [f"{prefix}_summary.csv", f"{prefix}_per_location.csv", f"{prefix}_readout.json"]
    if any(Path(o).exists() for o in outs) and not smoke:
        sys.exit("Refusing to overwrite aggregate outputs")
    d = pd.concat([pd.read_csv(f"{prefix}_shard{i}of{args.num_shards}_per_pair.csv") for i in range(args.num_shards)],
                  ignore_index=True)
    check(not d.pair_id.duplicated().any(), "duplicate pairs")
    check(smoke or len(d) == N_PAIRS[args.set], f"{len(d)} pairs")
    R = {"R_astar": ("astar_full", "astar_k1"), "R_dijkstra": ("dij_full", "dij_k1"),
         "dij_full_over_astar_full": ("dij_full", "astar_full"), "dij_full_over_astar_k1": ("dij_full", "astar_k1"),
         "astar_full_over_dij_k1": ("astar_full", "dij_k1")}
    for k, (a, b) in R.items():
        d[k] = d[a] / d[b]
    tp = pd.read_csv(f"{prefix}_timing_pairs.csv")
    tp["corr_astar_s"] = tp.coarse_search_s + tp.c_astar_k1_s
    tp["corr_dij_s"] = tp.coarse_search_s + tp.c_dij_k1_s
    tp["corr_mcp_s"] = tp.coarse_search_s + tp.mcp_k1_s
    TR = {"T_astar_full_over_corr_astar": ("c_astar_full_s", "corr_astar_s"),
          "T_dij_full_over_corr_dij": ("c_dij_full_s", "corr_dij_s"),
          "T_astar_full_over_corr_dij": ("c_astar_full_s", "corr_dij_s"),
          "T_dij_full_over_astar_full": ("c_dij_full_s", "c_astar_full_s"),
          "T_mcp_full_over_corr_mcp": ("mcp_full_s", "corr_mcp_s"),
          "T_mcp_full_over_c_astar_full": ("mcp_full_s", "c_astar_full_s")}
    for k, (a, b) in TR.items():
        tp[k] = tp[a] / tp[b]
    rows, out = [], {"set": args.set, "smoke": smoke, "n_pairs": len(d), "n_timed": len(tp)}
    for scope, keep in (("all", lambda x: x), ("without_misregistered", lambda x: x[~x.alias.isin(DROP[args.set])])):
        q, t = keep(d), keep(tp)
        if not len(q) or not len(t):
            check(smoke, f'empty scope {scope}')
            continue
        for k in list(R) + ["astar_full", "astar_k1", "dij_full", "dij_k1"]:
            v = q[k].to_numpy(float)
            lo, hi = boot_median(v, q.alias)
            rows.append({"scope": scope, "kind": "count", "measure": k, "n": len(v), "median": np.median(v), "ci_lo": lo,
                         "ci_hi": hi, "p10": np.quantile(v, .1), "p90": np.quantile(v, .9)})
        for k in list(TR) + [c for c in tp.columns if c.endswith("_s")]:
            v = t[k].to_numpy(float)
            lo, hi = boot_median(v, t.alias)
            rows.append({"scope": scope, "kind": "time", "measure": k, "n": len(v), "median": np.median(v), "ci_lo": lo,
                         "ci_hi": hi, "p10": np.quantile(v, .1), "p90": np.quantile(v, .9)})
        M = t.median(numeric_only=True)
        once = float(M.partition_s + M.coarse_graph_s)
        be = {nm: dict(zip(("routes", "saving_s"), break_even(once, float(M[base]), float(M.coarse_search_s + M[per]))))
              for nm, base, per in (("corridor_astar_vs_full_astar", "c_astar_full_s", "c_astar_k1_s"),
                                    ("corridor_dij_vs_full_astar", "c_astar_full_s", "c_dij_k1_s"),
                                    ("corridor_dij_vs_full_dij", "c_dij_full_s", "c_dij_k1_s"),
                                    ("corridor_mcp_vs_full_mcp", "mcp_full_s", "mcp_k1_s"))}
        out[scope] = {"once_per_tile_s": once, "break_even": be,
                      "share_timed_corridor_astar_slower_than_full_astar": float((t.corr_astar_s > t.c_astar_full_s).mean()),
                      "share_pairs_corridor_astar_more_expansions": float((q.astar_k1 > q.astar_full).mean()),
                      "share_pairs_corridor_cost_higher": float((q.cost_k1 > q.cost_full * (1 + REL)).mean()),
                      "median_cost_ratio_k1_over_full": float((q.cost_k1 / q.cost_full).median()),
                      "p90_cost_ratio_k1_over_full": float((q.cost_k1 / q.cost_full).quantile(.9))}
    loc = d.groupby("alias")[list(R) + ["astar_full", "astar_k1"]].median().reset_index()
    loc.insert(1, "n_pairs", d.groupby("alias").size().to_numpy())
    pd.DataFrame(rows).to_csv(outs[0], index=False)
    loc.to_csv(outs[1], index=False)
    Path(outs[2]).write_text(json.dumps(out, indent=2))
    print(pd.DataFrame(rows)[["scope", "measure", "median", "ci_lo", "ci_hi"]].round(4).to_string())
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["count", "timing", "aggregate"])
    ap.add_argument("--set", required=True, choices=["val", "test"])
    ap.add_argument("--final_test", action="store_true")
    ap.add_argument("--num_shards", type=int, default=10)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_tiles", type=int, default=None)
    ap.add_argument("--force_timing", action="store_true")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    args.out_prefix = str(_abs(args.out_prefix))
    {"count": run_count, "timing": run_timing, "aggregate": run_aggregate}[args.mode](args)


if __name__ == "__main__":
    main()
