"""
eval_planner_val.py — Legacy vs admissible A* heuristic on val (fix plan 1.6).

Configs: {physics_weighted_legacy (w = 1.5, as E005), admissible (w = 1.0)} ×
risk inputs {baseline = node-mean H_learned (x[:, 5]), GNN seeds 42/123/7
(deterministic eval-mode forward, no uncertainty)}. Every config plans the same
start–goal pairs (results/pairs/pairs_val.csv). Start/goal nodes = superpixels
containing the start/goal pixels.

Per pair and config:
  found, cost (planner graph cost), expanded (A* closed nodes), runtime_ms,
  hcr_dem   — fraction of centroid waypoints on true-hazard pixels
              (src.evaluation.metrics.hazard_crossing_rate_dem on the hazard mask, thr 0.5)
  haz_px    — true-hazard pixels on the rasterised path start → centroids → goal
  success   — haz_px == 0
  plr       — polyline length / straight start–goal distance

Statistics: location bootstrap (evaluate_dem_v2 helpers, same resamples for
every metric), paired deltas with Wilcoxon over per-location means, GNN mean ±
std over seeds. Split by pair difficulty (all / easy / hard).

Run from project root:
    python scripts/eval_planner_val.py --graph_dir data/processed/graphs_physical_v3 \
        --manifest data/processed/tile_manifest_physical_v3_val.csv \
        --pairs results/pairs/pairs_val.csv --out_prefix results/tables/phase1_val
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_dem_v2 import boot_weights, ci, load_gnn, loc_ratio, wilcoxon_p
from src.evaluation.metrics import hazard_crossing_rate_dem
from src.models.gnn_variants import predict_nodes
from src.evaluation.path_scoring import rasterize_polyline
from src.planning.astar import PhysicsAwareAStar, build_networkx_graph

import logging
logging.getLogger("src.planning.astar").setLevel(logging.ERROR)

HEURISTICS = {"legacy": ("physics_weighted_legacy", 1.5), "admissible": ("admissible", 1.0)}
METRICS = ["found", "cost", "expanded", "runtime_ms", "hcr_dem", "haz_px", "success", "plr"]


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def path_polyline(traj, start, goal):
    """(row, col) points: start pixel → waypoint centroids → goal pixel."""
    return [start] + [(w.y, w.x) for w in traj.waypoints] + [goal]


def pair_metrics(traj, stats, dt_ms, start, goal, hazard, valid):
    out = {k: float("nan") for k in METRICS}
    out.update(found=0.0, expanded=float(stats["expanded"]), runtime_ms=dt_ms)
    if traj is None:
        return out
    poly = path_polyline(traj, start, goal)
    rr, cc = rasterize_polyline(poly)
    haz = int(((hazard[rr, cc] > 0) & valid[rr, cc]).sum())
    seg = np.hypot(np.diff([p[0] for p in poly]), np.diff([p[1] for p in poly])).sum()
    straight = math.hypot(start[0] - goal[0], start[1] - goal[1])
    coords = [(int(round(w.y)), int(round(w.x))) for w in traj.waypoints]
    out.update(found=1.0, cost=float(traj.total_cost),
               hcr_dem=hazard_crossing_rate_dem(coords, hazard, valid, 0.5)["hcr"],
               haz_px=float(haz), success=float(haz == 0), plr=float(seg / max(straight, 1e-9)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--gnn_ckpts", nargs="+", default=[
        "checkpoints/gnn_noleak_s42.pt", "checkpoints/gnn_noleak_s123.pt", "checkpoints/gnn_noleak_s7.pt"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 7])
    ap.add_argument("--max_tiles", type=int, default=None)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.split == "test":
        sys.exit("fix plan rule 3: no development on the test split")

    prefix = _abs(args.out_prefix)
    outs = {k: Path(f"{prefix}_{k}.csv") for k in ("per_pair", "summary", "paired")}
    outs["meta"] = Path(f"{prefix}_meta.json")
    if any(p.exists() for p in outs.values()) and not args.overwrite:
        sys.exit(f"Refusing to overwrite {prefix}_* (use --overwrite)")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    with open(_abs(args.manifest)) as f:
        man = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}
    pairs_by_stem = defaultdict(list)
    with open(_abs(args.pairs)) as f:
        for r in csv.DictReader(f):
            pairs_by_stem[r["stem"]].append(r)
    stems = sorted(pairs_by_stem)
    if args.max_tiles:
        stems = stems[:: max(1, len(stems) // args.max_tiles)][: args.max_tiles]

    models = {s: load_gnn(_abs(p), dev) for s, p in zip(args.seeds, args.gnn_ckpts)}
    planners = {k: PhysicsAwareAStar(heuristic=h, heuristic_weight=w) for k, (h, w) in HEURISTICS.items()}
    inputs = ["baseline"] + [f"gnn_s{s}" for s in args.seeds]
    configs = [f"{i}|{h}" for i in inputs for h in HEURISTICS]

    rows = []
    for t_idx, stem in enumerate(stems):
        rec = man[stem]
        data = torch.load(str(_abs(args.graph_dir) / args.split / f"{stem}.pt"), weights_only=False)
        risk = np.load(rec["risk_npy"])
        valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
        hazard = np.load(rec["hazard_npy"])
        pm = data.pixel_membership.numpy()
        risk_inputs = {"baseline": data.x[:, 5].numpy().astype(np.float32)}
        for s, m in models.items():
            risk_inputs[f"gnn_s{s}"] = predict_nodes(m, data, dev).astype(np.float32)
        graphs = {i: build_networkx_graph(data, r, None) for i, r in risk_inputs.items()}
        for p in pairs_by_stem[stem]:
            start, goal = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            s_node, g_node = int(pm[start]), int(pm[goal])
            row = {"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"], "difficulty": p["difficulty"]}
            for i in inputs:
                G, nd = graphs[i]
                for hk, planner in planners.items():
                    t0 = time.perf_counter()
                    traj, st = planner.plan(G, nd, s_node, g_node, return_stats=True)
                    dt = (time.perf_counter() - t0) * 1e3
                    for k, v in pair_metrics(traj, st, dt, start, goal, hazard, valid).items():
                        row[f"{i}|{hk}|{k}"] = v
            rows.append(row)
        if (t_idx + 1) % 250 == 0 or t_idx + 1 == len(stems):
            el = time.time() - t_start
            print(f"{t_idx + 1}/{len(stems)} tiles | {el / 60:.1f} min | ETA "
                  f"{el / (t_idx + 1) * (len(stems) - t_idx - 1) / 60:.1f} min", flush=True)

    # --- statistics ---
    locs = sorted({r["alias"] for r in rows})
    loc_id = {a: i for i, a in enumerate(locs)}
    loc = np.array([loc_id[r["alias"]] for r in rows])
    diff = np.array([r["difficulty"] for r in rows])
    W = boot_weights(len(locs), args.n_boot, np.random.default_rng(args.boot_seed))
    col = lambda c, k: np.array([r[f"{c}|{k}"] for r in rows], dtype=np.float64)
    subsets = {"all": np.ones(len(rows), bool), "easy": diff == "easy", "hard": diff == "hard"}

    def loc_stats(v, m):
        s_, c_ = loc_ratio(np.where(m, v, np.nan), loc, len(locs))
        boot = (W @ s_) / np.maximum(W @ c_, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            per_loc = s_ / c_
        return float(np.nanmean(np.where(m, v, np.nan))), ci(boot), per_loc

    summary, paired = [], []
    for sub, m in subsets.items():
        for c in configs:
            for k in METRICS:
                mean, (lo, hi), _ = loc_stats(col(c, k), m)
                summary.append({"subset": sub, "config": c, "metric": k, "mean": mean,
                                "ci_lo": lo, "ci_hi": hi, "n_pairs": int(m.sum())})
        for k in METRICS:   # GNN mean ± std over seeds
            for hk in HEURISTICS:
                vals = [loc_stats(col(f"gnn_s{s}|{hk}", k), m)[0] for s in args.seeds]
                summary.append({"subset": sub, "config": f"gnn_mean_over_seeds|{hk}", "metric": k,
                                "mean": float(np.mean(vals)), "std_over_seeds": float(np.std(vals, ddof=1)),
                                "n_pairs": int(m.sum())})
        comps = [(f"{i}|admissible", f"{i}|legacy") for i in inputs]
        comps += [(f"gnn_s{s}|{hk}", f"baseline|{hk}") for hk in HEURISTICS for s in args.seeds]
        for a, b in comps:
            for k in ("success", "haz_px", "hcr_dem", "plr", "cost", "expanded", "runtime_ms"):
                d = col(a, k) - col(b, k)
                mean, (lo, hi), per_loc = loc_stats(d, m)
                paired.append({"subset": sub, "comparison": f"{a} - {b}", "metric": k, "delta": mean,
                               "ci_lo": lo, "ci_hi": hi, "wilcoxon_p_locations": wilcoxon_p(per_loc),
                               "n_locations": int(np.isfinite(per_loc).sum())})

    def write(path, rs):
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rs)
    write(outs["per_pair"], rows)
    write(outs["summary"], summary)
    write(outs["paired"], paired)
    import networkx, torch_geometric, platform
    meta = {"args": vars(args), "n_pairs": len(rows), "n_tiles": len(stems), "locations": locs,
            "heuristics": HEURISTICS, "runtime_s": round(time.time() - t_start, 1),
            "code": "uncommitted working tree",
            "env": {"python": platform.python_version(), "torch": torch.__version__,
                    "pyg": torch_geometric.__version__, "networkx": networkx.__version__,
                    "numpy": np.__version__, "device": str(dev)},
            "notes": ["GNN = deterministic eval forward, no MC dropout, no uncertainty penalty.",
                      "GNN checkpoints were trained on legacy_v2 labels; truth here is the graph dir's rule.",
                      f"Location bootstrap over {len(locs)} val locations: CIs are wide."]}
    with open(outs["meta"], "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"done {len(rows)} pairs in {(time.time() - t_start) / 60:.1f} min -> {prefix}_*")


if __name__ == "__main__":
    main()
