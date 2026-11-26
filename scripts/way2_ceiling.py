"""
way2_ceiling.py — Way 2 W0: true-map ceiling check for superpixel planning (val only).

Design, definitions and gate are fixed in docs/decision_log.md D021 (written before this
script). Every planner plans on the TRUE map and every path is scored with the same pixel
scorer (src/evaluation/path_scoring.score_path) as the oracle:

  i        stored KNN(+bridge) edges, node-mean cost (build_networkx_graph, true mean risk) = E015 "planner"
  i_frac   same, node input = true hazardous fraction                                     = E015 "planner_frac"
  ii       touching edges (4-conn), node-mean cost
  iii      touching edges, c*_ij = path_cost of the Bresenham crossing between rounded centroids
  v        touching edges, portal routing: centroid(i) → p_i → p_j → centroid(j)
  <k>_c    corridor stage for k ∈ {i, ii, iii, v}: pixel MCP on the true cost restricted to the
           superpixels crossed by k's rasterised polyline + their 1-ring of touching neighbours
           (iii_c is W0 planner (iv))
  theta    Theta* on the true pixel cost (subsample only; --mode theta)
  oracle   MCP_Geometric on the true pixel cost (reused from --reuse_oracle after a check)

Graph planners: PhysicsAwareAStar (admissible, w 1) with G.graph["c_min"] = min over edges of
cost / normalised length, which keeps h = c_min·‖Δpos‖/diag admissible and consistent for any
positive edge costs (K007).

Modes (run from project root):
  plan      python scripts/way2_ceiling.py --mode plan --num_shards 5 --shard_index 0 \
                --out_prefix results/tables/way2_w0
  theta     python scripts/way2_ceiling.py --mode theta --num_shards 4 --shard_index 0 \
                --out_prefix results/tables/way2_w0
  aggregate python scripts/way2_ceiling.py --mode aggregate --out_prefix results/tables/way2_w0
Shard files: {prefix}_{plan,theta}_shard{k}of{n}_{per_pair,per_tile}.csv; aggregate writes
{prefix}_summary.csv, _per_location.csv, _gate.json. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.path_scoring import pixel_cost_grid, rasterize_polyline, score_path, true_node_inputs
from src.graph.touching import portals, to_edge_index, touching_edges
from src.planning.astar import PhysicsAwareAStar, build_networkx_graph, load_planning_config
from src.planning.grid_astar import grid_mcp
from src.planning.theta_star import segment_cost, theta_star

logging.getLogger("src.planning.astar").setLevel(logging.ERROR)

GRAPH_PLANNERS = ["i", "i_frac", "ii", "iii", "v"]
CORRIDOR_OF = ["i", "ii", "iii", "v"]
METRICS = ["found", "cost", "rel_regret", "hazard_len_m", "success", "success_strict",
           "length_ratio", "runtime_s"]
MISREGISTERED = "Canyon Walls_059382"     # K016
POLAR = "Polar_057851"
THETA_PER_LOCATION = 140                  # D021
G0_GAP, G0_MARGIN, R3_SHARE = 0.25, 0.03, 0.5


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- graphs
def centroid_px(data, H, W):
    pos = data.pos.numpy().astype(np.float64)                      # (x = col, y = row)
    r = np.clip(np.rint(pos[:, 1]), 0, H - 1).astype(np.int64)
    c = np.clip(np.rint(pos[:, 0]), 0, W - 1).astype(np.int64)
    return r, c


def custom_graph(data, edge_index, edge_costs, template_G):
    """nx.DiGraph with given directed edge costs; c_min / tile_diag as build_networkx_graph."""
    import networkx as nx
    pos = data.pos.numpy().astype(np.float64)
    diag = template_G.graph["tile_diag"]
    G = nx.DiGraph(tile_diag=diag)
    G.add_nodes_from(range(pos.shape[0]))
    c_min = math.inf
    for (i, j), c in zip(edge_index.T.tolist(), edge_costs.tolist()):
        c = max(float(c), 1e-10)
        G.add_edge(i, j, cost=c)
        d = math.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]) / diag
        if d > 0:
            c_min = min(c_min, c / d)
    G.graph["c_min"] = float(c_min) if math.isfinite(c_min) else 0.0
    return G


def build_tile(data, cost):
    H, W = cost.shape
    pm = data.pixel_membership.numpy().astype(np.int64)
    cr, cc = centroid_px(data, H, W)
    pairs, blen = touching_edges(pm, 4)
    tei = to_edge_index(pairs)
    inputs = true_node_inputs(data)
    t0 = time.perf_counter()
    G_i, nd = build_networkx_graph(data, inputs["planner"], None)
    t_i = time.perf_counter() - t0
    t0 = time.perf_counter()
    G_if, _ = build_networkx_graph(data, inputs["planner_frac"], None)
    t_if = time.perf_counter() - t0
    t0 = time.perf_counter()
    d_t = SimpleNamespace(x=data.x, pos=data.pos, tier=getattr(data, "tier", None),
                          edge_index=torch.from_numpy(tei))
    G_ii, _ = build_networkx_graph(d_t, inputs["planner"], None)
    t_ii = time.perf_counter() - t0
    # (iii) crossing cost per direction (the scorer rasterises in travel direction)
    t0 = time.perf_counter()
    c3 = np.array([segment_cost(cost, cr[i], cc[i], cr[j], cc[j]) for i, j in tei.T])
    G_iii = custom_graph(data, tei, c3, G_i)
    t_iii = time.perf_counter() - t0
    # (v) portal cost per direction
    t0 = time.perf_counter()
    pr = portals(pm, pairs)                                    # (E, 2, 2): p_lo, p_hi
    portal = {}
    for k, (a, b) in enumerate(pairs.tolist()):
        portal[(a, b)] = (tuple(pr[k, 0]), tuple(pr[k, 1]))
        portal[(b, a)] = (tuple(pr[k, 1]), tuple(pr[k, 0]))
    c5 = []
    for i, j in tei.T.tolist():
        pi, pj = portal[(i, j)]
        c5.append(segment_cost(cost, cr[i], cc[i], *pi) + segment_cost(cost, *pi, *pj)
                  + segment_cost(cost, *pj, cr[j], cc[j]))
    G_v = custom_graph(data, tei, np.array(c5), G_i)
    t_v = time.perf_counter() - t0
    nbr = defaultdict(set)
    for a, b in pairs.tolist():
        nbr[a].add(b); nbr[b].add(a)
    stored = data.edge_index.numpy()
    st_und = {(min(a, b), max(a, b)) for a, b in stored.T.tolist() if a != b}
    touch_set = {(a, b) for a, b in pairs.tolist()}
    return SimpleNamespace(
        pm=pm, cr=cr, cc=cc, nd=nd, portal=portal, nbr=nbr, touch_set=touch_set,
        graphs={"i": G_i, "i_frac": G_if, "ii": G_ii, "iii": G_iii, "v": G_v},
        build_s={"i": t_i, "i_frac": t_if, "ii": t_ii, "iii": t_iii, "v": t_v},
        n_stored_und=len(st_und), n_touch=len(touch_set),
        n_stored_nontouch=len(st_und - touch_set), n_nodes=int(pm.max()) + 1)


def node_path(planner, G, nd, s, g):
    traj = planner.plan(G, nd, s, g)
    return None if traj is None else [w.node_id for w in traj.waypoints]


def polyline(T, kind, nodes, start, goal):
    pts = [start]
    for a, (n) in enumerate(nodes):
        if kind == "v" and a > 0:
            pi, pj = T.portal[(nodes[a - 1], n)]
            pts += [pi, pj]
        pts.append((int(T.cr[n]), int(T.cc[n])))
    return pts + [goal]


def corridor_path(T, cost, pts, start, goal):
    rr, cc = rasterize_polyline(pts)
    S = set(np.unique(T.pm[rr, cc]).tolist())
    ring = set()
    for n in S:
        ring |= T.nbr[n]
    mask = np.isin(T.pm, np.fromiter(S | ring, np.int64))
    rows, cols = np.nonzero(mask)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    sub = np.where(mask[r0:r1, c0:c1], cost[r0:r1, c0:c1], np.inf)
    path, _ = grid_mcp(sub, (start[0] - r0, start[1] - c0), (goal[0] - r0, goal[1] - c0))
    if path is None:
        return None, mask.sum()
    return list(zip((path[0] + r0).tolist(), (path[1] + c0).tolist())), int(mask.sum())


def score_row(row, k, pts, cost, hazard, valid, px_m, c_or, len_or, runtime):
    if pts is None:
        row.update({f"{k}|{m}": float("nan") for m in METRICS})
        row[f"{k}|found"] = 0.0
        return
    s = score_path(pts, cost, hazard, valid, px_m)
    row.update({f"{k}|found": 1.0, f"{k}|cost": s["cost"], f"{k}|rel_regret": (s["cost"] - c_or) / c_or,
                f"{k}|hazard_len_m": s["hazard_len_m"], f"{k}|success": s["success"],
                f"{k}|success_strict": s["success_strict"],
                f"{k}|length_ratio": s["length_px"] / max(len_or, 1e-9), f"{k}|runtime_s": runtime})


def crossing_hazard(T, hazard, valid, a, b):
    from skimage.draw import line
    rr, cc = line(int(T.cr[a]), int(T.cc[a]), int(T.cr[b]), int(T.cc[b]))
    return bool(np.any((hazard[rr, cc] > 0) & valid[rr, cc]))


# --------------------------------------------------------------------------- io
def load_inputs(args):
    with open(_abs(args.manifest)) as f:
        man = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}
    pairs_by_stem = defaultdict(list)
    with open(_abs(args.pairs)) as f:
        for r in csv.DictReader(f):
            pairs_by_stem[r["stem"]].append(r)
    oracle = {}
    with open(_abs(args.reuse_oracle)) as f:
        for r in csv.DictReader(f):
            oracle[r["pair_id"]] = {k: float(r[k]) for k in (
                "oracle|cost", "oracle|hazard_len_m", "oracle|success", "oracle|success_strict",
                "oracle|length_px")}
    return man, pairs_by_stem, oracle


def tile_arrays(rec, params):
    risk = np.load(rec["risk_npy"]).astype(np.float32)
    valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
    hazard = np.load(rec["hazard_npy"])
    return pixel_cost_grid(risk, valid, params), hazard, valid, float(rec.get("pixel_size_m") or 1.0)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def load_graph(args, stem):
    d = torch.load(str(_abs(args.graph_dir) / "val" / f"{stem}.pt"), weights_only=False)
    if (d.graph_stats or {}).get("use_target_for_slic") is not False:
        sys.exit(f"{stem}: graph not built leak-free (D017)")
    return d


# --------------------------------------------------------------------------- modes
def run_plan(args, stems, man, pairs_by_stem, oracle, prefix):
    params = load_planning_config()
    planner = PhysicsAwareAStar()
    rows, tiles = [], []
    t_start = time.time()
    for t_idx, stem in enumerate(stems):
        rec = man[stem]
        data = load_graph(args, stem)
        cost, hazard, valid, px_m = tile_arrays(rec, params)
        T = build_tile(data, cost)
        n_pairs_tile = len(pairs_by_stem[stem])
        jump = dict(steps=0, nontouch=0, nontouch_haz=0, touch_haz=0)
        n_drop = 0
        for p in pairs_by_stem[stem]:
            start, goal = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            s_n, g_n = int(T.pm[start]), int(T.pm[goal])
            row = {"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"],
                   "difficulty": p["difficulty"], "same_superpixel": float(s_n == g_n)}
            row.update(oracle[p["pair_id"]])
            if s_n == g_n:
                n_drop += 1
                rows.append(row)
                continue
            c_or, len_or = row["oracle|cost"], row["oracle|length_px"]
            for k in GRAPH_PLANNERS:
                t0 = time.perf_counter()
                nodes = node_path(planner, T.graphs[k], T.nd, s_n, g_n)
                pts = None if nodes is None else polyline(T, k, nodes, start, goal)
                rt = time.perf_counter() - t0 + T.build_s[k] / n_pairs_tile
                score_row(row, k, pts, cost, hazard, valid, px_m, c_or, len_or, rt)
                row[f"{k}|n_hops"] = float("nan") if nodes is None else len(nodes) - 1
                if k == "i" and nodes is not None:
                    for a, b in zip(nodes[:-1], nodes[1:]):
                        t = (min(a, b), max(a, b)) in T.touch_set
                        hz = crossing_hazard(T, hazard, valid, a, b)
                        jump["steps"] += 1
                        jump["nontouch"] += (not t)
                        jump["nontouch_haz"] += (not t) and hz
                        jump["touch_haz"] += t and hz
                if k in CORRIDOR_OF:
                    if pts is None:
                        score_row(row, f"{k}_c", None, cost, hazard, valid, px_m, c_or, len_or, 0.0)
                        continue
                    t0 = time.perf_counter()
                    cpts, area = corridor_path(T, cost, pts, start, goal)
                    score_row(row, f"{k}_c", cpts, cost, hazard, valid, px_m, c_or, len_or,
                              rt + time.perf_counter() - t0)
                    row[f"{k}_c|corridor_px"] = area
            rows.append(row)
        tiles.append({"stem": stem, "alias": rec["alias"], "n_nodes": T.n_nodes,
                      "n_stored_undirected": T.n_stored_und, "n_touching": T.n_touch,
                      "n_stored_nontouching": T.n_stored_nontouch, "n_pairs": n_pairs_tile,
                      "n_dropped_same_superpixel": n_drop,
                      **{f"i_path_{k}": v for k, v in jump.items()},
                      **{f"build_s_{k}": v for k, v in T.build_s.items()}})
        if (t_idx + 1) % 25 == 0 or t_idx + 1 == len(stems):
            el = time.time() - t_start
            print(f"{t_idx + 1}/{len(stems)} tiles | {el / 60:.1f} min | ETA "
                  f"{el / (t_idx + 1) * (len(stems) - t_idx - 1) / 60:.1f} min", flush=True)
    write_csv(f"{prefix}_per_pair.csv", rows)
    write_csv(f"{prefix}_per_tile.csv", tiles)


def theta_subsample(args, man, pairs_by_stem):
    """D021: 140 kept pairs per location, rng default_rng(0) per location (sorted pair ids)."""
    kept = defaultdict(list)
    for stem in sorted(pairs_by_stem):
        pm = load_graph(args, stem).pixel_membership.numpy()
        for p in pairs_by_stem[stem]:
            if pm[int(p["start_r"]), int(p["start_c"])] != pm[int(p["goal_r"]), int(p["goal_c"])]:
                kept[p["alias"]].append(p["pair_id"])
    chosen = []
    for alias in sorted(kept):
        ids = sorted(kept[alias])
        rng = np.random.default_rng(0)
        chosen += [ids[i] for i in sorted(rng.choice(len(ids), size=min(THETA_PER_LOCATION, len(ids)),
                                                     replace=False))]
    return chosen


def run_theta(args, man, pairs_by_stem, oracle, prefix):
    params = load_planning_config()
    sel_path = Path(f"{_abs(args.out_prefix)}_theta_subsample.csv")
    chosen = theta_subsample(args, man, pairs_by_stem)          # deterministic in every shard
    if args.shard_index == 0 and not sel_path.exists():
        write_csv(sel_path, [{"pair_id": c} for c in chosen])
    chosen = chosen[args.shard_index::args.num_shards]
    by_id = {p["pair_id"]: p for ps in pairs_by_stem.values() for p in ps}
    rows, t_start, cache = [], time.time(), {}
    for n, pid in enumerate(chosen):
        p = by_id[pid]
        if p["stem"] not in cache:
            cache = {p["stem"]: tile_arrays(man[p["stem"]], params)}
        cost, hazard, valid, px_m = cache[p["stem"]]
        start, goal = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        row = {"pair_id": pid, "stem": p["stem"], "alias": p["alias"], "difficulty": p["difficulty"],
               **oracle[pid]}
        t0 = time.perf_counter()
        pts, _ = theta_star(cost, start, goal)
        score_row(row, "theta", pts, cost, hazard, valid, px_m, row["oracle|cost"],
                  row["oracle|length_px"], time.perf_counter() - t0)
        row["theta|n_vertices"] = float("nan") if pts is None else len(pts)
        rows.append(row)
        el = time.time() - t_start
        print(f"{n + 1}/{len(chosen)} pairs | {el / 60:.1f} min | ETA "
              f"{el / (n + 1) * (len(chosen) - n - 1) / 60:.1f} min", flush=True)
    write_csv(f"{prefix}_per_pair.csv", rows)


def check_oracle(args, stems, man, pairs_by_stem, oracle, n_check):
    params = load_planning_config()
    worst = 0.0
    for stem in stems[:: max(1, len(stems) // n_check)][:n_check]:
        cost, *_ = tile_arrays(man[stem], params)
        p = pairs_by_stem[stem][0]
        _, c = grid_mcp(cost, (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"])))
        worst = max(worst, abs(c - oracle[p["pair_id"]]["oracle|cost"]) / oracle[p["pair_id"]]["oracle|cost"])
    print(f"oracle reuse check on {n_check} pairs: max relative |Δ cost| = {worst:.2e}")
    if worst > 1e-9:
        sys.exit("reused oracle costs do not reproduce: recompute the oracle")
    return worst


# --------------------------------------------------------------------------- aggregate
def run_aggregate(args, prefix):
    from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p
    outs = [Path(f"{prefix}_{s}") for s in ("summary.csv", "per_location.csv", "gate.json")]
    if any(p.exists() for p in outs):
        sys.exit(f"Refusing to overwrite {prefix}_summary/per_location/gate")

    def read(kind):
        rows, tiles = [], []
        for f in sorted(Path(prefix).parent.glob(f"{Path(prefix).name}_{kind}_shard*_per_pair.csv")):
            rows += list(csv.DictReader(open(f)))
            tf = Path(str(f).replace("_per_pair.csv", "_per_tile.csv"))
            if tf.exists():
                tiles += list(csv.DictReader(open(tf)))
        return rows, tiles

    plan_rows, tiles = read("plan")
    theta_rows, _ = read("theta")
    n_all = len(plan_rows)
    plan_rows = [r for r in plan_rows if float(r["same_superpixel"]) == 0.0]
    locs = sorted({r["alias"] for r in plan_rows})
    lid = {a: i for i, a in enumerate(locs)}
    W = boot_weights(len(locs), 2000, np.random.default_rng(0))

    def arr(rows, k):
        return np.array([float(r[k]) if r.get(k, "") not in ("", "nan") else np.nan for r in rows])

    def loc_of(rows):
        return np.array([lid[r["alias"]] for r in rows])

    def sums(v, loc, m):
        mm = m & np.isfinite(v)
        return (np.bincount(loc[mm], weights=v[mm], minlength=len(locs)),
                np.bincount(loc[mm], minlength=len(locs)).astype(float))

    methods = ["oracle"] + GRAPH_PLANNERS + [f"{k}_c" for k in CORRIDOR_OF]
    subsets = {"all": lambda r: True, "easy": lambda r: r["difficulty"] == "easy",
               "hard": lambda r: r["difficulty"] == "hard",
               "no_canyon_walls": lambda r: r["alias"] != MISREGISTERED,
               "polar_only": lambda r: r["alias"] == POLAR}
    summary, gate = [], {}
    loc_p = loc_of(plan_rows)
    for sub, f in subsets.items():
        m = np.array([f(r) for r in plan_rows])
        boot_means = {}
        for k in methods:
            for met in (["cost", "hazard_len_m", "success", "success_strict"] if k == "oracle" else METRICS):
                v = arr(plan_rows, f"{k}|{met}")
                s_, c_ = sums(v, loc_p, m)
                b = (W @ s_) / np.maximum(W @ c_, 1)
                if met == "success":
                    boot_means[k] = b
                lo, hi = ci(b)
                summary.append({"subset": sub, "method": k, "metric": met, "stat": "mean",
                                "value": float(s_.sum() / max(c_.sum(), 1)), "ci_lo": lo, "ci_hi": hi,
                                "n_pairs": int(c_.sum())})
            if k != "oracle":
                rr = arr(plan_rows, f"{k}|rel_regret")
                mm = m & np.isfinite(rr)
                for q, name in ((0.5, "median"), (0.9, "p90")):
                    summary.append({"subset": sub, "method": k, "metric": "rel_regret", "stat": name,
                                    "value": float(np.quantile(rr[mm], q)) if mm.any() else float("nan"),
                                    "n_pairs": int(mm.sum())})
        S = {k: float(np.nanmean(arr([r for r, x in zip(plan_rows, m) if x], f"{k}|success")))
             for k in methods}
        base = S["oracle"] - S["i"]
        for k in methods[1:]:
            g = (S[k] - S["i"]) / base if base else float("nan")
            gb = (boot_means[k] - boot_means["i"]) / (boot_means["oracle"] - boot_means["i"])
            lo, hi = ci(gb)
            summary.append({"subset": sub, "method": k, "metric": "gap_recovered_vs_oracle",
                            "stat": "ratio_of_means", "value": g, "ci_lo": lo, "ci_hi": hi,
                            "n_pairs": int(m.sum())})
        if sub == "all":
            r3 = (S["v"] - S["iii"]) / (S["oracle"] - S["iii"])
            r3b = (boot_means["v"] - boot_means["iii"]) / (boot_means["oracle"] - boot_means["iii"])
            d32 = boot_means["iii"] - boot_means["ii"]
            gap_b = (boot_means["iii"] - boot_means["i"]) / (boot_means["oracle"] - boot_means["i"])
            # per-location success (for location deltas)
            per_loc = {k: (sums(arr(plan_rows, f"{k}|success"), loc_p, m)[0] /
                           np.maximum(sums(arr(plan_rows, f"{k}|success"), loc_p, m)[1], 1)) for k in methods}
            gate = {
                "S": S, "gap_iii": (S["iii"] - S["i"]) / base, "gap_iii_ci": ci(gap_b),
                "gap_ii": (S["ii"] - S["i"]) / base, "iii_minus_ii": S["iii"] - S["ii"],
                "iii_minus_ii_ci": ci(d32), "oracle_minus_i": base,
                "oracle_minus_i_ci": ci(boot_means["oracle"] - boot_means["i"]),
                "r3_share_v": r3, "r3_share_v_ci": ci(r3b),
                "per_location_success": {k: dict(zip(locs, map(float, v))) for k, v in per_loc.items()},
                "iii_minus_i_locations_improved": int(np.sum(per_loc["iii"] > per_loc["i"])),
                "wilcoxon_iii_vs_i": wilcoxon_p(per_loc["iii"] - per_loc["i"]),
                "wilcoxon_iii_vs_ii": wilcoxon_p(per_loc["iii"] - per_loc["ii"]),
            }
            g0_cont = gate["gap_iii"] >= G0_GAP and gate["iii_minus_ii"] >= G0_MARGIN
            gate["G0"] = ("continue" if g0_cont else
                          "stop_abstraction_limit" if gate["gap_iii"] < G0_GAP else
                          "stop_knn_jump_is_main_fix")
            gate["R3"] = "switch_to_portal_routing" if r3 >= R3_SHARE else "keep_centroid_routing"
            gate["rules"] = {"G0": f"continue iff gap_iii >= {G0_GAP} and S_iii - S_ii >= {G0_MARGIN} (D021)",
                             "R3": f"portal iff (S_v - S_iii)/(S_oracle - S_iii) >= {R3_SHARE} (D021)"}
    # Theta* subsample (oracle on the same pairs)
    if theta_rows:
        loc_t = loc_of(theta_rows)
        mt = np.ones(len(theta_rows), bool)
        for k, mets in (("oracle", ["cost", "hazard_len_m", "success"]), ("theta", METRICS)):
            for met in mets:
                v = arr(theta_rows, f"{k}|{met}")
                s_, c_ = sums(v, loc_t, mt)
                lo, hi = ci((W @ s_) / np.maximum(W @ c_, 1))
                summary.append({"subset": "theta_subsample", "method": k, "metric": met, "stat": "mean",
                                "value": float(s_.sum() / max(c_.sum(), 1)), "ci_lo": lo, "ci_hi": hi,
                                "n_pairs": int(c_.sum())})
        rr = arr(theta_rows, "theta|rel_regret")
        for q, name in ((0.5, "median"), (0.9, "p90")):
            summary.append({"subset": "theta_subsample", "method": "theta", "metric": "rel_regret",
                            "stat": name, "value": float(np.nanquantile(rr, q)), "n_pairs": int(np.isfinite(rr).sum())})
        sub_ids = {r["pair_id"] for r in theta_rows}
        same = [r for r in plan_rows if r["pair_id"] in sub_ids]
        for k in GRAPH_PLANNERS + [f"{k}_c" for k in CORRIDOR_OF]:
            summary.append({"subset": "theta_subsample", "method": k, "metric": "success", "stat": "mean",
                            "value": float(np.nanmean(arr(same, f"{k}|success"))), "n_pairs": len(same)})
        gate["theta_subsample"] = {"n_pairs": len(theta_rows),
                                   "success_theta": float(np.nanmean(arr(theta_rows, "theta|success"))),
                                   "success_oracle": float(np.nanmean(arr(theta_rows, "oracle|success"))),
                                   "median_runtime_s": float(np.nanmedian(arr(theta_rows, "theta|runtime_s")))}
    # jump statistics and edge counts
    ti = lambda k: np.array([float(t[k]) for t in tiles])
    gate["edges"] = {"n_tiles": len(tiles), "mean_nodes": float(ti("n_nodes").mean()),
                     "mean_stored_undirected": float(ti("n_stored_undirected").mean()),
                     "mean_touching_undirected": float(ti("n_touching").mean()),
                     "share_stored_nontouching": float(ti("n_stored_nontouching").sum() / ti("n_stored_undirected").sum()),
                     "i_path_steps": int(ti("i_path_steps").sum()),
                     "share_i_steps_nontouching": float(ti("i_path_nontouch").sum() / ti("i_path_steps").sum()),
                     "p_hazard_crossing_given_nontouching_step": float(ti("i_path_nontouch_haz").sum() / max(ti("i_path_nontouch").sum(), 1)),
                     "p_hazard_crossing_given_touching_step": float(ti("i_path_touch_haz").sum() / max(ti("i_path_steps").sum() - ti("i_path_nontouch").sum(), 1))}
    gate["pairs"] = {"total": n_all, "dropped_same_superpixel": n_all - len(plan_rows), "kept": len(plan_rows)}
    for k in methods[1:]:
        rt = arr(plan_rows, f"{k}|runtime_s")
        gate.setdefault("runtime_s_median_p90", {})[k] = [float(np.nanmedian(rt)), float(np.nanquantile(rt, 0.9))]
    # per-location table
    per_loc_rows = []
    for a in locs:
        rs = [r for r in plan_rows if r["alias"] == a]
        o = {"alias": a, "n_pairs": len(rs)}
        for k in methods:
            for met in ("success", "hazard_len_m"):
                o[f"{k}|{met}"] = float(np.nanmean(arr(rs, f"{k}|{met}")))
        per_loc_rows.append(o)
    write_csv(outs[0], summary)
    write_csv(outs[1], per_loc_rows)
    gate["env"] = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}
    with open(outs[2], "w") as fh:
        json.dump(gate, fh, indent=2, default=float)
    print(json.dumps({k: gate[k] for k in ("G0", "R3", "S", "gap_iii", "gap_iii_ci", "iii_minus_ii",
                                            "r3_share_v", "pairs", "edges") if k in gate}, indent=2, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["plan", "theta", "aggregate"])
    ap.add_argument("--graph_dir", default="data/processed/graphs_v3cnn")
    ap.add_argument("--manifest", default="data/processed/tile_manifest_physical_v3_val.csv")
    ap.add_argument("--pairs", default="results/pairs/pairs_val.csv")
    ap.add_argument("--reuse_oracle", default="results/tables/phase2_val_per_pair.csv")
    ap.add_argument("--check_oracle", type=int, default=20, help="pairs recomputed to verify --reuse_oracle")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke: first N tiles (prefix must contain smoke)")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    if args.max_tiles and "smoke" not in args.out_prefix:
        sys.exit("partial runs must write to a prefix containing 'smoke'")
    if args.mode == "aggregate":
        return run_aggregate(args, _abs(args.out_prefix))
    prefix = Path(f"{_abs(args.out_prefix)}_{args.mode}_shard{args.shard_index}of{args.num_shards}")
    if Path(f"{prefix}_per_pair.csv").exists():
        sys.exit(f"Refusing to overwrite {prefix}_per_pair.csv")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    man, pairs_by_stem, oracle = load_inputs(args)
    stems = sorted(pairs_by_stem)
    if args.max_tiles:
        stems = stems[:: max(1, len(stems) // args.max_tiles)][: args.max_tiles]
        pairs_by_stem = {s: pairs_by_stem[s] for s in stems}
    if args.shard_index == 0 and args.check_oracle:
        check_oracle(args, stems, man, pairs_by_stem, oracle, min(args.check_oracle, len(stems)))
    if args.mode == "plan":
        run_plan(args, stems[args.shard_index::args.num_shards], man, pairs_by_stem, oracle, prefix)
    else:
        run_theta(args, man, pairs_by_stem, oracle, prefix)
    print(f"done -> {prefix}_*")


if __name__ == "__main__":
    main()
