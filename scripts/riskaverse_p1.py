"""
riskaverse_p1.py — Risk-averse planning on the CNN-predicted map (design and rules D028; plan
docs/superpowers/plans/2026-10-16-riskaverse-planning.md).

Modes
  plan       val tiles only; first 10 pairs per tile; for every cost family × knob
             (src/planning/risk_costs.py) a full-tile pixel search (same MCP engine as E026) and a
             1-ring superpixel corridor on the same cost; every path scored on the TRUE map
             → <prefix>_val_shard<i>of<n>_per_pair.csv / _per_tile.csv
  aggregate  leave-one-location-out knob choice per family, location bootstrap, D028 rules
             → <prefix>_summary.csv, _per_location.csv, _curves.csv, _verdict.json

Maps: p_full (pipeline CNN, region means checked against stored x[:, 5]); p_mean / p_std over the
5-CNN val ensemble (none of the members saw a val location); p_mc / s_mc over 10 MC-dropout passes.
Planning never uses a DEM array.

Run from project root:
    python scripts/riskaverse_p1.py --mode plan --num_shards 5 --shard_index 0 --out_prefix results/tables/riskaverse_p1
    python scripts/riskaverse_p1.py --mode aggregate --out_prefix results/tables/riskaverse_p1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.cnn_maps import FULL_CKPT, CnnMapper, ensemble_ckpts
from src.evaluation.path_scoring import pixel_cost_grid, score_path
from src.planning.astar import load_planning_config
from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, mcp_search, polyline,
                                   regions_on_points)
from src.planning.risk_costs import FAMILIES, cautious_cost, risk_map, scale_mult

MANIFEST = "data/processed/tile_manifest_physical_v3_val.csv"
PAIRS = "results/pairs/pairs_val.csv"
GRAPH_DIR = "data/processed/graphs_v3cnn/val"
PLANNERS = ("px", "k1")
METRICS = ["found", "success", "cost_true", "rel_regret", "hazard_len_m", "length_ratio", "search_s"]
NODE_MEAN_TOL = 1e-3
MC_PASSES, MC_SEED = 10, 0

# D028 thresholds (owner-approved 2026-10-16)
R1_MIN, R2_MIN, MIN_LOCS, LEN_CAP = 0.05, 0.02, 6, 1.30
PRIMARY = ("scale", "mean", "ucb")


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def configs():
    return [(f, k) for f, ks in FAMILIES.items() for k in ks]


def col(f, k, p, m):
    return f"{f}|{k:g}|{p}|{m}"


# --------------------------------------------------------------------------- plan
def load_maps(rec, stem, mapper):
    d = torch.load(str(_abs(GRAPH_DIR) / f"{stem}.pt"), weights_only=False)
    if (d.graph_stats or {}).get("use_target_for_slic") is not False:
        sys.exit(f"{stem}: graph not built leak-free (D017)")
    image = np.load(rec["image_npy"]).astype(np.float32)
    stack = mapper.prob_stack(image, ensemble_ckpts(rec["alias"], "val"))
    p_full = stack[0]                                          # VAL_ENSEMBLE[0] is the pipeline CNN
    pm = d.pixel_membership.numpy().astype(np.int64)
    n = int(pm.max()) + 1
    mean = np.bincount(pm.ravel(), p_full.astype(np.float64).ravel(), n) / np.bincount(pm.ravel(), minlength=n)
    diff = float(np.abs(mean - d.x[:, 5].numpy()).max())
    if diff > NODE_MEAN_TOL:
        sys.exit(f"{stem}: CNN map does not reproduce stored node means (max |Δ| {diff:.2e})")
    mc = mapper.prob_mc(image, FULL_CKPT, MC_PASSES, MC_SEED)
    maps = {"p_full": p_full, "p_mean": stack.mean(0), "p_std": stack.std(0),
            "p_mc": mc.mean(0), "s_mc": mc.std(0)}
    risk = np.load(rec["risk_npy"]).astype(np.float32)
    valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
    return pm, maps, risk, valid, np.load(rec["hazard_npy"]), float(rec.get("pixel_size_m") or 1.0), diff


def score(row, key, path, cost_true, hazard, valid, px_m, c_or, len_or, secs):
    if path is None:
        row.update({f"{key}|{m}": float("nan") for m in METRICS})
        row[f"{key}|found"] = 0.0
        return
    s = score_path(path, cost_true, hazard, valid, px_m)
    row.update({f"{key}|found": 1.0, f"{key}|success": s["success"], f"{key}|cost_true": s["cost"],
                f"{key}|rel_regret": (s["cost"] - c_or) / c_or if c_or else float("nan"),
                f"{key}|hazard_len_m": s["hazard_len_m"],
                f"{key}|length_ratio": s["length_px"] / len_or if len_or else float("nan"),
                f"{key}|search_s": secs})


def run_plan(args):
    prefix = f"{args.out_prefix}_val_shard{args.shard_index}of{args.num_shards}"
    smoke = "smoke" in args.out_prefix
    if Path(f"{prefix}_per_pair.csv").exists() and not smoke:
        sys.exit(f"Refusing to overwrite {prefix}_per_pair.csv")
    if args.one_per_location and not smoke:
        sys.exit("--one_per_location needs 'smoke' in --out_prefix")
    params = load_planning_config()
    with open(_abs(MANIFEST)) as f:
        man = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}
    pairs = defaultdict(list)
    with open(_abs(PAIRS)) as f:
        for r in csv.DictReader(f):
            if int(r["k"]) < args.pairs_per_tile:
                pairs[r["stem"]].append(r)
    stems = sorted(pairs)
    if args.one_per_location:
        first = {}
        for s in stems:
            first.setdefault(man[s]["alias"], s)
        stems = sorted(first.values())
    stems = stems[args.shard_index::args.num_shards]
    mapper = CnnMapper()
    rows, tiles = [], []
    t_start = time.time()
    for t_idx, stem in enumerate(stems):
        rec = man[stem]
        pm, maps, risk, valid, hazard, px_m, diff = load_maps(rec, stem, mapper)
        cost_true = pixel_cost_grid(risk, valid, params)
        plans = {}
        for f, k in configs():
            cost = cautious_cost(risk_map(f, maps, k), params, scale_mult(f, k))
            plans[(f, k)] = (cost, build_coarse_graph(pm, cost))
        for p in pairs[stem]:
            s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            o = mcp_search(cost_true, s, g)
            so = score_path(o.path, cost_true, hazard, valid, px_m)
            c_or, len_or = so["cost"], so["length_px"]
            row = {"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"], "difficulty": p["difficulty"],
                   "oracle|cost_true": c_or, "oracle|length_px": len_or, "oracle|success": so["success"]}
            for (f, k), (cost, cg) in plans.items():
                px = mcp_search(cost, s, g)
                score(row, f"{f}|{k:g}|px", px.path, cost_true, hazard, valid, px_m, c_or, len_or, px.seconds)
                nodes = coarse_path(cg, s, g)
                if nodes is None:
                    score(row, f"{f}|{k:g}|k1", None, cost_true, hazard, valid, px_m, c_or, len_or, 0.0)
                    continue
                m = corridor_mask(pm, cg.nbr, regions_on_points(pm, polyline(cg, nodes, s, g)), 1)
                r = mcp_search(cost, s, g, m)
                score(row, f"{f}|{k:g}|k1", r.path, cost_true, hazard, valid, px_m, c_or, len_or, r.seconds)
            rows.append(row)
        tiles.append({"stem": stem, "alias": rec["alias"], "node_mean_diff": diff, "n_pairs": len(pairs[stem]),
                      "ens_std_mean": float(maps["p_std"].mean()), "ens_std_p99": float(np.quantile(maps["p_std"], 0.99)),
                      "mc_std_mean": float(maps["s_mc"].mean()), "mc_std_p99": float(np.quantile(maps["s_mc"], 0.99))})
        if (t_idx + 1) % 25 == 0 or t_idx + 1 == len(stems):
            el = time.time() - t_start
            print(f"{t_idx + 1}/{len(stems)} tiles | {el / 60:.1f} min | ETA "
                  f"{el / (t_idx + 1) * (len(stems) - t_idx - 1) / 60:.1f} min", flush=True)
    write_csv(f"{prefix}_per_pair.csv", rows)
    write_csv(f"{prefix}_per_tile.csv", tiles)


# --------------------------------------------------------------------------- aggregate
def lolo_choose(table, held_out, cap):
    """table[location][knob] = (n_success, n_pairs, length_ratios) for one family (D028)."""
    knobs = sorted({k for loc in table.values() for k in loc})
    stats = []
    for k in knobs:
        ns = sum(table[a][k][0] for a in table if a != held_out and k in table[a])
        np_ = sum(table[a][k][1] for a in table if a != held_out and k in table[a])
        lr = np.concatenate([np.asarray(table[a][k][2], float) for a in table if a != held_out and k in table[a]])
        stats.append((k, ns / max(np_, 1), float(np.median(lr)) if lr.size else float("inf")))
    ok = [s for s in stats if s[2] <= cap]
    if ok:
        best = max(s[1] for s in ok)
        return min(s[0] for s in ok if s[1] == best)
    return min(stats, key=lambda s: (s[2], s[0]))[0]


def _f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", "nan", None) else float("nan")


def run_aggregate(args):
    import warnings
    warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
    from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p
    prefix = args.out_prefix
    if Path(f"{prefix}_verdict.json").exists() and "smoke" not in prefix:
        sys.exit(f"Refusing to overwrite {prefix}_verdict.json")
    rows = []
    for f in sorted(Path(prefix).parent.glob(f"{Path(prefix).name}_val_shard*_per_pair.csv")):
        rows += list(csv.DictReader(open(f)))
    ids = [r["pair_id"] for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate pair_ids across shard files")
    locs = sorted({r["alias"] for r in rows})
    lid = {a: i for i, a in enumerate(locs)}
    by_loc = defaultdict(list)
    for r in rows:
        by_loc[r["alias"]].append(r)
    W = boot_weights(len(locs), 2000, np.random.default_rng(0))

    def loc_table(fam, planner):
        return {a: {k: (np.nansum([_f(r, col(fam, k, planner, "success")) for r in rs]),
                        sum(np.isfinite(_f(r, col(fam, k, planner, "success"))) for r in rs),
                        np.array([_f(r, col(fam, k, planner, "length_ratio")) for r in rs]))
                    for k in FAMILIES[fam]} for a, rs in by_loc.items()}

    lolo, chosen, curves = {}, {}, []
    for planner in PLANNERS:
        for fam in FAMILIES:
            tab = loc_table(fam, planner)
            ch = {a: lolo_choose(tab, a, LEN_CAP) for a in locs}
            chosen[f"{fam}|{planner}"] = {a: float(k) for a, k in ch.items()}
            s = np.array([tab[a][ch[a]][0] for a in locs], float)
            c = np.array([tab[a][ch[a]][1] for a in locs], float)
            lr = np.concatenate([tab[a][ch[a]][2] for a in locs])
            rr = np.concatenate([[_f(r, col(fam, ch[a], planner, "rel_regret")) for r in by_loc[a]] for a in locs])
            lolo[(fam, planner)] = {"s": s, "c": c, "mean": float(s.sum() / c.sum()),
                                    "boot": (W @ s) / np.maximum(W @ c, 1), "per_loc": s / np.maximum(c, 1),
                                    "len_median": float(np.nanmedian(lr)), "regret_median": float(np.nanmedian(rr))}
            for k in FAMILIES[fam]:
                allr = [r for a in locs for r in by_loc[a]]
                curves.append({"planner": planner, "family": fam, "knob": k,
                               "success": float(np.nanmean([_f(r, col(fam, k, planner, "success")) for r in allr])),
                               "len_median": float(np.nanmedian([_f(r, col(fam, k, planner, "length_ratio")) for r in allr])),
                               "regret_median": float(np.nanmedian([_f(r, col(fam, k, planner, "rel_regret")) for r in allr]))})

    def diff(a, b):
        d = lolo[a]["boot"] - lolo[b]["boot"]
        lo, hi = ci(d)
        pl = lolo[a]["per_loc"] - lolo[b]["per_loc"]
        return {"a": "|".join(a), "b": "|".join(b), "value": lolo[a]["mean"] - lolo[b]["mean"], "ci_lo": lo,
                "ci_hi": hi, "k_positive": int((pl > 0).sum()), "n_loc": len(locs), "wilcoxon_p": wilcoxon_p(pl)}

    v = {"n_pairs": len(rows), "locations": locs, "len_cap": LEN_CAP, "chosen_knobs": chosen}
    base = ("base", "px")
    best = max(PRIMARY, key=lambda fm: lolo[(fm, "px")]["mean"])
    r1 = diff((best, "px"), base)
    r1["label"] = "caution_helps" if (r1["value"] >= R1_MIN and r1["ci_lo"] > 0 and r1["k_positive"] >= MIN_LOCS) \
        else "caution_no_gain"
    other = max(("scale", "mean"), key=lambda fm: lolo[(fm, "px")]["mean"])
    r2 = diff(("ucb", "px"), (other, "px"))
    r2["label"] = "uncertainty_adds" if (r2["value"] >= R2_MIN and r2["ci_lo"] > 0 and r2["k_positive"] >= MIN_LOCS) \
        else "uncertainty_no_gain"
    v.update({"R1": r1, "R2": r2, "R3": diff(("mean", "px"), base), "R5": diff(("ucb_mc", "px"), ("ucb", "px")),
              "R4": {f"{fm}|{pl}": {"success": lolo[(fm, pl)]["mean"], "len_median": lolo[(fm, pl)]["len_median"],
                                    "regret_median": lolo[(fm, pl)]["regret_median"]} for (fm, pl) in lolo},
              "corridor_vs_px": {fm: diff((fm, "k1"), (fm, "px")) for fm in FAMILIES}})
    oracle = np.array([_f(r, "oracle|success") for r in rows])
    v["oracle_success"] = float(np.nanmean(oracle))
    summary = [{"family": fm, "planner": pl, "success": d["mean"], "ci_lo": ci(d["boot"])[0], "ci_hi": ci(d["boot"])[1],
                "len_median": d["len_median"], "regret_median": d["regret_median"],
                "k_positive_vs_base": int((d["per_loc"] > lolo[base]["per_loc"]).sum())} for (fm, pl), d in lolo.items()]
    per_loc = [{"location": a, **{f"{fm}|{pl}": float(lolo[(fm, pl)]["per_loc"][lid[a]]) for (fm, pl) in lolo},
                **{f"knob|{key}": chosen[key][a] for key in chosen}} for a in locs]
    Path(f"{prefix}_verdict.json").write_text(json.dumps(v, indent=2, default=float))
    write_csv(f"{prefix}_summary.csv", summary)
    write_csv(f"{prefix}_per_location.csv", per_loc)
    write_csv(f"{prefix}_curves.csv", curves)
    print(json.dumps({"R1": r1["label"], "R2": r2["label"], "R1_value": r1["value"], "R2_value": r2["value"]}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["plan", "aggregate"])
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--pairs_per_tile", type=int, default=10)
    ap.add_argument("--one_per_location", action="store_true", help="smoke: first tile of each location")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    args.out_prefix = str(_abs(args.out_prefix))
    {"plan": run_plan, "aggregate": run_aggregate}[args.mode](args)


if __name__ == "__main__":
    main()
