"""
eval_paths_oracle.py — Oracle path test: planner error vs map error (fix plan Phase 2).

For every start–goal pair (results/pairs/pairs_val.csv), three kinds of path,
ALL scored with the same pixel cost on the TRUE (DEM) risk map
(src/evaluation/path_scoring.py):

  oracle   — pixel-grid 8-connected min-cost path on the true cost grid
             (src/planning/grid_astar.grid_mcp; exact optimum of the scoring cost)
  planner  — superpixel A* (configs/gnn.yaml planning.heuristic) with node risk
             = mean TRUE risk of the node's valid pixels (data.y of a v3 graph;
             nodes without valid pixels = 1.0, the invalid-pixel cost)
  planner_frac — same, node input = TRUE hazardous-pixel fraction (y_haz_frac).
             Predicted maps are probabilities P(node hazardous), so the map error
             against planner_frac does not mix a change of scale (mean risk vs
             probability) into "map quality"; both decompositions are reported
             (suffix _frac). Remaining caveat: GNN/CNN outputs are not calibrated
             to the fraction scale.
  pipeline — superpixel A* with a PREDICTED node risk: baseline (node-mean
             H_learned) and GNN seeds (deterministic eval forward)

Superpixel paths are the polyline start pixel → node centroids → goal pixel.

Phase 4.5 (optional): --ensemble_ckpts adds pipeline inputs "ens_k<k>" = mean of
the seed checkpoints as risk, their std as uncertainty, planned with the
continuous penalty cost *= 1 + k · mean(u_norm) for each k in --uncertainty_ks
(u_norm = clip(std / --uncertainty_scale, 0, 1); scale from val statistics).
--reuse_oracle <per_pair.csv> reads oracle costs from an earlier run of the same
pairs instead of recomputing them (pair ids must match).

  total regret  = C(pipeline) − C(oracle)
                = [C(planner) − C(oracle)]  (planner error, ≥ 0)
                + [C(pipeline) − C(planner)] (map error, can be < 0)

Outputs (results/tables/<prefix>_*.csv): per_pair, per_tile, per_location,
summary (location-bootstrap 95 % CIs; subsets all/easy/hard), paired
(GNN − baseline, Wilcoxon over per-location means), meta.json.

Run from project root:
    python scripts/eval_paths_oracle.py --graph_dir data/processed/graphs_physical_v3 \
        --manifest data/processed/tile_manifest_physical_v3_val.csv \
        --pairs results/pairs/pairs_val.csv --out_prefix results/tables/phase2_val
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_dem_v2 import boot_weights, ci, load_gnn, wilcoxon_p
from src.models.gnn_variants import predict_nodes
from src.evaluation.path_scoring import pixel_cost_grid, score_path, true_node_inputs
from src.planning.astar import PhysicsAwareAStar, build_networkx_graph, load_planning_config
from src.planning.grid_astar import grid_mcp

logging.getLogger("src.planning.astar").setLevel(logging.ERROR)

PATH_METRICS = ["found", "cost", "rel_regret", "hazard_len_m", "success", "success_strict",
                "length_ratio", "invalid_px"]
REFS = {"planner": "", "planner_frac": "_frac"}   # true-map reference planners (final review I1)


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def superpixel_path(planner, G, nd, pm, start, goal):
    traj = planner.plan(G, nd, int(pm[start]), int(pm[goal]))
    if traj is None:
        return None
    return [start] + [(w.y, w.x) for w in traj.waypoints] + [goal]


def weighted_quantile_boot(values, loc, W, q, chunk=100):
    """q-quantile of pooled values under each location-bootstrap resample (rows of W)."""
    m = np.isfinite(values)
    v, l = values[m], loc[m]
    order = np.argsort(v)
    v, l = v[order], l[order]
    out = []
    for i in range(0, W.shape[0], chunk):
        w = W[i:i + chunk][:, l]                      # (chunk, n) multiplicity per value
        cw = np.cumsum(w, axis=1)
        tot = cw[:, -1:]
        idx = (cw < q * tot).sum(axis=1)
        out.append(v[np.minimum(idx, len(v) - 1)])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--gnn_ckpts", nargs="*", default=[
        "checkpoints/gnn_noleak_s42.pt", "checkpoints/gnn_noleak_s123.pt", "checkpoints/gnn_noleak_s7.pt"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 7])
    ap.add_argument("--ensemble_ckpts", nargs="*", default=[])
    ap.add_argument("--uncertainty_ks", nargs="*", type=float, default=[0.0])
    ap.add_argument("--uncertainty_scale", type=float, default=None)
    ap.add_argument("--reuse_oracle", default=None)
    ap.add_argument("--max_tiles", type=int, default=None)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.split == "test":
        sys.exit("fix plan rule 3: no development on the test split")
    prefix = _abs(args.out_prefix)
    outs = {k: Path(f"{prefix}_{k}.csv") for k in ("per_pair", "per_tile", "per_location", "summary", "paired")}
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
    planner = PhysicsAwareAStar()                           # config default (admissible)
    ens_models = [load_gnn(_abs(c), dev) for c in args.ensemble_ckpts]
    ens_names = [f"ens_k{k:g}" for k in args.uncertainty_ks] if ens_models else []
    if ens_models and any(k > 0 for k in args.uncertainty_ks) and not args.uncertainty_scale:
        sys.exit("--uncertainty_scale (val statistic) is required for k > 0")
    preds = ["baseline"] + [f"gnn_s{s}" for s in args.seeds] + ens_names
    methods = list(REFS) + preds
    oracle_rows = {}
    if args.reuse_oracle:
        with open(_abs(args.reuse_oracle)) as f:
            for r in csv.DictReader(f):
                oracle_rows[r["pair_id"]] = {k: float(r[k]) for k in (
                    "oracle|cost", "oracle|hazard_len_m", "oracle|success", "oracle|success_strict",
                    "oracle|length_px")}
    params = load_planning_config()

    rows = []
    for t_idx, stem in enumerate(stems):
        rec = man[stem]
        data = torch.load(str(_abs(args.graph_dir) / args.split / f"{stem}.pt"), weights_only=False)
        if (data.graph_stats or {}).get("hazard_rule") is None:
            sys.exit("graphs must carry v3 valid-only labels (scripts/relabel_graphs.py)")
        risk = np.load(rec["risk_npy"]).astype(np.float32)
        valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
        hazard = np.load(rec["hazard_npy"])
        px_m = float(rec.get("pixel_size_m") or 1.0)
        cost = pixel_cost_grid(risk, valid, params)
        pm = data.pixel_membership.numpy()
        inputs = {**true_node_inputs(data), "baseline": data.x[:, 5].numpy().astype(np.float32)}
        for s, m in models.items():
            inputs[f"gnn_s{s}"] = predict_nodes(m, data, dev).astype(np.float32)
        graphs = {k: build_networkx_graph(data, v, None) for k, v in inputs.items()}
        if ens_models:
            from src.uncertainty.uncertainty_eval import ensemble_mean_std
            e_mean, e_std = ensemble_mean_std([predict_nodes(m, data, dev) for m in ens_models])
            for k, name in zip(args.uncertainty_ks, ens_names):
                graphs[name] = build_networkx_graph(
                    data, e_mean.astype(np.float32), e_std.astype(np.float32),
                    uncertainty_mode="continuous", uncertainty_k=k, uncertainty_scale=args.uncertainty_scale)

        for p in pairs_by_stem[stem]:
            start, goal = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            row = {"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"], "difficulty": p["difficulty"]}
            if args.reuse_oracle:
                row.update(oracle_rows[p["pair_id"]])
            else:
                path, c_or = grid_mcp(cost, start, goal)
                o = score_path(list(zip(*path)), cost, hazard, valid, px_m)
                row.update({"oracle|cost": c_or, "oracle|hazard_len_m": o["hazard_len_m"],
                            "oracle|success": o["success"], "oracle|success_strict": o["success_strict"],
                            "oracle|length_px": o["length_px"]})
            c_or = row["oracle|cost"]
            o = {"length_px": row["oracle|length_px"]}
            for k in methods:
                G, nd = graphs[k]
                poly = superpixel_path(planner, G, nd, pm, start, goal)
                if poly is None:
                    row.update({f"{k}|{m}": float("nan") for m in PATH_METRICS})
                    row[f"{k}|found"] = 0.0
                    continue
                s = score_path(poly, cost, hazard, valid, px_m)
                row.update({f"{k}|found": 1.0, f"{k}|cost": s["cost"],
                            f"{k}|rel_regret": (s["cost"] - c_or) / c_or,
                            f"{k}|hazard_len_m": s["hazard_len_m"], f"{k}|success": s["success"],
                            f"{k}|success_strict": s["success_strict"],
                            f"{k}|length_ratio": s["length_px"] / max(o["length_px"], 1e-9),
                            f"{k}|invalid_px": float(s["invalid_px"])})
            for k in preds:
                for ref, sfx in REFS.items():
                    row[f"{k}|planner_err{sfx}"] = row[f"{ref}|cost"] - c_or
                    row[f"{k}|map_err{sfx}"] = row[f"{k}|cost"] - row[f"{ref}|cost"]
                row[f"{k}|total_regret"] = row[f"{k}|cost"] - c_or
            rows.append(row)
        if (t_idx + 1) % 100 == 0 or t_idx + 1 == len(stems):
            el = time.time() - t_start
            print(f"{t_idx + 1}/{len(stems)} tiles | {el / 60:.1f} min | ETA "
                  f"{el / (t_idx + 1) * (len(stems) - t_idx - 1) / 60:.1f} min", flush=True)

    # ---------------- statistics ----------------
    locs = sorted({r["alias"] for r in rows})
    lid = {a: i for i, a in enumerate(locs)}
    loc = np.array([lid[r["alias"]] for r in rows])
    diff = np.array([r["difficulty"] for r in rows])
    W = boot_weights(len(locs), args.n_boot, np.random.default_rng(args.boot_seed))
    col = lambda k: np.array([r.get(k, np.nan) for r in rows], dtype=np.float64)
    subsets = {"all": np.ones(len(rows), bool), "easy": diff == "easy", "hard": diff == "hard"}

    def loc_sums(v, m):
        mm = m & np.isfinite(v)
        return (np.bincount(loc[mm], weights=v[mm], minlength=len(locs)),
                np.bincount(loc[mm], minlength=len(locs)).astype(float))

    def mean_ci(v, m):
        s_, c_ = loc_sums(v, m)
        with np.errstate(invalid="ignore", divide="ignore"):
            per_loc = s_ / c_
        return float(s_.sum() / max(c_.sum(), 1)), ci((W @ s_) / np.maximum(W @ c_, 1)), per_loc

    summary, paired = [], []
    for sub, m in subsets.items():
        for k in ["oracle"] + methods:
            for met in (["cost", "hazard_len_m", "success", "success_strict"] if k == "oracle" else PATH_METRICS):
                mean, (lo, hi), _ = mean_ci(col(f"{k}|{met}"), m)
                summary.append({"subset": sub, "method": k, "metric": met, "stat": "mean",
                                "value": mean, "ci_lo": lo, "ci_hi": hi, "n_pairs": int(m.sum())})
            if k == "oracle":
                continue
            rr = col(f"{k}|rel_regret")
            mm = m & np.isfinite(rr)
            for q, name in ((0.5, "median"), (0.9, "p90")):
                boot = weighted_quantile_boot(rr[mm], loc[mm], W, q)
                summary.append({"subset": sub, "method": k, "metric": "rel_regret", "stat": name,
                                "value": float(np.quantile(rr[mm], q)), "ci_lo": ci(boot)[0],
                                "ci_hi": ci(boot)[1], "n_pairs": int(mm.sum())})
        for k in preds:   # regret decomposition: share of pooled total regret
            for sfx in REFS.values():
                # one common mask for numerator and denominator (pairs where every term is defined)
                mm = m & np.isfinite(col(f"{k}|total_regret")) & np.isfinite(col(f"{k}|planner_err{sfx}"))
                tot_s, _ = loc_sums(col(f"{k}|total_regret"), mm)
                for part in (f"planner_err{sfx}", f"map_err{sfx}"):
                    ps, _ = loc_sums(col(f"{k}|{part}"), mm)
                    boot = (W @ ps) / (W @ tot_s)
                    summary.append({"subset": sub, "method": k, "metric": f"share_{part}",
                                    "stat": "ratio_of_sums", "value": float(ps.sum() / tot_s.sum()),
                                    "ci_lo": ci(boot)[0], "ci_hi": ci(boot)[1], "n_pairs": int(mm.sum())})
        gnn = [f"gnn_s{s}" for s in args.seeds]
        if gnn:
            for met in ("rel_regret", "hazard_len_m", "success", "length_ratio"):
                vals = [mean_ci(col(f"{g}|{met}"), m)[0] for g in gnn]
                summary.append({"subset": sub, "method": "gnn_mean_over_seeds", "metric": met, "stat": "mean",
                                "value": float(np.mean(vals)),
                                "std_over_seeds": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                "n_pairs": int(m.sum())})
        comps = [(g, "baseline") for g in gnn] + [(e, ens_names[0]) for e in ens_names[1:]]
        comps += [(ens_names[0], "baseline")] if ens_names else []
        for g, ref in comps:
            for met in ("rel_regret", "hazard_len_m", "success", "length_ratio", "cost"):
                d = col(f"{g}|{met}") - col(f"{ref}|{met}")
                mean, (lo, hi), per_loc = mean_ci(d, m)
                paired.append({"subset": sub, "comparison": f"{g} - {ref}", "metric": met, "delta": mean,
                               "ci_lo": lo, "ci_hi": hi, "wilcoxon_p_locations": wilcoxon_p(per_loc),
                               "n_locations": int(np.isfinite(per_loc).sum())})

    # per tile / per location means
    def group_means(key):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        out = []
        num_keys = [k for k in rows[0] if "|" in k]
        for gkey, rs in groups.items():
            o = {key: gkey, "n_pairs": len(rs), "alias": rs[0]["alias"]}
            for k in num_keys:
                v = np.array([x.get(k, np.nan) for x in rs], dtype=float)
                o[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            out.append(o)
        return out

    def write(path, rs):
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rs)
    write(outs["per_pair"], rows)
    write(outs["per_tile"], group_means("stem"))
    write(outs["per_location"], group_means("alias"))
    write(outs["summary"], summary)
    if paired:
        write(outs["paired"], paired)
    import networkx, skimage, torch_geometric
    meta = {"args": vars(args), "n_pairs": len(rows), "n_tiles": len(stems), "locations": locs,
            "planner": {"heuristic": planner.heuristic, "heuristic_weight": planner.heuristic_weight},
            "cost_params": {k: params[k] for k in ("risk_weight", "dist_weight", "risk_exp_scale")},
            "runtime_s": round(time.time() - t_start, 1), "code": "uncommitted working tree",
            "env": {"python": platform.python_version(), "torch": torch.__version__,
                    "pyg": torch_geometric.__version__, "networkx": networkx.__version__,
                    "skimage": skimage.__version__, "numpy": np.__version__, "device": str(dev)},
            "notes": ["Scoring cost and oracle: src/evaluation/path_scoring.py (per-length risk term, "
                      "no image-texture term, invalid pixels = risk 1).",
                      "planner/pipeline optimise the superpixel graph cost (per-hop risk term + texture term); "
                      "that mismatch is part of planner error.",
                      "GNN checkpoints were trained on legacy_v2 labels.",
                      f"Location bootstrap over {len(locs)} locations: CIs are wide."]}
    with open(outs["meta"], "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"done {len(rows)} pairs in {(time.time() - t_start) / 60:.1f} min -> {prefix}_*")


if __name__ == "__main__":
    main()
