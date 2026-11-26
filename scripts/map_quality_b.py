"""
map_quality_b.py — Map quality vs path safety, idea B (design and readout rules D036; numbers E031,
verdict D037).

Plans with the planner of record (1-ring superpixel corridor + pixel MCP, sp_k1 of E026) on 26 risk
maps per val tile and scores every path on the TRUE map:

  true                         the v3 risk map itself (map_idx 0)
  <family>|<level>             18 controlled corruptions of the true map
                               (src.evaluation.map_corruption.corrupt_risk, map_idx 1-18)
  cnn_july, cnn_full, cnn_f0..cnn_f3, cnn_ens
                               7 real CNN maps (map_idx 19-25)

Per map: cost = pixel_cost_grid(map, mask), mask = isfinite(map) for the CNN maps (E026 cost_pred
convention) and valid & isfinite(map) for true and the corrupted maps (E026 cost_true convention;
controller Ruling 4); coarse graph on the graphs_v3cnn partition with that cost; per pair
coarse_path -> polyline -> regions_on_points -> corridor_mask(k=1) -> mcp_search -> score_path on
the true cost / hazard / valid. A missing coarse path or corridor path is found=0, success=0.
Map metrics (D036): global AUROC / PR-AUC on the E012 pixel sample (2,048 px/tile, e012_pixels),
corridor AUROC / PR-AUC on all valid pixels within 8 px of the tile's oracle paths (first 10 pairs),
both from 4,096-bin per-location histograms (src.evaluation.map_metrics.HistAUROC).

Modes
  plan       one shard of the val tiles -> <prefix>_val_shard<i>of<n>_{per_pair.csv,per_tile.csv,hist.npz}
  aggregate  all shards -> <prefix>_summary.csv, _per_location.csv, _readout.json and the figure
  check      smoke checks: true|success vs E026 true_k1|success, cnn_full|success vs E026 sp_k1|success
             (same pairs), cnn_full global AUROC per location vs D014 (|d| <= 1e-4, Ruling 20; informational
             for smoke prefixes) -> <prefix>_check.json
  aggregate also enforces, for a full (non-smoke) run and before writing anything: cnn_full global AUROC
  per location reproduces D014 (|d| <= 1e-4) and the histograms hold exactly the sampled pixels.

Outputs are never overwritten; every file is written to a temporary name and renamed when complete
(the per_pair CSV is written last and marks a finished shard). Partial runs (--max_tiles,
--one_per_location) need 'smoke' in --out_prefix.

Run from project root:
    python scripts/map_quality_b.py --mode plan --num_shards 5 --shard_index 0 \
        --out_prefix results/tables/map_quality_b
    python scripts/map_quality_b.py --mode aggregate --out_prefix results/tables/map_quality_b
Full run detached: powershell -File scripts/start_map_quality_b_window.ps1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.map_corruption import FAMILIES

# --------------------------------------------------------------------------- D036 constants
CORRUPTION_FAMILIES = ("noise", "blur", "shift", "miss_small", "miss_large", "erode", "dilate")
CNN_KEYS = ("cnn_july", "cnn_full", "cnn_f0", "cnn_f1", "cnn_f2", "cnn_f3", "cnn_ens")
JULY_CKPT = "checkpoints/cnn_epoch_0007.pt"
PAIRS_PER_TILE = 10                       # first 10 pairs per tile (k < 10), as E027
E012_PX, E012_SEED = 2048, 0
BAND_PX = 8
B1_LEVELS, B1_MIN_DIFF = (0.80, 0.90), 0.05
N_BOOT, BOOT_SEED = 2000, 0
MISREGISTERED = "Canyon Walls_059382"     # K016; 6-location sensitivity drops it
N_PAIRS_FULL, N_TILES_FULL = 38200, 3820
E026_PREFIX = "results/tables/corridor_p0_val"
D014_VAL = "results/tables/cnn_retrain_val_per_location.csv"
D014_TOL = 1e-4                           # Ruling 20: exact reproduction of D014 (full run fails above it)
N_E012_PX_FULL = 7823360                  # 3,820 tiles x 2,048 px = D014 n_px
PATH_METRICS = ("found", "success", "hazard_len_m", "rel_regret")
FIGURE = "results/figures/map_quality_b_success_vs_auroc.png"


def level_str(level) -> str:
    return f"{float(level):g}"


def map_spec() -> list[tuple[str, str | None, float | None]]:
    """[(key, family, level)] in D036 map_idx order (index = map_idx)."""
    spec = [("true", "true", 0.0)]
    for fam in CORRUPTION_FAMILIES:
        spec += [(f"{fam}|{level_str(lv)}", fam, float(lv)) for lv in FAMILIES[fam]]
    spec += [(k, None, None) for k in CNN_KEYS]
    return spec


MAP_SPEC = map_spec()
MAP_KEYS = [k for k, _, _ in MAP_SPEC]
MAP_IDX = {k: i for i, k in enumerate(MAP_KEYS)}


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- atomic outputs
def _tmp(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".tmp")


def write_csv_tmp(path, rows) -> Path:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = _tmp(path)
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return tmp


def write_text_tmp(path, text) -> Path:
    tmp = _tmp(path)
    Path(tmp).write_text(text)
    return tmp


def write_npz_tmp(path, **arrays) -> Path:
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    return tmp


def write_csv_atomic(path, rows):
    os.replace(write_csv_tmp(path, rows), path)


def write_text_atomic(path, text):
    os.replace(write_text_tmp(path, text), path)


def refuse_existing(paths):
    hit = [str(p) for p in paths if Path(p).exists()]
    if hit:
        sys.exit("Refusing to overwrite: " + ", ".join(hit))


# --------------------------------------------------------------------------- pure helpers (tested)
def equal_weight(per_loc) -> float:
    """All-location value = equal-weight mean of the location values (D036); NaN propagates."""
    return float(np.mean(np.asarray(per_loc, float)))


def interp_at(points, L: float) -> float:
    """Piecewise-linear value at L through `points` [(x, y)] sorted by x (numpy.interp).

    NaN if fewer than one finite point or if L is not bracketed (L < min x or L > max x): no
    extrapolation (D036 B1). Non-monotone curves are used as they are.
    """
    pts = sorted((float(x), float(y)) for x, y in points if np.isfinite(x) and np.isfinite(y))
    if not pts:
        return float("nan")
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    if not (xs[0] <= L <= xs[-1]):
        return float("nan")
    return float(np.interp(L, xs, ys))


def family_curves(map_xy: dict, anchor_key: str = "true") -> dict[str, list[tuple[float, float]]]:
    """{family: [(x, y) of its levels] + the `true` point as common anchor}, sorted by x.

    map_xy: {map key: (x, y)}; corruption keys are "<family>|<level>".
    Points with a non-finite x or y are dropped (interp_at ignores them anyway); count them with
    n_nonfinite_curve_points.
    """
    anchor = map_xy[anchor_key]
    out = {}
    for fam in CORRUPTION_FAMILIES:
        pts = [map_xy[k] for k in map_xy if k.split("|")[0] == fam and "|" in k]
        pts = [tuple(map(float, p)) for p in pts] + [tuple(map(float, anchor))]
        out[fam] = sorted(p for p in pts if np.isfinite(p[0]) and np.isfinite(p[1]))
    return out


def n_nonfinite_curve_points(map_xy: dict) -> int:
    """Corruption maps and `true` whose (x, y) is not finite (dropped from the family curves)."""
    return int(sum(1 for k, (x, y) in map_xy.items()
                   if (k == "true" or k.split("|")[0] in CORRUPTION_FAMILIES)
                   and not (np.isfinite(x) and np.isfinite(y))))


def d014_compare(ours: dict, d014: dict, tol: float = D014_TOL) -> dict:
    """Ruling 20: cnn_full global AUROC per location vs D014 (model == "new"); pass iff every one of the
    D014 locations is present and |ours - d014| <= tol."""
    per = {a: {"ours": float(ours.get(a, float("nan"))), "d014": float(v),
               "diff": float(ours.get(a, float("nan"))) - float(v)} for a, v in sorted(d014.items())}
    diffs = np.array([p["diff"] for p in per.values()], float)
    max_abs = float(np.max(np.abs(diffs))) if diffs.size and np.isfinite(diffs).all() else float("nan")
    return {"tol": tol, "per_location": per, "max_abs_diff": max_abs,
            "pass": bool(diffs.size > 0 and np.isfinite(max_abs) and max_abs <= tol)}


def read_d014():
    with open(_abs(D014_VAL)) as f:
        return {r["alias"]: float(r["auroc"]) for r in csv.DictReader(f) if r["model"] == "new"}


def cnn_full_auroc(hg, locs_all) -> dict:
    return {locs_all[g]: hg["cnn_full"].auroc(g) for g in hg["cnn_full"].groups()}


def b1_readout(curves: dict, levels=B1_LEVELS, min_diff=B1_MIN_DIFF) -> dict:
    """D036 B1: success at each level L per family (bracketed only) and the error-type label."""
    table, reached_any_two, matters = {}, False, False
    for L in levels:
        vals = {f: interp_at(pts, L) for f, pts in curves.items()}
        reach = {f: v for f, v in vals.items() if np.isfinite(v)}
        ent = {"success_at_L": vals, "families_reaching": sorted(reach), "n_reaching": len(reach),
               "max_pairwise_diff": float("nan"), "max_pair": None,
               "duplicate_x": {f: len({p[0] for p in pts}) < len(pts) for f, pts in curves.items()},
               "non_monotone": {f: bool(np.any(np.diff([p[1] for p in pts]) < 0)
                                        and np.any(np.diff([p[1] for p in pts]) > 0))
                                for f, pts in curves.items()}}
        if len(reach) >= 2:
            reached_any_two = True
            hi = max(reach, key=reach.get)
            lo = min(reach, key=reach.get)
            ent["max_pairwise_diff"] = float(reach[hi] - reach[lo])
            ent["max_pair"] = [hi, lo]
            if ent["max_pairwise_diff"] >= min_diff:
                matters = True
        table[f"{L:.2f}"] = ent
    label = ("error_type_matters" if matters else
             "error_type_not_shown" if reached_any_two else "undetermined")
    return {"levels": table, "label": label, "min_diff": min_diff}


def _spearman(s, a):
    from scipy.stats import spearmanr
    if len(s) < 3 or np.all(s == s[0]) or np.all(a == a[0]):
        return float("nan")
    return float(spearmanr(s, a).statistic)


def b2_readout(succ, a, b, n_boot=N_BOOT, seed=BOOT_SEED) -> dict:
    """D036 B2: Spearman(success, global AUROC) = rho_a, Spearman(success, corridor AUROC) = rho_b,
    delta = rho_b - rho_a; location bootstrap (resample columns with replacement, all maps of each
    drawn location kept with duplicates), 95 % percentile CI of delta.

    succ, a, b: arrays [n_maps, n_loc]. Points with a non-finite value in any of the three are
    dropped (from point estimate and every resample alike) and counted.
    """
    from scripts.evaluate_dem_v2 import ci
    succ, a, b = (np.asarray(v, float) for v in (succ, a, b))
    n_loc = succ.shape[1]
    ok = np.isfinite(succ) & np.isfinite(a) & np.isfinite(b)

    def rhos(cols):
        m = ok[:, cols].ravel()
        s, x, y = succ[:, cols].ravel()[m], a[:, cols].ravel()[m], b[:, cols].ravel()[m]
        ra, rb = _spearman(s, x), _spearman(s, y)
        return ra, rb, rb - ra

    ra, rb, d = rhos(np.arange(n_loc))
    idx = np.random.default_rng(seed).integers(0, n_loc, size=(n_boot, n_loc))
    boot = np.array([rhos(r) for r in idx])
    lo, hi = ci(boot[:, 2])
    out = {"rho_global": ra, "rho_corridor": rb, "delta_rho": d, "ci_lo": lo, "ci_hi": hi,
           "rho_global_ci": list(ci(boot[:, 0])), "rho_corridor_ci": list(ci(boot[:, 1])),
           "n_points": int(ok.sum()), "n_points_total": int(ok.size), "n_dropped_nonfinite": int((~ok).sum()),
           "n_boot": n_boot, "n_boot_finite": int(np.isfinite(boot[:, 2]).sum()), "seed": seed}
    out["label"] = "corridor_auroc_better" if (np.isfinite(lo) and lo > 0) else "corridor_auroc_not_better"
    return out


def b3_readout(cnn_xy: dict, curves: dict) -> dict:
    """D036 B3: per CNN point, residual y - family(x) for every family bracketing x; nearest family =
    smallest |residual|; ties and 'no family brackets x' reported as such."""
    out = {}
    for name, (x, y) in cnn_xy.items():
        res = {}
        for f, pts in curves.items():
            v = interp_at(pts, x)
            if np.isfinite(v) and np.isfinite(y):
                res[f] = float(y - v)
        ent = {"x": float(x), "y": float(y), "residuals": res, "nearest": None, "tie": [], "status": ""}
        if not res:
            ent["status"] = "no_family_brackets_x"
        else:
            best = min(abs(r) for r in res.values())
            near = sorted(f for f, r in res.items() if abs(r) == best)
            ent["nearest"] = near[0] if len(near) == 1 else None
            ent["tie"] = near if len(near) > 1 else []
            ent["status"] = "tie" if len(near) > 1 else "ok"
        out[name] = ent
    return out


def d037_labels(b1: dict, b2: dict) -> dict:
    return {"B1": b1["label"], "B2": b2["label"], "B3": "reported_only"}


# --------------------------------------------------------------------------- plan
def read_val(pairs_per_tile=PAIRS_PER_TILE):
    from scripts.corridor_p0 import SETS
    cfg = SETS["val"]
    with open(_abs(cfg["manifest"])) as f:
        rows = list(csv.DictReader(f))
    if any(r["split"] != "val" for r in rows):
        sys.exit("val manifest contains non-val rows")
    man = {f"{r['alias']}_r{r['row']}_c{r['col']}": (i, r) for i, r in enumerate(rows)}  # t_idx = row index
    pairs = defaultdict(list)
    with open(_abs(cfg["pairs"])) as f:
        for r in csv.DictReader(f):
            if int(r["k"]) < pairs_per_tile:
                pairs[r["stem"]].append(r)
    locs = sorted({r["alias"] for r in rows})
    return cfg, man, pairs, locs


def select_stems(stems, man, num_shards, shard_index, max_tiles=None, one_per_location=False):
    stems = sorted(stems)
    if one_per_location:
        first = {}
        for s in stems:
            first.setdefault(man[s][1]["alias"], s)
        stems = sorted(first.values())
    stems = stems[shard_index::num_shards]
    if max_tiles is not None:
        stems = stems[:max_tiles]
    return stems


def build_maps(risk, hazard, valid, t_idx, cnn: dict):
    """The 26 maps in MAP_SPEC order. Corruptions use default_rng([0, t_idx, map_idx])."""
    from src.evaluation.map_corruption import corrupt_risk
    out = {}
    for i, (key, fam, lv) in enumerate(MAP_SPEC):
        if fam is None:
            out[key] = cnn[key]
        else:
            out[key] = corrupt_risk(risk, hazard, valid, fam, lv, np.random.default_rng([0, t_idx, i]))
    return out


def cost_mask(key, m, valid):
    """Ruling 4: CNN maps isfinite(map) (E026 cost_pred); true/corrupted valid & isfinite (cost_true)."""
    return np.isfinite(m) if key in CNN_KEYS else (valid & np.isfinite(m))


def run_plan(args):
    import torch
    from scripts.cnn_label_mismatch import e012_pixels
    from scripts.corridor_p0 import load_tile
    from src.evaluation.cnn_maps import FULL_CKPT, VAL_ENSEMBLE, CnnMapper, ckpt_for_location
    from src.evaluation.map_metrics import HistAUROC, path_band_mask
    from src.evaluation.path_scoring import pixel_cost_grid, score_path
    from src.planning.astar import load_planning_config
    from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, mcp_search,
                                       polyline, regions_on_points)

    smoke = "smoke" in args.out_prefix
    if (args.max_tiles is not None or args.one_per_location) and not smoke:
        sys.exit("--max_tiles / --one_per_location need 'smoke' in --out_prefix")
    prefix = f"{args.out_prefix}_val_shard{args.shard_index}of{args.num_shards}"
    outs = {k: Path(f"{prefix}_{k}") for k in ("meta.json", "hist.npz", "per_tile.csv", "per_pair.csv")}
    refuse_existing(outs.values())
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    if VAL_ENSEMBLE[0] != FULL_CKPT:
        sys.exit("VAL_ENSEMBLE[0] is not the pipeline CNN")
    if args.threads:
        torch.set_num_threads(args.threads)

    params = load_planning_config()
    cfg, man, pairs, locs = read_val()
    loc_id = {a: i for i, a in enumerate(locs)}
    stems = select_stems(pairs, man, args.num_shards, args.shard_index, args.max_tiles, args.one_per_location)
    mapper = CnnMapper(args.device)
    print(f"shard {args.shard_index}/{args.num_shards}: {len(stems)} tiles | device {mapper.device} | "
          f"torch threads {torch.get_num_threads()}", flush=True)
    hg = {k: HistAUROC() for k in MAP_KEYS}         # global (E012 sample)
    hc = {k: HistAUROC() for k in MAP_KEYS}         # corridor band
    rows, tiles = [], []
    t_start = time.time()
    for n_done, stem in enumerate(stems):
        t0 = time.perf_counter()
        t_idx, rec = man[stem]
        if ckpt_for_location(rec["alias"], "val") != FULL_CKPT:
            sys.exit("val CNN is not the pipeline CNN")
        T = load_tile(cfg, rec, stem, mapper, params)          # node-mean check on cnn_full stays
        risk = np.load(rec["risk_npy"]).astype(np.float32)
        valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
        if not np.array_equal(valid, T["valid"]):
            sys.exit(f"{stem}: valid mask differs from load_tile")
        hazard = T["hazard"]
        haz_b = np.asarray(hazard).astype(bool)
        t1 = time.perf_counter()
        folds = mapper.prob_stack(T["image"], VAL_ENSEMBLE[1:])
        cnn = {"cnn_july": mapper.prob(T["image"], JULY_CKPT), "cnn_full": T["prob"],
               "cnn_f0": folds[0], "cnn_f1": folds[1], "cnn_f2": folds[2], "cnn_f3": folds[3],
               "cnn_ens": np.stack([T["prob"], *folds]).mean(0)}   # == prob_stack(VAL_ENSEMBLE).mean(0)
        t2 = time.perf_counter()
        maps = build_maps(risk, hazard, valid, t_idx, cnn)
        t3 = time.perf_counter()
        # oracle paths (E026: mcp_search on cost_true) and the corridor band
        tp = []
        for p in pairs[stem]:
            s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            o = mcp_search(T["cost_true"], s, g)
            so = score_path(o.path, T["cost_true"], hazard, valid, T["px_m"])
            tp.append((p, s, g, o.path, so["cost"]))
        band = path_band_mask([x[3] for x in tp], valid.shape, BAND_PX) & valid
        band_lab = haz_b[band]
        idx, lab_s, _ = e012_pixels(rec["valid_npy"], rec["risk_npy"], rec["hazard_npy"], t_idx, E012_PX, E012_SEED)
        t4 = time.perf_counter()
        prow = [{"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"], "difficulty": p["difficulty"]}
                for p, *_ in tp]
        n_drop_g, n_drop_c = 0, 0
        lid = loc_id[rec["alias"]]
        for key in MAP_KEYS:
            m = maps[key]
            cost = pixel_cost_grid(m, cost_mask(key, m, valid), params)
            cg = build_coarse_graph(T["pm"], cost)
            for row, (p, s, g, _, c_or) in zip(prow, tp):
                path = None
                nodes = coarse_path(cg, s, g)
                if nodes is not None:
                    mk = corridor_mask(cg.pm, cg.nbr, regions_on_points(cg.pm, polyline(cg, nodes, s, g)), 1)
                    path = mcp_search(cost, s, g, mk).path
                if path is None:
                    row.update({f"{key}|found": 0.0, f"{key}|success": 0.0,
                                f"{key}|hazard_len_m": float("nan"), f"{key}|rel_regret": float("nan")})
                else:
                    sc = score_path(path, T["cost_true"], hazard, valid, T["px_m"])
                    row.update({f"{key}|found": 1.0, f"{key}|success": sc["success"],
                                f"{key}|hazard_len_m": sc["hazard_len_m"],
                                f"{key}|rel_regret": (sc["cost"] - c_or) / c_or if c_or else float("nan")})
            gs = m.ravel()[idx]
            ok = np.isfinite(gs)
            n_drop_g += int((~ok).sum())
            hg[key].add(lid, gs[ok], lab_s[ok])
            bs = m[band]
            ok = np.isfinite(bs)
            n_drop_c += int((~ok).sum())
            hc[key].add(lid, bs[ok], band_lab[ok])
        t5 = time.perf_counter()
        rows += prow
        hv = haz_b & valid
        tiles.append({"stem": stem, "alias": rec["alias"], "t_idx": t_idx, "n_pairs": len(tp),
                      "node_mean_diff": T["node_mean_diff"], "n_regions": T["n"],
                      "n_e012_px": int(len(idx)), "n_e012_pos": int(lab_s.sum()),
                      "n_band_px": int(band.sum()), "n_band_pos": int(band_lab.sum()),
                      "n_dropped_nonfinite_global": n_drop_g, "n_dropped_nonfinite_band": n_drop_c,
                      "n_hazard_risk_not_1": int((risk[hv] != 1.0).sum()),
                      "load_s": t1 - t0, "cnn_s": t2 - t1, "corrupt_s": t3 - t2, "oracle_band_s": t4 - t3,
                      "plan_metrics_s": t5 - t4, "tile_s": t5 - t0})
        el = time.time() - t_start
        if (n_done + 1) % 10 == 0 or n_done + 1 == len(stems) or smoke:
            print(f"{n_done + 1}/{len(stems)} tiles | last {t5 - t0:.1f} s | {el / 60:.1f} min | ETA "
                  f"{el / (n_done + 1) * (len(stems) - n_done - 1) / 60:.1f} min", flush=True)
    arrays = {"map_keys": np.array(MAP_KEYS), "locations": np.array(locs)}
    for kind, H in (("global", hg), ("corridor", hc)):
        for key in MAP_KEYS:
            gr, pos, neg = H[key].to_arrays()
            i = MAP_IDX[key]
            arrays[f"m{i:02d}_{kind}_groups"], arrays[f"m{i:02d}_{kind}_pos"], arrays[f"m{i:02d}_{kind}_neg"] = gr, pos, neg
    meta = {"python": platform.python_version(), "torch": torch.__version__, "device": str(mapper.device),
            "torch_threads": torch.get_num_threads(), "n_tiles": len(stems), "n_pairs": len(rows),
            "wall_s": time.time() - t_start, "args": vars(args)}
    try:                                                            # memory footprint (Windows: commit)
        import psutil
        mi = psutil.Process().memory_info()
        meta["peak_wset_gb"] = getattr(mi, "peak_wset", float("nan")) / 2 ** 30
        meta["peak_commit_gb"] = getattr(mi, "peak_pagefile", float("nan")) / 2 ** 30
    except ImportError:
        pass
    meta["cuda_device"] = torch.cuda.get_device_name(0) if mapper.device.type == "cuda" else None
    meta["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    meta["env_threads"] = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                         "CUDA_VISIBLE_DEVICES")}
    # all four files are written under temp names first, then renamed together; per_pair is renamed
    # last and marks the shard as finished (review M2/M4)
    tmps = [(write_text_tmp(outs["meta.json"], json.dumps(meta, indent=2, default=str)), outs["meta.json"]),
            (write_npz_tmp(outs["hist.npz"], **arrays), outs["hist.npz"]),
            (write_csv_tmp(outs["per_tile.csv"], tiles), outs["per_tile.csv"]),
            (write_csv_tmp(outs["per_pair.csv"], rows), outs["per_pair.csv"])]
    for tmp, final in tmps:
        os.replace(tmp, final)
    print(json.dumps(meta, default=str), flush=True)


# --------------------------------------------------------------------------- shards
SHARD_RE = re.compile(r"_val_shard(\d+)of(\d+)_per_pair\.csv$")


def find_shards(prefix):
    """Complete shard set of one prefix: {i: base} for i in 0..n-1, all three files present."""
    prefix = Path(prefix)
    found = {}
    for f in prefix.parent.glob(f"{prefix.name}_val_shard*of*_per_pair.csv"):
        m = SHARD_RE.search(f.name)
        if m and f.name == f"{prefix.name}_val_shard{m.group(1)}of{m.group(2)}_per_pair.csv":
            found[(int(m.group(1)), int(m.group(2)))] = str(f)[: -len("_per_pair.csv")]
    ns = {n for _, n in found}
    if len(ns) != 1:
        sys.exit(f"expected shards of exactly one --num_shards for {prefix}, got {sorted(ns)}")
    n = ns.pop()
    missing = [i for i in range(n) if (i, n) not in found]
    if missing:
        sys.exit(f"missing shards {missing} of {n}")
    bases = [found[(i, n)] for i in range(n)]
    for b in bases:
        for suf in ("_per_tile.csv", "_hist.npz", "_meta.json"):
            if not Path(b + suf).exists():
                sys.exit(f"incomplete shard {b} (no {suf})")
    return bases


def load_hists(bases):
    from src.evaluation.map_metrics import HistAUROC
    hg = {k: HistAUROC() for k in MAP_KEYS}
    hc = {k: HistAUROC() for k in MAP_KEYS}
    locs = None
    for b in bases:
        z = np.load(b + "_hist.npz")
        if list(z["map_keys"]) != MAP_KEYS:
            sys.exit(f"{b}: map keys differ")
        lz = list(z["locations"])
        if locs is not None and lz != locs:
            sys.exit(f"{b}: location list differs")
        locs = lz
        for kind, H in (("global", hg), ("corridor", hc)):
            for key in MAP_KEYS:
                i = MAP_IDX[key]
                H[key].merge(HistAUROC.from_arrays(z[f"m{i:02d}_{kind}_groups"], z[f"m{i:02d}_{kind}_pos"],
                                                   z[f"m{i:02d}_{kind}_neg"]))
    return hg, hc, locs


def hist_completeness(hg, hc, tiles) -> dict:
    """Every map's histograms hold exactly the sampled pixels: sum over maps of (pos + neg) plus the
    logged non-finite drops == 26 x the per-tile sample sizes (global: E012 sample; corridor: band)."""
    out = {"pass": True}
    for kind, H, n_col, d_col in (("global", hg, "n_e012_px", "n_dropped_nonfinite_global"),
                                  ("corridor", hc, "n_band_px", "n_dropped_nonfinite_band")):
        n_px = int(sum(int(t[n_col]) for t in tiles))
        drops = int(sum(int(t[d_col]) for t in tiles))
        per_map = {k: float(sum(H[k]._pos[g].sum() + H[k]._neg[g].sum() for g in H[k].groups())) for k in MAP_KEYS}
        ok = sum(per_map.values()) + drops == len(MAP_KEYS) * n_px
        out[kind] = {"n_px_per_map": n_px, "n_dropped_nonfinite": drops, "ok": bool(ok),
                     "min_per_map": min(per_map.values()), "max_per_map": max(per_map.values())}
        out["pass"] = out["pass"] and bool(ok)
    out["n_e012_px"] = out["global"]["n_px_per_map"]
    return out


def _f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", "nan", None) else float("nan")


# --------------------------------------------------------------------------- aggregate
def map_tables(rows, hg, hc, locs_all, locs, W):
    """Per-map / per-location metrics on the location subset `locs` (all-location = equal weight)."""
    from scripts.corridor_p0 import LocStats
    from scripts.evaluate_dem_v2 import ci
    gid = {a: locs_all.index(a) for a in locs}
    sel = [r for r in rows if r["alias"] in gid]
    per_loc, summary = [], []
    arr = {m: np.full((len(MAP_KEYS), len(locs)), np.nan) for m in
           ("success", "global_auroc", "global_prauc", "corridor_auroc", "corridor_prauc", "found",
            "hazard_len_m")}
    for mi, key in enumerate(MAP_KEYS):
        S = {m: LocStats(sel, f"{key}|{m}", locs, W) for m in ("success", "found", "hazard_len_m")}
        n_pairs = S["found"].c
        for li, a in enumerate(locs):
            g = gid[a]
            v = {"success": S["success"].per_loc[li], "found": S["found"].per_loc[li],
                 "hazard_len_m": S["hazard_len_m"].per_loc[li],
                 "global_auroc": hg[key].auroc(g), "global_prauc": hg[key].prauc(g),
                 "corridor_auroc": hc[key].auroc(g), "corridor_prauc": hc[key].prauc(g)}
            if n_pairs[li] == 0:
                v["success"] = v["found"] = v["hazard_len_m"] = float("nan")
            for m in arr:
                arr[m][mi, li] = v[m]
            rr = [_f(r, f"{key}|rel_regret") for r in sel if r["alias"] == a]
            per_loc.append({"map": key, "map_idx": mi, "location": a, "n_pairs": int(n_pairs[li]), **v,
                            "rel_regret_median": float(np.nanmedian(rr)) if np.isfinite(rr).any() else float("nan"),
                            "global_n_pos": float(hg[key]._pos[g].sum()) if g in hg[key]._pos else 0.0,
                            "global_n_neg": float(hg[key]._neg[g].sum()) if g in hg[key]._neg else 0.0,
                            "corridor_n_pos": float(hc[key]._pos[g].sum()) if g in hc[key]._pos else 0.0,
                            "corridor_n_neg": float(hc[key]._neg[g].sum()) if g in hc[key]._neg else 0.0})
        sl = arr["success"][mi]
        boot = (W @ np.nan_to_num(sl)) / W.sum(1) if np.isfinite(sl).all() else np.full(W.shape[0], np.nan)
        lo, hi = ci(boot)
        _, fam, lv = MAP_SPEC[mi]
        rr = [_f(r, f"{key}|rel_regret") for r in sel]
        summary.append({"map": key, "map_idx": mi, "family": fam if fam else "cnn",
                        "level": lv if lv is not None else "", "n_locations": len(locs), "n_pairs": len(sel),
                        "success": equal_weight(sl), "success_ci_lo": lo, "success_ci_hi": hi,
                        "found": equal_weight(arr["found"][mi]),
                        "hazard_len_m_mean": equal_weight(arr["hazard_len_m"][mi]),
                        "rel_regret_median": float(np.nanmedian(rr)) if np.isfinite(rr).any() else float("nan"),
                        "global_auroc": equal_weight(arr["global_auroc"][mi]),
                        "global_prauc": equal_weight(arr["global_prauc"][mi]),
                        "corridor_auroc": equal_weight(arr["corridor_auroc"][mi]),
                        "corridor_prauc": equal_weight(arr["corridor_prauc"][mi])})
    return summary, per_loc, arr


def readouts(summary, arr):
    xy_g = {s["map"]: (s["global_auroc"], s["success"]) for s in summary}
    xy_c = {s["map"]: (s["corridor_auroc"], s["success"]) for s in summary}
    cur_g, cur_c = family_curves(xy_g), family_curves(xy_c)
    b1 = b1_readout(cur_g)
    b1c = b1_readout(cur_c)
    b2 = b2_readout(arr["success"], arr["global_auroc"], arr["corridor_auroc"])
    b3 = b3_readout({k: xy_g[k] for k in CNN_KEYS}, cur_g)
    return {"B1": b1, "B1_corridor_x_reported_only": b1c, "B2": b2, "B3": b3,
            "curves_global": cur_g, "curves_corridor": cur_c,
            "n_nonfinite_curve_points": {"global": n_nonfinite_curve_points(xy_g),
                                         "corridor": n_nonfinite_curve_points(xy_c)}}


def make_figure(path, summary, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for fam, pts in curves.items():
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "o-", ms=4, lw=1.2, label=fam)
    for s in summary:
        if s["family"] == "cnn":
            ax.plot(s["global_auroc"], s["success"], "k*", ms=10)
            ax.annotate(s["map"], (s["global_auroc"], s["success"]), fontsize=7,
                        xytext=(4, 3), textcoords="offset points")
    t = [s for s in summary if s["map"] == "true"][0]
    ax.plot(t["global_auroc"], t["success"], "ks", ms=7, mfc="none")
    ax.annotate("true", (t["global_auroc"], t["success"]), fontsize=7, xytext=(4, -9), textcoords="offset points")
    for L in B1_LEVELS:
        ax.axvline(L, color="0.7", lw=0.8, ls="--")
    ax.set_xlabel("global AUROC (mean of 7 per-location values, E012 sample)")
    ax.set_ylabel("path success (equal-weight mean of 7 locations)")
    ax.set_title("Map quality vs path safety (sp_k1, val, D036)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    tmp = _tmp(path).with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, path)


def run_aggregate(args):
    from scripts.evaluate_dem_v2 import boot_weights
    prefix = args.out_prefix
    smoke = "smoke" in prefix
    fig_path = Path(f"{prefix}_success_vs_auroc.png") if smoke else _abs(FIGURE)
    outs = [Path(f"{prefix}_{s}") for s in ("summary.csv", "per_location.csv", "readout.json")] + [fig_path]
    refuse_existing(outs)
    bases = find_shards(prefix)
    rows = []
    for b in bases:
        with open(b + "_per_pair.csv") as f:
            rows += list(csv.DictReader(f))
    ids = [r["pair_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate pair_id across shards")
    n_tiles = len({r["stem"] for r in rows})
    if not smoke and (len(rows) != N_PAIRS_FULL or n_tiles != N_TILES_FULL):
        sys.exit(f"full aggregate needs {N_PAIRS_FULL} pairs / {N_TILES_FULL} tiles, got {len(rows)} / {n_tiles}")
    missing_cols = [f"{k}|{m}" for k in MAP_KEYS for m in PATH_METRICS if f"{k}|{m}" not in rows[0]]
    if missing_cols:
        sys.exit(f"missing columns {missing_cols[:5]}")
    hg, hc, locs_all = load_hists(bases)
    tiles = []
    for b in bases:
        with open(b + "_per_tile.csv") as f:
            tiles += list(csv.DictReader(f))
    # Ruling 20 / review I1: exact D014 reproduction and histogram completeness, BEFORE any output
    d014 = d014_compare(cnn_full_auroc(hg, locs_all), read_d014())
    comp = hist_completeness(hg, hc, tiles)
    if not smoke and comp["n_e012_px"] != N_E012_PX_FULL:
        comp["pass"] = False
        comp["note"] = f"E012 sample has {comp['n_e012_px']} px, expected {N_E012_PX_FULL}"
    if not smoke and not (d014["pass"] and comp["pass"]):
        print(json.dumps({"d014_check": d014, "hist_completeness": comp}, indent=2, default=float))
        sys.exit(f"D014 / histogram check failed (cnn_full max |d| {d014['max_abs_diff']:.3g} vs tol "
                 f"{D014_TOL}; completeness {comp['pass']}) - nothing written")
    locs7 = sorted({r["alias"] for r in rows})
    out = {"n_pairs": len(rows), "n_tiles": n_tiles, "n_shards": len(bases), "smoke": smoke,
           "d014_check": {**d014, "enforced": not smoke},
           "hist_completeness": {**comp, "enforced": not smoke},
           "shard_meta": [json.loads(Path(b + "_meta.json").read_text()) for b in bases],
           "rules": {"B1_levels": list(B1_LEVELS), "B1_min_diff": B1_MIN_DIFF, "n_boot": N_BOOT,
                     "boot_seed": BOOT_SEED, "band_px": BAND_PX, "e012_px": E012_PX}}
    summary_all, per_loc_all = [], []
    for name, locs in (("all7", locs7), ("no_canyon_walls", [a for a in locs7 if a != MISREGISTERED])):
        if not locs:                                       # only possible on a tiny smoke run
            out[name] = {"locations": [], "note": "no locations in this set"}
            continue
        W = boot_weights(len(locs), N_BOOT, np.random.default_rng(BOOT_SEED))
        summary, per_loc, arr = map_tables(rows, hg, hc, locs_all, locs, W)
        rd = readouts(summary, arr)
        out[name] = {"locations": locs, **{k: v for k, v in rd.items()}}
        summary_all += [{"set": name, **s} for s in summary]
        per_loc_all += [{"set": name, **p} for p in per_loc]
        if name == "all7":
            out["D037"] = d037_labels(rd["B1"], rd["B2"])
            fig_curves, fig_summary = rd["curves_global"], summary
    out["no_canyon_walls"]["note"] = "6-location sensitivity (D036): reported in E031, does not enter D037"
    write_csv_atomic(Path(f"{prefix}_summary.csv"), summary_all)
    write_csv_atomic(Path(f"{prefix}_per_location.csv"), per_loc_all)
    write_text_atomic(Path(f"{prefix}_readout.json"), json.dumps(out, indent=2, default=float))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    make_figure(fig_path, fig_summary, fig_curves)
    print(json.dumps({"D037": out["D037"], "B2": {k: out["all7"]["B2"][k] for k in
                      ("rho_global", "rho_corridor", "delta_rho", "ci_lo", "ci_hi")}}, indent=2, default=float))


# --------------------------------------------------------------------------- smoke checks
def run_check(args):
    """true|success vs E026 true_k1|success; cnn_full|success vs E026 sp_k1|success; cnn_full global
    AUROC per location vs D014 (Ruling 20: |d| <= D014_TOL; enforced in `pass` only for non-smoke prefixes).
    E026 success NaN (not found) counts as 0."""
    prefix = args.out_prefix
    out_json = Path(f"{prefix}_check.json")
    refuse_existing([out_json])
    bases = find_shards(prefix)
    rows = []
    for b in bases:
        with open(b + "_per_pair.csv") as f:
            rows += list(csv.DictReader(f))
    want = {r["pair_id"] for r in rows}
    ref = {}
    for f in sorted(_abs(E026_PREFIX).parent.glob(f"{_abs(E026_PREFIX).name}_shard*of5_per_pair.csv")):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["pair_id"] in want:
                    ref[r["pair_id"]] = r
    res = {"n_pairs": len(rows), "n_matched_e026": len(ref)}
    for ours, theirs in (("true", "true_k1"), ("cnn_full", "sp_k1")):
        mism, fmism = [], 0
        for r in rows:
            e = ref.get(r["pair_id"])
            if e is None:
                continue
            se = _f(e, f"{theirs}|success")
            se = 0.0 if not np.isfinite(se) else se
            if _f(r, f"{ours}|success") != se:
                mism.append(r["pair_id"])
            if _f(r, f"{ours}|found") != _f(e, f"{theirs}|found"):
                fmism += 1
        res[f"{ours}_vs_{theirs}"] = {"success_mismatch": len(mism), "found_mismatch": fmism,
                                      "mismatched_pairs": mism[:50],
                                      "ours_success_mean": float(np.mean([_f(r, f"{ours}|success") for r in rows
                                                                          if r["pair_id"] in ref]))}
    hg, _, locs_all = load_hists(bases)
    smoke = "smoke" in prefix
    d014 = d014_compare(cnn_full_auroc(hg, locs_all), read_d014())
    d014["enforced"] = not smoke
    if smoke:
        d014["note"] = ("informational: a smoke sample is not a location-level sample; the exact D014 check "
                        "(Ruling 20) is enforced by aggregate on the full run")
    res["cnn_full_auroc_vs_d014"] = d014
    res["pass"] = bool(res["n_matched_e026"] == len(rows)
                       and res["true_vs_true_k1"]["success_mismatch"] == 0
                       and res["cnn_full_vs_sp_k1"]["success_mismatch"] == 0
                       and (smoke or d014["pass"]))
    write_text_atomic(out_json, json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["plan", "aggregate", "check"])
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke: first N tiles of the shard")
    ap.add_argument("--one_per_location", action="store_true", help="smoke: first tile of each location")
    ap.add_argument("--device", default="auto", help="CNN device: auto | cpu | cuda")
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = leave default)")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    args.out_prefix = str(_abs(args.out_prefix))
    {"plan": run_plan, "aggregate": run_aggregate, "check": run_check}[args.mode](args)


if __name__ == "__main__":
    main()
