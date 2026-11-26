"""
hazard_buffer.py - idea A (D041): margin around CNN-detected hazards, planned with the E026 sp_k1 corridor,
scored on the true map, calibrated at site level on TRAIN and reported on val. Descriptive (no verdict);
numbers -> E034. The test split is never read.

Modes:
  plan       one set (val | train), one process, resumable: tiles are planned in chunks of --chunk_tiles and
             each finished chunk is written to <prefix>_<set>_parts/ (the done marker last). A rerun with the
             same settings, code and data skips finished chunks; any difference in the run identity exits 4.
             When every chunk is done the parts are merged and verified into
             <prefix>_<set>_{per_pair,per_tile}.csv and _meta.json (per_pair renamed last).
  check      none == E026 sp_k1 (found and success) on every pair of the set -> <prefix>_<set>_check.json;
             exit 1 if any pair differs or is missing.
  aggregate  picks on train (P_best, P_cal(c)), val tables with location-bootstrap CIs ->
             <prefix>_{summary,per_location}.csv, <prefix>_picks.json (refuse to overwrite).

Run from project root (launch detached: powershell -File scripts/start_hazard_buffer_window.ps1):
    python scripts/hazard_buffer.py --mode plan --set val --device cuda
    python scripts/hazard_buffer.py --mode check --set val
    python scripts/hazard_buffer.py --mode aggregate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.planning.hazard_buffer import (ALPHA, BUFFER_KEYS, NONE_KEY, TARGETS, VARIANT_KEYS,  # noqa: E402
                                        pick_best, pick_calibrated)

OUT_PREFIX = "results/tables/hazard_buffer"
E026_PREFIX = "results/tables/corridor_p0"
PAIRS_PER_TILE = {"val": 10, "train": 2}           # D041: val first 10 (as E027), train k < 2
SETS_ALLOWED = ("train", "val")
DEFAULT_CHUNK = 50
EXIT_IDENTITY = 4
CODE_FILES = ("scripts/hazard_buffer.py", "src/planning/hazard_buffer.py", "src/planning/corridor.py",
              "src/evaluation/path_scoring.py", "src/evaluation/cnn_maps.py", "scripts/corridor_p0.py")
PAIR_METRICS = ("found", "success", "hazard_len_m", "rel_regret")
TILE_COUNTS = ("n_cov", "n_haz", "n_marked", "n_valid")
MISREGISTERED = "Canyon Walls_059382"              # K016
N_BOOT, BOOT_SEED = 2000, 0


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(_abs(path), "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def write_csv(path: Path, rows: list[dict]) -> Path:
    """Write to a temp name and return it (the caller renames)."""
    tmp = _tmp(path)
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp


def write_text(path: Path, text: str) -> Path:
    tmp = _tmp(path)
    tmp.write_text(text)
    return tmp


def read_csv(path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def set_paths(prefix, set_name: str) -> dict[str, Path]:
    base = f"{_abs(prefix)}_{set_name}"
    return {"per_pair": Path(f"{base}_per_pair.csv"), "per_tile": Path(f"{base}_per_tile.csv"),
            "meta": Path(f"{base}_meta.json"), "check": Path(f"{base}_check.json"),
            "parts": Path(f"{base}_parts")}


def chunk_paths(parts: Path, j: int) -> dict[str, Path]:
    return {k: parts / f"c{j:05d}_{k}" for k in ("per_pair.csv", "per_tile.csv", "done.json")}


def is_smoke(prefix) -> bool:
    return "smoke" in Path(str(prefix)).name


# --------------------------------------------------------------------------- per tile
def plan_tile(T: dict, prs: list[dict], params: dict) -> tuple[list[dict], list[dict]]:
    """All 13 variants for one tile -> (per-pair rows, per-tile-and-variant count rows)."""
    from src.evaluation.path_scoring import pixel_cost_grid, score_path
    from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, mcp_search, polyline,
                                       regions_on_points)
    from src.planning.hazard_buffer import all_masks, buffered_map, coverage_counts

    masks = all_masks(T["prob"])
    rows = []
    sg = []
    for p in prs:
        s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        o = mcp_search(T["cost_true"], s, g)
        so = score_path(o.path, T["cost_true"], T["hazard"], T["valid"], T["px_m"]) if o.path is not None else None
        rows.append({"pair_id": p["pair_id"], "stem": p["stem"], "alias": p["alias"],
                     "oracle|success": so["success"] if so else 0.0,
                     "oracle|cost_true": so["cost"] if so else math.nan})
        sg.append((s, g))
    tiles = []
    for key in VARIANT_KEYS:
        b = buffered_map(T["prob"], masks[key])
        cost = pixel_cost_grid(b, np.isfinite(b), params)
        cg = build_coarse_graph(T["pm"], cost)
        for row, (s, g) in zip(rows, sg):
            path = None
            nodes = coarse_path(cg, s, g)
            if nodes is not None:
                mk = corridor_mask(cg.pm, cg.nbr, regions_on_points(cg.pm, polyline(cg, nodes, s, g)), 1)
                path = mcp_search(cost, s, g, mk).path
            if path is None:
                row.update({f"{key}|found": 0.0, f"{key}|success": 0.0, f"{key}|hazard_len_m": math.nan,
                            f"{key}|rel_regret": math.nan})
                continue
            sc = score_path(path, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
            c_or = row["oracle|cost_true"]
            row.update({f"{key}|found": 1.0, f"{key}|success": sc["success"],
                        f"{key}|hazard_len_m": sc["hazard_len_m"],
                        f"{key}|rel_regret": (sc["cost"] - c_or) / c_or if c_or and np.isfinite(c_or) else math.nan})
        cnt = coverage_counts(masks[key], T["hazard"], T["valid"])
        tiles.append({"stem": prs[0]["stem"], "alias": prs[0]["alias"], "key": key, **cnt})
    return rows, tiles


# --------------------------------------------------------------------------- plan (resumable)
def read_set(set_name: str):
    from scripts.judge_candidates import read_pairs
    cfg, man, pairs = read_pairs(set_name, PAIRS_PER_TILE[set_name])
    if cfg["split"] != set_name:
        sys.exit(f"SETS[{set_name!r}] has split {cfg['split']!r}")
    for stem, prs in pairs.items():
        if any(p["stem"] != stem or p["alias"] != man[stem]["alias"] for p in prs):
            sys.exit(f"{stem}: pairs-file stem/alias mismatch")
        if len(prs) != PAIRS_PER_TILE[set_name]:
            sys.exit(f"{stem}: {len(prs)} pairs, expected {PAIRS_PER_TILE[set_name]}")
    return cfg, man, pairs


def select_stems(pairs: dict, man: dict, max_tiles=None, one_per_location=False) -> list[str]:
    stems = sorted(pairs)
    if one_per_location:
        first = {}
        for s in stems:
            first.setdefault(man[s]["alias"], s)
        stems = sorted(first.values())
    return stems[:max_tiles] if max_tiles is not None else stems


def run_identity(args, cfg, stems, params, ckpts) -> dict:
    return {"set": args.set, "pairs_per_tile": PAIRS_PER_TILE[args.set], "chunk_tiles": args.chunk_tiles,
            "n_tiles": len(stems), "stems_sha256": hashlib.sha256("\n".join(stems).encode()).hexdigest(),
            "variants": list(VARIANT_KEYS), "planning_params": params,
            "code_sha256": {f: _sha256(f) for f in CODE_FILES},
            "data_sha256": {cfg["manifest"]: _sha256(cfg["manifest"]), cfg["pairs"]: _sha256(cfg["pairs"])},
            "ckpt_sha256": {c: _sha256(c) for c in sorted(set(ckpts))}, "graph_dir": cfg["graph_dir"],
            "device": args.device}


def open_parts(parts: Path, identity: dict) -> None:
    """Create the parts dir with its identity, or verify an existing one (exit 4 on any difference)."""
    idf = parts / "identity.json"
    if idf.exists():
        old = json.loads(idf.read_text())
        if old != json.loads(json.dumps(identity)):
            diff = sorted(k for k in set(old) | set(identity) if old.get(k) != json.loads(json.dumps(identity)).get(k))
            print(f"run identity differs from {parts} in {diff} - not mixing runs", flush=True)
            sys.exit(EXIT_IDENTITY)
        return
    parts.mkdir(parents=True, exist_ok=True)
    os.replace(write_text(idf, json.dumps(identity, indent=1)), idf)


def chunk_done(parts: Path, j: int, stems: list[str]) -> bool:
    cp = chunk_paths(parts, j)
    if not cp["done.json"].exists():
        return False
    d = json.loads(cp["done.json"].read_text())
    if d.get("stems") != stems or not cp["per_pair.csv"].exists() or not cp["per_tile.csv"].exists():
        print(f"chunk {j}: done marker does not match its tiles or files - stopping", flush=True)
        sys.exit(EXIT_IDENTITY)
    return True


def write_chunk(parts: Path, j: int, stems: list[str], rows: list[dict], tiles: list[dict], wall_s: float):
    cp = chunk_paths(parts, j)
    for k, data in (("per_pair.csv", rows), ("per_tile.csv", tiles)):
        os.replace(write_csv(cp[k], data), cp[k])
    os.replace(write_text(cp["done.json"], json.dumps({"stems": stems, "n_pairs": len(rows), "wall_s": wall_s})),
               cp["done.json"])


def merge(outs: dict, chunks: list[list[str]], pairs: dict) -> dict:
    """Concatenate the chunk CSVs in order, verify them, write per_tile then per_pair (temp + rename)."""
    rows, tiles = [], []
    for j in range(len(chunks)):
        cp = chunk_paths(outs["parts"], j)
        rows += read_csv(cp["per_pair.csv"])
        tiles += read_csv(cp["per_tile.csv"])
    stems = [s for ch in chunks for s in ch]
    want = [p["pair_id"] for s in stems for p in pairs[s]]
    got = [r["pair_id"] for r in rows]
    if got != want:
        sys.exit(f"merge: pair ids differ from the pairs file order ({len(got)} vs {len(want)})")
    tkeys = [(t["stem"], t["key"]) for t in tiles]
    if tkeys != [(s, k) for s in stems for k in VARIANT_KEYS]:
        sys.exit("merge: per-tile rows are not one per (tile, variant) in order")
    os.replace(write_csv(outs["per_tile"], tiles), outs["per_tile"])
    os.replace(write_csv(outs["per_pair"], rows), outs["per_pair"])
    return {"n_pairs": len(rows), "n_tiles": len(stems)}


def run_plan(args) -> None:
    import torch
    from scripts.corridor_p0 import load_tile
    from src.evaluation.cnn_maps import CnnMapper, ckpt_for_location
    from src.planning.astar import load_planning_config

    smoke = is_smoke(args.out_prefix)
    if (args.max_tiles is not None or args.one_per_location) and not smoke:
        sys.exit("--max_tiles / --one_per_location need 'smoke' in the --out_prefix name")
    outs = set_paths(args.out_prefix, args.set)
    finals = [outs["per_pair"], outs["per_tile"], outs["meta"]]
    if all(p.exists() for p in finals):
        print(f"{args.set}: done (final files exist)", flush=True)
        return
    if any(p.exists() for p in finals):
        sys.exit(f"{args.set}: only some final files exist (interrupted merge) - inspect; the parts dir is intact")
    if args.threads:
        torch.set_num_threads(args.threads)
    params = load_planning_config()
    cfg, man, pairs = read_set(args.set)
    stems = select_stems(pairs, man, args.max_tiles, args.one_per_location)
    ckpt_of = {a: ckpt_for_location(a, args.set) for a in sorted({man[s]["alias"] for s in stems})}
    identity = run_identity(args, cfg, stems, params, ckpt_of.values())
    open_parts(outs["parts"], identity)
    chunks = [stems[i:i + args.chunk_tiles] for i in range(0, len(stems), args.chunk_tiles)]
    todo = [j for j, ch in enumerate(chunks) if not chunk_done(outs["parts"], j, ch)]
    print(f"{args.set}: {len(stems)} tiles in {len(chunks)} chunks of {args.chunk_tiles} | {len(chunks) - len(todo)} "
          f"done, {len(todo)} to plan | {PAIRS_PER_TILE[args.set]} pairs/tile | {len(VARIANT_KEYS)} variants",
          flush=True)
    t_run = time.time()
    if todo:
        mapper = CnnMapper(args.device)
        print(f"CNN device {mapper.device} | torch threads {torch.get_num_threads()}", flush=True)
        for n_done, j in enumerate(todo):
            t0 = time.time()
            rows, tiles = [], []
            for stem in chunks[j]:
                rec = man[stem]
                T = load_tile(cfg, rec, stem, mapper, params)        # node-mean check (location-blind CNN)
                r, t = plan_tile(T, pairs[stem], params)
                rows += r
                tiles += t
            write_chunk(outs["parts"], j, chunks[j], rows, tiles, time.time() - t0)
            el = time.time() - t_run
            left = len(todo) - n_done - 1
            print(f"chunk {j + 1}/{len(chunks)} written | {sum(len(c) for c in chunks[:j + 1])}/{len(stems)} tiles | "
                  f"{el / 60:.1f} min this run | ETA {el / (n_done + 1) * left / 60:.1f} min", flush=True)
    info = merge(outs, chunks, pairs)
    meta = {"set": args.set, **info, "wall_s_this_run": time.time() - t_run,
            "chunk_wall_s": [json.loads(chunk_paths(outs["parts"], j)["done.json"].read_text())["wall_s"]
                             for j in range(len(chunks))],
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32), "torch_threads": torch.get_num_threads(),
            "identity": identity, "smoke": smoke}
    os.replace(write_text(outs["meta"], json.dumps(meta, indent=1, default=str)), outs["meta"])
    print(json.dumps({k: meta[k] for k in ("set", "n_pairs", "n_tiles", "wall_s_this_run")}), flush=True)


# --------------------------------------------------------------------------- check
def run_check(args) -> None:
    from scripts.judge_candidates import compare_ref, read_ref
    outs = set_paths(args.out_prefix, args.set)
    if not outs["per_pair"].exists():
        sys.exit(f"{outs['per_pair']} missing: run --mode plan first")
    rows = read_csv(outs["per_pair"])
    want = {r["pair_id"] for r in rows}
    ref = read_ref(f"{E026_PREFIX}_{args.set}", ["sp_k1|found", "sp_k1|success"], want)
    cmp = compare_ref(rows, ref, NONE_KEY, "sp_k1", compare_found=True)
    res = {"set": args.set, "n_pairs": len(rows), "n_matched_e026": len(ref),
           "coverage_pass": len(ref) == len(want), "none_vs_e026_sp_k1": cmp}
    res["pass"] = bool(res["coverage_pass"] and cmp["success_mismatch"] == 0 and cmp["found_mismatch"] == 0)
    os.replace(write_text(outs["check"], json.dumps(res, indent=1, default=str)), outs["check"])
    print(json.dumps({k: res[k] for k in ("set", "n_pairs", "n_matched_e026", "pass")}), flush=True)
    print(f"none vs E026 sp_k1: success mismatch {cmp['success_mismatch']}, found mismatch {cmp['found_mismatch']}",
          flush=True)
    if not res["pass"]:
        sys.exit(1)


# --------------------------------------------------------------------------- aggregate
def _arr(rows, col) -> np.ndarray:
    out = np.empty(len(rows))
    for i, r in enumerate(rows):
        v = r.get(col, "")
        out[i] = float(v) if v not in ("", None) else np.nan
    return out


def location_tables(tiles: list[dict]) -> tuple[list[str], dict, dict, dict]:
    """locations (sorted), coverage[key] (per location, nan without hazards), marked[key] (per location),
    pooled marked[key] over all tiles of the set."""
    locs = sorted({t["alias"] for t in tiles})
    li = {a: i for i, a in enumerate(locs)}
    sums = {k: np.zeros((len(locs), 4)) for k in VARIANT_KEYS}
    for t in tiles:
        sums[t["key"]][li[t["alias"]]] += [float(t[c]) for c in TILE_COUNTS]
    cov, mk, mk_pool = {}, {}, {}
    for k, s in sums.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            cov[k] = np.where(s[:, 1] > 0, s[:, 0] / s[:, 1], np.nan)
            mk[k] = s[:, 2] / s[:, 3]
        mk_pool[k] = float(s[:, 2].sum() / s[:, 3].sum())
    return locs, cov, mk, mk_pool


def make_picks(train_rows: list[dict], train_tiles: list[dict]) -> dict:
    locs, cov, _, mk_pool = location_tables(train_tiles)
    succ = {k: float(np.mean(_arr(train_rows, f"{k}|success"))) for k in VARIANT_KEYS}
    picks = {"basis": "TRAIN only (D041): pair-pooled success, location-pooled coverage/marked",
             "train_locations": locs, "train_success": succ, "train_marked": mk_pool,
             "train_coverage_by_location": {k: [None if not np.isfinite(v) else float(v) for v in cov[k]]
                                            for k in VARIANT_KEYS},
             "P_best": pick_best(succ, mk_pool), "P_cal": {}}
    for c in TARGETS:
        r = pick_calibrated({k: cov[k] for k in BUFFER_KEYS}, mk_pool, c, ALPHA)
        picks["P_cal"][f"{c:g}"] = {**r, "kth": {k: (None if not np.isfinite(v) else v) for k, v in r["kth"].items()},
                                    "max_kth": r["max_kth"]}
    return picks


def set_summary(rows, tiles, picks, n_boot=N_BOOT, seed=BOOT_SEED) -> tuple[list[dict], list[dict]]:
    """Summary rows (one per variant) and per-location rows for one set (pair-pooled, location bootstrap)."""
    from scripts.evaluate_dem_v2 import boot_weights, ci
    from scripts.judge_eval import Pooled
    locs, cov, mk, mk_pool = location_tables(tiles)
    alias = np.array([r["alias"] for r in rows])
    li = np.array([locs.index(a) for a in alias])
    W = boot_weights(len(locs), n_boot, np.random.default_rng(seed))
    keep6 = alias != MISREGISTERED
    locs6 = [a for a in locs if a != MISREGISTERED]
    li6 = np.array([locs6.index(a) for a in alias[keep6]])
    W6 = boot_weights(len(locs6), n_boot, np.random.default_rng(seed))
    solv = _arr(rows, "oracle|success") == 1.0
    label = {picks["P_best"]: ["P_best"]}
    for c, r in picks["P_cal"].items():
        if r["pick"]:
            label.setdefault(r["pick"], []).append(f"P_cal({c})")
    st0 = Pooled(_arr(rows, f"{NONE_KEY}|success"), li, len(locs), W)
    st0_6 = Pooled(_arr(rows, f"{NONE_KEY}|success")[keep6], li6, len(locs6), W6)
    summary, per_loc = [], []
    for k in VARIANT_KEYS:
        s = _arr(rows, f"{k}|success")
        st = Pooled(s, li, len(locs), W)
        lo, hi = ci(st.boot)
        dlo, dhi = ci(st.boot - st0.boot)
        st6 = Pooled(s[keep6], li6, len(locs6), W6)
        d6lo, d6hi = ci(st6.boot - st0_6.boot)
        f = _arr(rows, f"{k}|found") == 1.0
        rr = _arr(rows, f"{k}|rel_regret")[f]
        rr = rr[np.isfinite(rr)]
        hl = _arr(rows, f"{k}|hazard_len_m")[f]
        n_cov_ok = {c: int(np.sum(cov[k][np.isfinite(cov[k])] >= float(c))) for c in picks["P_cal"]}
        summary.append({"key": k, "pick": ";".join(label.get(k, [])), "success": st.mean, "ci_lo": lo, "ci_hi": hi,
                        "delta_vs_none": st.mean - st0.mean, "delta_ci_lo": dlo, "delta_ci_hi": dhi,
                        "success_solvable": float(s[solv].mean()) if solv.any() else math.nan,
                        "success_without_" + MISREGISTERED: st6.mean,
                        "delta_without_" + MISREGISTERED: st6.mean - st0_6.mean,
                        "delta_without_ci_lo": d6lo, "delta_without_ci_hi": d6hi,
                        "found_rate": float(f.mean()),
                        "rel_regret_median": float(np.median(rr)) if rr.size else math.nan,
                        "rel_regret_p90": float(np.percentile(rr, 90)) if rr.size else math.nan,
                        "hazard_len_m_mean": float(np.nanmean(hl)) if np.isfinite(hl).any() else math.nan,
                        "marked_pooled": mk_pool[k],
                        "coverage_loc_min": float(np.nanmin(cov[k])) if np.isfinite(cov[k]).any() else math.nan,
                        "coverage_loc_median": float(np.nanmedian(cov[k])) if np.isfinite(cov[k]).any() else math.nan,
                        **{f"n_loc_coverage_ge_{c}": n_cov_ok[c] for c in picks["P_cal"]},
                        "n_locations": len(locs), "n_pairs": len(rows)})
        for i, a in enumerate(locs):
            per_loc.append({"key": k, "alias": a, "n_pairs": int(st.c[i]), "success": float(st.per_loc[i]),
                            "coverage": float(cov[k][i]), "marked": float(mk[k][i])})
    return summary, per_loc


def run_aggregate(args) -> None:
    pre = _abs(args.out_prefix)
    outs = {k: Path(f"{pre}_{k}") for k in ("summary.csv", "per_location.csv", "picks.json")}
    if any(p.exists() for p in outs.values()):
        sys.exit(f"Refusing to overwrite aggregate outputs of {pre}")
    data = {}
    for s in SETS_ALLOWED:
        sp = set_paths(args.out_prefix, s)
        if not sp["per_pair"].exists():
            sys.exit(f"{sp['per_pair']} missing")
        if not args.allow_unchecked:
            chk = json.loads(sp["check"].read_text()) if sp["check"].exists() else {}
            if not chk.get("pass"):
                sys.exit(f"{s}: check missing or failed ({sp['check']})")
        data[s] = (read_csv(sp["per_pair"]), read_csv(sp["per_tile"]))
    picks = make_picks(*data["train"])
    summary, per_loc = [], []
    for s in ("val", "train"):
        sm, pl = set_summary(*data[s], picks)
        summary += [{"set": s + (" (in-sample)" if s == "train" else ""), **r} for r in sm]
        per_loc += [{"set": s, **r} for r in pl]
    pre.parent.mkdir(parents=True, exist_ok=True)
    os.replace(write_csv(outs["summary.csv"], summary), outs["summary.csv"])
    os.replace(write_csv(outs["per_location.csv"], per_loc), outs["per_location.csv"])
    os.replace(write_text(outs["picks.json"], json.dumps(picks, indent=1, default=float)), outs["picks.json"])
    print(json.dumps({"P_best": picks["P_best"],
                      "P_cal": {c: (r["pick"], r["max_kth"]) for c, r in picks["P_cal"].items()}}, default=float))
    for r in summary:
        if r["set"] == "val":
            print(f"{r['key']:<12} {r['pick']:<22} succ {r['success']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] "
                  f"d {r['delta_vs_none']:+.4f} [{r['delta_ci_lo']:+.4f}, {r['delta_ci_hi']:+.4f}] "
                  f"found {r['found_rate']:.3f} marked {r['marked_pooled']:.3f} cov_min {r['coverage_loc_min']:.3f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["plan", "check", "aggregate"])
    ap.add_argument("--set", choices=SETS_ALLOWED)
    ap.add_argument("--out_prefix", default=OUT_PREFIX)
    ap.add_argument("--device", default="cuda", help="cuda (default: CPU CNN floats fail the node-mean check)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--chunk_tiles", type=int, default=DEFAULT_CHUNK)
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke only")
    ap.add_argument("--one_per_location", action="store_true", help="smoke only")
    ap.add_argument("--allow_unchecked", action="store_true", help="aggregate: smoke only (skip the check gate)")
    args = ap.parse_args(argv)
    if args.mode in ("plan", "check") and args.set is None:
        ap.error("--set is required for plan / check")
    if args.allow_unchecked and not is_smoke(args.out_prefix):
        ap.error("--allow_unchecked needs 'smoke' in the --out_prefix name")
    {"plan": run_plan, "check": run_check, "aggregate": run_aggregate}[args.mode](args)


if __name__ == "__main__":
    main()
