"""
momo_paths.py — E043 (paths): val path success of the pipeline CNN, MOMO alone and the three CNN + MOMO
fusion maps (D045 + D045 Amendment 2; MOMO integration plan Task 10, controller ruling M16).

Maps per val tile (keys MAP_KEYS):
  cnn        T["prob"] of scripts.corridor_p0.load_tile with --cnn_set (the pipeline CNN; load_tile keeps
             the node-mean check against that CNN's graphs in --graph_dir)
  momo       CnnMapper.prob(image, --momo_ckpt): the same (1, 1, H, W) float32 image tensor the CNN gets;
             MomoSegmenter does its own preprocessing (min-max, 3 channels, ImageNet mean/std)
  ens_mean   (p_cnn + p_momo) / 2
  ens_logit  sigmoid((logit p_cnn + logit p_momo) / 2), p clipped to [1e-6, 1 - 1e-6]
  ens_max    max(p_cnn, p_momo)
The fusions are computed once per tile from the two eval-mode maps, in float64, with the pure rules of
src/models/load_segmenter.py (FUSIONS; the Ensemble* modules use the same functions), and cast once to
float32, so every map equals what the Ensemble* modules / CnnMapper would return; no member runs twice.
Nothing is fitted on val.

Checkpoint identity: at plan start, before any model is loaded, the shard records sha256 + epoch +
best_metric (+ monitor) of the MOMO checkpoint and of the --cnn_set val CNN checkpoint; the sha256 is checked
again before the shard is written (a checkpoint replaced mid-run -> exit 1). aggregate requires the same
identity in every shard and reports it in the readout.

Planner of record (sp_k1, E026 / E031): cost = pixel_cost_grid(map, isfinite(map)) (Ruling 4, the CNN-map
convention), coarse graph on the --graph_dir partition with that cost, coarse_path -> polyline ->
regions_on_points -> corridor_mask(k=1) -> mcp_search, every path scored on the TRUE cost / hazard /
valid (score_path). A missing coarse or corridor path is found=0, success=0. Pairs: the first 10 per val
tile of results/pairs/pairs_val.csv (38,200 pairs, 3,820 tiles).

Replication guard (aggregate, before anything is written): cnn|success of every pair must equal the
reference sp_k1|success of the corridor_p0 per-pair files of the SAME CNN set (not found = 0); also
cnn|found == sp_k1|found and the tile's n_regions == the reference n_regions, where those columns exist:
  e019      results/tables/corridor_p0_val_shard*of5_per_pair.csv (E026)
  <other>   results/tables/corridor_p0_<cnn_set>_val_shard*_per_pair.csv (corridor_p0 rerun for that set)
A missing reference or any differing pair -> exit 1, nothing written.

Modes
  plan       one shard of the val tiles -> <prefix>_val_shard<i>of<n>_{meta.json, per_tile.csv, per_pair.csv}
  aggregate  all shards -> <prefix>_summary.csv (per key: pooled pair-weighted success AND the equal-weight
             mean of the per-location values (E031 convention), each with a location-bootstrap CI from the
             same resamples, differences vs cnn paired, Wilcoxon over the per-location differences; floor
             0.0156 with 7 locations), _per_location.csv, _pairs_diff.csv (fixed / broken vs cnn,
             failure-set Jaccard and phi vs cnn, pooled best-of-2 {cnn, key} ceiling; per location and
             pooled), _readout.json. All four are written under temp names and renamed at the end.

Outputs are never overwritten; files are written under temp names and renamed (per_pair last = shard
finished). Partial runs (--max_tiles) need 'smoke' in --out_prefix. Run in the momo env (timm).

Run from project root:
    python scripts/momo_paths.py --mode plan --num_shards 5 --shard_index 0 --cnn_set recipe2 \
        --graph_dir data/processed/graphs_recipe2 --momo_ckpt checkpoints/momo_vitb16_s42_best.pt \
        --device cuda --out_prefix results/tables/momo_paths_val
    python scripts/momo_paths.py --mode aggregate --out_prefix results/tables/momo_paths_val
Full run detached: powershell -File scripts/start_momo_paths_window.ps1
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
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.map_quality_b import (BOOT_SEED, MISREGISTERED, N_BOOT, N_PAIRS_FULL, N_TILES_FULL, _f, read_val,
                                   refuse_existing, select_stems, write_csv_tmp, write_text_tmp)
from src.evaluation.cnn_maps import CNN_IMAGE_SETS, CNN_SETS

MAP_KEYS = ("cnn", "momo", "ens_mean", "ens_logit", "ens_max")
FUSION_KEYS = MAP_KEYS[2:]
BASE_KEY = "cnn"
BEST_KEY = "best_of_cnn_momo"
PATH_METRICS = ("found", "success", "hazard_len_m", "rel_regret")
POLAR = "Polar_057851"
REF_DIR = "results/tables"
REF_COL = "sp_k1|success"
REF_FOUND_COL = "sp_k1|found"
DEFAULT_MOMO = "checkpoints/momo_vitb16_s42_best.pt"
# project observations quoted next to the E043 numbers; quoted, NOT recomputed here. Each carries its
# convention: compare like with like (Task 10 review I1).
CONTEXT = {
    "source": "docs/research/momo_ensemble_assessment_2026-10-31.md (quoted, not recomputed)",
    "best_of_5_cnn_maps": {
        "value": 0.560, "convention": "equal-weight mean of the per-location values (E031 convention)",
        "compare_with": "success_all.best_of_cnn_momo.success_location_mean"},
    "failure_jaccard_among_5_cnn_maps": {
        "value": 0.84, "convention": "pairwise failure-set Jaccard among the 5 CNN maps; pooling (over pairs or "
                                     "locations, mean over member pairs) unverified",
        "compare_with": "cnn_momo.fail_jaccard_vs_cnn (pooled over all pairs)"},
    "failure_phi_among_5_cnn_maps": {
        "value": 0.78, "convention": "pairwise failure phi among the 5 CNN maps; pooling unverified",
        "compare_with": "cnn_momo.fail_phi_vs_cnn (pooled over all pairs)"},
}
IDENTITY_FIELDS = ("sha256", "epoch", "best_metric")


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- checkpoint identity
def sha256_file(path, chunk: int = 1 << 22) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(_abs(path), "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ckpt_identity(path) -> dict:
    """{path, sha256, epoch, best_metric, monitor} of one checkpoint file (weights_only load on the CPU; the
    model itself is not built)."""
    import torch
    ck = torch.load(str(_abs(path)), map_location="cpu", weights_only=True)
    out = {"path": str(path), "sha256": sha256_file(path),
           **{k: ck.get(k) for k in ("epoch", "best_metric", "monitor")}}
    del ck
    return out


def same_identity(idents: list[dict]) -> bool:
    """True iff every identity has the same sha256 / epoch / best_metric."""
    keys = {tuple((k, str(i.get(k))) for k in IDENTITY_FIELDS) for i in idents}
    return len(keys) == 1


def recheck_sha(ident: dict) -> None:
    """Exit if the checkpoint file changed since its identity was recorded."""
    now = sha256_file(ident["path"])
    if now != ident["sha256"]:
        sys.exit(f"checkpoint {ident['path']} changed during the run (sha256 {ident['sha256'][:12]} -> "
                 f"{now[:12]}) - nothing written")


# --------------------------------------------------------------------------- maps
def build_maps(p_cnn, p_momo) -> dict:
    """{key: map} in MAP_KEYS order; cnn / momo as given (float32), fusions computed in float64 via
    load_segmenter.FUSIONS and cast once to float32 (= the Ensemble* module / CnnMapper output)."""
    import torch
    from src.models.load_segmenter import FUSIONS
    members = [torch.from_numpy(np.asarray(p, np.float64)) for p in (p_cnn, p_momo)]
    out = {"cnn": p_cnn, "momo": p_momo}
    for k in FUSION_KEYS:
        out[k] = FUSIONS[k](members).numpy().astype(np.float32)
    return out


def loc_mean_boot(per_loc, W) -> np.ndarray:
    """Location-bootstrap resamples of the equal-weight mean of the per-location values: (W @ v) / n_loc,
    W = (n_boot, n_loc) multiplicities (rows sum to n_loc). Paired differences: pass the per-location
    differences."""
    W = np.asarray(W, np.float64)
    return (W @ np.asarray(per_loc, np.float64)) / W.sum(1)


# --------------------------------------------------------------------------- per-pair statistics
def _ok(s) -> np.ndarray:
    """success indicator; anything but 1.0 (0, NaN = not found) is a failure."""
    return np.asarray(s, np.float64) == 1.0


def fixed_broken(base, other) -> tuple[int, int]:
    """(fixed, broken) of `other` vs `base`: fixed = base fails and other succeeds; broken = the reverse."""
    b, o = _ok(base), _ok(other)
    return int((~b & o).sum()), int((b & ~o).sum())


def failure_jaccard(a, b) -> float:
    """|F_a ∩ F_b| / |F_a ∪ F_b| of the failure sets; NaN if neither fails anywhere."""
    fa, fb = ~_ok(a), ~_ok(b)
    union = int((fa | fb).sum())
    return float((fa & fb).sum() / union) if union else float("nan")


def failure_phi(a, b) -> float:
    """phi (Pearson) between the two failure indicators; NaN if either is constant."""
    fa, fb = (~_ok(a)).astype(np.float64), (~_ok(b)).astype(np.float64)
    if fa.size == 0 or fa.std() == 0 or fb.std() == 0:
        return float("nan")
    return float(np.corrcoef(fa, fb)[0, 1])


def best_of_k(*succ) -> np.ndarray:
    """Per-pair ceiling: 1.0 if any of the K maps succeeds on the pair (an oracle picks), else 0.0."""
    return np.stack([_ok(s) for s in succ]).any(0).astype(np.float64)


def _succ(rows, key) -> np.ndarray:
    return np.array([_f(r, f"{key}|success") for r in rows], np.float64)


def _scopes(rows):
    locs = sorted({r["alias"] for r in rows})
    out = [("all", rows), ("no_canyon_walls", [r for r in rows if r["alias"] != MISREGISTERED])]
    return out + [(a, [r for r in rows if r["alias"] == a]) for a in locs]


def pairs_diff_rows(rows) -> list[dict]:
    """Per scope (all, no_canyon_walls, each location) and key != cnn: fixed / broken vs cnn, failure-set
    Jaccard and phi vs cnn, best-of-2 {cnn, key} ceiling."""
    out = []
    for scope, sel in _scopes(rows):
        if not sel:
            continue
        base = _succ(sel, BASE_KEY)
        for k in MAP_KEYS:
            if k == BASE_KEY:
                continue
            o = _succ(sel, k)
            fixed, broken = fixed_broken(base, o)
            out.append({"scope": scope, "key": k, "n_pairs": len(sel),
                        "cnn_success": float(_ok(base).mean()), "key_success": float(_ok(o).mean()),
                        "fixed": fixed, "broken": broken, "net": fixed - broken,
                        "n_fail_cnn": int((~_ok(base)).sum()), "n_fail_key": int((~_ok(o)).sum()),
                        "n_fail_both": int((~_ok(base) & ~_ok(o)).sum()),
                        "fail_jaccard_vs_cnn": failure_jaccard(base, o), "fail_phi_vs_cnn": failure_phi(base, o),
                        "best_of_cnn_and_key": float(best_of_k(base, o).mean())})
    return out


# --------------------------------------------------------------------------- replication guard
def reference_glob(cnn_set: str) -> str:
    """corridor_p0 per-pair files (under REF_DIR) whose sp_k1|success the cnn key must reproduce."""
    CNN_SETS[cnn_set]                                              # KeyError for an unknown set
    if cnn_set == "e019":
        return "corridor_p0_val_shard*of5_per_pair.csv"            # E026
    return f"corridor_p0_{cnn_set}_val_shard*_per_pair.csv"


def load_reference(cnn_set: str, pair_ids, ref_dir=REF_DIR) -> tuple[dict, list[str]]:
    """{pair_id: {"success": sp_k1 success (not found / NaN = 0.0), "found": sp_k1 found (NaN if the column
    is absent), "n_regions": int or None (column absent)}} for the wanted pairs, and the files read."""
    d = _abs(ref_dir)
    pattern = reference_glob(cnn_set)
    files = sorted(d.glob(pattern))
    if not files:
        sys.exit(f"replication guard: no reference files {d / pattern} for cnn_set {cnn_set!r}. Produce them "
                 f"first: precompute_graphs for {cnn_set}, then scripts/corridor_p0.py --mode plan --set val "
                 f"--cnn_set {cnn_set} --graph_dir <its graphs> --out_prefix results/tables/corridor_p0_{cnn_set} "
                 f"(all shards)")
    want = set(pair_ids)
    ref = {}
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                pid = r["pair_id"]
                if pid not in want:
                    continue
                v = _f(r, REF_COL)
                nr = r.get("n_regions")
                e = {"success": v if np.isfinite(v) else 0.0, "found": _f(r, REF_FOUND_COL),
                     "n_regions": int(float(nr)) if nr not in (None, "", "nan") else None}
                if pid in ref and repr(ref[pid]) != repr(e):
                    sys.exit(f"replication guard: reference files disagree on {pid} ({ref[pid]} vs {e} in {f})")
                ref[pid] = e
    return ref, [str(f) for f in files]


def replication_guard(rows, ref: dict, tile_regions: dict | None = None) -> dict:
    """On every pair: cnn|success == reference success exactly; cnn|found == reference found (where the
    reference has the column); tile n_regions (tile_regions[stem], from the per-tile files) == reference
    n_regions (where both exist). Any failure -> exit 1 (nothing written)."""
    if not rows:
        sys.exit("replication guard: no per-pair rows")
    tile_regions = tile_regions or {}
    missing = [r["pair_id"] for r in rows if r["pair_id"] not in ref]
    have = [(r, ref[r["pair_id"]]) for r in rows if r["pair_id"] in ref]
    mism = [r["pair_id"] for r, e in have if _f(r, f"{BASE_KEY}|success") != e["success"]]
    found_checked = [(r, e) for r, e in have if np.isfinite(e["found"])]
    fmism = [r["pair_id"] for r, e in found_checked if _f(r, f"{BASE_KEY}|found") != e["found"]]
    reg_checked = [(r, e) for r, e in have if e["n_regions"] is not None and r["stem"] in tile_regions]
    rmism = [r["pair_id"] for r, e in reg_checked if int(tile_regions[r["stem"]]) != e["n_regions"]]
    res = {"n_pairs": len(rows), "n_reference": len(have), "n_missing_reference": len(missing),
           "n_mismatch": len(mism), "n_found_checked": len(found_checked), "n_found_mismatch": len(fmism),
           "n_regions_checked": len(reg_checked), "n_regions_mismatch": len(rmism),
           "missing": missing[:50], "mismatched": mism[:50], "found_mismatched": fmism[:50],
           "regions_mismatched": rmism[:50],
           "pass": not (missing or mism or fmism or rmism)}
    if not res["pass"]:
        print(json.dumps(res, indent=2))
        sys.exit(f"replication guard FAILED: {len(mism)} pairs differ from the reference {REF_COL}, "
                 f"{len(fmism)} on {REF_FOUND_COL}, {len(rmism)} on n_regions, {len(missing)} pairs have no "
                 f"reference - nothing written")
    return res


# --------------------------------------------------------------------------- plan
def run_plan(args):
    import torch
    from scripts.corridor_p0 import load_tile
    from scripts.eval_cnn_compare import ckpt_meta
    from src.evaluation.cnn_maps import CnnMapper, ckpt_for_location
    from src.evaluation.path_scoring import pixel_cost_grid, score_path
    from src.planning.astar import load_planning_config
    from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, mcp_search, polyline,
                                       regions_on_points)

    if args.cnn_set is None or args.graph_dir is None:
        sys.exit("--mode plan needs --cnn_set and --graph_dir")
    smoke = "smoke" in args.out_prefix
    if args.max_tiles is not None and not smoke:
        sys.exit("--max_tiles needs 'smoke' in --out_prefix")
    prefix = f"{args.out_prefix}_val_shard{args.shard_index}of{args.num_shards}"
    outs = {k: Path(f"{prefix}_{k}") for k in ("meta.json", "per_tile.csv", "per_pair.csv")}
    refuse_existing(outs.values())
    if not _abs(args.momo_ckpt).exists():
        sys.exit(f"MOMO checkpoint {args.momo_ckpt} not found")
    if not (_abs(args.graph_dir) / "val").is_dir():
        sys.exit(f"graph dir {args.graph_dir}/val not found (build it with precompute_graphs for {args.cnn_set})")
    cnn_ckpt = CNN_SETS[args.cnn_set][0]
    ident = {"cnn": ckpt_identity(cnn_ckpt), "momo": ckpt_identity(args.momo_ckpt)}   # before any model loads
    print(f"cnn {cnn_ckpt} sha256 {ident['cnn']['sha256'][:12]} epoch {ident['cnn']['epoch']} | "
          f"momo {args.momo_ckpt} sha256 {ident['momo']['sha256'][:12]} epoch {ident['momo']['epoch']}", flush=True)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    if args.threads:
        torch.set_num_threads(args.threads)

    params = load_planning_config()
    cfg0, man, pairs, locs = read_val()
    cfg = dict(cfg0, graph_dir=args.graph_dir)                    # copy: SETS["val"] stays unchanged
    stems = select_stems(pairs, man, args.num_shards, args.shard_index, args.max_tiles)
    mapper = CnnMapper(args.device)
    print(f"shard {args.shard_index}/{args.num_shards}: {len(stems)} tiles | cnn_set {args.cnn_set} ({cnn_ckpt}) | "
          f"momo {args.momo_ckpt} | graphs {args.graph_dir} | device {mapper.device} | "
          f"torch threads {torch.get_num_threads()}", flush=True)
    rows, tiles = [], []
    t_start = time.time()
    for n_done, stem in enumerate(stems):
        t0 = time.perf_counter()
        t_idx, rec = man[stem]
        if ckpt_for_location(rec["alias"], "val", cnn_set=args.cnn_set) != cnn_ckpt:
            sys.exit("val CNN is not the pipeline CNN of --cnn_set")
        T = load_tile(cfg, rec, stem, mapper, params, cnn_set=args.cnn_set)   # node-mean check vs --graph_dir
        t1 = time.perf_counter()
        p_momo = mapper.prob(T["image"], args.momo_ckpt)
        t2 = time.perf_counter()
        maps = build_maps(T["prob"], p_momo)
        tp = []
        for p in pairs[stem]:
            s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            o = mcp_search(T["cost_true"], s, g)
            so = score_path(o.path, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
            tp.append((p, s, g, so["cost"]))
        prow = [{"pair_id": p["pair_id"], "stem": stem, "alias": p["alias"], "difficulty": p["difficulty"]}
                for p, *_ in tp]
        nonfin = {}
        for key in MAP_KEYS:
            m = maps[key]
            fin = np.isfinite(m)
            nonfin[key] = int((~fin).sum())
            cost = pixel_cost_grid(m, fin, params)
            if key == BASE_KEY and not np.array_equal(cost, T["cost_pred"]):
                sys.exit(f"{stem}: cnn cost differs from load_tile cost_pred")
            cg = build_coarse_graph(T["pm"], cost)
            for row, (p, s, g, c_or) in zip(prow, tp):
                path = None
                nodes = coarse_path(cg, s, g)
                if nodes is not None:
                    mk = corridor_mask(cg.pm, cg.nbr, regions_on_points(cg.pm, polyline(cg, nodes, s, g)), 1)
                    path = mcp_search(cost, s, g, mk).path
                if path is None:
                    row.update({f"{key}|found": 0.0, f"{key}|success": 0.0,
                                f"{key}|hazard_len_m": float("nan"), f"{key}|rel_regret": float("nan")})
                else:
                    sc = score_path(path, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
                    row.update({f"{key}|found": 1.0, f"{key}|success": sc["success"],
                                f"{key}|hazard_len_m": sc["hazard_len_m"],
                                f"{key}|rel_regret": (sc["cost"] - c_or) / c_or if c_or else float("nan")})
        t3 = time.perf_counter()
        rows += prow
        tiles.append({"stem": stem, "alias": rec["alias"], "t_idx": t_idx, "n_pairs": len(tp), "n_regions": T["n"],
                      "node_mean_diff": T["node_mean_diff"],
                      **{f"n_nonfinite_{k}": v for k, v in nonfin.items()},
                      "load_cnn_s": t1 - t0, "momo_s": t2 - t1, "plan_s": t3 - t2, "tile_s": t3 - t0})
        el = time.time() - t_start
        if (n_done + 1) % 10 == 0 or n_done + 1 == len(stems) or smoke:
            print(f"{n_done + 1}/{len(stems)} tiles | last {t3 - t0:.1f} s | {el / 60:.1f} min | ETA "
                  f"{el / (n_done + 1) * (len(stems) - n_done - 1) / 60:.1f} min", flush=True)
    for i in ident.values():
        recheck_sha(i)
    meta = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "device": str(mapper.device), "torch_threads": torch.get_num_threads(), "n_tiles": len(stems),
            "n_pairs": len(rows), "wall_s": time.time() - t_start, "args": vars(args), "cnn_ckpt": cnn_ckpt,
            "ckpt_identity": ident, "ckpt_sha256_rechecked_at_end": True,
            "cnn_ckpt_meta": ckpt_meta(cnn_ckpt), "momo_ckpt_meta": ckpt_meta(args.momo_ckpt),
            "map_keys": list(MAP_KEYS), "map_dtype": "float32 (fusions computed in float64, cast once)",
            "code": "uncommitted working tree"}
    if mapper.device.type == "cuda":
        meta["cuda_device"] = torch.cuda.get_device_name(0)
        meta["cuda_max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        meta["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    meta["env_threads"] = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                         "CUDA_VISIBLE_DEVICES")}
    tmps = [(write_text_tmp(outs["meta.json"], json.dumps(meta, indent=2, default=str)), outs["meta.json"]),
            (write_csv_tmp(outs["per_tile.csv"], tiles), outs["per_tile.csv"]),
            (write_csv_tmp(outs["per_pair.csv"], rows), outs["per_pair.csv"])]
    for tmp, final in tmps:                                        # per_pair last: marks a finished shard
        os.replace(tmp, final)
    print(json.dumps({k: meta[k] for k in ("n_tiles", "n_pairs", "wall_s", "device")}, default=str), flush=True)


# --------------------------------------------------------------------------- aggregate
SHARD_RE = re.compile(r"_val_shard(\d+)of(\d+)_per_pair\.csv$")


def find_shards(prefix) -> list[str]:
    """Complete shard set of one prefix: bases for i in 0..n-1, per_pair + per_tile + meta present."""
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
        for suf in ("_per_tile.csv", "_meta.json"):
            if not Path(b + suf).exists():
                sys.exit(f"incomplete shard {b} (no {suf})")
    return bases


def summary_tables(rows) -> tuple[list[dict], list[dict]]:
    """Summary per subset x key (+ the best-of-2 {cnn, momo} ceiling) and per-location rows (all pairs)."""
    from scripts.corridor_p0 import LocStats
    from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p
    best = best_of_k(_succ(rows, BASE_KEY), _succ(rows, "momo"))
    rows = [dict(r, **{f"{BEST_KEY}|success": b}) for r, b in zip(rows, best)]
    keys = list(MAP_KEYS) + [BEST_KEY]
    subsets = {"all": lambda r: True, "no_canyon_walls": lambda r: r["alias"] != MISREGISTERED,
               "polar_only": lambda r: r["alias"] == POLAR,
               "easy": lambda r: r["difficulty"] == "easy", "hard": lambda r: r["difficulty"] == "hard"}
    summary, per_loc = [], []
    for sub, f in subsets.items():
        sel = [r for r in rows if f(r)]
        if not sel:
            continue
        locs = sorted({r["alias"] for r in sel})
        W = boot_weights(len(locs), N_BOOT, np.random.default_rng(BOOT_SEED))
        S = {k: LocStats(sel, f"{k}|success", locs, W) for k in keys}
        base = _succ(sel, BASE_KEY)
        for k in keys:
            lo, hi = ci(S[k].boot)
            d_boot = S[k].boot - S[BASE_KEY].boot
            d_lo, d_hi = ci(d_boot)
            pl = S[k].per_loc - S[BASE_KEY].per_loc
            lm_lo, lm_hi = ci(loc_mean_boot(S[k].per_loc, W))
            dlm_lo, dlm_hi = ci(loc_mean_boot(pl, W))                 # paired: same resamples
            fixed, broken = fixed_broken(base, _succ(sel, k))
            row = {"subset": sub, "key": k, "ceiling": k == BEST_KEY, "n_pairs": len(sel), "n_locations": len(locs),
                   "success": S[k].mean, "ci_lo": lo, "ci_hi": hi,
                   "d_vs_cnn": S[k].mean - S[BASE_KEY].mean, "d_ci_lo": d_lo, "d_ci_hi": d_hi,
                   "success_location_mean": float(np.mean(S[k].per_loc)),
                   "location_mean_ci_lo": lm_lo, "location_mean_ci_hi": lm_hi,
                   "d_location_mean_vs_cnn": float(np.mean(pl)),
                   "d_location_mean_ci_lo": dlm_lo, "d_location_mean_ci_hi": dlm_hi,
                   "n_loc_better": int((pl > 0).sum()), "n_loc_worse": int((pl < 0).sum()),
                   "wilcoxon_p_vs_cnn": wilcoxon_p(pl), "fixed_vs_cnn": fixed, "broken_vs_cnn": broken}
            if k != BEST_KEY:
                rr = np.array([_f(r, f"{k}|rel_regret") for r in sel])
                row.update({"found": LocStats(sel, f"{k}|found", locs, W).mean,
                            "hazard_len_m_mean": LocStats(sel, f"{k}|hazard_len_m", locs, W).mean,
                            "rel_regret_median": float(np.nanmedian(rr)) if np.isfinite(rr).any() else float("nan")})
            summary.append(row)
        if sub == "all":
            for i, a in enumerate(locs):
                for k in keys:
                    per_loc.append({"location": a, "key": k, "n_pairs": int(S[k].c[i]),
                                    "success": float(S[k].per_loc[i]),
                                    "d_vs_cnn": float(S[k].per_loc[i] - S[BASE_KEY].per_loc[i])})
    return summary, per_loc


def run_aggregate(args):
    prefix = args.out_prefix
    smoke = "smoke" in prefix
    outs = [Path(f"{prefix}_{s}") for s in ("summary.csv", "per_location.csv", "pairs_diff.csv", "readout.json")]
    refuse_existing(outs)
    bases = find_shards(prefix)
    rows, metas, tiles = [], [], []
    for b in bases:
        with open(b + "_per_pair.csv", newline="") as f:
            rows += list(csv.DictReader(f))
        with open(b + "_per_tile.csv", newline="") as f:
            tiles += list(csv.DictReader(f))
        metas.append(json.loads(Path(b + "_meta.json").read_text()))
    ids = [r["pair_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate pair_id across shards")
    n_tiles = len({r["stem"] for r in rows})
    if not smoke and (len(rows) != N_PAIRS_FULL or n_tiles != N_TILES_FULL):
        sys.exit(f"full aggregate needs {N_PAIRS_FULL} pairs / {N_TILES_FULL} tiles, got {len(rows)} / {n_tiles}")
    missing_cols = [f"{k}|{m}" for k in MAP_KEYS for m in PATH_METRICS if f"{k}|{m}" not in rows[0]]
    if missing_cols:
        sys.exit(f"missing columns {missing_cols[:5]}")
    run = {}
    for field in ("cnn_set", "graph_dir", "momo_ckpt"):
        vals = {m["args"][field] for m in metas}
        if len(vals) != 1:
            sys.exit(f"shards disagree on {field}: {sorted(vals)}")
        run[field] = vals.pop()
    if args.cnn_set is not None and args.cnn_set != run["cnn_set"]:
        sys.exit(f"--cnn_set {args.cnn_set} but the shards were planned with {run['cnn_set']}")
    if any("ckpt_identity" not in m for m in metas):
        sys.exit("a shard meta has no ckpt_identity (planned by an older momo_paths.py) - replan it")
    ckpts = {}
    for role in ("cnn", "momo"):
        idents = [m["ckpt_identity"][role] for m in metas]
        if not same_identity(idents):
            sys.exit(f"shards used different {role} checkpoints: "
                     f"{sorted({(i['sha256'], str(i['epoch']), str(i['best_metric'])) for i in idents})}")
        ckpts[role] = idents[0]
    tile_regions = {t["stem"]: int(t["n_regions"]) for t in tiles}
    ref, ref_files = load_reference(run["cnn_set"], set(ids), args.ref_dir)
    guard = replication_guard(rows, ref, tile_regions)            # exits 1 before anything is written
    summary, per_loc = summary_tables(rows)
    pdiff = pairs_diff_rows(rows)
    head = {s["key"]: {k: s[k] for k in ("success", "ci_lo", "ci_hi", "d_vs_cnn", "d_ci_lo", "d_ci_hi",
                                          "success_location_mean", "location_mean_ci_lo", "location_mean_ci_hi",
                                          "d_location_mean_vs_cnn", "d_location_mean_ci_lo", "d_location_mean_ci_hi",
                                          "wilcoxon_p_vs_cnn", "fixed_vs_cnn", "broken_vs_cnn")}
            for s in summary if s["subset"] == "all"}
    momo_all = next(r for r in pdiff if r["scope"] == "all" and r["key"] == "momo")
    best = head[BEST_KEY]
    out = {"n_pairs": len(rows), "n_tiles": n_tiles, "n_shards": len(bases), "smoke": smoke, **run,
           "checkpoints": ckpts,
           "replication_guard": {**guard, "reference_col": REF_COL, "reference_found_col": REF_FOUND_COL,
                                 "reference_files": ref_files},
           "success_all": head,
           "cnn_momo": {**{k: momo_all[k] for k in ("fixed", "broken", "net", "fail_jaccard_vs_cnn",
                                                    "fail_phi_vs_cnn")},
                        "best_of_cnn_momo_pooled": best["success"],
                        "best_of_cnn_momo_pooled_ci": [best["ci_lo"], best["ci_hi"]],
                        "best_of_cnn_momo_location_mean": best["success_location_mean"],
                        "best_of_cnn_momo_location_mean_ci": [best["location_mean_ci_lo"], best["location_mean_ci_hi"]],
                        "conventions": "pooled = pair-weighted over all pairs; location_mean = equal-weight mean of "
                                       "the per-location values (E031); Jaccard / phi pooled over all pairs"},
           "context_not_recomputed": CONTEXT,
           "rules": {"planner": "sp_k1", "cost_mask": "isfinite(map)", "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                     "success": "pair-weighted pooled (success) and equal-weight location mean "
                                "(success_location_mean), same bootstrap resamples; not found = failure",
                     "wilcoxon": "over per-location differences vs cnn; p floor 0.0156 with 7 locations (K019)",
                     "fusions": "load_segmenter.FUSIONS on the two eval-mode maps, float64, cast once to float32; "
                                "nothing fitted on val"},
           "shard_meta": metas}
    # all four under temp names first, then renamed (readout last)
    tmps = [(write_csv_tmp(outs[0], summary), outs[0]), (write_csv_tmp(outs[1], per_loc), outs[1]),
            (write_csv_tmp(outs[2], pdiff), outs[2]),
            (write_text_tmp(outs[3], json.dumps(out, indent=2, default=float)), outs[3])]
    for tmp, final in tmps:
        os.replace(tmp, final)
    print(json.dumps({"replication_guard": guard["pass"], "n_pairs": len(rows), "checkpoints": ckpts,
                      "success_all": head, "cnn_momo": out["cnn_momo"]}, indent=2, default=float))


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["plan", "aggregate"])
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke: first N tiles of the shard")
    ap.add_argument("--cnn_set", choices=[k for k in CNN_SETS if k not in CNN_IMAGE_SETS], default=None,
                    help="pipeline CNN set (D043; the real run: recipe2 = candidate A); plan: required; "
                         "aggregate: optional cross-check against the shards")
    ap.add_argument("--momo_ckpt", default=DEFAULT_MOMO)
    ap.add_argument("--graph_dir", default=None, help="stored graphs of --cnn_set (plan: required)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda (CPU floats can fail the node-mean check)")
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = leave default)")
    ap.add_argument("--ref_dir", default=REF_DIR, help="directory of the corridor_p0 reference per-pair files")
    ap.add_argument("--out_prefix", required=True)
    return ap


def main():
    args = build_parser().parse_args()
    args.out_prefix = str(_abs(args.out_prefix))
    {"plan": run_plan, "aggregate": run_aggregate}[args.mode](args)


if __name__ == "__main__":
    main()
