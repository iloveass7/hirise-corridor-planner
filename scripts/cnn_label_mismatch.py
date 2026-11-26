"""
cnn_label_mismatch.py — Does the CNN need retraining on the v3 labels? Step 1 (no training).

checkpoints/cnn_epoch_0007.pt was trained on the LEGACY label (focal loss on
risk > 0.7, risk = max(slope/30°, roughness/3 m)). Everything downstream now uses
the physical_v3 rule (slope >= 20° OR roughness >= 2 m). This script scores the
unchanged CNN output against three truths on the SAME val pixels:

  (a) legacy      risk > 0.7, risk = clip(max(slope/30, roughness/3), 0.05, 0.95)
                  (the clamp cannot change "> 0.7"; constants from base.yaml legacy_v2)
  (b) v3          slope >= 20° OR roughness >= 2 m  (the stored tiles_physical_v3 mask,
                  i.e. exactly the E012 truth; recomputed from the rasters and checked)
  (c) slope_only  slope >= 20°

Pixels: E012 sampling, unchanged — per val tile (manifest order t_idx), up to
2048 pixels from valid_npy & isfinite(v3 risk), rng = default_rng([seed, t_idx]).
Slope / roughness come from data/processed/labels/<alias>_{slope,roughness}.tif
on the tile grid (src/data/dem_window.read_label_tile).

Metrics: AUROC and PR-AUC (prevalence shown), pooled and per location.
  pooled CIs        : 2000-resample LOCATION bootstrap (same weights for every truth,
                      so differences are paired), as in scripts/evaluate_dem_v2.py
  per-location CIs  : APPROXIMATE (tile bootstrap): 2000-resample tile bootstrap within
                      the location (one location cannot be resampled at location level;
                      tiles are spatially correlated, so these CIs are too narrow)
  paired test       : Wilcoxon signed-rank over the 7 per-location differences

Step 1 verdict (fixed in advance, docs/experiment_registry.md E016), on AUROC POINT
differences (CIs are reported, not used):
  drop = AUROC(a) - AUROC(b)  (positive = v3 is worse)
  no_retrain    pooled drop <= 0.01 AND every location drop <= 0.03
  full_retrain  pooled drop  > 0.03
  step2         otherwise (pooled 0.01–0.03, or pooled <= 0.01 with a location > 0.03)
The same rule is evaluated on PR-AUC and reported, but does not decide: PR-AUC moves
with prevalence, and (a) and (b) have different prevalence.
The Step 1 verdict is INFORMATIVE ONLY: (a) is nested inside (b), so Step 1 cannot show
that retraining would not help. Step 2 (scripts/cnn_head_refit_v3.py) always runs and
makes the final decision.

Outputs (new files only; refuses to overwrite):
  {prefix}_pooled.csv  {prefix}_per_location.csv  {prefix}_diff.csv
  {prefix}_decision.json  {prefix}_meta.json

Run from project root (val only):
    python scripts/cnn_label_mismatch.py --out_prefix results/tables/cnn_label_mismatch_val
Smoke run (first 3 tiles per location, 100 resamples, CPU):
    python scripts/cnn_label_mismatch.py --smoke --device cpu \
        --out_prefix results/tables/smoke/cnn_label_mismatch_val
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_nodes_val import ap_from_hist
from scripts.evaluate_dem_v2 import auc_from_hist, boot_weights, ci, wilcoxon_p
from src.data.hazard_rule import HazardRule, compute_hazard_mask, compute_risk_label, load_hazard_rule
from src.evaluation.pixel_baselines import sample_pixels

TRUTHS = ("legacy", "v3", "slope_only")
COMPARISONS = (("v3", "legacy"), ("slope_only", "legacy"), ("v3", "slope_only"))
N_BINS = 2048
# legacy truth as specified for this check: risk > 0.7, risk = max(slope/30°, roughness/3 m)
LEGACY_SPEC = (30.0, 3.0, 0.7)
E012_POOLED = "results/tables/phase5_val_pixel_baselines_pooled.csv"
EPS = 1e-12  # float slack for the decision boundaries (0.80 - 0.79 > 0.01 in binary)


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- truths
def check_legacy_rule(rule: HazardRule) -> None:
    got = (rule.slope_limit_deg, rule.roughness_limit_m, rule.target_threshold)
    if rule.name != "legacy_v2" or got != LEGACY_SPEC:
        raise ValueError(f"legacy_v2 in configs/base.yaml is {got}, expected {LEGACY_SPEC} "
                         "(slope scale °, roughness scale m, risk threshold)")


def truths_from_rasters(slope: np.ndarray, rough: np.ndarray, valid: np.ndarray,
                        v3: HazardRule, legacy: HazardRule) -> dict[str, np.ndarray]:
    """Boolean truths (a)/(b)/(c); invalid or non-finite pixels are False in all three."""
    valid = np.asarray(valid, bool) & np.isfinite(slope) & np.isfinite(rough)
    with np.errstate(invalid="ignore"):
        a = compute_risk_label(slope, rough, valid, legacy) > legacy.target_threshold
        b = compute_hazard_mask(slope, rough, valid, v3).astype(bool)
        c = (slope >= v3.mask_slope_deg) & valid
    return {"legacy": a, "v3": b, "slope_only": c}


def e012_pixels(valid_npy, risk_npy, hazard_npy, t_idx: int, n: int, seed: int):
    """E012 (scripts/baselines_cnn.py) pixel sample of one val tile: (flat idx, v3 truth at idx)."""
    risk = np.load(risk_npy)
    valid = np.load(valid_npy).astype(bool) & np.isfinite(risk)
    haz = np.load(hazard_npy).astype(bool)
    idx = sample_pixels(valid, n, np.random.default_rng([seed, t_idx]))
    return idx, haz.ravel()[idx], valid


# --------------------------------------------------------------------------- metrics
def hists_by_group(scores, labels, group, n_groups: int, n_bins: int = N_BINS):
    """(pos, neg) score histograms (n_groups, n_bins); same binning as eval_nodes_val.score_hist."""
    b = np.clip((np.clip(scores, 0, 1) * n_bins).astype(np.int64), 0, n_bins - 1)
    lab = np.asarray(labels, bool)
    key = np.asarray(group, np.int64) * n_bins + b
    size = n_groups * n_bins
    pos = np.bincount(key[lab], minlength=size).reshape(n_groups, n_bins).astype(float)
    neg = np.bincount(key[~lab], minlength=size).reshape(n_groups, n_bins).astype(float)
    return pos, neg


def exact_metrics(scores, labels) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(labels, bool)
    both = 0 < y.sum() < y.size
    return {"auroc": float(roc_auc_score(y, scores)) if both else float("nan"),
            "prauc": float(average_precision_score(y, scores)) if both else float("nan"),
            "prevalence": float(y.mean()) if y.size else float("nan"),
            "n_px": int(y.size), "n_pos": int(y.sum())}


def boot_curves(scores, truths: dict, group, n_groups: int, W: np.ndarray) -> dict:
    """{truth: {"auroc": (n_boot,), "prauc": (n_boot,)}} with one weight matrix W for all truths."""
    out = {}
    for t, y in truths.items():
        pos, neg = hists_by_group(scores, y, group, n_groups)
        out[t] = {"auroc": auc_from_hist(W @ pos, W @ neg), "prauc": ap_from_hist(W @ pos, W @ neg)}
    return out


def decide(a_pooled: float, b_pooled: float, a_loc: dict, b_loc: dict,
           tol_pooled: float = 0.01, tol_loc: float = 0.03, tol_full: float = 0.03) -> dict:
    """Prespecified retrain rule. drop = a - b (positive = v3 truth scores worse)."""
    drop = a_pooled - b_pooled
    loc_drop = {k: a_loc[k] - b_loc[k] for k in a_loc}
    finite = {k: v for k, v in loc_drop.items() if np.isfinite(v)}
    worst_alias = max(finite, key=finite.get) if finite else None
    worst = finite[worst_alias] if finite else float("nan")
    if not np.isfinite(drop):
        verdict = "undetermined"
    elif drop > tol_full + EPS:
        verdict = "full_retrain"
    elif drop <= tol_pooled + EPS and (not finite or worst <= tol_loc + EPS):
        verdict = "no_retrain"
    else:
        verdict = "step2"
    return {"verdict": verdict, "pooled_drop": float(drop), "worst_location": worst_alias,
            "worst_location_drop": float(worst),
            "locations_over_tol": sorted(k for k, v in finite.items() if v > tol_loc + EPS),
            "locations_nan": sorted(k for k in loc_drop if k not in finite),
            "tol_pooled": tol_pooled, "tol_loc": tol_loc, "tol_full": tol_full}


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def select_tiles(rows: list[dict], max_per_location: int | None) -> list[int]:
    """Manifest indices to process (all, or the first K per location in manifest order)."""
    if not max_per_location:
        return list(range(len(rows)))
    seen: dict[str, int] = {}
    keep = []
    for i, r in enumerate(rows):
        if seen.get(r["alias"], 0) < max_per_location:
            seen[r["alias"]] = seen.get(r["alias"], 0) + 1
            keep.append(i)
    return keep


def load_cnn(ckpt: Path, device: str, resolve=None):
    """ckpt: a checkpoint path or an ensemble spec (src/models/load_segmenter.py); resolve, if
    given, is applied to each member path (never to the whole spec string)."""
    import torch
    from src.models.load_segmenter import load_segmenter
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                       else ("cpu" if device == "auto" else device))
    return load_segmenter(ckpt, dev, resolve=resolve), dev


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_manifest", default="data/processed/tile_manifest_physical_v3_val.csv")
    ap.add_argument("--cnn_ckpt", default="checkpoints/cnn_epoch_0007.pt")
    ap.add_argument("--px_per_tile", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0 ...")
    ap.add_argument("--max_tiles_per_location", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="first 3 tiles per location, 100 resamples; prefix must contain 'smoke'")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    if args.smoke:
        args.max_tiles_per_location = args.max_tiles_per_location or 3
        args.n_boot = min(args.n_boot, 100)
    if args.max_tiles_per_location and "smoke" not in args.out_prefix:
        sys.exit("partial runs must write to a prefix containing 'smoke'")
    prefix = _abs(args.out_prefix)
    if Path(f"{prefix}_pooled.csv").exists():
        sys.exit(f"Refusing to overwrite {prefix}_*")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import torch
    from src.data.dem_window import read_label_tile
    v3, legacy = load_hazard_rule("physical_v3"), load_hazard_rule("legacy_v2")
    check_legacy_rule(legacy)
    cnn, dev = load_cnn(_abs(args.cnn_ckpt), args.device)

    with open(_abs(args.val_manifest)) as f:
        val = list(csv.DictReader(f))
    if any(r["split"] != "val" for r in val):
        sys.exit("val manifest must contain only val tiles (fix plan rule 3)")
    todo = select_tiles(val, args.max_tiles_per_location)
    print(f"{len(todo)}/{len(val)} val tiles | device {dev}", flush=True)

    st = {k: [] for k in ("cnn", "tile", "alias", *TRUTHS)}
    n_dropped = 0
    legacy_check = {"tiles": 0, "px": 0, "mismatch_px": 0}
    for k, t_idx in enumerate(todo):
        r = val[t_idx]
        idx, haz_b, valid = e012_pixels(r["valid_npy"], r["risk_npy"], r["hazard_npy"],
                                        t_idx, args.px_per_tile, args.seed)
        rr, cc = int(r["row"]), int(r["col"])
        slope = read_label_tile(r["alias"], "slope", rr, cc).astype(np.float64)
        rough = read_label_tile(r["alias"], "roughness", rr, cc).astype(np.float64)
        tr = {t: v.ravel()[idx] for t, v in truths_from_rasters(slope, rough, valid, v3, legacy).items()}
        keep = np.isfinite(slope.ravel()[idx]) & np.isfinite(rough.ravel()[idx])
        # fail fast: (b) must be the stored E012 truth, else (a) vs (b) is confounded
        bad = int((tr["v3"][keep] != haz_b[keep]).sum())
        if bad:
            sys.exit(f"tile {t_idx} ({r['alias']} r{rr} c{cc}): recomputed v3 truth differs from "
                     f"hazard_npy at {bad}/{keep.sum()} sampled pixels — rasters and tiles disagree")
        n_dropped += int((~keep).sum())
        # (a) vs the stored legacy tile the CNN was trained on (tiles/<split>/*_risk.npy, 0.05 NoData fill)
        legacy_npy = Path(r["image_npy"].replace("_image.npy", "_risk.npy"))
        if legacy_npy.exists():
            stored = np.load(legacy_npy).ravel()[idx] > legacy.target_threshold
            legacy_check["tiles"] += 1
            legacy_check["px"] += int(keep.sum())
            legacy_check["mismatch_px"] += int((stored[keep] != tr["legacy"][keep]).sum())
        img = np.load(r["image_npy"]).astype(np.float32)
        with torch.no_grad():
            h = cnn(torch.from_numpy(img)[None, None].to(dev))[0, 0].cpu().numpy()
        st["cnn"].append(h.ravel()[idx][keep].astype(np.float64))
        st["legacy"].append(tr["legacy"][keep])
        st["v3"].append(haz_b[keep])
        st["slope_only"].append(tr["slope_only"][keep])
        st["tile"].append(np.full(int(keep.sum()), t_idx))
        st["alias"].append(np.full(int(keep.sum()), r["alias"], dtype=object))
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(todo)} tiles | {(time.time() - t0) / 60:.1f} min", flush=True)
    c = {k: np.concatenate(v) for k, v in st.items()}
    s = c["cnn"]
    truths = {t: c[t].astype(bool) for t in TRUTHS}
    locs = sorted(set(c["alias"]))
    loc = np.array([locs.index(a) for a in c["alias"]])
    print(f"{s.size} px from {len(todo)} tiles ({n_dropped} dropped: non-finite slope/roughness) | "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)

    # ---------------- pooled (location bootstrap) ----------------
    W = boot_weights(len(locs), args.n_boot, np.random.default_rng(args.boot_seed))
    pb = boot_curves(s, truths, loc, len(locs), W)
    pooled = {}
    rows_pooled = []
    for t in TRUTHS:
        m = exact_metrics(s, truths[t])
        for k in ("auroc", "prauc"):
            m[f"{k}_ci_lo"], m[f"{k}_ci_hi"] = ci(pb[t][k])
        m["prauc_minus_prevalence"] = m["prauc"] - m["prevalence"]
        pooled[t] = m
        rows_pooled.append({"truth": t, **m, "ci_method": f"location bootstrap n={args.n_boot}"})

    # ---------------- per location (tile bootstrap within location) ----------------
    per_loc = {t: {} for t in TRUTHS}
    lb = {}
    rows_loc = []
    for l, a in enumerate(locs):
        sel = loc == l
        tiles, tgrp = np.unique(c["tile"][sel], return_inverse=True)
        Wt = boot_weights(tiles.size, args.n_boot, np.random.default_rng([args.boot_seed, l]))
        lb[a] = boot_curves(s[sel], {t: v[sel] for t, v in truths.items()}, tgrp, tiles.size, Wt)
        ya, yb = truths["legacy"][sel], truths["v3"][sel]
        for t in TRUTHS:
            m = exact_metrics(s[sel], truths[t][sel])
            for k in ("auroc", "prauc"):
                m[f"{k}_ci_lo"], m[f"{k}_ci_hi"] = ci(lb[a][t][k])
            m["prauc_minus_prevalence"] = m["prauc"] - m["prevalence"]
            per_loc[t][a] = m
            rows_loc.append({"alias": a, "truth": t, "n_tiles": int(tiles.size), **m,
                             "n_v3_not_legacy": int((yb & ~ya).sum()),
                             "n_legacy_not_v3": int((ya & ~yb).sum()),
                             "ci_method": f"approximate (tile bootstrap) n={args.n_boot}"})

    # ---------------- differences ----------------
    rows_diff = []
    for t1, t0_ in COMPARISONS:
        name = f"{t1}-{t0_}"
        row = {"scope": "pooled", "comparison": name}
        for k in ("auroc", "prauc"):
            row[f"d_{k}"] = pooled[t1][k] - pooled[t0_][k]
            row[f"d_{k}_ci_lo"], row[f"d_{k}_ci_hi"] = ci(pb[t1][k] - pb[t0_][k])
            d_loc = np.array([per_loc[t1][a][k] - per_loc[t0_][a][k] for a in locs])
            row[f"d_{k}_wilcoxon_p_locations"] = wilcoxon_p(d_loc)
            row[f"d_{k}_n_locations_lower"] = int((d_loc < 0).sum())
        row["ci_method"] = f"location bootstrap n={args.n_boot} (paired)"
        rows_diff.append(row)
        for a in locs:
            row = {"scope": a, "comparison": name}
            for k in ("auroc", "prauc"):
                row[f"d_{k}"] = per_loc[t1][a][k] - per_loc[t0_][a][k]
                row[f"d_{k}_ci_lo"], row[f"d_{k}_ci_hi"] = ci(lb[a][t1][k] - lb[a][t0_][k])
            row["ci_method"] = f"approximate (tile bootstrap) n={args.n_boot} (paired)"
            rows_diff.append(row)

    write_csv(Path(f"{prefix}_pooled.csv"), rows_pooled)
    write_csv(Path(f"{prefix}_per_location.csv"), rows_loc)
    write_csv(Path(f"{prefix}_diff.csv"), rows_diff)

    # ---------------- decision ----------------
    dec = {k: decide(pooled["legacy"][k], pooled["v3"][k],
                     {a: per_loc["legacy"][a][k] for a in locs}, {a: per_loc["v3"][a][k] for a in locs})
           for k in ("auroc", "prauc")}
    decision = {"verdict": dec["auroc"]["verdict"], "governing_metric": "auroc (point differences)",
                "role": "informative only — Step 2 runs regardless and makes the final decision",
                "auroc": dec["auroc"], "prauc_informative_only": dec["prauc"],
                "smoke": bool(args.max_tiles_per_location),
                "note": "smoke run — verdict is NOT valid" if args.max_tiles_per_location else ""}
    with open(f"{prefix}_decision.json", "w") as fh:
        json.dump(decision, fh, indent=2)

    e012 = {}
    if not args.max_tiles_per_location and _abs(E012_POOLED).exists():
        with open(_abs(E012_POOLED)) as fh:
            ref = next(r for r in csv.DictReader(fh) if r["method"] == "cnn")
        e012 = {"e012_cnn_auroc": float(ref["auroc"]), "e012_n_px": int(ref["n_px"]),
                "abs_diff_auroc_v3": abs(float(ref["auroc"]) - pooled["v3"]["auroc"])}
        if e012["abs_diff_auroc_v3"] > 1e-4 or e012["e012_n_px"] != s.size:
            print(f"WARNING: (b) does not reproduce E012: {e012} vs n_px {s.size}", flush=True)
    import platform
    with open(f"{prefix}_meta.json", "w") as fh:
        json.dump({"args": vars(args), "locations": locs, "n_tiles": len(todo), "n_px": int(s.size),
                   "n_dropped_nonfinite": n_dropped, "e012_reproduction": e012,
                   "legacy_truth_vs_stored_legacy_tiles": legacy_check,
                   "v3_rule": {"slope_deg": v3.mask_slope_deg, "roughness_m": v3.mask_roughness_m},
                   "legacy_rule": dict(zip(("slope_scale_deg", "roughness_scale_m", "threshold"), LEGACY_SPEC)),
                   "device": str(dev), "torch": torch.__version__, "python": platform.python_version(),
                   "runtime_s": round(time.time() - t0, 1), "code": "uncommitted working tree",
                   "notes": ["per-location CIs: approximate (tile bootstrap); spatially correlated tiles -> too narrow",
                             "verdict uses point differences, not CIs; Step 1 verdict is informative, Step 2 decides",
                             "decision uses AUROC; PR-AUC verdict is informative only (prevalence differs)"]},
                  fh, indent=2)

    for r in rows_pooled:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows_diff:
        if r["comparison"] == "v3-legacy":
            print(r["scope"], "d_auroc", round(r["d_auroc"], 4), "d_prauc", round(r["d_prauc"], 4))
    print("legacy truth vs stored legacy tiles:", legacy_check)
    print("DECISION:", json.dumps(decision, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
