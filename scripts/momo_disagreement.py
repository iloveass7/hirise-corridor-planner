"""
momo_disagreement.py — D045 Amendment 2, REPORTED (not deciding): the disagreement map d = |p_cnn - p_momo|
as a candidate uncertainty signal for the pipeline CNN's own errors (MOMO integration plan Task 10).

Pixels: the E012 val sample of scripts/eval_cnn_compare.py (scripts.cnn_label_mismatch.e012_pixels, imported:
per val tile in manifest order t_idx up to 2,048 px of valid_npy & isfinite(v3 risk), rng
default_rng([seed 0, t_idx])). Truth = v3 hazard mask. Both maps from the same (1, 1, H, W) float32 image
tensor, eval mode, no grad (load_segmenter; MOMO preprocesses internally).
CNN error = (p_cnn >= 0.5) != truth. Pixels where either map is non-finite are dropped and counted.

Per location (+ equal-weight mean over locations, the same without Canyon Walls_059382, and pooled):
AUROC of d for predicting the CNN error, CNN error rate, d mean / median; and the CNN error rate in 10
equal-count bins of d (stable sort, numpy.array_split, as uncertainty_eval.ece_equal_count; ties may
straddle a bin edge, reported via d_min / d_max). Feeding d into the planner or GNN is NOT part of D045.

D045 Amendment 3 item 3 (baseline for d): the CNN's own confidence-based uncertainty u = 1 - |2 p_cnn - 1|
is reported next to d. Per location (+ the same summary rows, and pooled): AUROC of u for predicting the CNN
error (column auroc_u_cnn_error), and AUROC of d within 10 equal-count bins of u (stable sort,
numpy.array_split; per-bin AUROC and n in <prefix>_conf_bins.csv, bins with a single class are skipped).
auroc_d_within_u_bins ("d adds beyond u") = mean within-bin AUROC weighted by bin size over the bins that
have both classes (n_u_bins_used / n_u_bins_skipped alongside); 0.5 = d tells nothing about the error
beyond u. Ties in u may straddle a bin edge (u_min / u_max reported).
The 0.5 threshold that defines a CNN 'error' is a fixed, arbitrary choice (not tuned, not calibrated).

Outputs (refuses to overwrite; each written to a temp name and renamed): <prefix>_per_location.csv,
<prefix>_bins.csv, <prefix>_conf_bins.csv, <prefix>_meta.json. The meta records sha256 + epoch + best_metric (+ monitor) of both
checkpoints, taken before any model is loaded and re-checked (sha256) before writing.
Partial runs (--max_tiles_per_location) need 'smoke' in --out_prefix. Run in the momo env (timm).

Run from project root:
    python scripts/momo_disagreement.py --cnn_set recipe2 --momo_ckpt checkpoints/momo_vitb16_s42_best.pt \
        --out_prefix results/tables/momo_disagreement_val
CNN-pair control (Amendment 3 item 1): --momo_ckpt checkpoints/cnn_recipe2_maev2_s42_best.pt (any checkpoint
load_segmenter reads, so a second CNN works as the second member).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_cnn_compare import EXPECTED_N_PX, MISREGISTERED, e012_pixels, load_cnn, select_tiles
from scripts.map_quality_b import refuse_existing, write_csv_atomic, write_text_atomic
from scripts.momo_paths import ckpt_identity, recheck_sha
from src.evaluation.cnn_maps import CNN_IMAGE_SETS, CNN_SETS

THRESHOLD = 0.5      # fixed, arbitrary choice defining a CNN 'error' (D045 Amendment 3)
THRESHOLD_NOTE = "0.5 error threshold: a fixed, arbitrary choice (not tuned)"
N_BINS = 10
DEFAULT_MOMO = "checkpoints/momo_vitb16_s42_best.pt"


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- pure helpers (tested)
def disagreement(p_cnn, p_momo) -> np.ndarray:
    return np.abs(np.asarray(p_cnn, np.float64) - np.asarray(p_momo, np.float64))


def cnn_errors(p_cnn, truth, threshold: float = THRESHOLD) -> np.ndarray:
    return (np.asarray(p_cnn, np.float64) >= threshold) != np.asarray(truth, bool)


def confidence_uncertainty(p_cnn) -> np.ndarray:
    """u = 1 - |2 p - 1|: 0 at p in {0, 1}, 1 at p = 0.5 (the CNN's own confidence-based uncertainty)."""
    return 1.0 - np.abs(2.0 * np.asarray(p_cnn, np.float64) - 1.0)


def finite_mask(p_cnn, p_momo) -> np.ndarray:
    return np.isfinite(p_cnn) & np.isfinite(p_momo)


def error_auroc(d, err) -> float:
    """AUROC of d as a score for err; NaN unless both classes are present."""
    from sklearn.metrics import roc_auc_score
    err = np.asarray(err, bool)
    if not 0 < err.sum() < err.size:
        return float("nan")
    return float(roc_auc_score(err, np.asarray(d, np.float64)))


def bin_rows(d, err, n_bins: int = N_BINS) -> list[dict]:
    """CNN error rate in n_bins equal-count bins of d (ascending)."""
    d = np.asarray(d, np.float64)
    err = np.asarray(err, bool)
    out = []
    for b, idx in enumerate(np.array_split(np.argsort(d, kind="stable"), n_bins)):
        if idx.size == 0:
            continue
        out.append({"bin": b, "n_px": int(idx.size), "n_err": int(err[idx].sum()),
                    "error_rate": float(err[idx].mean()), "d_min": float(d[idx].min()),
                    "d_max": float(d[idx].max()), "d_mean": float(d[idx].mean())})
    return out


def conf_bin_rows(u, d, err, n_bins: int = N_BINS) -> list[dict]:
    """AUROC of d for predicting err within n_bins equal-count bins of u (ascending; stable sort +
    numpy.array_split). auroc_d is NaN and skipped=True for a bin that has a single class."""
    u, d, err = np.asarray(u, np.float64), np.asarray(d, np.float64), np.asarray(err, bool)
    out = []
    for b, idx in enumerate(np.array_split(np.argsort(u, kind="stable"), n_bins)):
        if idx.size == 0:
            continue
        a = error_auroc(d[idx], err[idx])
        out.append({"bin": b, "n_px": int(idx.size), "n_err": int(err[idx].sum()),
                    "error_rate": float(err[idx].mean()), "u_min": float(u[idx].min()),
                    "u_max": float(u[idx].max()), "u_mean": float(u[idx].mean()),
                    "auroc_d": a, "skipped": bool(np.isnan(a))})
    return out


def d_adds_beyond_u(rows: list[dict]) -> dict:
    """Mean within-bin AUROC of d weighted by bin size (n_px) over the bins that have both classes."""
    ok = [r for r in rows if not r["skipped"]]
    n_ok = sum(r["n_px"] for r in ok)
    return {"auroc_d_within_u_bins": (float(sum(r["n_px"] * r["auroc_d"] for r in ok) / n_ok) if n_ok else float("nan")),
            "n_u_bins_used": len(ok), "n_u_bins_skipped": len(rows) - len(ok)}


def _loc_row(name, d, err, u=None, n_bins: int = N_BINS) -> dict:
    row = _loc_row_d(name, d, err)
    if u is not None:
        row["auroc_u_cnn_error"] = error_auroc(u, err)
        row.update(d_adds_beyond_u(conf_bin_rows(u, d, err, n_bins)))
        row["u_mean"] = float(u.mean()) if d.size else float("nan")
    return row


def _loc_row_d(name, d, err) -> dict:
    return {"location": name, "n_px": int(d.size), "n_err": int(err.sum()),
            "error_rate": float(err.mean()) if d.size else float("nan"),
            "auroc_d_cnn_error": error_auroc(d, err),
            "d_mean": float(d.mean()) if d.size else float("nan"),
            "d_median": float(np.median(d)) if d.size else float("nan")}


def location_rows(d, err, loc, u=None, n_bins: int = N_BINS) -> list[dict]:
    """Per location, then mean_of_locations (equal weight), the same without Canyon Walls_059382, pooled.
    With u (confidence-based uncertainty): + auroc_u_cnn_error, auroc_d_within_u_bins (+ bin counts)."""
    d, err, loc = np.asarray(d, np.float64), np.asarray(err, bool), np.asarray(loc)
    u = None if u is None else np.asarray(u, np.float64)
    locs = sorted(set(loc.tolist()))
    rows = [_loc_row(a, d[loc == a], err[loc == a], None if u is None else u[loc == a], n_bins) for a in locs]
    for name, sel in (("mean_of_locations", rows),
                      (f"mean_of_locations_without_{MISREGISTERED}", [r for r in rows if r["location"] != MISREGISTERED])):
        nan_row = {"auroc_d_cnn_error": float("nan"), "error_rate": float("nan"),
                   "auroc_u_cnn_error": float("nan"), "auroc_d_within_u_bins": float("nan")}
        rows_ok = sel if sel else [nan_row]
        mean_row = {"location": name, "n_locations": len(sel),
                    "auroc_d_cnn_error": float(np.mean([r["auroc_d_cnn_error"] for r in rows_ok])),
                    "error_rate": float(np.mean([r["error_rate"] for r in rows_ok]))}
        if u is not None:
            for k in ("auroc_u_cnn_error", "auroc_d_within_u_bins"):
                mean_row[k] = float(np.mean([r[k] for r in rows_ok]))
        rows.append(mean_row)
    rows.append(_loc_row("pooled", d, err, u, n_bins))
    return rows


# --------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_manifest", default="data/processed/tile_manifest_physical_v3_val.csv")
    ap.add_argument("--cnn_set", choices=[k for k in CNN_SETS if k not in CNN_IMAGE_SETS], default="recipe2",
                    help="pipeline CNN set (D043); its full checkpoint is p_cnn (recipe2 = candidate A)")
    ap.add_argument("--momo_ckpt", default=DEFAULT_MOMO)
    ap.add_argument("--px_per_tile", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_bins", type=int, default=N_BINS)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_tiles_per_location", type=int, default=None, help="smoke: first K tiles per location")
    ap.add_argument("--out_prefix", required=True)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    partial = bool(args.max_tiles_per_location)
    if partial and "smoke" not in args.out_prefix:
        sys.exit("partial runs must write to a prefix containing 'smoke'")
    prefix = _abs(args.out_prefix)
    outs = [Path(f"{prefix}_{s}") for s in ("per_location.csv", "bins.csv", "conf_bins.csv", "meta.json")]
    refuse_existing(outs)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import torch
    cnn_ckpt = CNN_SETS[args.cnn_set][0]
    ident = {"cnn": ckpt_identity(cnn_ckpt), "momo": ckpt_identity(args.momo_ckpt)}   # before any model loads
    cnn, dev = load_cnn(cnn_ckpt, args.device, resolve=_abs)
    momo, _ = load_cnn(args.momo_ckpt, str(dev), resolve=_abs)
    with open(_abs(args.val_manifest)) as f:
        val = list(csv.DictReader(f))
    if any(r["split"] != "val" for r in val):
        sys.exit("val manifest must contain only val tiles")
    todo = select_tiles(val, args.max_tiles_per_location)
    print(f"{len(todo)}/{len(val)} val tiles | device {dev} | cnn {cnn_ckpt} | momo {args.momo_ckpt}", flush=True)
    st = {k: [] for k in ("cnn", "momo", "y", "alias")}
    for k, t_idx in enumerate(todo):
        r = val[t_idx]
        idx, haz, _ = e012_pixels(r["valid_npy"], r["risk_npy"], r["hazard_npy"], t_idx, args.px_per_tile, args.seed)
        img = np.load(r["image_npy"]).astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(img)[None, None].to(dev)
            st["cnn"].append(cnn(x)[0, 0].cpu().numpy().ravel()[idx].astype(np.float64))
            st["momo"].append(momo(x)[0, 0].cpu().numpy().ravel()[idx].astype(np.float64))
        st["y"].append(np.asarray(haz, bool))
        st["alias"].append(np.full(idx.size, r["alias"], dtype=object))
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(todo)} tiles | {(time.time() - t0) / 60:.1f} min", flush=True)
    c = {k: np.concatenate(v) for k, v in st.items()}
    n_sampled = int(c["y"].size)
    if not partial and n_sampled != EXPECTED_N_PX:
        sys.exit(f"pixel count {n_sampled} != E012 {EXPECTED_N_PX}: not the same pixel sample")
    ok = finite_mask(c["cnn"], c["momo"])
    d = disagreement(c["cnn"][ok], c["momo"][ok])
    err = cnn_errors(c["cnn"][ok], c["y"][ok])
    loc = c["alias"][ok].astype(str)
    u = confidence_uncertainty(c["cnn"][ok])
    per_loc = location_rows(d, err, loc, u, args.n_bins)
    bins, conf_bins = [], []
    for a in sorted(set(loc.tolist())):
        bins += [{"location": a, **b} for b in bin_rows(d[loc == a], err[loc == a], args.n_bins)]
        conf_bins += [{"location": a, **b} for b in conf_bin_rows(u[loc == a], d[loc == a], err[loc == a], args.n_bins)]
    bins += [{"location": "pooled", **b} for b in bin_rows(d, err, args.n_bins)]
    conf_bins += [{"location": "pooled", **b} for b in conf_bin_rows(u, d, err, args.n_bins)]
    for i in ident.values():
        recheck_sha(i)
    write_csv_atomic(Path(f"{prefix}_per_location.csv"), per_loc)
    write_csv_atomic(Path(f"{prefix}_bins.csv"), bins)
    write_csv_atomic(Path(f"{prefix}_conf_bins.csv"), conf_bins)
    write_text_atomic(Path(f"{prefix}_meta.json"), json.dumps(
        {"args": vars(args), "cnn_ckpt": cnn_ckpt, "ckpt_identity": ident, "ckpt_sha256_rechecked_at_end": True,
         "n_tiles": len(todo), "n_px_sampled": n_sampled,
         "n_dropped_nonfinite": int((~ok).sum()), "threshold": THRESHOLD, "threshold_note": THRESHOLD_NOTE,
         "u_definition": "u = 1 - |2 p_cnn - 1|", "n_u_bins": args.n_bins, "smoke": partial,
         "device": str(dev), "torch": torch.__version__, "python": platform.python_version(),
         "runtime_s": round(time.time() - t0, 1), "code": "uncommitted working tree",
         "note": "reported, not deciding (D045 Amendment 2); u baseline per Amendment 3 item 3"}, indent=2, default=str))
    print(f"CNN error = (p_cnn >= {THRESHOLD}) != truth; {THRESHOLD_NOTE}")
    for r in per_loc:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
