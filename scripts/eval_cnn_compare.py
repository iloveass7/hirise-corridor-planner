"""
eval_cnn_compare.py — old vs retrained CNN on the E012/E016 val pixels; applies D013.

Phase 2b of docs/cnn_retrain.md (val only). Both CNNs are scored on the SAME pixels:
per val tile (manifest order t_idx) up to 2048 pixels from valid_npy & isfinite(v3 risk),
rng = default_rng([seed 0, t_idx]) — scripts/cnn_label_mismatch.e012_pixels, unchanged.
Truth = v3 hazard mask (hazard_npy, slope >= 20° or roughness >= 2 m).

Deciding (D013, pre-registered): mean over the 7 val locations of the per-location
AUROC. accept_new_cnn iff mean_new - mean_old >= 0.002; otherwise keep_old_cnn.
--tie_margin 0 (D043 / D045): accept iff strictly higher; the margin used goes into
_decision.json.
Reported, not deciding: pooled AUROC [location-bootstrap CI], pooled / per-location
PR-AUC with prevalence, recall at 5 % / 10 % FPR, Brier, ECE (15 equal-count bins),
all with and without Canyon Walls_059382 (K016); Polar_057851 separately; Wilcoxon over
the 7 per-location deltas (p floor 0.0156, K019); per-location comparison with the E016
Step 2 head refit (seed-mean stopped heads, same pixels).
Checks: the old CNN must reproduce the E016 Step 1 per-location v3 AUROC (|Δ| <= 1e-4).
--old_ckpt / --new_ckpt may be ensemble specs ("ens:<a.pt>+<b.pt>", "ensmax:...", "enslogit:...",
src/models/load_segmenter.py); member paths are resolved from the project root one by one.
--old_expected PATH [--old_expected_model NAME] replaces that reference, e.g. with E019 from
the D014 table: --old_expected results/tables/cnn_retrain_val_per_location.csv
--old_expected_model new (rows of that table with model == NAME).
Paired ensemble comparison (D045 Amendment 3): --old_ckpt "enslogit:A+B" --new_ckpt "enslogit:A+M"
--old_expected <A+B run's _per_location.csv> --old_expected_model new checks the OLD ensemble against the
"new" rows of the A+B run (same pixels, same fusion), then compares A+M with A+B.

Outputs (new files only; refuses to overwrite):
  {prefix}_pooled.csv  {prefix}_per_location.csv  {prefix}_diff.csv
  {prefix}_decision.json  {prefix}_meta.json
  <panel_dir>/<tile>.png  (image | v3 label | old | new); default results/diagnostics/cnn_retrain_panels,
  which refuses to be reused: pass a new --panel_dir for every further run

Run from project root:
    python scripts/eval_cnn_compare.py --out_prefix results/tables/cnn_retrain_val
Smoke (3 tiles per location, 100 resamples):
    python scripts/eval_cnn_compare.py --smoke --out_prefix results/tables/smoke/cnn_retrain_val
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

from scripts.cnn_label_mismatch import (
    boot_curves, e012_pixels, select_tiles, write_csv, load_cnn,
)
from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p
from src.evaluation.pixel_baselines import recall_at_fpr
from src.uncertainty.uncertainty_eval import ece_equal_count

MODELS = ("old", "new")
TIE_MARGIN = 0.002
OLD_CKPT = "checkpoints/cnn_epoch_0007.pt"
NEW_CKPT = "checkpoints/cnn_v3clean_s42_best.pt"
MISREGISTERED = "Canyon Walls_059382"   # K016
POLAR = "Polar_057851"
EXPECTED_N_PX = 7_823_360              # E012 / E016
STEP1_PER_LOCATION = "results/tables/cnn_label_mismatch_val_per_location.csv"
STEP2_PER_LOCATION = "results/tables/cnn_label_mismatch_val_step2_per_location.csv"
PANEL_TILES = ("Valleys_042016_r00768_c02560", "Gullies_012459_r07424_c02560",
               "Gullies_012459_r05376_c01536", "Craters_017719_r08192_c02816",
               "Craters_017719_r06400_c03584")
PANEL_DIR = "results/diagnostics/cnn_retrain_panels"
EPS = 1e-12


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ckpt_meta(spec: str) -> dict:
    """One checkpoint -> its epoch / monitor / best_metric / run_meta; an ensemble spec ->
    {"kind": "ens_mean" | "ens_max" | "ens_logit", "members": [ckpt_meta(m) for m in members]}."""
    import torch
    from src.models.load_segmenter import parse_ensemble_spec
    ens = parse_ensemble_spec(spec)
    if ens is not None:
        kind, _, members = ens
        return {"kind": kind, "members": [ckpt_meta(m) for m in members]}
    ck = torch.load(str(_abs(spec)), map_location="cpu", weights_only=True)
    return {k: ck.get(k) for k in ("epoch", "monitor", "best_metric", "run_meta")}


# --------------------------------------------------------------------------- helpers
def verdict(mean_new: float, mean_old: float, tie_margin: float = TIE_MARGIN) -> str:
    """accept_new_cnn / keep_old_cnn. tie_margin > 0: accept iff gain >= margin (D013);
    tie_margin == 0: accept iff strictly higher (D043 / D045). NaN → keep."""
    delta = mean_new - mean_old
    if not np.isfinite(delta):
        return "keep_old_cnn"
    accept = delta > 0 if tie_margin == 0 else delta >= tie_margin - EPS
    return "accept_new_cnn" if accept else "keep_old_cnn"


def d013_verdict(mean_old: float, mean_new: float, tie: float = TIE_MARGIN) -> dict:
    """D013: accept only if the mean per-location AUROC gain is >= tie (NaN → keep).
    tie = 0 (D043 / D045): accept only if strictly higher."""
    delta = mean_new - mean_old
    rule = ("accept iff mean_new - mean_old > 0, i.e. strictly higher (D043 / D045)" if tie == 0
            else f"accept iff mean_new - mean_old >= {tie:g} (D013 a/b)")
    return {"verdict": verdict(mean_new, mean_old, tie),
            "mean_location_auroc_old": float(mean_old), "mean_location_auroc_new": float(mean_new),
            "delta_mean_location_auroc": float(delta), "tie_margin": tie, "rule": rule}


def metric_bundle(scores, labels) -> dict:
    s = np.asarray(scores, np.float64)
    y = np.asarray(labels, bool)
    from sklearn.metrics import average_precision_score, roc_auc_score
    both = 0 < y.sum() < y.size
    nan = float("nan")
    return {
        "auroc": float(roc_auc_score(y, s)) if both else nan,
        "prauc": float(average_precision_score(y, s)) if both else nan,
        "prevalence": float(y.mean()) if y.size else nan,
        "n_px": int(y.size), "n_pos": int(y.sum()),
        "recall_fpr05": recall_at_fpr(s, y, 0.05) if both else nan,
        "recall_fpr10": recall_at_fpr(s, y, 0.10) if both else nan,
        "brier": float(np.mean((s - y) ** 2)) if y.size else nan,
        "ece15": ece_equal_count(s, y, 15)[0] if y.size >= 15 else nan,
    }


def old_reproduction(old_auroc: dict, expected: dict) -> dict:
    """|AUROC of the old model - expected| per location present in both (the old_expected self-check)."""
    return {a: abs(old_auroc[a] - expected[a]) for a in old_auroc if a in expected}


def mean_location_auroc(per_loc: dict, exclude=()) -> float:
    vals = {a: m["auroc"] for a, m in per_loc.items() if a not in set(exclude)}
    bad = [a for a, v in vals.items() if not np.isfinite(v)]
    if bad:
        raise ValueError(f"per-location AUROC undefined at {bad}; D013 mean cannot be computed")
    return float(np.mean(list(vals.values())))


def mean_diff_ci(d_loc: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile CI of the mean per-location delta, resampling locations (informative only)."""
    d_loc = np.asarray(d_loc, np.float64)
    idx = rng.integers(0, d_loc.size, size=(n_boot, d_loc.size))
    return ci(d_loc[idx].mean(1))


def parse_tile_id(tid: str) -> tuple[str, int, int]:
    alias, r, c = tid.rsplit("_", 2)
    return alias, int(r[1:]), int(c[1:])


def find_tiles(rows: list[dict], ids) -> list[int]:
    key = {(r["alias"], int(r["row"]), int(r["col"])): i for i, r in enumerate(rows)}
    out = []
    for tid in ids:
        k = parse_tile_id(tid)
        if k not in key:
            raise KeyError(f"tile {tid} not in the val manifest")
        out.append(key[k])
    return out


def load_head_refit(path) -> dict:
    """E016 Step 2: per-location AUROC of the seed-mean stopped head refit (same E012 pixels)."""
    with open(path, newline="") as f:
        return {r["alias"]: float(r["auroc"]) for r in csv.DictReader(f)
                if r["head"] == "seed_mean" and r["fit"] == "stopped"}


def load_step1_v3(path) -> dict:
    with open(path, newline="") as f:
        return {r["alias"]: float(r["auroc"]) for r in csv.DictReader(f) if r["truth"] == "v3"}


def load_old_expected(path, model: str | None = None) -> dict:
    """Per-location AUROC the old CNN must reproduce. model None: the E016 Step 1 table (v3 truth);
    otherwise the rows of a D014-style table (alias, model, auroc, ...) whose model == `model`."""
    if model is None:
        return load_step1_v3(path)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if "model" not in (reader.fieldnames or []):
            raise ValueError(f"{path} has no 'model' column (columns: {reader.fieldnames}); "
                             f"--old_expected_model {model!r} needs a D014-style table")
        out = {r["alias"]: float(r["auroc"]) for r in reader if r["model"] == model}
    if not out:
        raise ValueError(f"no rows with model == {model!r} in {path}")
    return out


def panel_title(role: str, ckpt) -> str:
    """'Old CNN (<ckpt file stem>)' / 'New CNN (<ckpt file stem>)'."""
    if role not in MODELS:
        raise ValueError(f"role must be one of {MODELS}, got {role!r}")
    from src.models.load_segmenter import parse_ensemble_spec
    ens = parse_ensemble_spec(ckpt)
    if ens is not None:
        return f"{role.capitalize()} CNN ({ens[0]}: {' + '.join(Path(m).stem for m in ens[2])})"
    return f"{role.capitalize()} CNN ({Path(ckpt).stem})"


def save_panels(rows, cnns, dev, out_dir: Path, ckpts: dict | None = None, new_lookup: dict | None = None) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    ckpts = ckpts or {"old": OLD_CKPT, "new": NEW_CKPT}
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for tid, t_idx in zip(PANEL_TILES, find_tiles(rows, PANEL_TILES)):
        r = rows[t_idx]
        out = out_dir / f"{tid}.png"
        if out.exists():
            raise FileExistsError(f"refusing to overwrite {out}")
        img = np.load(r["image_npy"]).astype(np.float32)
        valid = np.load(r["valid_npy"]).astype(bool)
        haz = np.load(r["hazard_npy"]).astype(float)
        haz[~valid] = np.nan
        with torch.no_grad():
            x = torch.from_numpy(img)[None, None].to(dev)
            preds = {m: cnns[m](x)[0, 0].cpu().numpy() for m in MODELS if not (m == "new" and new_lookup)}
            if new_lookup:
                x_new = torch.from_numpy(_new_image(new_lookup, r))[None, None].to(dev)
                preds["new"] = cnns["new"](x_new)[0, 0].cpu().numpy()
        fig, ax = plt.subplots(1, 4, figsize=(18, 4.8))
        panels = [(img, "Image", "gray", None), (haz, "v3 label (grey = NoData)", "RdYlGn_r", (0, 1)),
                  (preds["old"], panel_title("old", ckpts["old"]), "RdYlGn_r", (0, 1)),
                  (preds["new"], panel_title("new", ckpts["new"]), "RdYlGn_r", (0, 1))]
        for a, (data, title, cmap, lim) in zip(ax, panels):
            cm = plt.get_cmap(cmap).copy()
            cm.set_bad("0.6")
            im = a.imshow(data, cmap=cm, **({"vmin": lim[0], "vmax": lim[1]} if lim else {}))
            a.set_title(title, fontsize=10)
            a.axis("off")
            if lim:
                plt.colorbar(im, ax=a, fraction=0.046, pad=0.04)
        fig.suptitle(tid, fontsize=11)
        plt.tight_layout()
        plt.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        written.append(str(out))
    return written


def _new_image(lookup: dict, r: dict) -> np.ndarray:
    """Input image of the new model for manifest row r, from --new_image_manifest (native tiles)."""
    from src.data.native_tiles import load_image_npy
    key = (r["alias"], int(r["row"]), int(r["col"]))
    if key not in lookup:
        sys.exit(f"tile {key} is not in --new_image_manifest")
    return load_image_npy(lookup[key])


# --------------------------------------------------------------------------- main
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_manifest", default="data/processed/tile_manifest_physical_v3_val.csv")
    ap.add_argument("--old_ckpt", default=OLD_CKPT)
    ap.add_argument("--new_ckpt", default=NEW_CKPT)
    ap.add_argument("--px_per_tile", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_tiles_per_location", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="3 tiles per location, 100 resamples")
    ap.add_argument("--panel_dir", default=PANEL_DIR,
                    help="new directory for every run: the default already holds the E019 panels")
    ap.add_argument("--no_panels", action="store_true")
    ap.add_argument("--old_expected", default=STEP1_PER_LOCATION,
                    help="per-location AUROC table the old CNN must reproduce (|Δ| <= 1e-4)")
    ap.add_argument("--old_expected_model", default=None,
                    help="model name to select from --old_expected (D014 table: old / new); "
                         "default: E016 Step 1 format (truth == v3)")
    ap.add_argument("--tie_margin", type=float, default=TIE_MARGIN,
                    help="accept iff gain >= margin (D013: 0.002); 0 = accept iff strictly higher")
    ap.add_argument("--new_image_manifest", default=None,
                    help="manifest whose image_npy feeds the NEW model (cnn native: 1024^2 tiles); the old model, "
                         "the pixels and the labels stay from --val_manifest. Default: same images for both")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args(argv)
    if not (np.isfinite(args.tie_margin) and args.tie_margin >= 0):
        ap.error(f"--tie_margin must be finite and >= 0, got {args.tie_margin}")
    return args


def main():
    args = parse_args()
    if args.smoke:
        args.max_tiles_per_location = args.max_tiles_per_location or 3
        args.n_boot = min(args.n_boot, 100)
    partial = bool(args.max_tiles_per_location)
    if partial and "smoke" not in args.out_prefix:
        sys.exit("partial runs must write to a prefix containing 'smoke'")
    prefix = _abs(args.out_prefix)
    if any(Path(f"{prefix}_{s}").exists() for s in ("pooled.csv", "per_location.csv", "diff.csv",
                                                     "decision.json", "meta.json")):
        sys.exit(f"Refusing to overwrite {prefix}_*")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import torch
    cnns, dev = {}, None
    for m, p in (("old", args.old_ckpt), ("new", args.new_ckpt)):
        cnns[m], dev = load_cnn(p, args.device, resolve=_abs)     # _abs per member, also for specs
    old_info = ckpt_meta(args.old_ckpt)       # also for an ensemble spec (members resolved inside)
    new_info = ckpt_meta(args.new_ckpt)

    with open(_abs(args.val_manifest)) as f:
        val = list(csv.DictReader(f))
    if any(r["split"] != "val" for r in val):
        sys.exit("val manifest must contain only val tiles")
    new_lookup = None
    if args.new_image_manifest:
        from src.data.native_tiles import image_lookup
        new_lookup = image_lookup(_abs(args.new_image_manifest))
    todo = select_tiles(val, args.max_tiles_per_location)
    print(f"{len(todo)}/{len(val)} val tiles | device {dev} | new ckpt epoch {new_info.get('epoch')}"
          f"{' | ' + new_info['kind'] if 'kind' in new_info else ''}", flush=True)

    st = {k: [] for k in ("old", "new", "y", "tile", "alias")}
    for k, t_idx in enumerate(todo):
        r = val[t_idx]
        idx, haz, _ = e012_pixels(r["valid_npy"], r["risk_npy"], r["hazard_npy"],
                                  t_idx, args.px_per_tile, args.seed)
        img = np.load(r["image_npy"]).astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(img)[None, None].to(dev)
            x_in = {"old": x, "new": x}
            if new_lookup is not None:
                x_in["new"] = torch.from_numpy(_new_image(new_lookup, r))[None, None].to(dev)
            for m in MODELS:
                st[m].append(cnns[m](x_in[m])[0, 0].cpu().numpy().ravel()[idx].astype(np.float64))
        st["y"].append(haz)
        st["tile"].append(np.full(idx.size, t_idx))
        st["alias"].append(np.full(idx.size, r["alias"], dtype=object))
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(todo)} tiles | {(time.time() - t0) / 60:.1f} min", flush=True)
    c = {k: np.concatenate(v) for k, v in st.items()}
    y = c["y"].astype(bool)
    locs = sorted(set(c["alias"]))
    loc = np.array([locs.index(a) for a in c["alias"]])
    print(f"{y.size} px | {(time.time() - t0) / 60:.1f} min", flush=True)
    if not partial and y.size != EXPECTED_N_PX:
        sys.exit(f"pixel count {y.size} != E012/E016 {EXPECTED_N_PX}: not the same pixel sample")

    # ---------------- per location ----------------
    per_loc = {m: {a: metric_bundle(c[m][loc == l], y[loc == l]) for l, a in enumerate(locs)} for m in MODELS}
    if _abs(args.old_expected).exists():
        expected = load_old_expected(_abs(args.old_expected), args.old_expected_model)
    elif args.old_expected == STEP1_PER_LOCATION and args.old_expected_model is None:
        expected = {}
    else:
        sys.exit(f"--old_expected {args.old_expected} not found")
    repro = old_reproduction({a: per_loc["old"][a]["auroc"] for a in locs}, expected)
    if not partial and (not repro or max(repro.values()) > 1e-4):
        sys.exit(f"old CNN does not reproduce {args.old_expected} (model {args.old_expected_model}) "
                 f"per-location AUROC: {repro}")
    refit = load_head_refit(_abs(STEP2_PER_LOCATION)) if _abs(STEP2_PER_LOCATION).exists() else {}

    rows_loc = []
    for a in locs:
        for m in MODELS:
            rows_loc.append({"alias": a, "model": m, **per_loc[m][a]})
        if a in refit:
            rows_loc.append({"alias": a, "model": "e016_head_refit_seed_mean", "auroc": refit[a],
                             "note": "AUROC only, from " + STEP2_PER_LOCATION})

    # ---------------- pooled (all, and without Canyon Walls) ----------------
    rows_pooled = []
    pooled = {}
    W = boot_weights(len(locs), args.n_boot, np.random.default_rng(args.boot_seed))
    scopes = {"all_locations": np.ones(y.size, bool), f"without_{MISREGISTERED}": c["alias"] != MISREGISTERED}
    for scope, sel in scopes.items():
        keep_l = [l for l, a in enumerate(locs) if sel[loc == l].any()]
        remap = {l: i for i, l in enumerate(keep_l)}
        g = np.array([remap[l] for l in loc[sel]])
        Ws = boot_weights(len(keep_l), args.n_boot, np.random.default_rng(args.boot_seed)) \
            if scope != "all_locations" else W
        bc = {m: boot_curves(c[m][sel], {"v3": y[sel]}, g, len(keep_l), Ws)["v3"] for m in MODELS}
        pooled[scope] = {}
        for m in MODELS:
            mb = metric_bundle(c[m][sel], y[sel])
            for k in ("auroc", "prauc"):
                mb[f"{k}_ci_lo"], mb[f"{k}_ci_hi"] = ci(bc[m][k])
            excl = [MISREGISTERED] if scope != "all_locations" else []
            mb["mean_location_auroc"] = mean_location_auroc(per_loc[m], exclude=excl)
            mb["n_locations"] = len(keep_l)
            pooled[scope][m] = mb
            rows_pooled.append({"scope": scope, "model": m, **mb,
                                "ci_method": f"location bootstrap n={args.n_boot}"})
        pooled[scope]["boot"] = bc

    # ---------------- differences (new - old) ----------------
    rows_diff = []
    rng_ci = np.random.default_rng([args.boot_seed, 99])
    summary = {}
    for scope in scopes:
        excl = [MISREGISTERED] if scope != "all_locations" else []
        ls = [a for a in locs if a not in excl]
        d_auc = np.array([per_loc["new"][a]["auroc"] - per_loc["old"][a]["auroc"] for a in ls])
        d_pr = np.array([per_loc["new"][a]["prauc"] - per_loc["old"][a]["prauc"] for a in ls])
        po, pn = pooled[scope]["old"], pooled[scope]["new"]
        row = {"scope": f"pooled_{scope}",
               "d_mean_location_auroc": pn["mean_location_auroc"] - po["mean_location_auroc"],
               "d_mean_location_auroc_ci_lo": None, "d_mean_location_auroc_ci_hi": None}
        row["d_mean_location_auroc_ci_lo"], row["d_mean_location_auroc_ci_hi"] = mean_diff_ci(d_auc, args.n_boot, rng_ci)
        for k in ("auroc", "prauc", "recall_fpr05", "recall_fpr10", "brier", "ece15"):
            row[f"d_{k}"] = pn[k] - po[k]
        for k in ("auroc", "prauc"):
            row[f"d_{k}_ci_lo"], row[f"d_{k}_ci_hi"] = ci(pooled[scope]["boot"]["new"][k] - pooled[scope]["boot"]["old"][k])
        row.update(wilcoxon_p_location_auroc=wilcoxon_p(d_auc), n_locations=len(ls),
                   n_locations_auroc_higher=int((d_auc > 0).sum()),
                   wilcoxon_p_location_prauc=wilcoxon_p(d_pr),
                   n_locations_prauc_higher=int((d_pr > 0).sum()),
                   ci_method=f"pooled: location bootstrap n={args.n_boot} (paired); "
                             f"mean-location: bootstrap over locations n={args.n_boot}")
        rows_diff.append(row)
        summary[scope] = row
    for a in locs:
        rows_diff.append({"scope": a,
                          "d_auroc": per_loc["new"][a]["auroc"] - per_loc["old"][a]["auroc"],
                          "d_prauc": per_loc["new"][a]["prauc"] - per_loc["old"][a]["prauc"],
                          "prevalence": per_loc["new"][a]["prevalence"],
                          "auroc_new_minus_head_refit": (per_loc["new"][a]["auroc"] - refit[a]) if a in refit else None,
                          "auroc_head_refit_minus_old": (refit[a] - per_loc["old"][a]["auroc"]) if a in refit else None})

    write_csv(Path(f"{prefix}_pooled.csv"), rows_pooled)
    write_csv(Path(f"{prefix}_per_location.csv"), rows_loc)
    write_csv(Path(f"{prefix}_diff.csv"), rows_diff)

    # ---------------- D013 decision ----------------
    dec = d013_verdict(pooled["all_locations"]["old"]["mean_location_auroc"],
                       pooled["all_locations"]["new"]["mean_location_auroc"], tie=args.tie_margin)
    decision = {**dec, "decision_id": "D014 (to be written from this file)",
                "new_ckpt": args.new_ckpt, "new_ckpt_epoch": new_info.get("epoch"), "old_ckpt": args.old_ckpt,
                "secondary_not_deciding": {
                    "without_canyon_walls_d_mean_location_auroc":
                        summary[f"without_{MISREGISTERED}"]["d_mean_location_auroc"],
                    "pooled_d_auroc": summary["all_locations"]["d_auroc"],
                    "pooled_d_prauc": summary["all_locations"]["d_prauc"],
                    "wilcoxon_p_location_auroc": summary["all_locations"]["wilcoxon_p_location_auroc"],
                    "n_locations_auroc_higher": summary["all_locations"]["n_locations_auroc_higher"],
                    "polar": {m: {k: per_loc[m].get(POLAR, {}).get(k) for k in ("auroc", "prauc", "prevalence")}
                              for m in MODELS},
                    "new_beats_head_refit_at": sorted(a for a in locs if a in refit and per_loc["new"][a]["auroc"] > refit[a]),
                },
                "selection_caveat": "both CNNs selected their epoch on val PR-AUC and are compared on val (D013 f)",
                "smoke": partial, "note": "smoke run — verdict NOT valid" if partial else ""}
    with open(f"{prefix}_decision.json", "w") as fh:
        json.dump(decision, fh, indent=2)

    panels = [] if (args.no_panels or partial) else save_panels(val, cnns, dev, _abs(args.panel_dir),
                                                                  {"old": args.old_ckpt, "new": args.new_ckpt}, new_lookup)
    with open(f"{prefix}_meta.json", "w") as fh:
        json.dump({"args": vars(args), "locations": locs, "n_tiles": len(todo), "n_px": int(y.size),
                   "old_expected": {"path": args.old_expected, "model": args.old_expected_model},
                   "old_ckpt_reproduces_e016_step1": {"max_abs_diff_auroc": max(repro.values()) if repro else None,
                                                     "per_location": repro},
                   "old_ckpt": old_info, "new_ckpt": new_info, "panels": panels, "device": str(dev), "torch": torch.__version__,
                   "python": platform.python_version(), "runtime_s": round(time.time() - t0, 1),
                   "code": "uncommitted working tree",
                   "notes": ["deciding metric: unweighted mean of 7 per-location AUROCs (D013)",
                             "pooled metrics mix between-location prevalence (K018)",
                             "Wilcoxon over 7 locations: p floor 0.0156 (K019)"]},
                  fh, indent=2, default=str)

    for r in rows_pooled:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "ci_method"})
    for r in rows_diff:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "ci_method"})
    print("DECISION:", json.dumps(decision, indent=1, default=str))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
