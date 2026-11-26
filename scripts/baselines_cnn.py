"""
baselines_cnn.py — Pixel-level hazard baselines on val (fix plan 5.4) and
per-location analysis (5.2).

Truth: physical_v3 hazard mask (tiles_physical_v3). Pixels: up to --px_per_tile
valid pixels per val tile (seeded per tile), every val tile.

Methods
  prevalence  each pixel scored with its LOCATION's val hazard share (uses val
              labels — a reference floor, not a deployable model)
  texture_lr  image-only texture/gradient features (src/evaluation/pixel_baselines.py)
              + StandardScaler + logistic regression, fit on TRAIN pixels whose v3
              truth is computed on the fly from the train slope/roughness rasters
  cnn         checkpoints/cnn_epoch_0007.pt (selected on val, E001; cnn_best.pt
              was selected on test and is NOT used), raw H_learned
  coarse DEM  skipped: no CTX/MOLA DEM in data/ (CTX imagery only)

Metrics: AUROC, PR-AUC (prevalence shown), recall at FPR 5 % / 10 %, Brier,
ECE (equal-count); pooled with location-bootstrap 95 % CIs, and per location.
Per-location CNN AUROC / PR-AUC vs location hazard share → figure (5.2; no
sun incidence/azimuth metadata exists in data/).

Run from project root:
    python scripts/baselines_cnn.py --out_prefix results/tables/phase5_val_pixel_baselines
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_nodes_val import ap_from_hist, score_hist
from scripts.evaluate_dem_v2 import auc_from_hist, boot_weights, ci
from src.data.dem_window import read_label_tile
from src.data.hazard_rule import compute_hazard_mask, load_hazard_rule
from src.evaluation.pixel_baselines import TEXTURE_FEATURES, recall_at_fpr, sample_pixels, texture_features
from src.models.risk_model import build_risk_model
from src.uncertainty.uncertainty_eval import ece_equal_count


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_manifest", default="data/processed/tile_manifest_physical_v3_val.csv")
    ap.add_argument("--train_manifest", default="data/processed/tile_manifest.csv")
    ap.add_argument("--cnn_ckpt", default="checkpoints/cnn_epoch_0007.pt")
    ap.add_argument("--px_per_tile", type=int, default=2048)
    ap.add_argument("--n_train_tiles", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--fig", default="results/figures/phase5_val_cnn_per_location.png")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    prefix = _abs(args.out_prefix)
    if Path(f"{prefix}_pooled.csv").exists() and not args.overwrite:
        sys.exit(f"Refusing to overwrite {prefix}_*")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rule = load_hazard_rule("physical_v3")

    # ---------------- texture LR on TRAIN ----------------
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    with open(_abs(args.train_manifest)) as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    rng = np.random.default_rng(args.seed)
    Xtr, ytr = [], []
    for i in rng.choice(len(train), size=min(args.n_train_tiles, len(train)), replace=False):
        r = train[i]
        a, rr, cc = r["alias"], int(r["row"]), int(r["col"])
        valid = read_label_tile(a, "validity", rr, cc).astype(bool)
        haz = compute_hazard_mask(read_label_tile(a, "slope", rr, cc), read_label_tile(a, "roughness", rr, cc),
                                  valid, rule)
        idx = sample_pixels(valid, args.px_per_tile, rng)
        Xtr.append(texture_features(np.load(r["image_npy"])).reshape(-1, len(TEXTURE_FEATURES))[idx])
        ytr.append(haz.ravel()[idx])
    Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr).astype(bool)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    print(f"texture LR fit on {ytr.size} train pixels (prevalence {ytr.mean():.3f}) "
          f"in {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---------------- val pixels ----------------
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = build_risk_model()
    ck = torch.load(str(_abs(args.cnn_ckpt)), map_location="cpu", weights_only=False)
    cnn.load_state_dict(ck["model"])
    cnn = cnn.eval().to(dev)
    with open(_abs(args.val_manifest)) as f:
        val = list(csv.DictReader(f))
    if any(r["split"] != "val" for r in val):
        sys.exit("val manifest must contain only val tiles (fix plan rule 3)")
    st = {k: [] for k in ("y", "cnn", "texture_lr", "alias")}
    for t_idx, r in enumerate(val):
        risk = np.load(r["risk_npy"])
        valid = np.load(r["valid_npy"]).astype(bool) & np.isfinite(risk)
        haz = np.load(r["hazard_npy"]).astype(bool)
        idx = sample_pixels(valid, args.px_per_tile, np.random.default_rng([args.seed, t_idx]))
        img = np.load(r["image_npy"]).astype(np.float32)
        with torch.no_grad():
            h = cnn(torch.from_numpy(img)[None, None].to(dev))[0, 0].cpu().numpy()
        st["y"].append(haz.ravel()[idx])
        st["cnn"].append(h.ravel()[idx].astype(np.float64))
        st["texture_lr"].append(lr.predict_proba(texture_features(img).reshape(-1, len(TEXTURE_FEATURES))[idx])[:, 1])
        st["alias"].append(np.full(idx.size, r["alias"], dtype=object))
        if (t_idx + 1) % 500 == 0:
            print(f"{t_idx + 1}/{len(val)} val tiles | {(time.time() - t0) / 60:.1f} min", flush=True)
    c = {k: np.concatenate(v) for k, v in st.items()}
    y = c["y"].astype(bool)
    locs = sorted(set(c["alias"]))
    loc = np.array([locs.index(a) for a in c["alias"]])
    prev_loc = np.array([y[loc == l].mean() for l in range(len(locs))])
    c["prevalence"] = prev_loc[loc]

    from sklearn.metrics import average_precision_score, roc_auc_score
    W = boot_weights(len(locs), args.n_boot, np.random.default_rng(0))
    methods = ["prevalence", "texture_lr", "cnn"]
    pooled, per_loc = [], []

    def metrics(s, yy):
        both = 0 < yy.sum() < yy.size
        return {"auroc": roc_auc_score(yy, s) if both else float("nan"),
                "prauc": average_precision_score(yy, s) if both else float("nan"),
                "recall_at_fpr05": recall_at_fpr(s, yy, 0.05) if both else float("nan"),
                "recall_at_fpr10": recall_at_fpr(s, yy, 0.10) if both else float("nan"),
                "brier": float(np.mean((s - yy) ** 2)), "ece": ece_equal_count(s, yy, 15)[0],
                "prevalence": float(yy.mean()), "n_px": int(yy.size)}

    for mth in methods:
        s = c[mth]
        m = metrics(s, y)
        nb = 2048
        pos = np.zeros((len(locs), nb)); neg = np.zeros((len(locs), nb))
        for l in range(len(locs)):
            pos[l], neg[l] = score_hist(s[loc == l], y[loc == l], nb)
        for name, boot in (("auroc", auc_from_hist(W @ pos, W @ neg)), ("prauc", ap_from_hist(W @ pos, W @ neg))):
            m[f"{name}_ci_lo"], m[f"{name}_ci_hi"] = ci(boot)
        pooled.append({"method": mth, **m})
        for l, a in enumerate(locs):
            per_loc.append({"method": mth, "alias": a, **metrics(s[loc == l], y[loc == l])})

    def write(path, rs):
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rs)
    write(Path(f"{prefix}_pooled.csv"), pooled)
    write(Path(f"{prefix}_per_location.csv"), per_loc)

    from scipy.stats import spearmanr
    cnn_loc = [r for r in per_loc if r["method"] == "cnn"]
    corr = {k: dict(zip(("rho", "p"), map(float, spearmanr([r["prevalence"] for r in cnn_loc],
                                                          [r[k] for r in cnn_loc])))) for k in ("auroc", "prauc")}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a_, k in zip(ax, ("auroc", "prauc")):
        for mth, mk in (("cnn", "o"), ("texture_lr", "s")):
            rs = [r for r in per_loc if r["method"] == mth]
            a_.scatter([r["prevalence"] for r in rs], [r[k] for r in rs], marker=mk, label=mth)
            for r in rs if mth == "cnn" else []:
                a_.annotate(r["alias"].split("_")[0], (r["prevalence"], r[k]), fontsize=7)
        if k == "prauc":
            xs = np.linspace(0, max(r["prevalence"] for r in per_loc), 10)
            a_.plot(xs, xs, "k--", lw=0.8, label="prevalence floor")
        a_.set(xlabel="location hazard share (val pixels)", ylabel=k.upper())
        a_.legend(fontsize=8)
    fig.tight_layout()
    fp = _abs(args.fig)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fp, dpi=130)
    with open(f"{prefix}_meta.json", "w") as fh:
        json.dump({"args": vars(args), "locations": locs, "n_val_px": int(y.size), "n_train_px": int(ytr.size),
                   "train_prevalence": float(ytr.mean()), "cnn_per_location_vs_prevalence_spearman": corr,
                   "lr_coef": dict(zip(TEXTURE_FEATURES, lr[-1].coef_[0].round(4).tolist())),
                   "runtime_s": round(time.time() - t0, 1), "code": "uncommitted working tree",
                   "notes": ["prevalence baseline uses val labels (reference floor only)",
                             "coarse-DEM baseline skipped: no CTX/MOLA DEM in data/",
                             "no sun incidence/azimuth metadata in data/ (5.2)"]}, fh, indent=2)
    for r in pooled:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("CNN per-location vs prevalence:", corr, f"| {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
