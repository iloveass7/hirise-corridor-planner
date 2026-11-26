"""
r2_cnn_train_val_gap.py — way2_edge_costs.md Revision 1, R2: in-sample shift of the pipeline CNN.

Pre-set rule D018 (logged before this script was run):
  fires if  (a) mean per-location AUROC(train) - mean per-location AUROC(val) > 0.03
        or  (b) pooled ECE(train) < 0.5 * pooled ECE(val)
Pixels: E012 rule per tile (up to 2,048 px from valid_npy & isfinite(v3 risk),
rng default_rng([seed 0, t_idx]), t_idx = row index in that split's FULL manifest),
scripts/cnn_label_mismatch.e012_pixels unchanged. Truth = v3 hazard_npy.
Train = 26 clean locations (D010/D011 excluded). Val check: the pixel count must equal
E012's 7,823,360 and val per-location AUROC must reproduce D014's new-CNN values.
Also reported (not deciding): node-mean CNN probability (graphs_v3cnn x[:, 5]) quantiles
per split, and 15-bin equal-count reliability curves per split.

Outputs (refuses to overwrite): {prefix}_per_location.csv  {prefix}_pooled.csv
  {prefix}_reliability.csv  {prefix}_node_mean_quantiles.csv  {prefix}_decision.json

Run from project root:
    python scripts/r2_cnn_train_val_gap.py --out_prefix results/tables/r2_cnn_train_val_gap
OOF repeat (D020 d): train tiles scored by their fold's CNN, val by --ckpt; node-mean
quantiles then read --train_graph_dir for train:
    python scripts/r2_cnn_train_val_gap.py --oof_folds results/tables/oof_cnn_folds.csv         --oof_ckpt_pattern checkpoints/cnn_v3clean_oof_f{fold}_s42_best.pt         --train_graph_dir data/processed/graphs_v3cnn_oof --out_prefix results/tables/r2_oof_train_val_gap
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

from scripts.cnn_label_mismatch import e012_pixels, load_cnn
from scripts.eval_cnn_compare import metric_bundle
from src.uncertainty.uncertainty_eval import ece_equal_count

EXCLUDE = ("Volcanic_006712", "Canyon Walls_067718", "Canyon Walls_036307")   # D010/D011
MANIFESTS = {"train": "data/processed/tile_manifest_physical_v3_train.csv",
             "val": "data/processed/tile_manifest_physical_v3_val.csv"}
EXPECTED_VAL_PX = 7_823_360
D014_VAL = "results/tables/cnn_retrain_val_per_location.csv"
AUROC_GAP = 0.03          # D018 (a)
ECE_RATIO = 0.5           # D018 (b)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def d018_verdict(mean_auc_train, mean_auc_val, ece_train, ece_val) -> dict:
    a = (mean_auc_train - mean_auc_val) > AUROC_GAP
    b = ece_train < ECE_RATIO * ece_val
    return {"fires": bool(a or b), "a_auroc_gap": float(mean_auc_train - mean_auc_val),
            "a_fires": bool(a), "b_ece_train": float(ece_train), "b_ece_val": float(ece_val),
            "b_ratio": float(ece_train / ece_val) if ece_val > 0 else float("nan"), "b_fires": bool(b),
            "rule": "fires iff mean-loc AUROC(train) - (val) > 0.03 OR pooled ECE(train) < 0.5 * ECE(val) (D018)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/cnn_v3clean_s42_best.pt")
    ap.add_argument("--graph_dir", default="data/processed/graphs_v3cnn")
    ap.add_argument("--train_graph_dir", default=None, help="graph root for train node means (default --graph_dir)")
    ap.add_argument("--oof_folds", default=None, help="CSV alias,fold (scripts/make_oof_folds.py)")
    ap.add_argument("--oof_ckpt_pattern", default=None, help="checkpoint path with {fold}")
    ap.add_argument("--px_per_tile", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke: first N tiles per split")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    partial = args.max_tiles is not None
    if partial and "smoke" not in args.out_prefix:
        sys.exit("partial runs must write to a prefix containing 'smoke'")
    prefix = _abs(args.out_prefix)
    outs = [Path(f"{prefix}_{s}") for s in ("per_location.csv", "pooled.csv", "reliability.csv",
                                            "node_mean_quantiles.csv", "decision.json")]
    if any(p.exists() for p in outs):
        sys.exit(f"Refusing to overwrite {prefix}_*")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import torch
    cnn, dev = load_cnn(_abs(args.ckpt), args.device)
    fold_of, fold_cnn = {}, {}
    if args.oof_folds:
        if not args.oof_ckpt_pattern:
            sys.exit("--oof_folds needs --oof_ckpt_pattern")
        fold_of = {r["alias"]: int(r["fold"]) for r in csv.DictReader(open(_abs(args.oof_folds)))}
        for f in sorted(set(fold_of.values())):
            fold_cnn[f], _ = load_cnn(_abs(args.oof_ckpt_pattern.format(fold=f)), args.device)

    per_loc_rows, pooled_rows, rel_rows, q_rows = [], [], [], []
    res = {}
    for split, man in MANIFESTS.items():
        rows = list(csv.DictReader(open(_abs(man))))
        if any(r["split"] != split for r in rows):
            sys.exit(f"{man} mixes splits")
        todo = [i for i, r in enumerate(rows) if r["alias"] not in EXCLUDE]
        todo = todo[: args.max_tiles] if partial else todo
        s_l, y_l, a_l = [], [], []
        for k, t_idx in enumerate(todo):
            r = rows[t_idx]
            idx, haz, _ = e012_pixels(r["valid_npy"], r["risk_npy"], r["hazard_npy"],
                                      t_idx, args.px_per_tile, args.seed)
            img = np.load(r["image_npy"]).astype(np.float32)
            net = fold_cnn[fold_of[r["alias"]]] if (fold_of and split == "train") else cnn
            with torch.no_grad():
                p = net(torch.from_numpy(img)[None, None].to(dev))[0, 0].cpu().numpy()
            s_l.append(p.ravel()[idx].astype(np.float64))
            y_l.append(haz)
            a_l.append(np.full(idx.size, r["alias"], dtype=object))
            if (k + 1) % 1000 == 0:
                print(f"{split} {k + 1}/{len(todo)} tiles | {(time.time() - t0) / 60:.1f} min", flush=True)
        s, y, al = np.concatenate(s_l), np.concatenate(y_l).astype(bool), np.concatenate(a_l)
        locs = sorted(set(al))
        print(f"{split}: {len(todo)} tiles, {len(locs)} locations, {y.size} px", flush=True)
        if split == "val" and not partial and y.size != EXPECTED_VAL_PX:
            sys.exit(f"val pixel count {y.size} != E012 {EXPECTED_VAL_PX}")

        pl = {}
        for a in locs:
            m = al == a
            pl[a] = metric_bundle(s[m], y[m])
            per_loc_rows.append({"split": split, "alias": a, **pl[a]})
        aucs = np.array([pl[a]["auroc"] for a in locs])
        if not np.all(np.isfinite(aucs)):
            sys.exit(f"{split}: per-location AUROC undefined at {[a for a in locs if not np.isfinite(pl[a]['auroc'])]}")
        pooled = metric_bundle(s, y)
        ece, rel = ece_equal_count(s, y, 15)
        pooled.update({"mean_location_auroc": float(aucs.mean()),
                       "mean_location_prauc": float(np.mean([pl[a]["prauc"] for a in locs])),
                       "mean_location_ece15": float(np.mean([pl[a]["ece15"] for a in locs])),
                       "n_locations": len(locs), "n_tiles": len(todo)})
        pooled_rows.append({"split": split, **pooled})
        for b in range(len(rel["count"])):
            rel_rows.append({"split": split, "bin": b, "confidence": float(rel["confidence"][b]),
                             "frequency": float(rel["frequency"][b]), "count": int(rel["count"][b])})
        res[split] = {"pooled": pooled, "per_location": pl}

        if split == "val" and not partial and _abs(D014_VAL).exists():
            ref = {r["alias"]: float(r["auroc"]) for r in csv.DictReader(open(_abs(D014_VAL)))
                   if r["model"] == "new"}
            diff = max(abs(pl[a]["auroc"] - ref[a]) for a in locs)
            res["val_reproduces_d014_max_abs_diff"] = diff
            if diff > 1e-4:
                sys.exit(f"val does not reproduce D014 new-CNN per-location AUROC (max |Δ| {diff})")

        # node-mean CNN probability on the graphs actually used downstream (reported only)
        gdir = _abs(args.train_graph_dir if (split == "train" and args.train_graph_dir) else args.graph_dir) / split
        files = sorted(gdir.glob("*.pt"))
        files = files[: args.max_tiles] if partial else files
        h = np.concatenate([torch.load(str(f), weights_only=False).x[:, 5].numpy() for f in files])
        qs = [0.05, 0.25, 0.5, 0.75, 0.95]
        q_rows.append({"split": split, "n_graphs": len(files), "n_nodes": int(h.size),
                       "mean": float(h.mean()), **{f"q{int(q * 100):02d}": float(np.quantile(h, q)) for q in qs},
                       "frac_gt_0.5": float((h > 0.5).mean())})

    for path, rows in zip(outs[:4], (per_loc_rows, pooled_rows, rel_rows, q_rows)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    tr, va = res["train"]["pooled"], res["val"]["pooled"]
    verdict = d018_verdict(tr["mean_location_auroc"], va["mean_location_auroc"], tr["ece15"], va["ece15"])
    verdict.update({"partial": partial, "ckpt": args.ckpt, "oof_folds": args.oof_folds,
                    "oof_ckpt_pattern": args.oof_ckpt_pattern, "minutes": (time.time() - t0) / 60,
                    "val_reproduces_d014_max_abs_diff": res.get("val_reproduces_d014_max_abs_diff"),
                    "train": {k: tr[k] for k in ("mean_location_auroc", "mean_location_prauc", "auroc", "prauc", "ece15", "brier", "prevalence", "n_px", "n_locations")},
                    "val": {k: va[k] for k in ("mean_location_auroc", "mean_location_prauc", "auroc", "prauc", "ece15", "brier", "prevalence", "n_px", "n_locations")}})
    with open(outs[4], "w") as fh:
        json.dump(verdict, fh, indent=2)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
