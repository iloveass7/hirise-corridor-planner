"""
bennu_threshold_metrics.py — D030: precision / sensitivity / accuracy / mIoU of the pipeline CNN on val
at a fixed threshold, in the convention of Driver, Tomita, Ho, Tsiotras (AAS 23-294, arXiv 2301.13254,
Sec. 4.1, Table 1), for the side-by-side row in docs/published_comparison.md.

Pre-set (D030, logged before this script was run):
  hazard iff p >= 0.5 (no tuning); SAFE is the positive class (Bennu convention);
  precision = TS/(TS+FS), sensitivity = TS/(TS+FU), accuracy = (TS+TU)/valid,
  mIoU = 1/2 [TS/(valid-TU) + TU/(valid-TS)]; also hazard-class precision/recall.
Pixels: every valid pixel of every val tile, valid = valid_npy & isfinite(v3 risk) (E012 mask),
truth = v3 hazard_npy. Tiles overlap, so pixels repeat across tiles (same as earlier pixel metrics).
Check: on the E012 2,048-px sample, per-location AUROC must reproduce D014 (max |d| <= 1e-4).

Outputs (refuses to overwrite): {prefix}_per_location.csv  {prefix}_summary.csv  {prefix}_meta.json

Run from project root:
    python scripts/bennu_threshold_metrics.py --out_prefix results/tables/bennu_threshold_val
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

THRESHOLD = 0.5                       # D030
MISREGISTERED = "Canyon Walls_059382"  # K016
VAL_MANIFEST = "data/processed/tile_manifest_physical_v3_val.csv"
D014_VAL = "results/tables/cnn_retrain_val_per_location.csv"
KEYS = ("ts", "fs", "tu", "fu")


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def confusion(p, haz, threshold: float = THRESHOLD) -> dict:
    """Counts with SAFE as positive: ts = safe predicted safe, fs = hazard predicted safe,
    tu = hazard predicted hazard, fu = safe predicted hazard. Hazard predicted iff p >= threshold."""
    pred_haz = np.asarray(p) >= threshold
    haz = np.asarray(haz, bool)
    return {"ts": int(np.sum(~pred_haz & ~haz)), "fs": int(np.sum(~pred_haz & haz)),
            "tu": int(np.sum(pred_haz & haz)), "fu": int(np.sum(pred_haz & ~haz))}


def _div(a, b) -> float:
    return float(a / b) if b > 0 else float("nan")


def metrics_from_confusion(c: dict) -> dict:
    ts, fs, tu, fu = (c[k] for k in KEYS)
    n = ts + fs + tu + fu
    return {"precision_safe": _div(ts, ts + fs), "sensitivity_safe": _div(ts, ts + fu),
            "accuracy": _div(ts + tu, n),
            "miou": 0.5 * (_div(ts, n - tu) + _div(tu, n - ts)),
            "precision_hazard": _div(tu, tu + fu), "recall_hazard": _div(tu, tu + fs),
            "pred_hazard_share": _div(tu + fu, n), "prevalence": _div(tu + fs, n), "n_px": int(n)}


def _add(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) + b[k] for k in KEYS}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/cnn_v3clean_s42_best.pt")
    ap.add_argument("--manifest", default=VAL_MANIFEST)
    ap.add_argument("--px_per_tile", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke: first N tiles")
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--final_test", action="store_true",
                    help="allow test rows in --manifest (the single final run); default refuses non-val")
    ap.add_argument("--reference_csv", default=D014_VAL,
                    help="per-location AUROC table the E012-sample check runs against (default: the D014 table)")
    ap.add_argument("--reference_model", default="new",
                    help="rows of --reference_csv with model == NAME (default: new)")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    partial = args.max_tiles is not None
    if partial and "smoke" not in args.out_prefix:
        sys.exit("partial runs must write to a prefix containing 'smoke'")
    prefix = _abs(args.out_prefix)
    outs = [Path(f"{prefix}_{s}") for s in ("per_location.csv", "summary.csv", "meta.json")]
    if any(p.exists() for p in outs):
        sys.exit(f"Refusing to overwrite {prefix}_*")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import torch
    from scripts.cnn_label_mismatch import e012_pixels, load_cnn
    from scripts.eval_cnn_compare import metric_bundle
    from src.data.native_tiles import load_image_npy

    rows = list(csv.DictReader(open(_abs(args.manifest))))
    allowed = {"val", "test"} if args.final_test else {"val"}
    if any(r["split"] not in allowed for r in rows):
        sys.exit(f"{args.manifest} is not val-only" + ("" if args.final_test else " (test rows need --final_test)"))
    all_val = all(r["split"] == "val" for r in rows)
    cnn, dev = load_cnn(_abs(args.ckpt), args.device)
    todo = list(range(len(rows)))[: args.max_tiles] if partial else list(range(len(rows)))

    conf, n_tiles = {}, {}
    s_l, y_l, a_l = [], [], []
    for k, t_idx in enumerate(todo):
        r = rows[t_idx]
        idx, haz_s, valid = e012_pixels(r["valid_npy"], r["risk_npy"], r["hazard_npy"],
                                        t_idx, args.px_per_tile, args.seed)
        haz = np.load(r["hazard_npy"]).astype(bool)
        img = load_image_npy(r["image_npy"])
        with torch.no_grad():
            p = cnn(torch.from_numpy(img)[None, None].to(dev))[0, 0].cpu().numpy()
        a = r["alias"]
        conf[a] = _add(conf.get(a, {}), confusion(p[valid], haz[valid]))
        n_tiles[a] = n_tiles.get(a, 0) + 1
        s_l.append(p.ravel()[idx].astype(np.float64)); y_l.append(haz_s)
        a_l.append(np.full(idx.size, a, dtype=object))
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(todo)} tiles | {(time.time() - t0) / 60:.1f} min", flush=True)

    # consistency check against D014 on the E012 sample
    s, y, al = np.concatenate(s_l), np.concatenate(y_l).astype(bool), np.concatenate(a_l)
    locs = sorted(conf)
    auc = {a: metric_bundle(s[al == a], y[al == a])["auroc"] for a in locs}
    d014_diff = None
    if not partial and all_val:                      # D014 reference exists for val only
        ref = {r["alias"]: float(r["auroc"]) for r in csv.DictReader(open(_abs(args.reference_csv)))
               if r["model"] == args.reference_model}
        missing = [a for a in locs if a not in ref]
        if missing:
            sys.exit(f"{args.reference_csv} has no model == {args.reference_model!r} row for {missing}")
        d014_diff = max(abs(auc[a] - ref[a]) for a in locs)
        if d014_diff > 1e-4:
            sys.exit(f"E012-sample AUROC does not reproduce {args.reference_csv} model {args.reference_model} "
                     f"(max |d| {d014_diff})")

    per_loc = []
    for a in locs:
        per_loc.append({"alias": a, "n_tiles": n_tiles[a], **conf[a], **metrics_from_confusion(conf[a]),
                        "auroc_e012": auc[a]})
    metric_keys = list(metrics_from_confusion(conf[locs[0]]))
    pooled = {}
    for a in locs:
        pooled = _add(pooled, conf[a])
    pooled_wo = {}
    for a in locs:
        if a != MISREGISTERED:
            pooled_wo = _add(pooled_wo, conf[a])
    summary = [
        {"aggregate": "pooled", **pooled, **metrics_from_confusion(pooled)},
        {"aggregate": "mean_over_locations", **{k: "" for k in KEYS},
         **{m: float(np.mean([row[m] for row in per_loc])) for m in metric_keys}},
    ]
    if pooled_wo:
        summary.append({"aggregate": f"pooled_without_{MISREGISTERED}", **pooled_wo,
                        **metrics_from_confusion(pooled_wo)})

    for path, out_rows in zip(outs[:2], (per_loc, summary)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
            w.writeheader(); w.writerows(out_rows)
    meta = {"rule": "D030", "threshold": THRESHOLD, "positive_class": "safe", "ckpt": args.ckpt,
            "manifest": args.manifest, "partial": partial, "n_tiles": len(todo), "n_locations": len(locs),
            "d014_auroc_max_abs_diff": d014_diff,
            "reference_csv": args.reference_csv, "reference_model": args.reference_model, "minutes": (time.time() - t0) / 60,
            "torch": torch.__version__, "device": str(dev)}
    with open(outs[2], "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps({"summary": summary, "meta": meta}, indent=2))


if __name__ == "__main__":
    main()
