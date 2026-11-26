"""
final_map_metrics.py
--------------------
D049 (1): AUROC and PR-AUC of CNN A on the E012 pixels, per site, site mean and pooled, with location bootstrap CIs.
Per-site AUROC must reproduce the stored value (test: fp_test_bennu; val: cnn_recipe2_val) within 1e-4, otherwise it
stops and writes nothing. Nothing is overwritten. --split test is refused without --final_test.

Run from project root (env research):
    python scripts/final_map_metrics.py --split val  --out_prefix results/tables/final_map_val
    python scripts/final_map_metrics.py --split test --final_test --out_prefix results/tables/final_map_test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CKPT = "checkpoints/cnn_recipe2_s42_best.pt"
CKPT_SHA256 = "f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42"
REF = {"test": ("results/tables/fp_test_bennu_per_location.csv", "auroc_e012", None),
       "val": ("results/tables/cnn_recipe2_val_per_location.csv", "auroc", "new")}
DROP = {"val": ("Canyon Walls_059382",), "test": ("Canyon Walls_074900", "Valleys_029246")}
PX_PER_TILE, SEED, N_BOOT, BOOT_SEED, TOL = 2048, 0, 2000, 0, 1e-4


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def reference_auroc(split: str) -> dict[str, float]:
    path, col, model = REF[split]
    return {r["alias"]: float(r[col]) for r in csv.DictReader(open(_abs(path))) if model is None or r["model"] == model}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--final_test", action="store_true", help="allow --split test (the single D049 test run)")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final_test:
        sys.exit("--split test is the final test split: refused without --final_test")
    outs = [Path(f"{_abs(args.out_prefix)}_{s}") for s in ("per_location.csv", "summary.csv", "meta.json")]
    if any(p.exists() for p in outs):
        sys.exit(f"Refusing to overwrite {args.out_prefix}_*")
    sha = hashlib.sha256(_abs(CKPT).read_bytes()).hexdigest()
    if sha != CKPT_SHA256:
        sys.exit(f"{CKPT} sha256 {sha} is not the registered CNN A")

    import torch
    from scripts.cnn_label_mismatch import boot_curves, e012_pixels, load_cnn
    from scripts.eval_cnn_compare import metric_bundle
    from scripts.evaluate_dem_v2 import boot_weights, ci

    t0 = time.time()
    rows = list(csv.DictReader(open(_abs(f"data/processed/tile_manifest_physical_v3_{args.split}.csv"))))
    if any(r["split"] != args.split for r in rows):
        sys.exit("manifest contains another split")
    cnn, dev = load_cnn(_abs(CKPT), "auto")
    sc, yy, al = [], [], []
    for k, r in enumerate(rows):
        idx, haz, _ = e012_pixels(r["valid_npy"], r["risk_npy"], r["hazard_npy"], k, PX_PER_TILE, SEED)
        with torch.no_grad():
            p = cnn(torch.from_numpy(np.load(r["image_npy"]).astype(np.float32))[None, None].to(dev))[0, 0].cpu().numpy()
        sc.append(p.ravel()[idx].astype(np.float64))
        yy.append(haz)
        al.append(np.full(idx.size, r["alias"], dtype=object))
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(rows)} tiles | {(time.time() - t0) / 60:.1f} min", flush=True)
    s, y, a = np.concatenate(sc), np.concatenate(yy).astype(bool), np.concatenate(al)
    locs = sorted(set(a))
    per = {loc: metric_bundle(s[a == loc], y[a == loc]) for loc in locs}
    ref = reference_auroc(args.split)
    diff = max(abs(per[loc]["auroc"] - ref[loc]) for loc in locs)
    if diff > TOL:
        sys.exit(f"per-site AUROC does not reproduce {REF[args.split][0]} (max |d| {diff})")
    per_rows = [{"alias": loc, **{k: per[loc][k] for k in ("auroc", "prauc", "prevalence", "n_px", "n_pos")},
                 "prauc_over_prevalence": per[loc]["prauc"] / per[loc]["prevalence"]} for loc in locs]
    summary = []
    for scope, keep in (("all", locs), ("without_misregistered", [l for l in locs if l not in DROP[args.split]])):
        m = np.isin(a, keep)
        gid = {l: i for i, l in enumerate(keep)}
        g = np.array([gid[x] for x in a[m]])
        W = boot_weights(len(keep), N_BOOT, np.random.default_rng(BOOT_SEED))
        pooled = metric_bundle(s[m], y[m])
        bc = boot_curves(s[m], {"y": y[m]}, g, len(keep), W)["y"]
        row = {"scope": scope, "n_sites": len(keep), "n_px": pooled["n_px"], "hazard_share_pooled": pooled["prevalence"],
               "hazard_share_site_mean": float(np.mean([per[l]["prevalence"] for l in keep]))}
        for k in ("auroc", "prauc"):
            v = np.array([per[l][k] for l in keep])
            lo, hi = ci((W @ v) / W.sum(1))
            row.update({f"{k}_site_mean": float(v.mean()), f"{k}_site_lo": lo, f"{k}_site_hi": hi})
            lo, hi = ci(bc[k])
            row.update({f"{k}_pooled": pooled[k], f"{k}_pooled_lo": lo, f"{k}_pooled_hi": hi})
        summary.append(row)
    for path, data in zip(outs[:2], (per_rows, summary)):
        with open(path, "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    outs[2].write_text(json.dumps({"rule": "D049", "split": args.split, "ckpt": CKPT, "ckpt_sha256": sha,
                                   "px_per_tile": PX_PER_TILE, "seed": SEED, "n_tiles": len(rows),
                                   "max_abs_auroc_diff_to_reference": diff, "reference": REF[args.split],
                                   "minutes": (time.time() - t0) / 60, "torch": torch.__version__, "device": str(dev)}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
