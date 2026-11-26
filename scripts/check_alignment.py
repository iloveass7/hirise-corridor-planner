"""
check_alignment.py — Image vs DEM-hillshade offset estimate (fix plan 5.3).

For a few val tiles per location: hillshade the DEM at 8 sun azimuths, keep
the azimuth whose hillshade correlates best with the image (no illumination
metadata is available in data/), then estimate the sub-pixel shift with
skimage.registration.phase_cross_correlation (upsample 10). NoData pixels are
filled with the tile mean before correlating.

The shift is the (row, col) translation that registers the image onto the
hillshade; |shift| of a few pixels or more would mean labels and image are
misaligned. Correlation peaks are weak for low-relief tiles — read the
correlation column before trusting a shift.

Run from project root:
    python scripts/check_alignment.py --manifest data/processed/tile_manifest_physical_v3_val.csv \
        --per_location 3 --out results/tables/phase5_val_alignment.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from skimage.registration import phase_cross_correlation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dem_window import hillshade, read_dem_tile


def _z(a):
    a = np.where(np.isfinite(a), a, np.nanmean(a))
    return (a - a.mean()) / (a.std() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--per_location", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(PROJECT_ROOT / args.manifest) as f:
        rows = list(csv.DictReader(f))
    if any(r["split"] == "test" for r in rows):
        sys.exit("fix plan rule 3: val only")
    rng = np.random.default_rng(args.seed)
    by = {}
    for r in rows:
        by.setdefault(r["alias"], []).append(r)
    out = []
    for alias in sorted(by):
        rs = by[alias]
        # prefer high-relief tiles (hazard share) so the correlation has structure
        rs = sorted(rs, key=lambda r: -float(r["hazardous_frac"]))[: max(10, args.per_location)]
        for k in rng.choice(len(rs), size=min(args.per_location, len(rs)), replace=False):
            r = rs[k]
            img = _z(np.load(r["image_npy"]).astype(np.float64))
            z, px = read_dem_tile(alias, int(r["row"]), int(r["col"]))
            best = max(((float((img * _z(hillshade(z, px, az))).mean()), az) for az in range(0, 360, 45)))
            corr, az = best
            hs = _z(hillshade(z, px, az))
            shift, err, _ = phase_cross_correlation(hs, img, upsample_factor=10)
            out.append({"alias": alias, "row": r["row"], "col": r["col"], "pixel_size_m": round(px, 3),
                        "best_azimuth_deg": az, "corr_at_zero_shift": round(corr, 4),
                        "shift_row_px": round(float(shift[0]), 2), "shift_col_px": round(float(shift[1]), 2),
                        "shift_px": round(float(np.hypot(*shift)), 2), "pcc_error": round(float(err), 4)})
            print(out[-1])
    p = PROJECT_ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    s = np.array([o["shift_px"] for o in out])
    print(f"{len(out)} tiles: |shift| median {np.median(s):.2f} px, max {s.max():.2f} px -> {p}")


if __name__ == "__main__":
    main()
