"""E047 (read-only): share of valid label pixels just below the hazard limit vs hazard share, per val/test site."""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(r"D:\Physics Aware - Graphical Neural Network for Planetary Path Planning\pa-gnn")
L = ROOT / "data/processed/labels_physical_v3"
rows = []
for split in ("val", "test"):
    sites = sorted(pd.read_csv(ROOT / f"data/processed/tile_manifest_physical_v3_{split}.csv", usecols=["alias"]).alias.unique())
    for a in sites:
        with rasterio.open(L / f"{a}_risk.tif") as src:
            r = src.read(1, masked=True)
        v = np.ma.filled(r.astype(np.float32), np.nan)
        v = v[np.isfinite(v)]
        n = v.size
        haz = (v >= 1.0).sum()
        rows.append(dict(split=split, site=a, valid_px=n, hazard_share=haz / n,
                         near_0p9=((v >= 0.9) & (v < 1.0)).sum() / n,
                         near_0p8=((v >= 0.8) & (v < 1.0)).sum() / n))
        print(rows[-1], flush=True)
d = pd.DataFrame(rows)
for split, g in d.groupby("split"):
    w = g.valid_px / g.valid_px.sum()
    print(split, "pooled hazard", round((g.hazard_share * w).sum(), 4), "near 0.9-1", round((g.near_0p9 * w).sum(), 4),
          "near 0.8-1", round((g.near_0p8 * w).sum(), 4),
          "ratio near0.9/hazard", round((g.near_0p9 * w).sum() / (g.hazard_share * w).sum(), 3))
out = ROOT / "results/tables/label_near_threshold_valtest.csv"
if out.exists():
    raise SystemExit(f"Refusing to overwrite {out}")
d.to_csv(out, index=False)
