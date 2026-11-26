"""
audit_labels.py — Visual label audit panels (fix plan 5.1).

Draws N random val tiles (seeded) as 4-panel PNGs: image | risk label overlay |
hazard mask overlay | DEM hillshade, and writes a CSV template for the owner to
mark each tile right / wrong / unclear.

Run from project root:
    python scripts/audit_labels.py --manifest data/processed/tile_manifest_physical_v3_val.csv \
        --n 50 --seed 0 --out_dir results/diagnostics/label_audit
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dem_window import hillshade, read_dem_tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="results/diagnostics/label_audit")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = PROJECT_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(PROJECT_ROOT / args.manifest) as f:
        rows = list(csv.DictReader(f))
    if any(r["split"] == "test" for r in rows):
        sys.exit("fix plan rule 3: audit val only")
    rng = np.random.default_rng(args.seed)
    pick = sorted(rng.choice(len(rows), size=min(args.n, len(rows)), replace=False))
    template = []
    for i in pick:
        r = rows[i]
        stem = f"{r['alias']}_r{int(r['row']):05d}_c{int(r['col']):05d}"
        img = np.load(r["image_npy"])
        risk = np.load(r["risk_npy"])
        haz = np.load(r["hazard_npy"])
        valid = np.load(r["valid_npy"]).astype(bool)
        z, px = read_dem_tile(r["alias"], int(r["row"]), int(r["col"]))
        hs = hillshade(z, px)
        fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
        ax[0].imshow(img, cmap="gray"); ax[0].set_title("image")
        ax[1].imshow(img, cmap="gray"); ax[1].imshow(np.ma.masked_invalid(risk), cmap="magma", alpha=0.5, vmin=0, vmax=1)
        ax[1].set_title(f"risk label ({r.get('hazard_rule', 'legacy_v2')})")
        ax[2].imshow(img, cmap="gray")
        ax[2].imshow(np.ma.masked_where(haz == 0, haz), cmap="autumn", alpha=0.55)
        ax[2].contour(~valid, levels=[0.5], colors="cyan", linewidths=0.6)
        ax[2].set_title(f"hazard mask {100 * haz[valid].mean():.1f} % (cyan = NoData edge)")
        ax[3].imshow(hs, cmap="gray"); ax[3].set_title(f"DEM hillshade (az 315°, {px:.2f} m/px)")
        for a in ax:
            a.set_axis_off()
        fig.suptitle(stem)
        fig.tight_layout()
        fig.savefig(out / f"{stem}.png", dpi=80)
        plt.close(fig)
        template.append({"stem": stem, "alias": r["alias"], "png": f"{stem}.png",
                         "hazard_frac": f"{haz[valid].mean():.4f}", "verdict (right/wrong/unclear)": "",
                         "notes": ""})
    with open(out / "audit_template.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(template[0]))
        w.writeheader()
        w.writerows(template)
    print(f"{len(template)} panels + audit_template.csv -> {out}")


if __name__ == "__main__":
    main()
