"""
relabel.py — Risk/hazard relabel from cached slope/roughness tifs.

Reads data/processed/labels/<alias>_slope.tif, _roughness.tif and
_validity.tif, recomputes ONLY risk and hazard with a named hazard rule
(configs/base.yaml ``hazard:``, src/data/hazard_rule.py) and writes
<alias>_risk.tif and <alias>_hazard.tif into a rule-specific directory.

Never writes into data/processed/labels (the legacy_v2 labels behind E001–E005).
Does NOT touch slope, roughness, validity, or any upstream artifact.

With --tiles it also cuts the new risk/hazard rasters on the EXACT grid of the
existing tile manifest (same padding, same row/col) into
data/processed/tiles_<rule>/<split>/ and writes a manifest
data/processed/tile_manifest_<rule>_<split>.csv whose image_npy/valid_npy point
at the existing tiles. The cut validity tile is checked against the existing
*_valid.npy (grid check). Risk tiles keep NaN at NoData (no 0.05 fill).

Run from pa-gnn/ root:
    python scripts/relabel.py --rule physical_v3 --split val --tiles
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dem_processing import (
    compute_risk_label,
    compute_hazard_mask,
    _write_single_band_tif,
)
from src.data.hazard_rule import load_hazard_rule
from src.data.tiling import TILE_SIZE, STRIDE, _pad_to_multiple

LABELS = PROJECT_ROOT / "data" / "processed" / "labels"
MANIFEST = PROJECT_ROOT / "data" / "processed" / "tile_manifest.csv"
SPLITS = PROJECT_ROOT / "data" / "splits"


def load(path):
    with rasterio.open(str(path)) as ds:
        return ds.read(1)


def relabel_one(alias, rule, out_dir):
    slope_p = LABELS / f"{alias}_slope.tif"
    rough_p = LABELS / f"{alias}_roughness.tif"
    valid_p = LABELS / f"{alias}_validity.tif"
    if not (slope_p.exists() and rough_p.exists() and valid_p.exists()):
        print(f"  SKIP {alias}: missing slope/roughness/validity")
        return None

    slope = load(slope_p).astype(np.float32)
    rough = load(rough_p).astype(np.float32)
    valid = load(valid_p).astype(bool)

    risk = compute_risk_label(slope, rough, valid, rule)
    hazard = compute_hazard_mask(slope, rough, valid, rule)

    with rasterio.open(str(slope_p)) as ref:
        px = abs(ref.transform.a)
        _write_single_band_tif(risk, ref, out_dir / f"{alias}_risk.tif", "float32", nodata=np.nan)
        _write_single_band_tif(hazard, ref, out_dir / f"{alias}_hazard.tif", "uint8", nodata=None)

    haz_frac = float(hazard[valid].mean()) if valid.any() else 0.0
    print(f"  {alias:28s} px={px:.3f} m  hazard={haz_frac*100:5.1f}%  "
          f"risk_p50={np.nanpercentile(risk, 50):.3f}")
    return {"alias": alias, "risk": risk, "hazard": hazard, "valid": valid,
            "pixel_size_m": px, "hazard_frac": haz_frac}


def cut_tiles(lab, records, rule, tiles_dir):
    """Cut tiles at the manifest positions; return new manifest rows and grid mismatches."""
    risk_pad = _pad_to_multiple(lab["risk"], TILE_SIZE, STRIDE)
    haz_pad = _pad_to_multiple(lab["hazard"], TILE_SIZE, STRIDE)
    val_pad = _pad_to_multiple(lab["valid"].astype(np.uint8), TILE_SIZE, STRIDE)
    out, mismatched = [], 0
    for rec in records:
        r, c = int(rec["row"]), int(rec["col"])
        sl = (slice(r, r + TILE_SIZE), slice(c, c + TILE_SIZE))
        v = val_pad[sl]
        if not np.array_equal(v, np.load(rec["valid_npy"]).astype(np.uint8)):
            mismatched += 1
        prefix = f"{rec['alias']}_r{r:05d}_c{c:05d}"
        risk_npy = tiles_dir / f"{prefix}_risk.npy"
        haz_npy = tiles_dir / f"{prefix}_hazard.npy"
        risk_t = risk_pad[sl].astype(np.float32)
        haz_t = haz_pad[sl].astype(np.uint8)
        np.save(str(risk_npy), risk_t)
        np.save(str(haz_npy), haz_t)
        new = dict(rec)
        new.update(risk_npy=str(risk_npy), hazard_npy=str(haz_npy), hazard_rule=rule.name,
                   pixel_size_m=f"{lab['pixel_size_m']:.4f}",
                   hazardous_frac=round(float(haz_t[v == 1].mean()) if v.any() else 0.0, 4))
        out.append(new)
    return out, mismatched


def main():
    ap = argparse.ArgumentParser(description="Relabel risk/hazard with a named hazard rule")
    ap.add_argument("--rule", default=None, help="physical_v3 | legacy_v2 (default: config active)")
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--out_dir", default=None, help="default: data/processed/labels_<rule>")
    ap.add_argument("--tiles", action="store_true", help="also cut tiles + write a manifest")
    args = ap.parse_args()

    rule = load_hazard_rule(args.rule)
    out_dir = Path(args.out_dir) if args.out_dir else LABELS.parent / f"labels_{rule.name}"
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    if out_dir.resolve() == LABELS.resolve():
        sys.exit(f"Refusing to overwrite the legacy label dir {LABELS}")
    out_dir.mkdir(parents=True, exist_ok=True)

    aliases = sorted(p.name[:-len("_slope.tif")] for p in LABELS.glob("*_slope.tif"))
    if args.split != "all":
        keep = {l.strip() for l in open(SPLITS / f"{args.split}.txt") if l.strip()}
        aliases = [a for a in aliases if a in keep]
    if not aliases:
        sys.exit(f"No aliases to relabel in {LABELS} for split {args.split}")

    with open(MANIFEST) as f:
        manifest = list(csv.DictReader(f))
    if args.split != "all":
        manifest = [r for r in manifest if r["split"] == args.split]

    tiles_dir = None
    if args.tiles:
        tiles_dir = LABELS.parent / f"tiles_{rule.name}" / args.split
        tiles_dir.mkdir(parents=True, exist_ok=True)

    print(f"Rule {rule.name}: slope>={rule.mask_slope_deg} deg or roughness>={rule.mask_roughness_m} m "
          f"| {len(aliases)} DEMs -> {out_dir}\n")
    t0 = time.time()
    rows, mism = [], 0
    for a in aliases:
        lab = relabel_one(a, rule, out_dir)
        if lab is None or tiles_dir is None:
            continue
        recs = [r for r in manifest if r["alias"] == a]
        new_rows, m = cut_tiles(lab, recs, rule, tiles_dir)
        rows += new_rows
        mism += m
        print(f"    tiles: {len(new_rows)} cut, validity grid mismatches: {m}")

    if tiles_dir is not None:
        man_out = LABELS.parent / f"tile_manifest_{rule.name}_{args.split}.csv"
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(man_out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nManifest: {man_out} ({len(rows)} tiles, {mism} validity mismatches)")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. slope/roughness/validity untouched.")


if __name__ == "__main__":
    main()
