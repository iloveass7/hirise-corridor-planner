"""
make_native_tiles.py
--------------------
cnn native: build 1024 px (2x DTM grid) image tiles. The standard native2 tag supports train/val;
the isolated native_final tag supports test only with explicit exclusion of Gullies_005943.

Modes (run from project root, conda env research):
  build  (default)   python scripts/make_native_tiles.py --split val
                     tiles -> data/processed/tiles_<tag>/<split>/, manifest data/processed/tile_manifest_physical_v3_<split>_<tag>.csv
                     (+ .meta.json), written only when every tile exists; refuses an existing manifest; resumes finished tiles.
  smoke              ... --max_tiles_per_site 3 --out_dir data/processed/smoke_tiles_native2   (out_dir must contain "smoke")
  check              ... --check 3 [--out_dir <smoke dir>]
                     K evenly strided tiles per site: median/min r0 and share of best_shift == (0,0) of block_mean(native)
                     vs the v3 512 px tile. Exit 1 if any site has median r0 < 0.90 or share < 0.8.
                     Table -> results/tables/native_tiles_check_<split>.csv (smoke: <out_dir>/native_tiles_check_<split>.csv); never overwrites.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.native_tiles import (  # noqa: E402
    NATIVE_FACTOR,
    NATIVE_TAG,
    block_mean,
    load_image_npy,
    native_manifest_path,
    native_tile_dir,
    native_vrt,
    quantise_unit,
    read_native_window,
    registration_score,
)
from src.data.tiling import TILE_SIZE, _normalise_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VAULT_CSV = ROOT / "data" / "raw" / "mars_terrain_vault.csv"
TIF_CACHE = ROOT / "data" / "processed" / "tif_cache"
V3_COLUMNS = ["split", "alias", "row", "col", "image_npy", "risk_npy", "hazard_npy", "valid_npy",
              "nodata_frac", "sat_frac", "hazardous_frac", "hazard_rule", "pixel_size_m"]
MANIFEST_COLUMNS = V3_COLUMNS + ["image_factor"]
NATIVE_SIZE = TILE_SIZE * NATIVE_FACTOR
R0_MIN, SHARE_MIN = 0.90, 0.8


def v3_manifest_path(split: str) -> Path:
    return ROOT / "data" / "processed" / f"tile_manifest_physical_v3_{split}.csv"


def tile_stem(alias: str, row: int, col: int) -> str:
    return f"{alias}_r{int(row):05d}_c{int(col):05d}"


def tile_done(path) -> bool:
    """True only for an existing, readable uint8 (NATIVE_SIZE, NATIVE_SIZE) npy."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        a = np.load(p, mmap_mode="r")
        return a.dtype == np.uint8 and a.shape == (NATIVE_SIZE, NATIVE_SIZE)
    except Exception:
        return False


def write_manifest(rows, out) -> None:
    """Write the native manifest. Raises FileNotFoundError (and creates nothing) if any image_npy is missing,
    FileExistsError if out exists."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    missing = [r["image_npy"] for r in rows if not Path(r["image_npy"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} native tiles missing, e.g. {missing[0]}; manifest not written")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)


def read_rows(path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def strided(items: list, k: int) -> list:
    """k evenly strided items (all if k >= len)."""
    n = len(items)
    if k >= n:
        return list(items)
    return [items[int(i * n / k)] for i in range(k)]


def site_files() -> dict:
    """alias -> (dem tif, browse tif) from the vault (tif_cache/dem/<dtm stem>.tif, tif_cache/browse/<ortho stem>.tif)."""
    out = {}
    for r in read_rows(VAULT_CSV):
        out[r["alias"].strip()] = (
            TIF_CACHE / "dem" / (Path(r["dtm_path"].strip()).stem + ".tif"),
            TIF_CACHE / "browse" / (Path(r["ortho_path"].strip()).stem + ".tif"),
        )
    return out


def _tile_path(tile_dir: Path, alias: str, row: int, col: int) -> Path:
    return tile_dir / f"{tile_stem(alias, row, col)}_image.npy"


def _build_chunk(dem_tif: str, browse_tif: str, items: list) -> int:
    """Worker: own VRT, windowed reads only. items = [(row, col, out_path)]. Returns tiles written."""
    n = 0
    with native_vrt(dem_tif, browse_tif, NATIVE_FACTOR) as vrt:
        for row, col, path in items:
            if tile_done(path):
                continue
            raw = read_native_window(vrt, row, col, NATIVE_FACTOR, TILE_SIZE)
            q = quantise_unit(_normalise_image(raw))
            tmp = Path(str(path)[:-4] + ".tmp.npy")
            np.save(tmp, q)
            os.replace(tmp, path)
            n += 1
    return n


def _chunks(seq: list, n: int) -> list:
    return [seq[i::n] for i in range(n) if seq[i::n]]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--tag", default=NATIVE_TAG, choices=[NATIVE_TAG, "native_final"],
                   help="native_final is the isolated epoch-8 final-test dataset")
    p.add_argument("--exclude_locations", nargs="*", default=[],
                   help="explicitly omit locations (native_final test requires Gullies_005943 exclusion)")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--min_free_gb", type=float, default=30.0)
    p.add_argument("--max_tiles_per_site", type=int, default=None, help="smoke: K evenly strided tiles per site (needs --out_dir)")
    p.add_argument("--out_dir", type=str, default=None, help='smoke directory (path must contain "smoke")')
    p.add_argument("--check", type=int, default=None, metavar="K", help="report registration for K tiles per site")
    return p


def _free_gb(path: Path) -> float:
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def run_check(args, rows: list, v3_rows: dict, csv_out: Path) -> int:
    if csv_out.exists():
        print(f"refusing to overwrite {csv_out}", file=sys.stderr)
        return 2
    by_site = {}
    for r in rows:
        by_site.setdefault(r["alias"], []).append(r)
    table, failed = [], False
    print(f"{'site':28s} {'n':>3s} {'median_r0':>10s} {'min_r0':>8s} {'share_shift00':>14s}")
    for alias in sorted(by_site):
        r0s, zero = [], 0
        sel = strided(by_site[alias], args.check)
        for r in sel:
            native = load_image_npy(r["image_npy"])
            base = load_image_npy(v3_rows[(alias, r["row"], r["col"])]["image_npy"])
            s = registration_score(native, base, NATIVE_FACTOR, 2)
            r0s.append(s["r0"])
            zero += tuple(s["best_shift"]) == (0, 0)
        med, mn, share = float(np.median(r0s)), float(np.min(r0s)), zero / len(sel)
        bad = med < R0_MIN or share < SHARE_MIN
        failed |= bad
        table.append({"site": alias, "n_tiles": len(sel), "median_r0": round(med, 4), "min_r0": round(mn, 4),
                      "share_shift_00": round(share, 4), "pass": int(not bad)})
        print(f"{alias:28s} {len(sel):3d} {med:10.4f} {mn:8.4f} {share:14.3f}{'  FAIL' if bad else ''}")
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print(f"wrote {csv_out}")
    print("CHECK", "FAILED" if failed else "PASSED")
    return 1 if failed else 0


def order_like_v3(out_rows: list, v3_rows: list) -> list:
    """Native manifest rows in the v3 manifest's row order (e012_pixels seeds on the row index).
    Fails loudly if a row is not a v3 row or appears twice."""
    by_key = {(r["alias"], str(r["row"]), str(r["col"])): r for r in out_rows}
    if len(by_key) != len(out_rows):
        raise ValueError("duplicate (alias,row,col) in native rows")
    v3_keys = [(r["alias"], str(r["row"]), str(r["col"])) for r in v3_rows]
    ordered = [by_key[k] for k in v3_keys if k in by_key]
    if len(ordered) != len(out_rows):
        raise ValueError("native rows contain keys that are not in the v3 manifest")
    return ordered


def busy_refusal(checker=None):
    """Reason string if another train_cnn / corridor_p0 / precompute_graphs python job is alive, else None.
    checker: callable returning corridor_p0.busy_check()-style dict (injectable for tests)."""
    if checker is None:
        from scripts.corridor_p0 import busy_check as checker  # lazy: imports torch
    chk = checker()
    if chk.get("busy"):
        return "machine busy, not starting: " + "; ".join(chk.get("reasons") or ["busy"])
    return None


def main(argv=None, busy_checker=None) -> int:
    args = build_parser().parse_args(argv)
    why = busy_refusal(busy_checker)
    if why:
        print(why, file=sys.stderr)
        return 3
    split = args.split
    smoke = args.out_dir is not None
    if smoke:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
        if "smoke" not in str(out_dir.name).lower():
            print('--out_dir must contain "smoke"', file=sys.stderr)
            return 2
        tile_dir = out_dir / split
        manifest_out = out_dir / f"tile_manifest_physical_v3_{split}_{NATIVE_TAG}.csv"
        check_csv = out_dir / f"native_tiles_check_{split}.csv"
    else:
        if args.max_tiles_per_site is not None:
            print("--max_tiles_per_site needs --out_dir (smoke)", file=sys.stderr)
            return 2
        if split == "test" and args.tag != "native_final":
            print("refused: test tiles can only be built with --tag native_final", file=sys.stderr)
            return 2
        tile_dir = native_tile_dir(split, args.tag)
        manifest_out = native_manifest_path(split, args.tag)
        check_csv = ROOT / "results" / "tables" / f"native_tiles_check_{split}_{args.tag}.csv"

    v3_path = v3_manifest_path(split)
    v3 = read_rows(v3_path)
    if split == "test" and args.tag == "native_final":
        required = {"Gullies_005943"}
        if not required.issubset(set(args.exclude_locations)):
            print("refused: native_final test must exclude Gullies_005943 (source imagery lacks 2x sampling)",
                  file=sys.stderr)
            return 2
    elif split == "test":
        print("refused: test tiles can only be built with --tag native_final", file=sys.stderr)
        return 2
    if split != "test" and args.exclude_locations:
        print("refused: --exclude_locations is only supported for the isolated native_final test", file=sys.stderr)
        return 2
    excluded_missing = set(args.exclude_locations) - {r["alias"] for r in v3}
    if excluded_missing:
        print(f"refused: excluded locations not in {split} manifest: {sorted(excluded_missing)}", file=sys.stderr)
        return 2
    v3 = [r for r in v3 if r["alias"] not in set(args.exclude_locations)]
    v3_by_key = {(r["alias"], r["row"], r["col"]): r for r in v3}

    if args.check is not None:
        if not manifest_out.is_file():
            print(f"native manifest missing: {manifest_out}", file=sys.stderr)
            return 2
        return run_check(args, read_rows(manifest_out), v3_by_key, check_csv)

    if manifest_out.exists():
        print(f"refusing: manifest exists {manifest_out}", file=sys.stderr)
        return 2
    free = _free_gb(tile_dir)
    if free < args.min_free_gb:
        print(f"refusing: free disk {free:.1f} GB < --min_free_gb {args.min_free_gb}", file=sys.stderr)
        return 2

    sites = site_files()
    per_site = {}
    for r in v3:
        per_site.setdefault(r["alias"], []).append(r)
    unknown = [a for a in per_site if a not in sites]
    if unknown:
        print(f"sites missing in vault: {unknown}", file=sys.stderr)
        return 2
    for a in per_site:
        for p in sites[a]:
            if not p.is_file():
                print(f"missing raster for {a}: {p}", file=sys.stderr)
                return 2

    tile_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out_rows, timings, written = [], {}, 0
    for alias in sorted(per_site):
        rows = per_site[alias]
        if args.max_tiles_per_site is not None:
            rows = strided(rows, args.max_tiles_per_site)
        items = [(int(r["row"]), int(r["col"]), _tile_path(tile_dir, alias, r["row"], r["col"])) for r in rows]
        ts = time.time()
        dem_tif, browse_tif = sites[alias]
        chunks = _chunks(items, max(1, min(args.workers, len(items))))
        if len(chunks) == 1:
            n = _build_chunk(str(dem_tif), str(browse_tif), chunks[0])
        else:
            with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
                futs = [ex.submit(_build_chunk, str(dem_tif), str(browse_tif), c) for c in chunks]
                n = sum(f.result() for f in futs)
        written += n
        timings[alias] = round(time.time() - ts, 1)
        print(f"{alias}: {len(items)} tiles ({n} new) in {timings[alias]}s", flush=True)
        for r, (_, _, path) in zip(rows, items):
            out_rows.append({**{k: r[k] for k in V3_COLUMNS}, "image_npy": str(path), "image_factor": NATIVE_FACTOR})

    out_rows = order_like_v3(out_rows, v3)      # v3 row order, not site-sorted
    write_manifest(out_rows, manifest_out)
    sha = hashlib.sha256(v3_path.read_bytes()).hexdigest()
    meta = {"split": split, "n_tiles": len(out_rows), "n_sites": len(per_site), "n_written_this_run": written,
            "input_manifest": str(v3_path), "input_manifest_sha256": sha, "image_factor": NATIVE_FACTOR,
            "resampling": "bilinear", "dtype": "uint8", "tile_px": NATIVE_SIZE, "smoke": smoke,
            "site_seconds": timings, "total_seconds": round(time.time() - t0, 1)}
    with open(str(manifest_out) + ".meta.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)
    print(f"manifest: {manifest_out}  ({len(out_rows)} rows, {meta['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
