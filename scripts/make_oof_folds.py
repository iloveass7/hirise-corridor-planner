"""
make_oof_folds.py — location-grouped folds for the out-of-fold CNN (R2 / D018, rule D020).

Rule (deterministic, no seed): the 26 clean train locations (D010/D011 excluded) are
grouped by terrain type (alias prefix before "_"). Types are processed in descending
order of total tiles (ties: name); within a type, locations in descending tile count
(ties: name); each location goes to the fold with the fewest tiles among the folds that
do not yet hold a location of that type (ties: lowest fold index); if every fold already
holds that type, among all folds. With 4 folds and 4 locations per type, every fold gets
exactly one location of each 4-location type.

Output: results/tables/oof_cnn_folds.csv (alias, terrain, fold, n_tiles) — refuses to overwrite.

Run from project root:
    python scripts/make_oof_folds.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXCLUDE = ("Volcanic_006712", "Canyon Walls_067718", "Canyon Walls_036307")   # D010/D011


def assign_folds(tiles: dict[str, int], n_folds: int) -> dict[str, int]:
    by_type: dict[str, list[str]] = {}
    for a in tiles:
        by_type.setdefault(a.rsplit("_", 1)[0], []).append(a)
    types = sorted(by_type, key=lambda t: (-sum(tiles[a] for a in by_type[t]), t))
    load = [0] * n_folds
    has = [set() for _ in range(n_folds)]
    fold = {}
    for t in types:
        for a in sorted(by_type[t], key=lambda a: (-tiles[a], a)):
            cand = [f for f in range(n_folds) if t not in has[f]] or list(range(n_folds))
            f = min(cand, key=lambda f: (load[f], f))
            fold[a] = f
            load[f] += tiles[a]
            has[f].add(t)
    return fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/tile_manifest_physical_v3_train.csv")
    ap.add_argument("--n_folds", type=int, default=4)
    ap.add_argument("--out", default="results/tables/oof_cnn_folds.csv")
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    if out.exists():
        sys.exit(f"Refusing to overwrite {out}")
    rows = list(csv.DictReader(open(PROJECT_ROOT / args.manifest)))
    tiles = Counter(r["alias"] for r in rows if r["alias"] not in EXCLUDE)
    fold = assign_folds(dict(tiles), args.n_folds)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["alias", "terrain", "fold", "n_tiles"])
        for a in sorted(fold, key=lambda a: (fold[a], a)):
            w.writerow([a, a.rsplit("_", 1)[0], fold[a], tiles[a]])
    for f in range(args.n_folds):
        locs = [a for a in fold if fold[a] == f]
        print(f"fold {f}: {len(locs)} locations, {sum(tiles[a] for a in locs)} tiles: {', '.join(sorted(locs))}")


if __name__ == "__main__":
    main()
