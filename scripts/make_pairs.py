"""
make_pairs.py — Seeded start–goal pairs per tile (fix plan 1.5).

For every tile of the split: 20 pairs (seed 0), endpoints on valid
non-hazardous pixels under the tile manifest's hazard rule, straight-line
distance >= 200 px, endpoints in different superpixels of the tile's graph
(else superpixel A* has nothing to plan), labelled easy (straight segment
crosses no true-hazard pixel) or hard. The SAME file is used by every method.

Each tile gets its own generator seeded from (seed, tile index in sorted
order), so the pairs of a tile do not depend on other tiles.

Run from project root:
    python scripts/make_pairs.py --split val \
        --manifest data/processed/tile_manifest_physical_v3_val.csv \
        --graph_dir data/processed/graphs_physical_v3 --out results/pairs/pairs_val.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.pairs import sample_pairs


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def check_coverage(manifest_stems: set[str], graph_stems: set[str]) -> None:
    """Exit unless there is exactly one graph per manifest tile of the split: a tile whose graph failed to build
    would otherwise drop out of the pairs (and the evaluation) without any error."""
    missing, extra = sorted(manifest_stems - graph_stems), sorted(graph_stems - manifest_stems)
    if missing or extra:
        sys.exit(f"graph coverage: {len(manifest_stems)} manifest tiles, {len(graph_stems)} graphs; "
                 f"{len(missing)} tiles without a graph (e.g. {missing[:5]}), "
                 f"{len(extra)} graphs not in the manifest (e.g. {extra[:5]})")
    if not manifest_stems:
        sys.exit("graph coverage: no tiles for this split")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_per_tile", type=int, default=20)
    ap.add_argument("--min_dist", type=float, default=200.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--final_test", action="store_true",
                    help="required for --split test (the test split is used once, for the frozen protocol D040)")
    args = ap.parse_args()
    if args.split == "test" and not args.final_test:
        print("refused: test pairs are made only for the final run (--final_test, D040)", file=sys.stderr)
        sys.exit(2)
    out = _abs(args.out)
    if out.exists() and not args.overwrite:
        sys.exit(f"Refusing to overwrite {out}")

    with open(_abs(args.manifest)) as f:
        man = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)
               if r.get("split", args.split) == args.split}
    files = sorted((_abs(args.graph_dir) / args.split).glob("*.pt"))
    check_coverage(set(man), {f.stem for f in files})
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, short, t0 = [], 0, time.time()
    for t_idx, f in enumerate(files):
        rec = man[f.stem]
        risk = np.load(rec["risk_npy"])
        valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
        hazard = np.load(rec["hazard_npy"])
        pm = torch.load(str(f), weights_only=False).pixel_membership.numpy()
        rng = np.random.default_rng([args.seed, t_idx])
        pairs = sample_pairs(valid, hazard, rng, n=args.n_per_tile, min_dist=args.min_dist,
                             reject=lambda s, g: pm[s] == pm[g])
        short += len(pairs) < args.n_per_tile
        for k, p in enumerate(pairs):
            rows.append({"pair_id": f"{f.stem}#{k:02d}", "stem": f.stem, "alias": rec["alias"],
                         "k": k, **p, "hazard_rule": rec.get("hazard_rule", "legacy_v2")})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hard = sum(r["difficulty"] == "hard" for r in rows)
    print(f"{len(rows)} pairs from {len(files)} tiles ({short} tiles with < {args.n_per_tile}); "
          f"hard {hard} ({100 * hard / len(rows):.1f} %); {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
