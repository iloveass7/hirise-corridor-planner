"""
fp_smoke_manifest.py
--------------------
Smoke manifest for the final-pipeline val runner (scripts/run_final_pipeline_val.sh, SMOKE=1).

Writes the subset of a set's tile manifest that the runner's smoke steps read: the union of
  - the corridor smoke tiles  = corridor_p0.plan_stems(pairs, num_shards, shard_index, corridor_max_tiles)
  - the timing smoke tiles    = corridor_p0.timing_stems(pairs, timing_per_location, timing_max_tiles)
so the smoke graph builds cover exactly the graphs those steps load. Rows keep the manifest's
columns and row order. The output path must contain "smoke" (smoke-only file; it may be rewritten).

Run from project root:
    python scripts/fp_smoke_manifest.py --set val --out data/processed/smoke_runner_manifest_val.csv \
        --corridor_max_tiles 7 --timing_per_location 1 --timing_max_tiles 7
"""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.corridor_p0 import SETS, _abs, plan_stems, read_set, timing_stems  # noqa: E402


def smoke_stems(pairs, corridor_max_tiles, timing_per_location, timing_max_tiles, num_shards=1, shard_index=0):
    corridor = plan_stems(pairs, num_shards, shard_index, corridor_max_tiles)
    timing = timing_stems(pairs, timing_per_location, timing_max_tiles)
    return corridor, timing, set(corridor) | set(timing)


def build_parser():
    ap = argparse.ArgumentParser(description="Smoke manifest = union of corridor-smoke and timing-smoke tiles.")
    ap.add_argument("--set", choices=[s for s in SETS if s != "test"], default="val")
    ap.add_argument("--out", required=True, help="output csv; the path must contain 'smoke'")
    ap.add_argument("--manifest", default=None, help="override the set's manifest (tests)")
    ap.add_argument("--pairs", default=None, help="override the set's pairs csv (tests)")
    ap.add_argument("--corridor_max_tiles", type=int, default=7)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--timing_per_location", type=int, default=1)
    ap.add_argument("--timing_max_tiles", type=int, default=7)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = _abs(args.out)
    if "smoke" not in str(out):
        sys.exit(f"refused: --out {out} must contain 'smoke' (smoke-only manifest)")
    cfg = dict(SETS[args.set])
    if args.manifest:
        cfg["manifest"] = args.manifest
    if args.pairs:
        cfg["pairs"] = args.pairs
    man, pairs = read_set(cfg)
    corridor, timing, union = smoke_stems(pairs, args.corridor_max_tiles, args.timing_per_location,
                                          args.timing_max_tiles, args.num_shards, args.shard_index)
    missing = sorted(union - set(man))
    if missing:
        sys.exit(f"{len(missing)} smoke stem(s) not in manifest {cfg['manifest']}: {missing[:5]}")
    with open(_abs(cfg["manifest"]), newline="") as fh:
        rd = csv.DictReader(fh)
        fields = list(rd.fieldnames or [])
        rows = [r for r in rd if f"{r['alias']}_r{r['row']}_c{r['col']}" in union]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"corridor smoke stems ({len(corridor)}): {corridor}")
    print(f"timing smoke stems ({len(timing)}): {timing}")
    print(f"wrote {out}: {len(rows)} rows (union of {len(union)} stems)")


if __name__ == "__main__":
    main()
