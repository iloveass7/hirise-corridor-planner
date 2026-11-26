"""Filter existing per-pair planner shards to a frozen pair-ID set without altering measurements."""
import argparse
import csv
import glob
import sys
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", required=True, help="existing corridor output prefix")
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--pairs", required=True, help="CSV containing the exact pair_id set to retain")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    dst = Path(a.out)
    if dst.exists():
        sys.exit(f"refusing to overwrite {dst}")
    with open(a.pairs, newline="", encoding="utf-8") as f:
        ids = {r["pair_id"] for r in csv.DictReader(f)}
    pattern = f"{a.prefix}_{a.split}_shard*of*_per_pair.csv"
    files = sorted(Path(p) for p in glob.glob(pattern))
    if not files:
        sys.exit(f"no planner shards found for {pattern}")
    rows, fields = [], None
    for path in files:
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = fields or reader.fieldnames
            if reader.fieldnames != fields:
                sys.exit(f"inconsistent columns in {path}")
            rows.extend(r for r in reader if r.get("pair_id") in ids)
    got = [r["pair_id"] for r in rows]
    if len(set(got)) != len(got):
        sys.exit("duplicate pair IDs across filtered planner shards")
    missing = ids - set(got)
    if missing:
        sys.exit(f"baseline planner results missing {len(missing)} retained pair IDs; e.g. {sorted(missing)[:5]}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"filtered {len(rows)} paired planner results from {len(files)} shards -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
