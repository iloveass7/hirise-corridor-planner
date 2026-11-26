"""Create an isolated pair CSV by excluding specified location aliases without resampling pairs."""
import argparse
import csv
import sys
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--exclude_locations", nargs="+", required=True)
    a = p.parse_args(argv)
    src, dst = Path(a.input), Path(a.output)
    if not src.is_file():
        sys.exit(f"missing input pair file: {src}")
    if dst.exists():
        sys.exit(f"refusing to overwrite: {dst}")
    with src.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or "alias" not in fields or "pair_id" not in fields:
        sys.exit("input pair file must contain alias and pair_id columns")
    excluded = set(a.exclude_locations)
    aliases = {r["alias"] for r in rows}
    missing = excluded - aliases
    if missing:
        sys.exit(f"excluded aliases absent from input: {sorted(missing)}")
    kept = [r for r in rows if r["alias"] not in excluded]
    if not kept:
        sys.exit("no pairs remain after exclusion")
    if len({r["pair_id"] for r in kept}) != len(kept):
        sys.exit("duplicate pair_id values in filtered output")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(kept)
    print(f"{len(kept)} preserved pairs from {len(aliases - excluded)} locations -> {dst}")
    print(f"excluded locations: {', '.join(sorted(excluded))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
