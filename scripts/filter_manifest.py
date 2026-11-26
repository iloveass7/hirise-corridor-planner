"""Write an isolated manifest excluding specified site aliases; never overwrites an existing manifest."""
import argparse
import csv
import sys
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--exclude_locations", nargs="+", required=True)
    a = p.parse_args(argv)
    src, dst = Path(a.input), Path(a.output)
    if not src.is_file():
        sys.exit(f"missing input manifest: {src}")
    if dst.exists():
        sys.exit(f"refusing to overwrite: {dst}")
    with src.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    if not fields or "alias" not in fields or "split" not in fields:
        sys.exit("manifest must contain alias and split columns")
    if any(r["split"] != a.split for r in rows):
        sys.exit(f"input manifest must contain only split {a.split!r}")
    aliases = {r["alias"] for r in rows}
    missing = set(a.exclude_locations) - aliases
    if missing:
        sys.exit(f"excluded aliases absent from manifest: {sorted(missing)}")
    kept = [r for r in rows if r["alias"] not in set(a.exclude_locations)]
    if not kept:
        sys.exit("no manifest rows remain after exclusion")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(kept)
    print(f"{len(kept)} rows, {len({r['alias'] for r in kept})} locations -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
