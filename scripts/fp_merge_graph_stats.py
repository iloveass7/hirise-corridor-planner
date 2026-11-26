"""
fp_merge_graph_stats.py
-----------------------
One combined per-tile graph-stats csv for a finished graph build (final-pipeline val runner,
scripts/run_final_pipeline_val.sh), plus a coverage check.

precompute_graphs.py writes its stats csv once at the end of a run and, when the csv already exists
(a resumed build), writes <stem>_resume<n>.csv instead. So after a restart the per-tile rows are split
over several files, and graphs written by a run that was killed before its end have no row at all.
This script:
  1. checks that <graph_dir>/<split>/ holds exactly one .pt per manifest row of <split> (exit 1 and name
     the missing / extra stems otherwise, e.g. tiles precompute logged as failed);
  2. takes the union of rows of <stats_csv> and <stats_csv stem>_resume<n>.csv (n ascending; header from
     the first file, columns first seen in later files appended; a stem seen twice keeps the later row);
  3. fills a stem without a csv row from the graph_stats stored in its .pt, flattened like precompute
     (dict values -> <key>_<subkey>), plus stem and split;
  4. writes <out> with a last column stats_source in {csv, pt}, rows in manifest order.
<out> is derived from the inputs: an existing <out> with identical content is left alone; one with
different content is never overwritten (exit 1).

Run from project root:
    python scripts/fp_merge_graph_stats.py --graph_dir data/processed/graphs_A_ad_s1p0 --split val \
        --manifest data/processed/tile_manifest_physical_v3_val.csv \
        --out data/processed/graphs_A_ad_s1p0/graph_stats_val_combined.csv
"""

import argparse
import csv
import io
import os
import re
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _flatten(stats):
    flat = {}
    for k, v in stats.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                flat[f"{k}_{k2}"] = v2
        else:
            flat[k] = v
    return flat


def stats_files(stats_csv):
    stats_csv = Path(stats_csv)
    pat = re.compile(re.escape(stats_csv.stem) + r"_resume(\d+)" + re.escape(stats_csv.suffix))
    resumes = sorted(((int(m.group(1)), f) for f in stats_csv.parent.iterdir() if (m := pat.fullmatch(f.name))),
                     key=lambda t: t[0])
    files = ([stats_csv] if stats_csv.exists() else []) + [f for _, f in resumes]
    return files


def build_parser():
    ap = argparse.ArgumentParser(description="Combine (resumed) graph-stats csvs and check build coverage.")
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--manifest", required=True, help="manifest whose <split> rows the build must cover")
    ap.add_argument("--stats_csv", default=None, help="precompute --stats_csv (default <graph_dir>/graph_stats_<split>.csv)")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    gdir = _abs(args.graph_dir)
    stats_csv = _abs(args.stats_csv) if args.stats_csv else gdir / f"graph_stats_{args.split}.csv"
    out = _abs(args.out)

    with open(_abs(args.manifest), newline="") as fh:
        order = [f"{r['alias']}_r{r['row']}_c{r['col']}" for r in csv.DictReader(fh) if r.get("split") == args.split]
    expected = set(order)
    if not expected:
        sys.exit(f"manifest {args.manifest} has no rows with split {args.split!r}")
    on_disk = {f.stem for f in (gdir / args.split).glob("*.pt")}
    missing, extra = sorted(expected - on_disk), sorted(on_disk - expected)
    if missing or extra:
        sys.exit(f"coverage: {gdir / args.split} has {len(on_disk)} graphs for {len(expected)} manifest rows; "
                 f"{len(missing)} missing (e.g. {missing[:5]}), {len(extra)} not in the manifest (e.g. {extra[:5]})")

    files = stats_files(stats_csv)
    fields, rows, dup = [], {}, 0
    for f in files:
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            fields += [c for c in (rd.fieldnames or []) if c not in fields]
            for r in rd:
                s = r.get("stem", "")
                if s not in expected:
                    sys.exit(f"{f}: stem {s!r} is not a {args.split} row of {args.manifest}")
                if r.get("split", args.split) != args.split:
                    sys.exit(f"{f}: stem {s} has split {r.get('split')!r}")
                dup += s in rows
                rows[s] = {**r, "stats_source": "csv"}
    filled = [s for s in order if s not in rows]
    if filled:
        import torch
        for s in filled:
            d = torch.load(str(gdir / args.split / f"{s}.pt"), weights_only=False)
            r = _flatten(dict(getattr(d, "graph_stats", None) or {}))
            r["stem"], r["split"] = s, args.split
            fields += [c for c in r if c not in fields]
            rows[s] = {**r, "stats_source": "pt"}
    fields = [c for c in fields if c != "stats_source"] + ["stats_source"]

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, restval="", lineterminator="\r\n")
    w.writeheader()
    for s in order:
        w.writerow(rows[s])
    text = buf.getvalue()
    if out.exists():
        if out.read_bytes() == text.encode("utf-8"):
            print(f"{out} exists with identical content (left unchanged)")
            return
        sys.exit(f"refused: {out} exists with different content (not overwritten)")
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    print(f"stats files: {[f.name for f in files]}; rows from csv {len(order) - len(filled)}, "
          f"filled from .pt {len(filled)}, stems seen twice {dup}")
    print(f"wrote {out}: {len(order)} rows, {len(fields)} columns")


if __name__ == "__main__":
    main()
