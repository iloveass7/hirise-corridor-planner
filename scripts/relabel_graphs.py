"""
relabel_graphs.py — Copy precomputed graphs with new node labels.

Graph structure (SLIC, node features, edges) of graphs_noleak_e7 depends only
on the image and H_learned (use_target_for_slic=False, E001), never on the DEM
label. A new hazard rule therefore changes only the node labels. This script
loads each graph from --src_dir/<split>, sets y / y_haz_frac / valid_frac from
the tiles of a relabelled manifest using VALID pixels only
(src.graph.graph_builder.attach_node_labels) and saves it to --out_dir/<split>.

Equivalence with a full rebuild is checked separately by rebuilding a sample
with scripts/precompute_graphs.py --manifest ... and comparing (fix plan 0.7).

Run from project root:
    python scripts/relabel_graphs.py --split val \
        --src_dir data/processed/graphs_noleak_e7 \
        --manifest data/processed/tile_manifest_physical_v3_val.csv \
        --out_dir data/processed/graphs_physical_v3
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

from src.data.hazard_rule import load_hazard_rule
from src.graph.graph_builder import attach_node_labels


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--src_dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src = _abs(args.src_dir) / args.split
    out = _abs(args.out_dir) / args.split
    if out.resolve() == src.resolve():
        sys.exit("Refusing to write into the source graph directory")
    out.mkdir(parents=True, exist_ok=True)
    with open(_abs(args.manifest)) as f:
        man = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}

    files = sorted(src.glob("*.pt"))
    t0, n_done, n_skip, no_valid_nodes, n_nodes = time.time(), 0, 0, 0, 0
    for f in files:
        dst = out / f.name
        if dst.exists() and not args.overwrite:
            n_skip += 1
            continue
        rec = man[f.stem]
        rule = load_hazard_rule(rec.get("hazard_rule") or "legacy_v2")
        risk = np.load(rec["risk_npy"]).astype(np.float32)
        hazard = np.load(rec["hazard_npy"])
        valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
        data = torch.load(str(f), weights_only=False)
        attach_node_labels(data, risk, hazard, valid, rule)
        data.graph_stats["relabelled_from"] = str(Path(args.src_dir) / args.split)
        no_valid_nodes += data.graph_stats["n_nodes_no_valid"]
        n_nodes += int(data.x.shape[0])
        torch.save(data, str(dst))
        n_done += 1
    print(f"{n_done} relabelled, {n_skip} skipped (exist), {len(files)} source graphs; "
          f"nodes {n_nodes}, nodes without valid pixels {no_valid_nodes}; "
          f"{(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
