"""
k028_partition_check.py — K028: map effect vs partition effect of the CNN retrain (val only).

2 × 2 design on the val split:
    map       ∈ {old = cnn_epoch_0007.pt, new = cnn_v3clean_s42_best.pt}
    partition ∈ {old = graphs_physical_v3 (SLIC from the old map),
                 new = graphs_v3cnn       (SLIC from the new map)}
Score of a node = mean CNN probability over the node's pixels (= node feature 5,
src/graph/node_features.py). Truth = the partition's own v3 node truth
(y_haz_frac >= 0.5, nodes without valid pixels dropped), as in eval_nodes_val.py.
Metrics = per-location and pooled AUROC / PR-AUC from the same 4096-bin histograms
as eval_nodes_val.py. The diagonal cells must reproduce the graphs' stored x[:, 5]
(checked and reported as max |Δ|).

Run from project root:
    python scripts/k028_partition_check.py --out_prefix results/tables/k028_partition_check
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_dem_v2 import auc_from_hist
from scripts.eval_nodes_val import ap_from_hist, score_hist
from src.data.hazard_rule import node_hazard_truth, rule_for_graph
from src.models.risk_model import build_risk_model

MAPS = {"old": "checkpoints/cnn_epoch_0007.pt", "new": "checkpoints/cnn_v3clean_s42_best.pt"}
PARTS = {"old": "data/processed/graphs_physical_v3", "new": "data/processed/graphs_v3cnn"}


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_cnn(path, dev):
    m = build_risk_model()
    m.load_state_dict(torch.load(str(_abs(path)), map_location="cpu", weights_only=False)["model"])
    return m.eval().to(dev)


def node_means(h, membership, n_nodes):
    lab = membership.astype(np.int64).ravel()
    s = np.bincount(lab, weights=h.astype(np.float64).ravel(), minlength=n_nodes)
    c = np.bincount(lab, minlength=n_nodes)
    return s / np.maximum(c, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/tile_manifest_physical_v3_val.csv")
    ap.add_argument("--n_bins", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None, help="first N tiles (smoke run)")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    out_csv = Path(f"{_abs(args.out_prefix)}_per_location.csv")
    if out_csv.exists():
        sys.exit(f"Refusing to overwrite {out_csv}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    recs = list(csv.DictReader(open(_abs(args.manifest))))
    if any(r["split"] != "val" for r in recs):
        sys.exit("val only")
    recs = recs[: args.limit] if args.limit else recs
    cnns = {k: load_cnn(p, dev) for k, p in MAPS.items()}

    cells = [(m, p) for m in MAPS for p in PARTS]
    score = {c: [] for c in cells}
    truth = {p: [] for p in PARTS}
    loc = {p: [] for p in PARTS}
    n_nodes = {p: 0 for p in PARTS}
    stored_diff = {p: 0.0 for p in PARTS}
    aliases = sorted({r["alias"] for r in recs})
    for r in recs:
        stem = f'{r["alias"]}_r{r["row"]}_c{r["col"]}.pt'
        img = np.load(r["image_npy"]).astype(np.float32)
        x = torch.from_numpy(img)[None, None].to(dev)
        with torch.no_grad():
            h = {k: m(x)[0, 0].cpu().numpy() for k, m in cnns.items()}
        for p, gdir in PARTS.items():
            d = torch.load(str(_abs(gdir) / "val" / stem), weights_only=False)
            frac = d.y_haz_frac.numpy().astype(np.float64)
            keep = np.isfinite(frac)
            truth[p].append(node_hazard_truth(d.y.numpy(), frac, rule_for_graph(d))[keep])
            loc[p].append(np.full(keep.sum(), aliases.index(r["alias"])))
            n_nodes[p] += d.num_nodes
            for m in MAPS:
                s = node_means(h[m], d.pixel_membership.numpy(), d.num_nodes)
                if m == p:  # diagonal: must equal the stored feature 5
                    stored_diff[p] = max(stored_diff[p],
                                         float(np.abs(s - d.x[:, 5].numpy()).max()))
                score[(m, p)].append(s[keep])

    nL = len(aliases)
    rows, summary = [], {}
    for m, p in cells:
        s = np.concatenate(score[(m, p)])
        y = np.concatenate(truth[p]).astype(bool)
        lc = np.concatenate(loc[p])
        pos = np.zeros((nL, args.n_bins)); neg = np.zeros((nL, args.n_bins))
        for l in range(nL):
            pos[l], neg[l] = score_hist(s[lc == l], y[lc == l], args.n_bins)
        au, pr = auc_from_hist(pos, neg), ap_from_hist(pos, neg)
        for l, a in enumerate(aliases):
            rows.append({"map": m, "partition": p, "alias": a, "n_nodes": int((lc == l).sum()),
                         "n_pos": int(pos[l].sum()), "prevalence": float(pos[l].sum() / max((lc == l).sum(), 1)),
                         "auroc": float(au[l]), "prauc": float(pr[l]),
                         "mean_score": float(s[lc == l].mean())})
        summary[f"map_{m}__part_{p}"] = {
            "pooled_auroc": float(auc_from_hist(pos.sum(0), neg.sum(0))),
            "pooled_prauc": float(ap_from_hist(pos.sum(0), neg.sum(0))),
            "mean_loc_auroc": float(np.mean(au)), "mean_loc_prauc": float(np.mean(pr))}

    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    meta = {"args": vars(args), "maps": MAPS, "partitions": PARTS, "n_tiles": len(recs),
            "n_nodes_total": n_nodes, "stored_feature5_max_abs_diff": stored_diff,
            "summary": summary, "minutes": (time.time() - t0) / 60}
    with open(f"{_abs(args.out_prefix)}_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"{len(recs)} tiles, {meta['minutes']:.1f} min; stored x[:,5] max |Δ|: {stored_diff}")
    for k, v in summary.items():
        print(f"{k:24s} " + "  ".join(f"{a} {b:.4f}" for a, b in v.items()))
    print(f"{'alias':22s} " + " ".join(f"{m}/{p}".rjust(15) for m, p in cells) + "   (AUROC | PR-AUC)")
    for a in aliases:
        vals = {(r["map"], r["partition"]): r for r in rows if r["alias"] == a}
        print(f"{a:22s} " + " ".join(f'{vals[c]["auroc"]:.3f}|{vals[c]["prauc"]:.3f}'.rjust(15) for c in cells))


if __name__ == "__main__":
    main()
