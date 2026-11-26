"""
choose_threshold.py — Decision threshold on calibrated predictions, chosen on val
(fix plan 6.2; replaces the hard-coded 0.7).

Rule (written down before looking at results): on temperature-calibrated
probabilities, choose the HIGHEST threshold t such that node recall >= target
(default 0.90 — DECISION NEEDED, owner to confirm). Reported two ways:
  pooled     t from all val nodes pooled
  per-location-min  the smallest of the per-location thresholds, so EVERY val
             location reaches the target recall
For each: recall and false-positive rate per location at t.

Scores: baseline (node-mean H_learned) and the GNN seed ensemble mean; each is
calibrated with a temperature fitted on all val (the T carried to test) — the
threshold is defined on that calibrated scale.

Run from project root:
    python scripts/choose_threshold.py --graph_dir data/processed/graphs_physical_v3 \
        --target_recall 0.90 --out results/tables/phase6_val_threshold.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_dem_v2 import load_gnn
from src.data.hazard_rule import node_hazard_truth, rule_for_graph
from src.models.gnn_variants import predict_nodes
from src.uncertainty.uncertainty_eval import ensemble_mean_std, fit_temperature, threshold_for_recall


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--gnn_ckpts", nargs="+", default=[
        "checkpoints/gnn_noleak_s42.pt", "checkpoints/gnn_noleak_s123.pt", "checkpoints/gnn_noleak_s7.pt"])
    ap.add_argument("--target_recall", type=float, default=0.90)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.split == "test":
        sys.exit("fix plan rule 3: thresholds are chosen on val only")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_gnn(PROJECT_ROOT / c, dev) for c in args.gnn_ckpts]
    st = {"baseline": [], "ensemble": [], "y": [], "alias": []}
    for f in sorted((PROJECT_ROOT / args.graph_dir / args.split).glob("*.pt")):
        d = torch.load(str(f), weights_only=False)
        frac = d.y_haz_frac.numpy()
        keep = np.isfinite(frac)
        st["y"].append(node_hazard_truth(d.y.numpy(), frac, rule_for_graph(d))[keep])
        st["baseline"].append(d.x[:, 5].numpy().astype(np.float64)[keep])
        st["ensemble"].append(ensemble_mean_std([predict_nodes(m, d, dev) for m in models])[0][keep])
        st["alias"].append(np.full(keep.sum(), f.stem.rsplit("_r", 1)[0], dtype=object))
    c = {k: np.concatenate(v) for k, v in st.items()}
    y = c["y"].astype(bool)
    locs = sorted(set(c["alias"]))
    rows, meta = [], {"target_recall": args.target_recall, "locations": locs}
    for name in ("baseline", "ensemble"):
        z = _logit(c[name])
        T = fit_temperature(z, y)
        p = 1 / (1 + np.exp(-z / T))
        t_pool, r_pool = threshold_for_recall(p, y, args.target_recall)
        per = {a: threshold_for_recall(p[c["alias"] == a], y[c["alias"] == a], args.target_recall)[0]
               for a in locs if y[c["alias"] == a].any()}
        t_min = min(per.values())
        meta[name] = {"temperature": T, "t_pooled": t_pool, "recall_pooled": r_pool,
                      "t_per_location": per, "t_per_location_min": t_min}
        for rule_name, t in (("pooled", t_pool), ("per_location_min", t_min)):
            for a in ["ALL"] + locs:
                m = np.ones_like(y) if a == "ALL" else (c["alias"] == a)
                pred = p[m] >= t
                yy = y[m]
                rows.append({"score": name, "rule": rule_name, "threshold_calibrated": round(t, 6),
                             "threshold_raw_prob": round(float(1 / (1 + np.exp(-T * np.log(t / (1 - t))))), 6),
                             "temperature": round(T, 4), "alias": a,
                             "recall": float((pred & yy).sum() / max(yy.sum(), 1)),
                             "fpr": float((pred & ~yy).sum() / max((~yy).sum(), 1)),
                             "precision": float((pred & yy).sum() / max(pred.sum(), 1)),
                             "prevalence": float(yy.mean()), "n_nodes": int(m.sum())})
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out.with_suffix(".json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    for r in rows:
        if r["alias"] == "ALL":
            print(r)
    print("->", out)


if __name__ == "__main__":
    main()
