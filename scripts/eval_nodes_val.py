"""
eval_nodes_val.py — Node-level metrics on val graphs (fix plan 3.7 ablation table).

Truth: the graphs' hazard rule (physical_v3: hazardous-pixel fraction of the
node's VALID pixels >= 0.5; nodes without valid pixels dropped).
Scorers: baseline = node-mean H_learned (x[:, 5]) and any number of models,
each given as  name=ckpt1,ckpt2,...  (one checkpoint per training seed).

Metrics per scorer: AUROC, PR-AUC (average precision; prevalence shown),
MAE vs the soft hazard fraction, Brier vs the binary truth. Location bootstrap
95 % CIs (histogram AUROC / AP, same resamples for every scorer → paired
deltas), Wilcoxon over per-location values, mean ± std over seeds.

Run from project root:
    python scripts/eval_nodes_val.py --graph_dir data/processed/graphs_physical_v3 \
        --models gnn=checkpoints/gnn_noleak_s42.pt,checkpoints/gnn_noleak_s123.pt,checkpoints/gnn_noleak_s7.pt \
        --out_prefix results/tables/phase3_val_nodes_E002-4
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

from scripts.evaluate_dem_v2 import auc_from_hist, boot_weights, ci, load_gnn, wilcoxon_p
from src.data.hazard_rule import node_hazard_truth, rule_for_graph
from src.models.gnn_variants import predict_nodes


def score_hist(scores, labels, n_bins):
    b = np.clip((np.clip(scores, 0, 1) * n_bins).astype(np.int64), 0, n_bins - 1)
    lab = np.asarray(labels, bool)
    return (np.bincount(b[lab], minlength=n_bins).astype(float),
            np.bincount(b[~lab], minlength=n_bins).astype(float))


def ap_from_hist(pos, neg):
    """Average precision from score histograms (..., n_bins); ties within a bin grouped."""
    tp = np.cumsum(pos[..., ::-1], -1)
    fp = np.cumsum(neg[..., ::-1], -1)
    P = tp[..., -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.nan_to_num(tp / (tp + fp))
        rec = tp / P
    drec = np.diff(np.concatenate([np.zeros_like(rec[..., :1]), rec], -1), axis=-1)
    return (drec * prec).sum(-1)


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--models", nargs="*", default=[], help="name=ckpt1,ckpt2,...")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--n_bins", type=int, default=4096)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.split == "test":
        sys.exit("fix plan rule 3: no development on the test split")
    prefix = _abs(args.out_prefix)
    outs = {k: Path(f"{prefix}_{k}.csv") for k in ("node", "summary", "paired", "per_location")}
    if any(p.exists() for p in outs.values()) and not args.overwrite:
        sys.exit(f"Refusing to overwrite {prefix}_*")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    models = {}
    for spec in args.models:
        name, ckpts = spec.split("=", 1)
        for i, c in enumerate(ckpts.split(",")):
            models[f"{name}#{i}"] = (name, c, load_gnn(_abs(c), dev))

    files = sorted((_abs(args.graph_dir) / args.split).glob("*.pt"))
    store = {k: [] for k in ["baseline", *models, "frac", "truth", "loc"]}
    rule_name = None
    for f in files:
        d = torch.load(str(f), weights_only=False)
        rule = rule_for_graph(d)
        rule_name = rule_name or rule.name
        if rule.name != rule_name:
            sys.exit("graphs mix hazard rules")
        frac = getattr(d, "y_haz_frac", None)
        frac = frac.numpy().astype(np.float64) if frac is not None else d.y.numpy().astype(np.float64)
        keep = np.isfinite(frac)
        store["frac"].append(frac[keep])
        store["truth"].append(node_hazard_truth(d.y.numpy(), frac, rule)[keep])
        store["loc"].append(np.full(keep.sum(), -1))
        store["baseline"].append(d.x[:, 5].numpy().astype(np.float64)[keep])
        for k, (_, _, m) in models.items():
            store[k].append(predict_nodes(m, d, dev)[keep])
        store.setdefault("alias", []).append(f.stem.rsplit("_r", 1)[0])
    locs = sorted(set(store["alias"]))
    for i, a in enumerate(store["alias"]):
        store["loc"][i][:] = locs.index(a)
    cat = {k: np.concatenate(v) for k, v in store.items() if k != "alias"}
    loc, y, frac, nL = cat["loc"], cat["truth"].astype(bool), cat["frac"], len(locs)
    W = boot_weights(nL, args.n_boot, np.random.default_rng(args.boot_seed))

    from sklearn.metrics import average_precision_score, roc_auc_score
    scorers = ["baseline", *models]
    stats = {}
    for k in scorers:
        s = cat[k]
        pos = np.zeros((nL, args.n_bins)); neg = np.zeros((nL, args.n_bins))
        for l in range(nL):
            pos[l], neg[l] = score_hist(s[loc == l], y[loc == l], args.n_bins)
        mae_s = np.bincount(loc, weights=np.abs(s - frac), minlength=nL)
        bri_s = np.bincount(loc, weights=(s - y) ** 2, minlength=nL)
        cnt = np.bincount(loc, minlength=nL).astype(float)
        stats[k] = dict(
            auroc=roc_auc_score(y, s), prauc=average_precision_score(y, s),
            mae=float(np.abs(s - frac).mean()), brier=float(((s - y) ** 2).mean()),
            boot=dict(auroc=auc_from_hist(W @ pos, W @ neg), prauc=ap_from_hist(W @ pos, W @ neg),
                      mae=(W @ mae_s) / (W @ cnt), brier=(W @ bri_s) / (W @ cnt)),
            loc=dict(auroc=auc_from_hist(pos, neg), prauc=ap_from_hist(pos, neg),
                     mae=mae_s / cnt, brier=bri_s / cnt))

    node_rows, per_loc, paired, summary = [], [], [], []
    for k in scorers:
        name, ck = (k, "") if k == "baseline" else (models[k][0], models[k][1])
        for met in ("auroc", "prauc", "mae", "brier"):
            lo, hi = ci(stats[k]["boot"][met])
            node_rows.append({"scorer": k, "model": name, "ckpt": ck, "metric": met,
                              "value": stats[k][met], "ci_lo": lo, "ci_hi": hi,
                              "n_nodes": int(y.size), "prevalence": float(y.mean())})
            for l, a in enumerate(locs):
                per_loc.append({"scorer": k, "alias": a, "metric": met, "value": float(stats[k]["loc"][met][l]),
                                "n_nodes": int((loc == l).sum()), "prevalence": float(y[loc == l].mean())})
            if k != "baseline":
                d = stats[k]["boot"][met] - stats["baseline"]["boot"][met]
                lo, hi = ci(d)
                paired.append({"comparison": f"{k} - baseline", "model": name, "ckpt": ck, "metric": met,
                               "delta": stats[k][met] - stats["baseline"][met], "ci_lo": lo, "ci_hi": hi,
                               "wilcoxon_p_locations": wilcoxon_p(stats[k]["loc"][met] - stats["baseline"]["loc"][met]),
                               "n_locations": nL})
    for name in dict.fromkeys(v[0] for v in models.values()):
        ks = [k for k, v in models.items() if v[0] == name]
        for met in ("auroc", "prauc", "mae", "brier"):
            vals = [stats[k][met] for k in ks]
            deltas = [stats[k][met] - stats["baseline"][met] for k in ks]
            summary.append({"model": name, "metric": met, "n_seeds": len(ks), "mean": float(np.mean(vals)),
                            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                            "baseline": stats["baseline"][met], "delta_mean": float(np.mean(deltas)),
                            "delta_std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0})

    def write(path, rs):
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rs)
    write(outs["node"], node_rows)
    write(outs["per_location"], per_loc)
    if paired:
        write(outs["paired"], paired)
        write(outs["summary"], summary)
    with open(f"{prefix}_meta.json", "w") as fh:
        json.dump({"args": vars(args), "hazard_rule": rule_name, "locations": locs, "n_nodes": int(y.size),
                   "prevalence": float(y.mean()), "runtime_s": round(time.time() - t0, 1),
                   "code": "uncommitted working tree"}, fh, indent=2)
    for r in node_rows:
        if r["scorer"] == "baseline" or r["scorer"].endswith("#0"):
            print(f"{r['scorer']:14s} {r['metric']:6s} {r['value']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")
    for r in summary:
        print(f"{r['model']} {r['metric']}: {r['mean']:.4f} ± {r['std']:.4f} (baseline {r['baseline']:.4f}; "
              f"delta {r['delta_mean']:+.4f} ± {r['delta_std']:.4f})")
    print(f"{y.size} nodes, prevalence {y.mean():.4f}, {nL} locations, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
