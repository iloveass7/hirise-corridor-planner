"""
eval_uncertainty.py — Calibration and uncertainty quality on val (fix plan 4.2–4.4).

Scores (node level, v3 truth: hazard fraction of valid pixels >= 0.5):
  baseline  node-mean H_learned (single CNN, no uncertainty)
  ensemble  mean of the GNN seed checkpoints; uncertainty = sample std over seeds (4.2a)
  mc        MC dropout of one GNN checkpoint (--mc_ckpt, --mc_passes, no wall-clock
            early stop); uncertainty = std over passes (4.2c). BatchNorm stays in eval
            mode (src/uncertainty/mc_dropout.mc_dropout_mode); attention dropout is not
            sampled (docs/known_issues.md K011).

Calibration (4.3): temperature T on logit(p), fitted on val. Reported two ways:
  loo   — each location calibrated with T fitted on the OTHER val locations
          (honest estimate; val is also the evaluation set)
  full  — T fitted on all val (the T to carry forward to test)

Metrics (4.4): ECE (equal-count bins) + reliability diagram, Brier; sparsification
curve + AUSE (error = |p − truth|, remove most-uncertain first vs oracle order);
AUROC of uncertainty for wrong predictions (p >= 0.5 vs truth); per-location mean
uncertainty vs per-location AUROC.

Also writes the val uncertainty scale (99th percentile) used by the planner
penalty (4.1/4.5).

Run from project root:
    python scripts/eval_uncertainty.py --graph_dir data/processed/graphs_physical_v3 \
        --out_prefix results/tables/phase4_val_uncertainty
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

from scripts.evaluate_dem_v2 import load_gnn
from src.data.hazard_rule import node_hazard_truth, rule_for_graph
from src.models.gnn_variants import predict_nodes
from src.uncertainty.mc_dropout import MCDropoutEstimator
from src.uncertainty.uncertainty_eval import (
    ece_equal_count, ensemble_mean_std, fit_temperature, loo_location_temperature,
    sparsification, uncertainty_auroc,
)


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--gnn_ckpts", nargs="+", default=[
        "checkpoints/gnn_noleak_s42.pt", "checkpoints/gnn_noleak_s123.pt", "checkpoints/gnn_noleak_s7.pt"])
    ap.add_argument("--mc_ckpt", default="checkpoints/gnn_noleak_s42.pt")
    ap.add_argument("--mc_passes", type=int, default=10)
    ap.add_argument("--mc_seed", type=int, default=0)
    ap.add_argument("--n_bins", type=int, default=15)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--fig_prefix", default="results/figures/phase4_val")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.split == "test":
        sys.exit("fix plan rule 3: no development on the test split")
    prefix = _abs(args.out_prefix)
    if Path(f"{prefix}_summary.csv").exists() and not args.overwrite:
        sys.exit(f"Refusing to overwrite {prefix}_*")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    models = [load_gnn(_abs(c), dev) for c in args.gnn_ckpts]
    mc = MCDropoutEstimator(load_gnn(_abs(args.mc_ckpt), dev), n_passes=args.mc_passes, device=dev,
                            max_time_ms=float("inf"))
    torch.manual_seed(args.mc_seed)
    files = sorted((_abs(args.graph_dir) / args.split).glob("*.pt"))
    st = {k: [] for k in ("baseline", "ens_mean", "ens_std", "mc_mean", "mc_std", "y", "alias")}
    for f in files:
        d = torch.load(str(f), weights_only=False)
        rule = rule_for_graph(d)
        frac = d.y_haz_frac.numpy()
        keep = np.isfinite(frac)
        st["y"].append(node_hazard_truth(d.y.numpy(), frac, rule)[keep])
        st["baseline"].append(d.x[:, 5].numpy().astype(np.float64)[keep])
        m, s = ensemble_mean_std([predict_nodes(m_, d, dev) for m_ in models])
        st["ens_mean"].append(m[keep]); st["ens_std"].append(s[keep])
        out = mc.estimate_node_uncertainty(d)
        st["mc_mean"].append(out["risk_mean"].numpy().astype(np.float64)[keep])
        st["mc_std"].append(np.sqrt(out["risk_var"].numpy().astype(np.float64))[keep])
        st["alias"].append(np.full(keep.sum(), f.stem.rsplit("_r", 1)[0], dtype=object))
    c = {k: np.concatenate(v) for k, v in st.items()}
    y = c["y"].astype(bool)
    locs = sorted(set(c["alias"]))
    loc = np.array([locs.index(a) for a in c["alias"]])

    from sklearn.metrics import roc_auc_score
    rows, curves, per_loc = [], {}, []
    unc_of = {"baseline": None, "ensemble": c["ens_std"], "mc": c["mc_std"]}
    score_of = {"baseline": c["baseline"], "ensemble": c["ens_mean"], "mc": c["mc_mean"]}
    temps = {}
    for name, p in score_of.items():
        z = _logit(p)
        T_full = fit_temperature(z, y)
        loo_T, p_loo = loo_location_temperature(z, y, loc)
        temps[name] = {"full": T_full, "loo": {locs[k]: v for k, v in loo_T.items()}}
        for cal, q in (("raw", p), ("temp_loo", p_loo), ("temp_full_in_sample", 1 / (1 + np.exp(-z / T_full)))):
            ece, bins = ece_equal_count(q, y, args.n_bins)
            rows.append({"score": name, "calibration": cal, "auroc": roc_auc_score(y, q), "ece_equal_count": ece,
                         "brier": float(np.mean((q - y) ** 2)), "T_full": T_full, "n_nodes": int(y.size)})
            curves[(name, cal)] = bins
        u = unc_of[name]
        if u is not None:
            err = np.abs(p_loo - y)
            sp = sparsification(err, u)
            wrong = (p_loo >= 0.5) != y
            rows[-2].update(ause=sp["ause"], unc_auroc_wrong=uncertainty_auroc(u, wrong),
                            unc_mean=float(u.mean()), unc_p99=float(np.quantile(u, 0.99)),
                            unc_max=float(u.max()))
            curves[(name, "sparsification")] = sp
            for l, a in enumerate(locs):
                m = loc == l
                per_loc.append({"score": name, "alias": a, "mean_uncertainty": float(u[m].mean()),
                                "auroc": roc_auc_score(y[m], p[m]) if 0 < y[m].sum() < m.sum() else float("nan"),
                                "prevalence": float(y[m].mean()), "n_nodes": int(m.sum())})

    def write(path, rs):
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rs)
    write(Path(f"{prefix}_summary.csv"), rows)
    write(Path(f"{prefix}_per_location.csv"), per_loc)
    from scipy.stats import spearmanr
    corr = {}
    for name in ("ensemble", "mc"):
        pl = [r for r in per_loc if r["score"] == name]
        rho, pv = spearmanr([r["mean_uncertainty"] for r in pl], [r["auroc"] for r in pl])
        corr[name] = {"spearman_rho": float(rho), "p": float(pv), "n_locations": len(pl)}
    scale = {"ensemble_std_p99": float(np.quantile(c["ens_std"], 0.99)),
             "mc_std_p99": float(np.quantile(c["mc_std"], 0.99))}
    with open(f"{prefix}_meta.json", "w") as fh:
        json.dump({"args": vars(args), "temperatures": temps, "uncertainty_scale_val": scale,
                   "per_location_unc_vs_auroc": corr, "locations": locs, "n_nodes": int(y.size),
                   "runtime_s": round(time.time() - t0, 1), "code": "uncommitted working tree"},
                  fh, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_prefix = _abs(args.fig_prefix)
    fig_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, name in zip(axes, score_of):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        for cal, mk in (("raw", "o-"), ("temp_loo", "s-")):
            b = curves[(name, cal)]
            ax.plot(b["confidence"], b["frequency"], mk, ms=3, label=cal)
        ax.set(title=name, xlabel="mean predicted probability", ylabel="hazard frequency")
        ax.legend()
    fig.tight_layout(); fig.savefig(f"{fig_prefix}_reliability.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name in ("ensemble", "mc"):
        sp = curves[(name, "sparsification")]
        ax.plot(sp["fractions"], sp["curve"], label=f"{name} (AUSE {sp['ause']:.4f})")
        ax.plot(sp["fractions"], sp["oracle"], "--", label=f"{name} oracle")
    ax.set(xlabel="fraction of most-uncertain nodes removed", ylabel="mean |p − truth|")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{fig_prefix}_sparsification.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for name in ("ensemble", "mc"):
        pl = [r for r in per_loc if r["score"] == name]
        ax.scatter([r["mean_uncertainty"] for r in pl], [r["auroc"] for r in pl], label=name)
    ax.set(xlabel="per-location mean uncertainty (std)", ylabel="per-location AUROC")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{fig_prefix}_unc_vs_auroc.png", dpi=130); plt.close(fig)

    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("scale", scale, "| corr", corr, f"| {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
