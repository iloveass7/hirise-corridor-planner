"""
sensitivity_nodes.py — Node-level results vs the hazard limits (fix plan 6.1, node part).

Slope limit X ∈ {15, 20, 25, 30}°, roughness limit either fixed (Y = 2.0 m) or
scaled with X (Y = X / 10 m) — the roughness choice is a DECISION NEEDED, so both
are reported. For each setting the node truth (valid-pixel hazard fraction >= 0.5)
is recomputed in memory from the val slope/roughness/validity rasters on the
EXISTING superpixels (graph structure does not depend on labels, E006). Nothing
is written to data/.

Scorers: baseline (node-mean H_learned), GNN seeds (trained on legacy labels).
Metrics: AUROC, PR-AUC with location-bootstrap CIs, prevalence, Δ GNN − baseline.
Path metrics per setting (Phase 2 oracle, ~75 min each) are not run here.

Run from project root:
    python scripts/sensitivity_nodes.py --graph_dir data/processed/graphs_physical_v3 \
        --out results/tables/phase6_val_sensitivity_nodes.csv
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

from scripts.eval_nodes_val import ap_from_hist, score_hist
from scripts.evaluate_dem_v2 import auc_from_hist, boot_weights, ci, load_gnn
from src.data.dem_window import read_label_tile
from src.data.hazard_rule import compute_hazard_mask, load_hazard_rule, node_label_stats, with_limits
from src.models.gnn_variants import predict_nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--manifest", default="data/processed/tile_manifest_physical_v3_val.csv")
    ap.add_argument("--slopes", nargs="+", type=float, default=[15, 20, 25, 30])
    ap.add_argument("--gnn_ckpts", nargs="+", default=[
        "checkpoints/gnn_noleak_s42.pt", "checkpoints/gnn_noleak_s123.pt", "checkpoints/gnn_noleak_s7.pt"])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    base = load_hazard_rule("physical_v3")
    settings = {}
    for x in args.slopes:
        settings[f"s{x:g}_r2.0_fixed"] = with_limits(base, x, 2.0)
        settings[f"s{x:g}_r{x / 10:g}_scaled"] = with_limits(base, x, x / 10.0)
    settings = dict(sorted(settings.items()))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_gnn(PROJECT_ROOT / c, dev) for c in args.gnn_ckpts]
    with open(PROJECT_ROOT / args.manifest) as f:
        man = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}
    if any(r["split"] != "val" for r in man.values()):
        sys.exit("val only (fix plan rule 3)")

    st = {k: [] for k in ["baseline", *[f"gnn{i}" for i in range(len(models))], "alias", *settings]}
    for f in sorted((PROJECT_ROOT / args.graph_dir / "val").glob("*.pt")):
        d = torch.load(str(f), weights_only=False)
        r = man[f.stem]
        a, rr, cc = r["alias"], int(r["row"]), int(r["col"])
        slope, rough = read_label_tile(a, "slope", rr, cc), read_label_tile(a, "roughness", rr, cc)
        valid = read_label_tile(a, "validity", rr, cc).astype(bool)
        pm, n = d.pixel_membership.numpy(), d.x.shape[0]
        fr = {}
        for k, rule in settings.items():
            haz = compute_hazard_mask(slope, rough, valid, rule)
            fr[k] = node_label_stats(pm, np.zeros_like(slope), haz, valid, n)["y_haz_frac"]
        keep = np.isfinite(fr[next(iter(fr))])
        for k in settings:
            st[k].append(fr[k][keep] >= base.node_hazard_fraction)
        st["baseline"].append(d.x[:, 5].numpy().astype(np.float64)[keep])
        for i, m in enumerate(models):
            st[f"gnn{i}"].append(predict_nodes(m, d, dev)[keep])
        st["alias"].append(np.full(keep.sum(), a, dtype=object))
    c = {k: np.concatenate(v) for k, v in st.items()}
    locs = sorted(set(c["alias"]))
    loc = np.array([locs.index(a) for a in c["alias"]])
    W = boot_weights(len(locs), args.n_boot, np.random.default_rng(0))
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = []
    for k in settings:
        y = c[k]
        res = {}
        for sc in ["baseline", *[f"gnn{i}" for i in range(len(models))]]:
            s = c[sc]
            pos = np.zeros((len(locs), 2048)); neg = np.zeros((len(locs), 2048))
            for l in range(len(locs)):
                pos[l], neg[l] = score_hist(s[loc == l], y[loc == l], 2048)
            res[sc] = {"auroc": roc_auc_score(y, s), "prauc": average_precision_score(y, s),
                       "auroc_b": auc_from_hist(W @ pos, W @ neg), "prauc_b": ap_from_hist(W @ pos, W @ neg)}
        g = [res[f"gnn{i}"] for i in range(len(models))]
        row = {"setting": k, "slope_limit_deg": settings[k].slope_limit_deg,
               "roughness_limit_m": settings[k].roughness_limit_m, "node_prevalence": float(y.mean())}
        for met in ("auroc", "prauc"):
            row[f"baseline_{met}"] = res["baseline"][met]
            row[f"baseline_{met}_ci"] = "[%.4f, %.4f]" % ci(res["baseline"][f"{met}_b"])
            row[f"gnn_{met}_mean"] = float(np.mean([x[met] for x in g]))
            row[f"gnn_{met}_std"] = float(np.std([x[met] for x in g], ddof=1))
            d = np.mean([x[f"{met}_b"] for x in g], axis=0) - res["baseline"][f"{met}_b"]
            row[f"delta_{met}_gnn_mean_minus_baseline"] = row[f"gnn_{met}_mean"] - row[f"baseline_{met}"]
            row[f"delta_{met}_ci"] = "[%.4f, %.4f]" % ci(d)
        rows.append(row)
        print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
