"""
Build the fix-plan 3.7 ablation table (val only) from the outputs of
eval_nodes_val.py and eval_paths_oracle.py (one paths run per variant).

    python scripts/build_ablation_table.py --variants gnn_v3 mlp_v3 gnnres_v3 gnnas_v3 gnnase_v3 gnnases_v3 \
        --nodes_prefix results/tables/phase3_val_nodes_ablation \
        --paths_prefix results/tables/phase3_val_paths_ --out results/tables/phase3_val_ablation_table.csv

Per variant: node AUROC / PR-AUC / MAE / Brier (mean ± std over seeds) and the
paired Δ vs the CNN-only baseline (per-seed location-bootstrap CI and Wilcoxon p,
reported as the range over seeds); path success, true hazard length and median
relative regret (mean ± std over seeds) and the paired Δ vs baseline. Also the
same path metrics without the misregistered val location (K016), computed as a
pair-weighted mean over the remaining locations.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDE = "Canyon Walls_059382"   # K016
SEEDS = (42, 123, 7)


def _rng(vals, fmt="{:+.4f}"):
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if np.isclose(lo, hi) else f"{fmt.format(lo)} to {fmt.format(hi)}"


def node_rows(prefix: str, variant: str) -> dict:
    summ = pd.read_csv(f"{prefix}_summary.csv")
    paired = pd.read_csv(f"{prefix}_paired.csv")
    out = {}
    for met in ("auroc", "prauc", "mae", "brier"):
        r = summ[(summ.model == variant) & (summ.metric == met)].iloc[0]
        out[f"node_{met}"] = f"{r['mean']:.4f} ± {r['std']:.4f}"
        out["_base_node_" + met] = r["baseline"]
        if met in ("auroc", "prauc"):
            p = paired[(paired.model == variant) & (paired.metric == met)]
            out[f"node_d{met}"] = f"{r['delta_mean']:+.4f}"
            out[f"node_d{met}_ci"] = "; ".join(f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(p.ci_lo, p.ci_hi))
            out[f"node_d{met}_p"] = _rng(list(p.wilcoxon_p_locations), "{:.3f}")
    return out


def path_rows(prefix: str, variant: str) -> dict:
    summ = pd.read_csv(f"{prefix}{variant}_summary.csv")
    paired = pd.read_csv(f"{prefix}{variant}_paired.csv")
    loc = pd.read_csv(f"{prefix}{variant}_per_location.csv")
    out = {}
    s = summ[summ.subset == "all"]
    seeds = [f"gnn_s{x}" for x in SEEDS]
    for met, stat in (("success", "mean"), ("hazard_len_m", "mean"), ("rel_regret", "median")):
        v = [s[(s.method == m) & (s.metric == met) & (s.stat == stat)].value.iloc[0] for m in seeds]
        b = s[(s.method == "baseline") & (s.metric == met) & (s.stat == stat)].value.iloc[0]
        out[f"path_{met}"] = f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"
        out[f"_base_path_{met}"] = b
        p = paired[(paired.subset == "all") & (paired.metric == met)
                   & paired.comparison.str.startswith("gnn_s")]
        if len(p):
            out[f"path_d{met}"] = f"{p.delta.mean():+.4f}"
            out[f"path_d{met}_ci"] = "; ".join(f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(p.ci_lo, p.ci_hi))
            out[f"path_d{met}_p"] = _rng(list(p.wilcoxon_p_locations), "{:.3f}")
    keep = loc[loc.alias != EXCLUDE]
    w = keep.n_pairs.to_numpy(float)
    for met in ("success", "hazard_len_m"):
        v = [np.average(keep[f"{m}|{met}"], weights=w) for m in seeds]
        out[f"noCW_path_{met}"] = f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"
        out[f"_base_noCW_path_{met}"] = np.average(keep[f"baseline|{met}"], weights=w)
        out[f"_planner_noCW_path_{met}"] = np.average(keep[f"planner|{met}"], weights=w)
        out[f"_oracle_noCW_path_{met}"] = np.average(keep[f"oracle|{met}"], weights=w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--nodes_prefix", required=True)
    ap.add_argument("--paths_prefix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite")
    rows = []
    for v in args.variants:
        r = {"variant": v}
        r.update(node_rows(args.nodes_prefix, v))
        r.update(path_rows(args.paths_prefix, v))
        rows.append(r)
    df = pd.DataFrame(rows)
    refs = {k: df[k].iloc[0] for k in df.columns if k.startswith("_")}
    df = df[[c for c in df.columns if not c.startswith("_")]]
    df.to_csv(out, index=False)
    print(df.T.to_string())
    print("\nreferences (identical across runs):")
    for k, val in refs.items():
        print(f"  {k}: {val:.4f}")


if __name__ == "__main__":
    main()
