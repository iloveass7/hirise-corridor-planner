"""Post-hoc, read-only analysis of E024 per-pair tables (TRUE map only).

Question: if refinement were applied only to queries whose coarse superpixel path is NOT
hazard-free (a perfect, oracle trigger at query level), how much refinement is skipped and
what does it cost in success, path-cost regret and runtime, compared with always refining?
This is an UPPER BOUND for any real trigger: on the true map the check is exact.
"""
import glob
import sys

import numpy as np
import pandas as pd

root = sys.argv[1]
files = sorted(glob.glob(f"{root}/results/tables/way2_w0_plan_shard*of5_per_pair.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print("files", len(files), "pairs", len(df), "locations", df["alias"].nunique())
TILE_PX = 512 * 512


def boot_ci(per_loc, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(per_loc, float)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


for k in ["i", "iii"]:
    d = df[(df[f"{k}|found"] == 1) & (df[f"{k}_c|found"] == 1)].copy()
    ok = d[f"{k}|success"] == 1
    d["gated_success"] = np.where(ok, d[f"{k}|success"], d[f"{k}_c|success"])
    d["gated_rt"] = np.where(ok, d[f"{k}|runtime_s"], d[f"{k}_c|runtime_s"])
    d["gated_regret"] = np.where(ok, d[f"{k}|rel_regret"], d[f"{k}_c|rel_regret"])
    d["refined"] = (~ok).astype(float)
    loc = d.groupby("alias")
    print(f"\n=== planner {k}  (pairs with both found: {len(d)} of {len(df)})")
    print(f"n_hops median {d[f'{k}|n_hops'].median():.0f}  IQR "
          f"{d[f'{k}|n_hops'].quantile(.25):.0f}-{d[f'{k}|n_hops'].quantile(.75):.0f}")
    print(f"coarse success {d[f'{k}|success'].mean():.3f} | always-refine {d[f'{k}_c|success'].mean():.3f}"
          f" | gated {d['gated_success'].mean():.3f}")
    print(f"share of queries refined under gating {d['refined'].mean():.3f}  "
          f"per-location {loc['refined'].mean().round(3).to_dict()}")
    lo, hi = boot_ci(loc["refined"].mean().values)
    print(f"  location-bootstrap CI of refined share [{lo:.3f}, {hi:.3f}]")
    both = (d[f"{k}|success"] == 1) & (d[f"{k}_c|success"] == 0)
    print(f"coarse ok but corridor fails: {int(both.sum())} pairs")
    print(f"median rel. regret: coarse {d[f'{k}|rel_regret'].median():.3f}, always-refine "
          f"{d[f'{k}_c|rel_regret'].median():.3f}, gated {d['gated_regret'].median():.3f}; "
          f"on skipped (coarse-ok) pairs coarse regret median {d.loc[ok, f'{k}|rel_regret'].median():.3f} "
          f"p90 {d.loc[ok, f'{k}|rel_regret'].quantile(.9):.3f}")
    print(f"runtime mean ms: coarse {1e3*d[f'{k}|runtime_s'].mean():.2f}, always-refine "
          f"{1e3*d[f'{k}_c|runtime_s'].mean():.2f}, gated {1e3*d['gated_rt'].mean():.2f}")
    print(f"runtime median ms: coarse {1e3*d[f'{k}|runtime_s'].median():.2f}, always-refine "
          f"{1e3*d[f'{k}_c|runtime_s'].median():.2f}")
    cp = d[f"{k}_c|corridor_px"]
    print(f"corridor area px median {cp.median():.0f} ({cp.median()/TILE_PX:.1%} of tile), "
          f"mean {cp.mean():.0f} ({cp.mean()/TILE_PX:.1%})")
    for diff in ["easy", "hard"]:
        e = d[d["difficulty"] == diff]
        print(f"  {diff}: n {len(e)}, coarse success {e[f'{k}|success'].mean():.3f}, refined share "
              f"{e['refined'].mean():.3f}, gated {e['gated_success'].mean():.3f}, always {e[f'{k}_c|success'].mean():.3f}")

# Length vs cost on the pairs a perfect trigger would skip (coarse path already hazard-free).
for k in ["i", "iii"]:
    ok = df[k + "|success"] == 1
    print(k, "coarse-ok pairs", int(ok.sum()),
          "| coarse length_ratio median %.3f p90 %.3f" % (df.loc[ok, k + "|length_ratio"].median(), df.loc[ok, k + "|length_ratio"].quantile(.9)),
          "| refined on same pairs: length_ratio median %.3f, rel_regret median %.3f" % (df.loc[ok, k + "_c|length_ratio"].median(), df.loc[ok, k + "_c|rel_regret"].median()))
