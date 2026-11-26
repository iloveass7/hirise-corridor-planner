"""Read-only analysis for the two paper files (2026-11-25).

Reads stored E033 (test) and E045 (val) per-pair shards and graph stats. Plans nothing and
trains nothing. Every number it prints is a descriptive, post-hoc statistic that is not in
the experiment registry. Same location bootstrap design as the registry (2,000 resamples of
locations, default_rng(0), sorted alias order).

Run:  python docs/papers/paper_analysis_readonly.py
"""
import glob, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

T = "results/tables/"
COLS = (["pair_id", "stem", "alias", "difficulty", "px|haz_mean_prob"] +
        [f"{k}|{m}" for k in ("oracle", "px", "sp_k1", "grid_k1")
         for m in ("success", "expansions", "length_m", "area_px", "cost_true", "search_s", "hazard_len_m")])


def load(prefix):
    fs = sorted(glob.glob(f"{T}{prefix}_shard*of5_per_pair.csv"))
    assert len(fs) == 5, (prefix, fs)
    return pd.concat([pd.read_csv(f, usecols=COLS) for f in fs], ignore_index=True)


def boot(d, col, n=2000):
    g = d.groupby("alias")[col].agg(["sum", "count"]).sort_index()
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    idx = np.random.default_rng(0).integers(0, len(g), size=(n, len(g)))
    W = np.stack([np.bincount(r, minlength=len(g)) for r in idx]).astype(float)
    b = (W @ s) / (W @ c)
    per = s / c
    p = wilcoxon(per).pvalue if np.any(per != 0) else float("nan")
    return s.sum() / c.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5), per.mean(), int((per > 0).sum()), len(per), p


def line(name, r):
    print(f"{name:34s} pooled {r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}]  site-mean {r[3]:+.4f}  >0 at {r[4]}/{r[5]}  Wilcoxon p {r[6]:.4f}")


def block(d, title):
    print(f"\n== {title}: {len(d)} pairs, {d.alias.nunique()} sites")
    for a, b in (("sp_k1", "px"), ("grid_k1", "sp_k1"), ("oracle", "px"), ("oracle", "sp_k1")):
        d["_x"] = d[f"{a}|success"] - d[f"{b}|success"]
        line(f"{a} - {b}", boot(d, "_x"))
    d["straight"] = (d.difficulty == "easy").astype(float)
    d["_x"] = d["sp_k1|success"] - d["straight"]; line("sp_k1 - straight", boot(d, "_x"))
    d["_x"] = d["px|success"] - d["straight"]; line("px - straight", boot(d, "_x"))
    r = d["px|expansions"] / d["sp_k1|expansions"]
    print("Dijkstra expansions ratio px/sp_k1: median %.3f p10 %.3f p90 %.3f; median px %.0f, sp_k1 %.0f, grid_k1 %.0f"
          % (r.median(), r.quantile(.1), r.quantile(.9), d["px|expansions"].median(), d["sp_k1|expansions"].median(), d["grid_k1|expansions"].median()))
    print("corridor area share: sp_k1 median %.3f mean %.3f; grid_k1 median %.3f" % ((d["sp_k1|area_px"] / 262144).median(), (d["sp_k1|area_px"] / 262144).mean(), (d["grid_k1|area_px"] / 262144).median()))
    print("in-run search time px/sp_k1 ratio of medians %.3f (shards in parallel, not the timing run)" % (d["px|search_s"].median() / d["sp_k1|search_s"].median()))
    f = d[d["px|success"] == 0]
    print("failed px routes: %d; mean CNN prob on crossed hazard px: median %.3f, share < 0.5: %.3f" % (len(f), f["px|haz_mean_prob"].median(), (f["px|haz_mean_prob"] < .5).mean()))
    L = d["px|length_m"]; print("length sp_k1/px ratio: median %.4f, mean %.4f, p90 %.4f" % ((d["sp_k1|length_m"] / L).median(), (d["sp_k1|length_m"] / L).mean(), (d["sp_k1|length_m"] / L).quantile(.9)))
    e = d[d.difficulty == "easy"]; h = d[d.difficulty == "hard"]
    for n, q in (("easy", e), ("hard", h)):
        print(f"{n}: n {len(q)} ({len(q)/len(d):.3f}) straight {q.straight.mean():.3f} px {q['px|success'].mean():.3f} sp_k1 {q['sp_k1|success'].mean():.3f} oracle {q['oracle|success'].mean():.3f}")


def refine(d, stats, title):
    s = pd.read_csv(stats)
    st = "stem" if "stem" in s else ("tile" if "tile" in s else None)
    print(f"\n== refinement split {title}; stats columns: {list(s.columns)}")
    nn = "n_nodes" if "n_nodes" in s else "total_nodes"
    print("tiles %d, n_refined == 0: %d (%.3f); n_nodes==100: %.3f; nodes mean %.1f" % (len(s), (s.n_refined == 0).sum(), (s.n_refined == 0).mean(), (s[nn] == 100).mean(), s[nn].mean()))
    if st is None:
        return
    m = d.merge(s[[st, "n_refined"]], left_on="stem", right_on=st, how="left", suffixes=("", "_s"))
    for n, q in (("n_refined > 0", m[m.n_refined > 0]), ("n_refined = 0", m[m.n_refined == 0])):
        q = q.copy(); q["_x"] = q["sp_k1|success"] - q["grid_k1|success"]
        line(f"{n}: sp_k1 - grid_k1", boot(q, "_x"))
        q["_x"] = q["sp_k1|success"] - q["px|success"]
        line(f"{n}: sp_k1 - px", boot(q, "_x"))
        print(f"   tiles {q.stem.nunique()} pairs {len(q)} sp_k1 {q['sp_k1|success'].mean():.4f} grid {q['grid_k1|success'].mean():.4f} px {q['px|success'].mean():.4f}")


t = load("fp_test_ad_s0p5_base_test")
block(t, "TEST base, all")
block(t[~t.alias.isin(["Canyon Walls_074900", "Valleys_029246"])].copy(), "TEST base, without D042 sites")
refine(t, "data/processed/graphs_A_ad_s0p5/graph_stats_test_combined.csv", "TEST x0.5")
for s in ("0p5", "1p0", "2p0", "3p0", "4p0"):
    base = f"data/processed/graphs_A_ad_s{s}/graph_stats_val"
    gp = next((q for q in (base + "_combined.csv", base + ".csv") if os.path.exists(q)), None)
    if gp is None:
        print(f"== VAL x{s}: graph stats not on disk any more, refinement split skipped")
        continue
    a, u, g = load(f"fp_val_ad_s{s}_base_val"), load(f"fp_val_un_s{s}_base_val"), pd.read_csv(gp)
    m = a.merge(u[["pair_id", "sp_k1|success"]], on="pair_id", suffixes=("", "_un")).merge(g[["stem", "n_refined"]], on="stem")
    print(f"== VAL uniform - adaptive at x{s} by refinement: tiles with n_refined = 0: {(g.n_refined == 0).mean():.3f}")
    for n, q in (("n_refined > 0", m[m.n_refined > 0]), ("n_refined = 0", m[m.n_refined == 0])):
        q = q.copy()
        q["_x"] = q["sp_k1|success_un"] - q["sp_k1|success"]
        line(n, boot(q, "_x"))
block(load("fp_val_ad_s0p5_base_val"), "VAL x0.5 base, all")
