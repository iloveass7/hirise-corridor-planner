"""Thesis figures for the final pipeline (plan 2026-11-02, D046): charts from FINISHED val outputs only.

Reads the readout csvs (pipeline_readout.py), the corridor per-pair csvs, the timing jsons and the pairs file.
CPU only, no model code. Writes PNGs plus a csv of the plotted numbers next to each figure (table view).
Refuses to overwrite an existing figure.

Figures
  fig1_size_curve        nodes per tile vs hazard-free success (sp_k1), adaptive vs uniform, with
                         full-map pixel search, straight line and oracle as reference lines
  fig2_size_time         nodes per tile vs pipeline time per route (pipeline_s, GPU CNN)
  fig3_search_area       nodes per tile vs median corridor area (% of tile)
  fig4_matched_delta     adaptive - uniform success at matched size, paired location-bootstrap CI
  fig5_settings          dist / base / safe / unc: success with CI, and median path length
  fig6_per_site          per-site success: corridor, full-map search, straight line, oracle
  fig7_timing_breakdown  where the time goes per tile: CNN, graph, coarse, search (GPU and 1-thread CPU CNN)
  fig8_replanning        time per route when the rover plans N routes on one tile (one-time costs shared)

Usage
  python scripts/fp_figures.py                       # full val run -> results/figures/fp_val/
  python scripts/fp_figures.py --smoke               # smoke outputs -> results/figures/smoke_fp_val/
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TILE_PX = 512 * 512
SCALES = ["0p5", "1p0", "2p0", "3p0", "4p0"]
SETTINGS = ["dist", "base", "safe", "unc"]
DROP = "Canyon Walls_059382"
KEY = "sp_k1"

# Categorical slots 1-5 of the dataviz reference palette (light), validated: CVD worst adjacent dE 9.1.
# Aqua and yellow are below 3:1 on the surface, so every series is also direct-labelled and marker-coded.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, MUTED, GRID, SURF = "#1f1f1e", "#52514c", "#8a8983", "#e6e5e0", "#fcfcfb"
ALLOC = {"ad": ("adaptive SLIC", BLUE, "o"), "un": ("uniform SLIC (matched size)", ORANGE, "s")}
SET_COL = {"dist": BLUE, "base": ORANGE, "safe": AQUA, "unc": YELLOW}
SET_LABEL = {"dist": "dist (risk ×0.5)", "base": "base", "safe": "safe (risk ×4)", "unc": "unc (MC mean + 1·σ)"}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 7, "savefig.dpi": 200,
    })


class Out:
    """Collects outputs; refuses to overwrite (project rule: never overwrite results)."""

    def __init__(self, out_dir: Path):
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.written: list[str] = []

    def save(self, fig, name: str, table: pd.DataFrame, note: str):
        png, tab = self.dir / f"{name}.png", self.dir / f"{name}.csv"
        for p in (png, tab):
            if p.exists():
                sys.exit(f"Refusing to overwrite {p}")
        fig.text(0.01, 0.005, note, fontsize=7.5, color=MUTED, ha="left", va="bottom", wrap=True)
        fig.savefig(png, bbox_inches="tight")
        plt.close(fig)
        table.to_csv(tab, index=False)
        self.written += [str(png), str(tab)]
        print(f"wrote {png}")


# ----------------------------------------------------------------------------- inputs
def tables(args) -> Path:
    return ROOT / args.tables


def readout(args, name: str, part: str) -> pd.DataFrame | None:
    p = tables(args) / f"{args.prefix}fp_readout_val_{name}_{part}.csv"
    return pd.read_csv(p) if p.exists() else None


def per_pair(args, tag: str, setting: str, cols=None) -> pd.DataFrame | None:
    files = sorted(glob.glob(str(tables(args) / f"{args.prefix}fp_val_{tag}_{setting}_val_shard*of*_per_pair.csv")))
    if not files:
        return None
    return pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)


def timing(args, tag: str, setting: str) -> dict | None:
    p = tables(args) / f"{args.prefix}fp_timing_val_{tag}_{setting}_timing.json"
    return json.loads(p.read_text())["median_s"] if p.exists() else None


def straight_line(args, pair_ids: pd.Series | None) -> pd.DataFrame:
    """Straight start-goal segment: success = no true-hazard pixel on it (pairs file, src/evaluation/pairs.py)."""
    p = pd.read_csv(ROOT / args.pairs, usecols=["pair_id", "alias", "straight_hazard_px"])
    if pair_ids is not None:
        p = p[p.pair_id.isin(set(pair_ids))]
    p["success"] = (p.straight_hazard_px == 0).astype(float)
    return p


def row(df, run, key, scope):
    r = df[(df.run == run) & (df.key == key) & (df.scope == scope)]
    return None if r.empty else r.iloc[0]


def scopes_present(df) -> list[str]:
    return [s for s in ("all", "without_dropped") if s in set(df.scope)]


# ----------------------------------------------------------------------------- figures
def fig1_size_curve(args, out: Out):
    s, c = readout(args, "sweep", "summary"), readout(args, "sweep", "cost")
    if s is None or c is None:
        return print("fig1: sweep readout missing, skipped")
    nodes = dict(zip(c.run, c.n_nodes_mean))
    scopes = scopes_present(s)
    fig, axes = plt.subplots(1, len(scopes), figsize=(5.6 * len(scopes), 4.2), sharey=True, squeeze=False)
    rows = []
    pp = per_pair(args, "ad_s1p0", "base", cols=["pair_id", "alias"])
    sl = straight_line(args, pp.pair_id if pp is not None else None)
    for ax, scope in zip(axes[0], scopes):
        for alloc, (lab, col, mk) in ALLOC.items():
            xs, ys, lo, hi = [], [], [], []
            for t in SCALES:
                r = row(s, f"{alloc}_s{t}", KEY, scope)
                if r is None or f"{alloc}_s{t}" not in nodes:
                    continue
                xs.append(nodes[f"{alloc}_s{t}"]); ys.append(r.success_pooled)
                lo.append(r.success_pooled_ci_lo); hi.append(r.success_pooled_ci_hi)
                rows.append(dict(scope=scope, run=f"{alloc}_s{t}", series=lab, n_nodes_mean=xs[-1],
                                 success_pooled=ys[-1], ci_lo=lo[-1], ci_hi=hi[-1]))
            if xs:
                ax.errorbar(xs, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], color=col, marker=mk,
                            capsize=3, elinewidth=1, label=lab, markeredgecolor=SURF, markeredgewidth=1.5)
                ax.annotate(lab.split(" (")[0], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK2)
        refs = []
        r = row(s, "ad_s1p0", "px", scope)
        if r is not None:
            refs.append(("full-map pixel search", r.success_pooled, "--"))
        r = row(s, "ad_s1p0", "oracle", scope)
        if r is not None:
            refs.append(("oracle (true map)", r.success_pooled, ":"))
        sls = sl if scope == "all" else sl[sl.alias != DROP]
        refs.append(("straight line", float(sls.success.mean()), "-."))
        for name, y, ls in refs:
            ax.axhline(y, color=MUTED, ls=ls, lw=1.2)
            ax.annotate(f"{name} {y:.3f}", (1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                        textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK2)
            rows.append(dict(scope=scope, run="reference", series=name, success_pooled=y))
        ax.set_title("All 7 val sites" if scope == "all" else f"Without {DROP} (misregistered)")
        ax.set_xlabel("superpixels per tile (realised mean)")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("hazard-free success (pooled, 95 % location-bootstrap CI)")
    axes[0][-1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Graph size vs route safety (1-ring corridor, base cost, CNN A, val)", x=0.01, ha="left")
    out.save(fig, "fig1_size_curve", pd.DataFrame(rows),
             "Success = route crosses no DEM-truth hazard pixel; averaged over found routes (found rate reported in the "
             "readout). Straight line from the pairs file (straight_hazard_px == 0).")


def fig2_size_time(args, out: Out):
    c = readout(args, "sweep", "cost")
    if c is None:
        return print("fig2: sweep cost missing, skipped")
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    rows = []
    for alloc, (lab, col, mk) in ALLOC.items():
        d = c[c.run.str.startswith(alloc + "_")].sort_values("n_nodes_mean")
        d = d[np.isfinite(d.pipeline_s)]
        if d.empty:
            continue
        ax.plot(d.n_nodes_mean, 1000 * d.pipeline_s, color=col, marker=mk, label=lab, markeredgecolor=SURF)
        ax.annotate(lab.split(" (")[0], (d.n_nodes_mean.iloc[-1], 1000 * d.pipeline_s.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK2)
        rows += [dict(run=r.run, series=lab, n_nodes_mean=r.n_nodes_mean, pipeline_ms=1000 * r.pipeline_s)
                 for r in d.itertuples()]
    t = timing(args, "ad_s1p0", "base")
    if t:
        px = 1000 * (t["cnn_s"] + t["px_full_s"])
        ax.axhline(px, color=MUTED, ls="--", lw=1.2)
        ax.annotate(f"full-map pixel search incl. CNN {px:.0f} ms", (1.0, px), xycoords=("axes fraction", "data"),
                    xytext=(-2, 3), textcoords="offset points", ha="right", fontsize=8, color=INK2)
        rows.append(dict(run="reference", series="pixel pipeline (cnn_s + px_full_s)", pipeline_ms=px))
    ax.set_xlabel("superpixels per tile (realised mean)")
    ax.set_ylabel("time for one route from a new tile (ms, median)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("Graph size vs pipeline time (GPU CNN, one route per tile)", loc="left")
    out.save(fig, "fig2_size_time", pd.DataFrame(rows),
             "pipeline_s = CNN + graph build + coarse graph + coarse search + corridor search (pipeline_readout). "
             "Uniform build time includes the adaptive pass that sizes it (D046 AMENDMENT 1). RTX 3060 Ti / Ryzen 5 5600X.")


def fig3_search_area(args, out: Out):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    rows = []
    c = readout(args, "sweep", "cost")
    nodes = dict(zip(c.run, c.n_nodes_mean)) if c is not None else {}
    for alloc, (lab, col, mk) in ALLOC.items():
        xs, ys = [], []
        for t in SCALES:
            run = f"{alloc}_s{t}"
            d = per_pair(args, run, "base", cols=[f"{KEY}|area_px"])
            if d is None or run not in nodes:
                continue
            xs.append(nodes[run]); ys.append(100 * float(d[f"{KEY}|area_px"].median()) / TILE_PX)
            rows.append(dict(run=run, series=lab, n_nodes_mean=xs[-1], corridor_area_pct_median=ys[-1]))
        if xs:
            ax.plot(xs, ys, color=col, marker=mk, label=lab, markeredgecolor=SURF)
            ax.annotate(lab.split(" (")[0], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK2)
    if not rows:
        plt.close(fig)
        return print("fig3: per-pair csvs missing, skipped")
    ax.set_xlabel("superpixels per tile (realised mean)")
    ax.set_ylabel("corridor area searched (% of tile, median)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("How much of the tile the pixel search looks at (full-map search = 100 %)", loc="left")
    out.save(fig, "fig3_search_area", pd.DataFrame(rows), "Median over all val pairs of the 1-ring corridor area.")


def fig4_matched_delta(args, out: Out):
    rows = []
    for t in SCALES:
        s = readout(args, f"match_s{t}", "summary")
        if s is None:
            continue
        for scope in scopes_present(s):
            r = row(s, f"un_s{t}", KEY, scope)
            if r is None:
                continue
            # readout delta is un - ad (reference ad); plot ad - un
            rows.append(dict(scale=t, scope=scope, delta_ad_minus_un=-r.delta_success_vs_ref_pooled,
                             ci_lo=-r.delta_success_vs_ref_pooled_ci_hi, ci_hi=-r.delta_success_vs_ref_pooled_ci_lo,
                             wilcoxon_p=r.wilcoxon_p_vs_ref, n_loc_un_higher=r.n_loc_higher_vs_ref))
    if not rows:
        return print("fig4: match readouts missing, skipped")
    d = pd.DataFrame(rows)
    scopes = [s for s in ("all", "without_dropped") if s in set(d.scope)]
    fig, axes = plt.subplots(1, len(scopes), figsize=(5.2 * len(scopes), 3.8), sharey=True, squeeze=False)
    for ax, scope in zip(axes[0], scopes):
        e = d[d.scope == scope]
        x = np.arange(len(e))
        ax.errorbar(x, e.delta_ad_minus_un, yerr=[e.delta_ad_minus_un - e.ci_lo, e.ci_hi - e.delta_ad_minus_un],
                    fmt="o", color=BLUE, capsize=3, elinewidth=1, markeredgecolor=SURF)
        for xi, v in zip(x, e.delta_ad_minus_un):
            ax.annotate(f"{v:+.4f}", (xi, v), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK2)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(x, [f"×{t.replace('p', '.')}" for t in e.scale])
        ax.set_xlabel("budget scale")
        ax.set_title("All 7 val sites" if scope == "all" else f"Without {DROP}")
    axes[0][0].set_ylabel("success: adaptive − uniform\n(pooled, paired 95 % CI)")
    fig.suptitle("Adaptive vs uniform superpixels at the same node count", x=0.01, ha="left")
    out.save(fig, "fig4_matched_delta", d,
             "Positive = adaptive safer. Paired location bootstrap (2,000, seed 0) over the same pairs. On tiles "
             "without hazard refinement both partitions are plain SLIC (D046 AMENDMENT 1).")


def fig5_settings(args, out: Out):
    s = readout(args, "settings", "summary")
    if s is None:
        return print("fig5: settings readout missing, skipped")
    rows = []
    for st in SETTINGS:
        r = row(s, st, KEY, "all")
        if r is not None:
            rows.append(dict(setting=st, success_pooled=r.success_pooled, ci_lo=r.success_pooled_ci_lo,
                             ci_hi=r.success_pooled_ci_hi, path_len_median_m=r.path_len_median_m,
                             length_ratio_median=r.length_ratio_median, regret_median=r.regret_median,
                             delta_vs_base=r.delta_success_vs_ref_pooled,
                             delta_ci_lo=r.delta_success_vs_ref_pooled_ci_lo,
                             delta_ci_hi=r.delta_success_vs_ref_pooled_ci_hi))
    if not rows:
        return print("fig5: no sp_k1 rows, skipped")
    d = pd.DataFrame(rows)
    use_m = bool(np.isfinite(d.path_len_median_m).all())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    x = np.arange(len(d))
    for xi, r in zip(x, d.itertuples()):
        a1.errorbar([xi], [r.success_pooled], yerr=[[r.success_pooled - r.ci_lo], [r.ci_hi - r.success_pooled]],
                    fmt="o", color=SET_COL[r.setting], capsize=3, elinewidth=1, markeredgecolor=SURF, markersize=8)
        a1.annotate(f"{r.success_pooled:.3f}", (xi, r.success_pooled), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)
        v = r.path_len_median_m if use_m else r.length_ratio_median
        a2.bar([xi], [v], width=0.6, color=SET_COL[r.setting], edgecolor=SURF, linewidth=2)
        a2.annotate(f"{v:.0f} m" if use_m else f"{v:.3f}", (xi, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK2)
    for a in (a1, a2):
        a.set_xticks(x, [SET_LABEL[t] for t in d.setting], fontsize=8.5)
    a1.set_ylabel("hazard-free success (pooled, 95 % CI)")
    a1.set_title("Route safety", loc="left")
    a2.set_ylabel("median path length (m)" if use_m else "median path length ÷ oracle length")
    a2.set_title("Route length", loc="left")
    a2.grid(axis="x", visible=False)
    fig.suptitle("Corridor cost settings, fixed in advance (graph ×1.0 adaptive, CNN A, val)", x=0.01, ha="left")
    out.save(fig, "fig5_settings", d, "Each setting plans on its own cost; success is scored on DEM truth. "
             "unc plans on the MC-dropout mean map + 1·σ, so unc vs base mixes a shifted map with the uncertainty term.")


def fig6_per_site(args, out: Out):
    p = readout(args, "settings", "per_location")
    if p is None:
        return print("fig6: settings per_location missing, skipped")
    pp = per_pair(args, "ad_s1p0", "base", cols=["pair_id", "alias"])
    sl = straight_line(args, pp.pair_id if pp is not None else None).groupby("alias").success.mean()
    series = [("corridor (ours)", KEY, BLUE, "o"), ("full-map pixel search", "px", ORANGE, "s"),
              ("oracle (true map)", "oracle", AQUA, "D")]
    locs = sorted(set(p.location))
    fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(locs) + 1.6))
    y = np.arange(len(locs))
    rows = []
    for k, (lab, key, col, mk) in enumerate(series):
        e = p[(p.run == "base") & (p.key == key)].set_index("location")
        vals = [e.success_pooled.get(l, np.nan) for l in locs]
        ax.plot(vals, y + (k - 1.5) * 0.14, ls="none", marker=mk, color=col, label=lab, markeredgecolor=SURF)
        rows += [dict(location=l, series=lab, success_pooled=v) for l, v in zip(locs, vals)]
    vals = [sl.get(l, np.nan) for l in locs]
    ax.plot(vals, y + 1.5 * 0.14, ls="none", marker="v", color=YELLOW, label="straight line", markeredgecolor=SURF)
    rows += [dict(location=l, series="straight line", success_pooled=v) for l, v in zip(locs, vals)]
    ax.set_yticks(y, [f"{l} (misregistered)" if l == DROP else l for l in locs], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("hazard-free success (pooled per site)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8.5)
    ax.set_title("Per val site (graph ×1.0 adaptive, base cost)", loc="left", pad=28)
    out.save(fig, "fig6_per_site", pd.DataFrame(rows), "Values per site are in the csv next to this figure.")


def _stack(ax, ypos, parts, label_min_frac=0.06):
    left, total = 0.0, sum(v for _, v, _ in parts)
    for name, v, col in parts:
        ax.barh([ypos], [v], left=left, color=col, edgecolor=SURF, linewidth=2, height=0.6)
        if total and v / total >= label_min_frac:
            ax.annotate(f"{v:.0f}", (left + v / 2, ypos), ha="center", va="center", fontsize=8, color=INK)
        left += v
    ax.annotate(f"{total:.0f} ms", (left, ypos), xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=8.5, color=INK2)


def fig7_timing_breakdown(args, out: Out):
    t = timing(args, "ad_s1p0", "base")
    if not t:
        return print("fig7: timing ad_s1p0 base missing, skipped")
    ms = {k: 1000 * v for k, v in t.items() if isinstance(v, (int, float))}
    segs = [("CNN hazard map", BLUE), ("graph build", ORANGE), ("coarse graph", AQUA), ("coarse route", YELLOW),
            ("pixel search", MAGENTA)]
    bars = [("ours, GPU CNN", [ms["cnn_s"], ms["graph_build_s"], ms["coarse_graph_s"], ms["coarse_search_s"],
                               ms["corridor_k1_s"]]),
            ("full-map search, GPU CNN", [ms["cnn_s"], 0, 0, 0, ms["px_full_s"]]),
            ("ours, CPU CNN (1 thread)", [ms["cnn_cpu"], ms["graph_build_s"], ms["coarse_graph_s"],
                                          ms["coarse_search_s"], ms["corridor_k1_s"]]),
            ("full-map search, CPU CNN (1 thread)", [ms["cnn_cpu"], 0, 0, 0, ms["px_full_s"]])]
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    rows = []
    for i, (name, vals) in enumerate(bars):
        _stack(ax, i, [(s, v, c) for (s, c), v in zip(segs, vals)])
        rows.append(dict(pipeline=name, **{s: v for (s, _), v in zip(segs, vals)}, total_ms=sum(vals)))
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("time for one route from a new tile (ms, median over timed tiles)")
    ax.grid(axis="y", visible=False)
    for s, c in segs:
        ax.barh([np.nan], [0], color=c, label=s)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=8)
    ax.set_title("Where the time goes (graph ×1.0 adaptive, base cost)", loc="left", pad=26)
    out.save(fig, "fig7_timing_breakdown", pd.DataFrame(rows),
             "Same compiled search engine for corridor and full-map search. Pixel A* (E030) is timed with a separate "
             "pure-Python engine, so its wall time is not comparable and is not shown; its expansion ratio is 1.66×.")


def fig8_replanning(args, out: Out):
    t = timing(args, "ad_s1p0", "base")
    if not t:
        return print("fig8: timing ad_s1p0 base missing, skipped")
    n = np.arange(1, 61)
    once_ours = t["cnn_s"] + t["graph_build_s"] + t["coarse_graph_s"]
    ours = 1000 * (once_ours / n + t["coarse_search_s"] + t["corridor_k1_s"])
    full = 1000 * (t["cnn_s"] / n + t["px_full_s"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(n, ours, color=BLUE, label="ours (corridor)")
    ax.plot(n, full, color=ORANGE, ls="--", label="full-map pixel search")
    ax.annotate("ours", (n[-1], ours[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                color=INK2)
    ax.annotate("full-map", (n[-1], full[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=INK2)
    cross = n[ours <= full]
    if cross.size:
        ax.axvline(cross[0], color=MUTED, lw=1, ls=":")
        ax.annotate(f"ours cheaper from {cross[0]} routes per tile", (cross[0], ax.get_ylim()[1] * 0.92),
                    xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel("routes planned on the same tile (re-planning)")
    ax.set_ylabel("time per route (ms, GPU CNN)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Re-planning on one orbital tile: one-time costs shared", loc="left")
    out.save(fig, "fig8_replanning",
             pd.DataFrame(dict(routes_per_tile=n, ours_ms=ours, full_map_ms=full)),
             "Model from measured medians (E046): CNN, graph and coarse graph once per tile; coarse route + corridor "
             "search per route. Not a timed re-planning run.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="read smoke_ outputs, write results/figures/smoke_fp_val")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--pairs", default="results/pairs/pairs_val.csv")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    args.prefix = "smoke_" if args.smoke else ""
    out_dir = ROOT / (args.out_dir or ("results/figures/smoke_fp_val" if args.smoke else "results/figures/fp_val"))
    style()
    out = Out(out_dir)
    for f in (fig1_size_curve, fig2_size_time, fig3_search_area, fig4_matched_delta, fig5_settings, fig6_per_site,
              fig7_timing_breakdown, fig8_replanning):
        f(args, out)
    print(f"{len(out.written) // 2} figures in {out_dir}")


if __name__ == "__main__":
    main()
