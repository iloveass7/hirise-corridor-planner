"""All paper figures and tables for the final pipeline, from FINISHED outputs only (CPU, no model code).

Final system: CNN A -> adaptive SLIC x0.5 -> coarse route -> 1-ring corridor -> pixel search (D047).
Headline numbers come from the test split (E033, frozen protocol D040); design-choice figures (graph size,
adaptive vs uniform) come from val and say so in their file name and title.

Writes into one new folder (refuses to write into a non-empty one):
  figures/   PDF (vector, for LaTeX) + PNG (preview) + CSV of the plotted numbers, one set per figure
  tables/    CSV + LaTeX (booktabs) per table
  README.md  index: every output, what it shows, where its numbers come from, and the disclosures to keep

Missing inputs are skipped with a message, so the script also runs while the test run is still going.
Nothing here applies thresholds or verdicts; it reports numbers.

Usage (project root, conda env research):
  python scripts/paper_figures.py                                   # test headline + val design figures
  python scripts/paper_figures.py --out_dir results/figures/paper_v2
  # dry check of every code path on val outputs (graph x1.0, where all four val settings exist):
  python scripts/paper_figures.py --split val --tag ad_s1p0 --out_dir results/figures/paper_valcheck
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.fp_figures as fpf  # noqa: E402  (val design figures, palette and style)
from scripts.evaluate_dem_v2 import boot_weights, ci  # noqa: E402  (same bootstrap as pipeline_readout)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = fpf.BLUE, fpf.ORANGE, fpf.AQUA, fpf.YELLOW, fpf.MAGENTA
INK, INK2, MUTED, GRID, SURF = fpf.INK, fpf.INK2, fpf.MUTED, fpf.GRID, fpf.SURF
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # blue ramp

TILE_PX = 512 * 512
SETTINGS = ["dist", "base", "safe", "unc"]
SET_LABEL = fpf.SET_LABEL
DROPS = {"test": ["Canyon Walls_074900", "Valleys_029246"], "val": ["Canyon Walls_059382"]}  # D042 / K016
TRAIN_EXCLUDED = ["Volcanic_006712", "Canyon Walls_067718", "Canyon Walls_036307"]          # D010 / D011
# method -> (label, colour, marker); "straight" is computed here from the pairs file
METHODS = {
    "straight": ("straight line", YELLOW, "v"),
    "grid_k1": ("uniform-grid corridor", MAGENTA, "P"),
    "sp_k1": ("ours: superpixel corridor", BLUE, "o"),
    "px": ("full-map pixel search", ORANGE, "s"),
    "oracle": ("oracle (true map)", AQUA, "D"),
}
BOOT_N, BOOT_SEED = 2000, 0


# ----------------------------------------------------------------------------- output
class Out:
    def __init__(self, root: Path, formats):
        self.root, self.formats = root, formats
        self.fig_dir, self.tab_dir = root / "figures", root / "tables"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.tab_dir.mkdir(parents=True, exist_ok=True)
        self.index: list[tuple[str, str, str, str]] = []   # (kind, name, what, source)
        self.inputs: set[str] = set()

    def figure(self, fig, name, data: pd.DataFrame, what: str, source: str, note: str = ""):
        if note:
            fig.text(0.01, -0.03, note, fontsize=7, color=MUTED, ha="left", va="top", wrap=True)
        for ext in self.formats:
            fig.savefig(self.fig_dir / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        data.to_csv(self.fig_dir / f"{name}.csv", index=False)
        self.index.append(("figure", name, what, source))
        print(f"figure  {name}")

    def table(self, df: pd.DataFrame, name, what: str, source: str, caption: str, digits=3):
        df.to_csv(self.tab_dir / f"{name}.csv", index=False)
        (self.tab_dir / f"{name}.tex").write_text(to_latex(df, caption, f"tab:{name}", digits), encoding="utf-8")
        self.index.append(("table", name, what, source))
        print(f"table   {name}")

    def skip(self, name, why):
        self.index.append(("skipped", name, why, ""))
        print(f"skip    {name}: {why}")


class ValOut(fpf.Out):
    """fp_figures.Out writing PDF + PNG into figures/ with a val_ prefix, registered in our index."""

    def __init__(self, out: Out):
        self.dir, self.written, self.parent = out.fig_dir, [], out

    def save(self, fig, name, table, note):
        name = f"val_{name}"
        fig.text(0.01, -0.03, note, fontsize=7, color=MUTED, ha="left", va="top", wrap=True)
        for ext in self.parent.formats:
            fig.savefig(self.dir / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        table.to_csv(self.dir / f"{name}.csv", index=False)
        self.written.append(name)
        self.parent.index.append(("figure", name, VAL_WHAT.get(name, "val design figure"),
                                  "fp_readout_val_* / fp_val_* / fp_timing_val_* (val split)"))
        print(f"figure  {name}")


VAL_WHAT = {
    "val_fig1_size_curve": "Graph size (nodes per tile) vs hazard-free success, adaptive vs uniform SLIC (val).",
    "val_fig2_size_time": "Graph size vs pipeline time per route (val).",
    "val_fig3_search_area": "Graph size vs corridor area searched (val).",
    "val_fig4_matched_delta": "Adaptive minus uniform success at matched node count, paired CI (val, E045).",
}


def to_latex(df: pd.DataFrame, caption: str, label: str, digits: int) -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "--"
            return f"{v:.{digits}f}" if abs(v) < 1e5 else f"{v:.3g}"
        return str(v).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\columnwidth}{!}{%", rf"\begin{{tabular}}{{{'l' * len(cols)}}}", r"\toprule",
             " & ".join(cell(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(cell(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- inputs
class Data:
    def __init__(self, a):
        self.a, self.t = a, ROOT / a.tables
        self._pp: dict[str, pd.DataFrame | None] = {}
        self.drops = DROPS[a.split]

    def _use(self, p: Path):
        self.a.out.inputs.add(str(p.relative_to(ROOT)))

    def per_pair(self, setting) -> pd.DataFrame | None:
        if setting not in self._pp:
            pat = str(self.t / f"fp_{self.a.split}_{self.a.tag}_{setting}_{self.a.split}_shard*of*_per_pair.csv")
            files = sorted(glob.glob(pat))
            n_exp = {int(Path(f).name.split("of")[1].split("_")[0]) for f in files}
            if not files or len(n_exp) != 1 or len(files) != n_exp.pop():
                self._pp[setting] = None          # missing or incomplete shards
            else:
                for f in files:
                    self._use(Path(f))
                self._pp[setting] = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        return self._pp[setting]

    def readout(self, part) -> pd.DataFrame | None:
        p = self.t / f"fp_readout_{self.a.split}_{self.a.readout}_{part}.csv"
        if not p.exists():
            return None
        self._use(p)
        return pd.read_csv(p)

    def timing(self, setting) -> dict | None:
        p = self.t / f"fp_timing_{self.a.split}_{self.a.tag}_{setting}_timing.json"
        if not p.exists():
            return None
        self._use(p)
        return json.loads(p.read_text())

    def bennu(self, part) -> pd.DataFrame | None:
        p = self.t / f"{self.a.bennu_prefix}_{part}.csv"
        if not p.exists():
            return None
        self._use(p)
        return pd.read_csv(p)

    def pairs(self) -> pd.DataFrame:
        p = ROOT / self.a.pairs
        self._use(p)
        d = pd.read_csv(p)
        d["straight|success"] = (d.straight_hazard_px == 0).astype(float)
        return d


def scopes(df_alias: pd.Series, drops) -> dict[str, np.ndarray]:
    return {"all": np.ones(len(df_alias), bool), "without_dropped": ~df_alias.isin(drops).to_numpy()}


def loc_boot(success: np.ndarray, alias: np.ndarray, rng_seed=BOOT_SEED):
    """Pooled + location-mean success with a location bootstrap (same weights as pipeline_readout)."""
    ok = np.isfinite(success)
    locs = sorted(set(alias))
    lid = np.array([locs.index(a) for a in alias])
    s = np.bincount(lid[ok], success[ok], len(locs))
    c = np.bincount(lid[ok], minlength=len(locs)).astype(float)
    W = boot_weights(len(locs), BOOT_N, np.random.default_rng(rng_seed))
    with np.errstate(invalid="ignore", divide="ignore"):
        per = s / c
        pooled_b = (W @ s) / (W @ c)
        m = np.isfinite(per)
        locmean_b = (W[:, m] @ per[m]) / W[:, m].sum(axis=1)
    lo, hi = ci(pooled_b)
    llo, lhi = ci(locmean_b)
    return dict(success_pooled=s.sum() / c.sum(), success_pooled_ci_lo=lo, success_pooled_ci_hi=hi,
                success_location_mean=float(np.nanmean(per)), success_location_mean_ci_lo=llo,
                success_location_mean_ci_hi=lhi, n_pairs=int(len(success)), n_loc=len(locs))


def straight_rows(d: Data, pair_ids=None) -> list[dict]:
    p = d.pairs()
    if pair_ids is not None:
        p = p[p.pair_id.isin(set(pair_ids))]
    rows = []
    for scope, m in scopes(p.alias, d.drops).items():
        e = p[m]
        r = loc_boot(e["straight|success"].to_numpy(), e.alias.to_numpy())
        rows.append(dict(run="(any)", key="straight", scope=scope, found_rate=1.0, **r))
    return rows


def main_rows(d: Data) -> pd.DataFrame | None:
    s = d.readout("summary")
    if s is None:
        return None
    s = s[s.key.isin(METHODS)].copy()
    pp = d.per_pair("base")
    s = pd.concat([s, pd.DataFrame(straight_rows(d, pp.pair_id if pp is not None else None))], ignore_index=True)
    return s


def label(key):
    return METHODS[key][0]


# ----------------------------------------------------------------------------- figures (headline split)
def fig_pipeline_diagram(d: Data, out: Out):
    t = d.timing("base")
    c = d.readout("cost")
    pp = d.per_pair("base")
    med = (t or {}).get("median_s", {})
    def ms(k):
        if k not in med or not np.isfinite(med[k]):
            return "n/a"
        v = 1000 * med[k]
        return f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms" if v >= 1 else f"{v:.2f} ms"
    nodes = f"median {c[c.run == 'base'].n_nodes_median.iloc[0]:.0f} nodes" if c is not None and \
        (c.run == "base").any() else "nodes: n/a"
    area = f"median {100 * pp['sp_k1|area_px'].median() / TILE_PX:.0f} % of tile" if pp is not None else "area: n/a"
    scale = d.a.tag.split("_s")[-1].replace("p", ".")
    boxes = [
        ("Orbital\nHiRISE tile", "512 × 512 px\n+ start and goal"),
        ("Hazard CNN", f"DeepLabV3+ /\nMobileNetV3\nGPU {ms('cnn_s')}\nCPU {ms('cnn_cpu')}"),
        ("Adaptive\nSLIC graph", f"budget ×{scale}\n{nodes}\n{ms('graph_build_s')}"),
        ("Coarse route", f"on the superpixel\ngraph\n{ms('coarse_graph_s')} + {ms('coarse_search_s')}"),
        ("1-ring\ncorridor", f"route regions\n+ neighbours\n{area}"),
        ("Pixel search", f"inside the\ncorridor only\n{ms('corridor_k1_s')}"),
    ]
    fig, ax = plt.subplots(figsize=(12, 3.4))
    fig.subplots_adjust(left=0.01, right=0.99)
    ax.set_xlim(0, len(boxes)), ax.set_ylim(0, 1.25), ax.axis("off")
    for i, (head, body) in enumerate(boxes):
        col = BLUE if i in (1, 2, 3, 4, 5) else MUTED
        ax.add_patch(FancyBboxPatch((i + 0.06, 0.28), 0.84, 0.86, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    fc=SURF, ec=col, lw=1.6))
        ax.text(i + 0.48, 0.98, head, ha="center", va="center", fontsize=9.5, weight="bold", color=INK,
                linespacing=1.1)
        ax.text(i + 0.48, 0.55, body, ha="center", va="center", fontsize=8, color=INK2, linespacing=1.35)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((i + 0.92, 0.71), (i + 1.04, 0.71), arrowstyle="-|>", mutation_scale=12,
                                         color=INK2, lw=1.2))
    ax.text(0.06, 0.08, "Evaluation (not on board): every route is scored on the DEM-truth hazard map "
            "(slope ≥ 20° or roughness ≥ 2.0 m) against a pixel-search oracle on that true map.",
            fontsize=8.5, color=INK2, ha="left")
    ax.set_title(f"Onboard long-range planning pipeline (median times, {d.a.split} timing run)", loc="left")
    rows = [dict(stage=h, detail=b.replace("\n", " | ")) for h, b in boxes]
    out.figure(fig, "fig01_pipeline_diagram", pd.DataFrame(rows),
               "Block diagram of the final pipeline with measured median stage times, graph size and corridor area.",
               "timing json (base), readout cost.csv, per-pair csv (base)",
               "Times: median per tile, RTX 3060 Ti GPU / 1-thread CPU for the CNN; search runs on the CPU.")


def fig_main_success(d: Data, out: Out):
    m = main_rows(d)
    if m is None:
        return out.skip("fig02_main_success", "readout summary missing")
    m = m[(m.run.isin(["base", "(any)"]))]
    sc = [s for s in ("all", "without_dropped") if s in set(m.scope)]
    fig, axes = plt.subplots(1, len(sc), figsize=(5.4 * len(sc), 3.4), sharey=True, squeeze=False)
    keys = list(METHODS)
    rows = []
    for ax, scope in zip(axes[0], sc):
        for i, k in enumerate(keys):
            r = m[(m.key == k) & (m.scope == scope)]
            if r.empty:
                continue
            r = r.iloc[0]
            lab, col, mk = METHODS[k]
            ax.errorbar([r.success_pooled], [i], xerr=[[r.success_pooled - r.success_pooled_ci_lo],
                                                       [r.success_pooled_ci_hi - r.success_pooled]],
                        fmt=mk, color=col, capsize=3, elinewidth=1.2, markersize=8, markeredgecolor=SURF)
            ax.annotate(f"{r.success_pooled:.3f}", (r.success_pooled_ci_hi, i), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=INK2)
            rows.append(dict(scope=scope, method=lab, success_pooled=r.success_pooled,
                             ci_lo=r.success_pooled_ci_lo, ci_hi=r.success_pooled_ci_hi, n_pairs=r.n_pairs))
        ax.set_yticks(range(len(keys)), [label(k) for k in keys], fontsize=9)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("hazard-free success (pooled, 95 % location-bootstrap CI)")
        ax.set_title(f"All {d.a.split} sites" if scope == "all" else "Without misregistered sites (D042)",
                     loc="left")
        ax.grid(axis="y", visible=False)
    axes[0][0].invert_yaxis()
    fig.suptitle(f"Route safety on the {d.a.split} split (base cost)", x=0.01, ha="left")
    out.figure(fig, "fig02_main_success", pd.DataFrame(rows),
               "Headline: hazard-free success of ours vs straight line, uniform-grid corridor, full-map pixel "
               "search and the oracle; with and without the D042 sites.",
               "readout summary (base) + pairs file (straight line)",
               "Success = route crosses no DEM-truth hazard pixel, over found routes. Oracle plans on the true map.")


def fig_gap(d: Data, out: Out):
    m = main_rows(d)
    if m is None:
        return out.skip("fig03_gap_decomposition", "readout summary missing")
    m = m[(m.scope == "all") & (m.run.isin(["base", "(any)"]))].set_index("key").success_pooled
    if not all(k in m for k in ("straight", "sp_k1", "px", "oracle")):
        return out.skip("fig03_gap_decomposition", "a method row is missing")
    keys = ["straight", "sp_k1", "px", "oracle"]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for i, k in enumerate(keys):
        ax.bar([i], [m[k]], width=0.62, color=METHODS[k][1], edgecolor=SURF, linewidth=2)
        ax.annotate(f"{m[k]:.3f}", (i, m[k]), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=9, color=INK2)

    def bracket(i0, i1, txt, y):
        ax.annotate("", (i0, y), (i1, y), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
        ax.text((i0 + i1) / 2, y + 0.02, txt, ha="center", fontsize=8.5, color=INK)
    top = max(m[keys]) + 0.08
    bracket(1, 2, f"abstraction loss {m['px'] - m['sp_k1']:+.3f}", top)
    bracket(2, 3, f"map error {m['oracle'] - m['px']:+.3f}", top + 0.1)
    ax.set_xticks(range(4), [label(k).replace(": ", ":\n").replace("pixel search", "pixel\nsearch")
                             .replace(" (true", "\n(true") for k in keys], fontsize=8.5)
    ax.set_ylim(0, min(1.15, top + 0.25))
    ax.set_ylabel("hazard-free success (pooled)")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Where the gap to the oracle comes from ({d.a.split}, base cost)", loc="left")
    rows = [dict(method=label(k), success_pooled=m[k]) for k in keys] + [
        dict(method="abstraction loss (px - ours)", success_pooled=m["px"] - m["sp_k1"]),
        dict(method="map error (oracle - px)", success_pooled=m["oracle"] - m["px"])]
    out.figure(fig, "fig03_gap_decomposition", pd.DataFrame(rows),
               "Gap to the oracle split into CNN-map error (oracle vs full-map search on the CNN map) and "
               "planning-abstraction loss (full-map search vs our corridor).", "readout summary (base, all sites)",
               "Map error: same pixel planner, true vs CNN map. Abstraction loss: same CNN map, full map vs corridor.")


def fig_settings(d: Data, out: Out):
    s = d.readout("summary")
    if s is None:
        return out.skip("fig04_settings_tradeoff", "readout summary missing")
    # three panels, one measure each: success, paired change vs base (CI), median length ratio.
    # The absolute CIs are wide (site-to-site spread) and nearly identical across settings, so they are in tab01;
    # the paired CI of the change vs base is the one that compares settings.
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(len(SETTINGS))
    rows = []
    for j, k in enumerate(("sp_k1", "px")):
        e = s[(s.key == k) & (s.scope == "all")].set_index("run").reindex(SETTINGS)
        if e.success_pooled.isna().all():
            continue
        lab, col, mk = METHODS[k]
        off = (j - 0.5) * 0.18
        a1.plot(x + off, e.success_pooled, ls="none", marker=mk, color=col, label=lab, markeredgecolor=SURF)
        dl = e.delta_success_vs_ref_pooled
        a2.errorbar(x + off, dl, yerr=[dl - e.delta_success_vs_ref_pooled_ci_lo,
                                       e.delta_success_vs_ref_pooled_ci_hi - dl],
                    fmt=mk, color=col, capsize=3, elinewidth=1, markeredgecolor=SURF, label=lab)
        a3.plot(x + off, e.length_ratio_median, ls="none", marker=mk, color=col, label=lab, markeredgecolor=SURF)
        for st, r in e.iterrows():
            rows.append(dict(method=lab, setting=st, success_pooled=r.success_pooled, ci_lo=r.success_pooled_ci_lo,
                             ci_hi=r.success_pooled_ci_hi, delta_vs_base=r.delta_success_vs_ref_pooled,
                             delta_ci_lo=r.delta_success_vs_ref_pooled_ci_lo,
                             delta_ci_hi=r.delta_success_vs_ref_pooled_ci_hi,
                             length_ratio_median=r.length_ratio_median, path_len_median_m=r.path_len_median_m))
    if not rows:
        plt.close(fig)
        return out.skip("fig04_settings_tradeoff", "no sp_k1/px rows")
    for a in (a1, a2, a3):
        a.set_xticks(x, SETTINGS)
        a.set_xlabel("cost setting")
        a.grid(axis="x", visible=False)
    a2.axhline(0, color=MUTED, lw=1)
    a1.set_ylabel("hazard-free success (pooled)")
    a2.set_ylabel("change vs base (paired 95 % CI)")
    a3.set_ylabel("median route length ÷ oracle length")
    a1.set_title("Safety", loc="left")
    a2.set_title("Safety change vs base", loc="left")
    a3.set_title("Route length", loc="left")
    h, lb = a1.get_legend_handles_labels()
    fig.legend(h, lb, loc="upper right", ncol=2, fontsize=8.5, bbox_to_anchor=(0.99, 1.04))
    fig.suptitle(f"Cost settings ({d.a.split})", x=0.01, y=1.04, ha="left")
    fig.subplots_adjust(wspace=0.4, top=0.85)
    out.figure(fig, "fig04_settings_tradeoff", pd.DataFrame(rows),
               "The four fixed cost settings (dist/base/safe/unc): success, paired change vs base, and median "
               "length ratio, for ours and full-map search.", "readout summary (all settings)",
               "Settings fixed on val before the test (D047). unc plans on the MC-dropout mean map + 1·σ. "
               "dist = risk ×0.5, safe = risk ×4.")


def fig_per_site(d: Data, out: Out):
    p = d.readout("per_location")
    pp = d.per_pair("base")
    if p is None:
        return out.skip("fig05_per_site / fig06_site_matrix", "readout per_location missing")
    pr = d.pairs()
    if pp is not None:
        pr = pr[pr.pair_id.isin(set(pp.pair_id))]
    sl = pr.groupby("alias")["straight|success"].mean()
    locs = sorted(set(p.location))
    keys = list(METHODS)
    mat = pd.DataFrame(index=locs, columns=keys, dtype=float)
    for k in keys:
        if k == "straight":
            mat[k] = [sl.get(l, np.nan) for l in locs]
        else:
            e = p[(p.run == "base") & (p.key == k)].set_index("location")
            mat[k] = [e.success_pooled.get(l, np.nan) for l in locs]
    names = [f"{l} *" if l in d.drops else l for l in locs]
    # dot plot
    fig, ax = plt.subplots(figsize=(7.6, 0.5 * len(locs) + 1.7))
    y = np.arange(len(locs))
    for j, k in enumerate(keys):
        lab, col, mk = METHODS[k]
        ax.plot(mat[k], y + (j - 2) * 0.13, ls="none", marker=mk, color=col, label=lab, markeredgecolor=SURF)
    ax.set_yticks(y, names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("hazard-free success (pooled per site)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    ax.set_title(f"Per site ({d.a.split}, base cost; * = misregistered, D042)", loc="left", pad=40)
    tab = mat.reset_index().rename(columns={"index": "location"})
    out.figure(fig, "fig05_per_site", tab, "Per-site hazard-free success for every method.",
               "readout per_location (base) + pairs file")
    # matrix (heatmap)
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(locs) + 1.6))
    v = mat.to_numpy(float)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", SEQ)
    ax.imshow(v, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color=SURF if v[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(keys)), [label(k).replace(": ", ":\n") for k in keys], fontsize=8)
    ax.set_yticks(range(len(locs)), names, fontsize=8)
    ax.grid(False)
    ax.set_title(f"Success matrix: site × method ({d.a.split}, base)", loc="left")
    out.figure(fig, "fig06_site_matrix", tab, "Heatmap version of the per-site table (site × method).",
               "readout per_location (base) + pairs file")


def fig_paired(d: Data, out: Out):
    pp = d.per_pair("base")
    if pp is None:
        return out.skip("fig07_paired_outcomes", "per-pair csv (base) missing")
    pr = d.pairs().set_index("pair_id")["straight|success"]
    pp = pp.assign(**{"straight|success": pp.pair_id.map(pr)})
    comps = [("sp_k1", "px"), ("sp_k1", "straight")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    rows = []
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", SEQ)
    for ax, (a, b) in zip(axes, comps):
        e = pp[[f"{a}|success", f"{b}|success"]].dropna()
        M = np.array([[((e.iloc[:, 0] == i) & (e.iloc[:, 1] == j)).sum() for j in (1, 0)] for i in (1, 0)], float)
        ax.imshow(M / M.sum(), cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                f = M[i, j] / M.sum()
                ax.text(j, i, f"{int(M[i, j]):,}\n{100 * f:.1f} %", ha="center", va="center", fontsize=9,
                        color=SURF if f > 0.55 else INK)
                rows.append(dict(comparison=f"{a} vs {b}", row=f"{a} {'safe' if i == 0 else 'crosses hazard'}",
                                 col=f"{b} {'safe' if j == 0 else 'crosses hazard'}", n_pairs=int(M[i, j]),
                                 fraction=f))
        ax.set_xticks([0, 1], [f"{label(b)}\nsafe", "crosses\nhazard"], fontsize=8)
        ax.set_yticks([0, 1], ["ours\nsafe", "crosses\nhazard"], fontsize=8)
        ax.grid(False)
        ax.set_title(f"ours vs {label(b)}", loc="left", fontsize=10)
    fig.suptitle(f"Paired outcomes per start–goal pair ({d.a.split}, base)", x=0.01, ha="left")
    out.figure(fig, "fig07_paired_outcomes", pd.DataFrame(rows),
               "2×2 matrices of per-pair success: ours vs full-map search and ours vs straight line.",
               "per-pair csv (base) + pairs file", "Pairs where both routes were found.")


def fig_difficulty(d: Data, out: Out):
    pp = d.per_pair("base")
    if pp is None:
        return out.skip("fig08_success_by_difficulty", "per-pair csv (base) missing")
    pr = d.pairs().set_index("pair_id")
    e = pp.assign(**{"straight|success": pp.pair_id.map(pr["straight|success"]), "dist_px": pp.pair_id.map(pr.dist_px)})
    edges = np.quantile(e.dist_px, np.linspace(0, 1, 6))
    e["dist_bin"] = pd.cut(e.dist_px, edges, include_lowest=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    rows = []
    diffs = sorted(e.difficulty.dropna().unique())
    for j, k in enumerate(METHODS):
        lab, col, mk = METHODS[k]
        col_s = f"{k}|success"
        g = e.groupby("difficulty")[col_s].mean().reindex(diffs)
        a1.bar(np.arange(len(diffs)) + (j - 2) * 0.16, g.to_numpy(), width=0.15, color=col, edgecolor=SURF,
               label=lab)
        h = e.groupby("dist_bin", observed=True)[col_s].mean()
        mids = [iv.mid for iv in h.index]
        a2.plot(mids, h.to_numpy(), color=col, marker=mk, markeredgecolor=SURF, label=lab)
        rows += [dict(method=lab, group="difficulty", bin=str(x), success=v) for x, v in g.items()]
        rows += [dict(method=lab, group="straight-line distance (px)", bin=str(x), success=v) for x, v in h.items()]
    a1.set_xticks(range(len(diffs)), diffs)
    a1.set_xlabel("pair difficulty (pairs file)")
    a1.set_ylabel("hazard-free success (mean over pairs)")
    a1.grid(axis="x", visible=False)
    a2.set_xlabel("start–goal distance (px, quintile bins)")
    a2.legend(loc="lower center", bbox_to_anchor=(-0.1, 1.02), ncol=5, fontsize=8)
    a1.set_ylim(0, 1)
    fig.suptitle(f"Success by pair difficulty and distance ({d.a.split}, base)", x=0.01, y=1.08, ha="left")
    out.figure(fig, "fig08_success_by_difficulty", pd.DataFrame(rows),
               "Success split by pair difficulty (easy/hard: straight line hits a hazard or not) and by distance.",
               "per-pair csv (base) + pairs file", "Unweighted mean over pairs (not location-pooled).")


def fig_search_effort(d: Data, out: Out):
    pp = d.per_pair("base")
    if pp is None:
        return out.skip("fig09_search_effort", "per-pair csv (base) missing")
    area = 100 * pp["sp_k1|area_px"] / TILE_PX
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = (pp["sp_k1|expansions"] / pp["px|expansions"]).replace([np.inf, -np.inf], np.nan).dropna()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.hist(area.dropna(), bins=50, color=BLUE, edgecolor=SURF, linewidth=0.5)
    a1.axvline(area.median(), color=INK2, ls="--", lw=1)
    a1.annotate(f"median {area.median():.1f} %", (area.median(), a1.get_ylim()[1] * 0.9), xytext=(4, 0),
                textcoords="offset points", fontsize=8.5, color=INK2)
    a1.set_xlabel("corridor area (% of tile; full-map search = 100 %)")
    a1.set_ylabel("pairs")
    a2.hist(ratio, bins=50, color=BLUE, edgecolor=SURF, linewidth=0.5)
    a2.axvline(ratio.median(), color=INK2, ls="--", lw=1)
    a2.annotate(f"median {ratio.median():.3f}", (ratio.median(), a2.get_ylim()[1] * 0.9), xytext=(4, 0),
                textcoords="offset points", fontsize=8.5, color=INK2)
    a2.set_xlabel("pixel expansions: corridor ÷ full map")
    fig.suptitle(f"Search effort per route ({d.a.split}, base)", x=0.01, ha="left")
    q = lambda s: dict(median=s.median(), p10=s.quantile(0.1), p90=s.quantile(0.9), mean=s.mean())  # noqa: E731
    rows = [dict(measure="corridor_area_pct", **q(area.dropna())), dict(measure="expansion_ratio", **q(ratio))]
    out.figure(fig, "fig09_search_effort", pd.DataFrame(rows),
               "Distribution of corridor area and of pixel expansions relative to full-map search.",
               "per-pair csv (base)")


def fig_failures(d: Data, out: Out):
    pp = d.per_pair("base")
    if pp is None:
        return out.skip("fig10_failures_and_length", "per-pair csv (base) missing")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.7))
    rows = []
    for k in ("sp_k1", "px", "oracle", "grid_k1"):
        lab, col, _ = METHODS[k]
        f = pp.loc[pp[f"{k}|success"] == 0, f"{k}|hazard_len_m"].dropna().sort_values()
        if len(f):
            a1.plot(f.to_numpy(), np.arange(1, len(f) + 1) / len(f), color=col, label=f"{lab} (n={len(f):,})")
            rows.append(dict(method=lab, measure="hazard_len_m_on_failures", median=f.median(),
                             p90=f.quantile(0.9), n=len(f)))
        if k != "oracle":
            r = pp[f"{k}|length_ratio"].dropna().sort_values()
            a2.plot(r.to_numpy(), np.arange(1, len(r) + 1) / len(r), color=col, label=lab)
            rows.append(dict(method=lab, measure="length_ratio", median=r.median(), p90=r.quantile(0.9), n=len(r)))
    a1.set_xscale("log")
    a1.set_xlabel("hazard length crossed by a failed route (m, log)")
    a1.set_ylabel("cumulative share of failed routes")
    a1.legend(fontsize=7.5, loc="lower right")
    a2.set_xlim(np.nanpercentile(pp["sp_k1|length_ratio"], 1), np.nanpercentile(pp["sp_k1|length_ratio"], 99))
    a2.set_xlabel("route length ÷ oracle route length")
    a2.set_ylabel("cumulative share of routes")
    a2.legend(fontsize=7.5, loc="lower right")
    fig.suptitle(f"How badly routes fail, and how long they are ({d.a.split}, base)", x=0.01, ha="left")
    out.figure(fig, "fig10_failures_and_length", pd.DataFrame(rows),
               "CDF of hazard length crossed on failed routes, and CDF of route-length ratio to the oracle.",
               "per-pair csv (base)", "Oracle failures = pairs where every route crosses some true hazard.")


def _timing_bars(t, mc=False):
    m = {k: 1000 * v for k, v in t["median_s"].items() if isinstance(v, (int, float))}
    cnn = m.get("cnn_mc_s", np.nan) if mc else m["cnn_s"]
    return m, [("ours, GPU CNN", [cnn, m["graph_build_s"], m["coarse_graph_s"], m["coarse_search_s"], m["corridor_k1_s"]]),
               ("full-map search, GPU CNN", [cnn, 0, 0, 0, m["px_full_s"]]),
               ("ours, CPU CNN (1 thread)", [m["cnn_cpu"], m["graph_build_s"], m["coarse_graph_s"],
                                             m["coarse_search_s"], m["corridor_k1_s"]]),
               ("full-map search, CPU CNN (1 thread)", [m["cnn_cpu"], 0, 0, 0, m["px_full_s"]])]


def fig_timing(d: Data, out: Out):
    t = d.timing("base")
    if t is None:
        return out.skip("fig11_timing_breakdown / fig12_replanning", "timing json (base) missing")
    m, bars = _timing_bars(t)
    segs = [("CNN hazard map", BLUE), ("graph build", ORANGE), ("coarse graph", AQUA), ("coarse route", YELLOW),
            ("pixel search", MAGENTA)]
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    rows = []
    for i, (name, vals) in enumerate(bars):
        fpf._stack(ax, i, [(s, v, c) for (s, c), v in zip(segs, vals)])
        rows.append(dict(pipeline=name, **{s: v for (s, _), v in zip(segs, vals)}, total_ms=sum(vals)))
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("time for one route from a new tile (ms, median over timed tiles)")
    ax.grid(axis="y", visible=False)
    for s, c in segs:
        ax.barh([np.nan], [0], color=c, label=s)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=8)
    ax.set_title(f"Where the time goes ({d.a.split}, base cost)", loc="left", pad=26)
    out.figure(fig, "fig11_timing_breakdown", pd.DataFrame(rows),
               "Stacked median stage times per route: ours vs full-map search, GPU and 1-thread CPU CNN.",
               "timing json (base)", "Same compiled search engine for corridor and full-map search.")
    # re-planning model
    s = {k: v for k, v in t["median_s"].items()}
    n = np.arange(1, 61)
    ours = 1000 * ((s["cnn_s"] + s["graph_build_s"] + s["coarse_graph_s"]) / n + s["coarse_search_s"] + s["corridor_k1_s"])
    full = 1000 * (s["cnn_s"] / n + s["px_full_s"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(n, ours, color=BLUE, label=label("sp_k1"))
    ax.plot(n, full, color=ORANGE, ls="--", label=label("px"))
    cross = n[ours <= full]
    if cross.size:
        ax.axvline(cross[0], color=MUTED, lw=1, ls=":")
        ax.annotate(f"ours cheaper from {cross[0]} routes per tile", (cross[0], ax.get_ylim()[1] * 0.9),
                    xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel("routes planned on the same tile (re-planning)")
    ax.set_ylabel("time per route (ms, GPU CNN)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title(f"Re-planning on one tile: one-time costs shared ({d.a.split})", loc="left")
    out.figure(fig, "fig12_replanning", pd.DataFrame(dict(routes_per_tile=n, ours_ms=ours, full_map_ms=full)),
               "Time per route when N routes are planned on one tile (CNN and graph built once).",
               "timing json (base)", "Model from measured medians, not a timed re-planning run.")


def fig_map_quality(d: Data, out: Out):
    s, p = d.bennu("summary"), d.bennu("per_location")
    if s is None or p is None:
        return out.skip("fig13_map_confusion / fig14_map_per_site", "map metrics (bennu) missing")
    r = s[s["aggregate"] == "pooled"].iloc[0]
    # SAFE positive (D030): ts safe->safe, fs hazard predicted safe, tu hazard->hazard, fu safe predicted hazard
    M = np.array([[r.tu, r.fs], [r.fu, r.ts]], float)
    Mn = M / M.sum(axis=1, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", SEQ)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(Mn, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{100 * Mn[i, j]:.1f} %\n({M[i, j] / 1e6:.0f} M px)", ha="center", va="center",
                    fontsize=9, color=SURF if Mn[i, j] > 0.55 else INK)
    ax.set_xticks([0, 1], ["predicted\nhazard", "predicted\nsafe"])
    ax.set_yticks([0, 1], ["true\nhazard", "true\nsafe"])
    ax.grid(False)
    ax.set_title(f"CNN hazard map, p ≥ 0.5 ({d.a.split} pixels)", loc="left", fontsize=10)
    rows = [dict(truth=t, pred=pc, pixels=M[i, j], row_share=Mn[i, j])
            for i, t in enumerate(["hazard", "safe"]) for j, pc in enumerate(["hazard", "safe"])]
    out.figure(fig, "fig13_map_confusion", pd.DataFrame(rows),
               "Row-normalised confusion matrix of the CNN map at the fixed 0.5 threshold, all valid pixels.",
               "map metrics summary (pooled)", "Tiles overlap, so pixels repeat across tiles.")
    # per site
    p = p.sort_values("alias")
    meas = [("auroc_e012", "AUROC", BLUE, "o"), ("recall_hazard", "hazard recall", ORANGE, "s"),
            ("precision_hazard", "hazard precision", AQUA, "D"), ("prevalence", "true hazard share", YELLOW, "v")]
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(p) + 1.7))
    y = np.arange(len(p))
    for j, (c, lab, col, mk) in enumerate(meas):
        if c in p:
            ax.plot(p[c], y + (j - 1.5) * 0.15, ls="none", marker=mk, color=col, label=lab, markeredgecolor=SURF)
    ax.set_yticks(y, [f"{a} *" if a in d.drops else a for a in p.alias], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
    ax.set_xlabel("value (0–1)")
    ax.set_title(f"CNN map quality per site ({d.a.split}; * = D042)", loc="left", pad=26)
    out.figure(fig, "fig14_map_per_site", p, "Per-site AUROC, hazard recall/precision and true hazard share.",
               "map metrics per_location")


# ----------------------------------------------------------------------------- tables
def tables(d: Data, out: Out):
    # main results (+ straight line)
    m = main_rows(d)
    if m is not None:
        cols = ["run", "key", "scope", "n_pairs", "n_loc", "found_rate", "success_pooled", "success_pooled_ci_lo",
                "success_pooled_ci_hi", "success_location_mean", "success_location_mean_ci_lo",
                "success_location_mean_ci_hi", "regret_median", "length_ratio_median", "path_len_median_m"]
        t = m.reindex(columns=cols).copy()
        t.insert(2, "method", t.key.map(label))
        t = t.rename(columns={"run": "setting"})
        out.table(t, "tab01_main_results", "Every setting × method × scope with CIs, regret and length.",
                  "readout summary + pairs file", f"Hazard-free success on the {d.a.split} split (95 % location "
                  "bootstrap CI, 2,000 resamples, seed 0).")
        short = t[(t.scope == "all") & t.setting.isin(["base", "(any)"])]
        short = short.assign(success=[f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in
                                      zip(short.success_pooled, short.success_pooled_ci_lo, short.success_pooled_ci_hi)])
        out.table(short[["method", "n_pairs", "found_rate", "success", "length_ratio_median", "path_len_median_m"]],
                  "tab02_main_compact", "Compact headline table for the paper body (base, all sites).",
                  "tab01", "Route safety vs baselines (base cost, all sites).")
    s = d.readout("summary")
    if s is not None:
        dl = s[(s.key.isin(["sp_k1", "px"])) & (s.run != "base")]
        dl = dl[["run", "key", "scope", "delta_success_vs_ref_pooled", "delta_success_vs_ref_pooled_ci_lo",
                 "delta_success_vs_ref_pooled_ci_hi", "wilcoxon_p_vs_ref", "n_loc_higher_vs_ref"]]
        out.table(dl.assign(key=dl.key.map(label)).rename(columns={"run": "setting", "key": "method"}),
                  "tab03_settings_vs_base", "Change in success of each setting vs base, paired CI and Wilcoxon p.",
                  "readout summary", "Settings vs base: paired location-bootstrap CI and Wilcoxon signed-rank p "
                  "over locations.", digits=4)
    p = d.readout("per_location")
    if p is not None:
        e = p[p.run == "base"].pivot_table(index=["location", "dropped_location"], columns="key",
                                           values="success_pooled").reset_index()
        n = p[(p.run == "base") & (p.key == "sp_k1")].set_index("location").n_pairs
        e.insert(2, "n_pairs", e.location.map(n))
        out.table(e.rename(columns={k: label(k) for k in METHODS}), "tab04_per_site",
                  "Per-site success for every method (base).", "readout per_location", "Per-site hazard-free success.")
    # timing
    rows = []
    for st in SETTINGS:
        t = d.timing(st)
        if t is None:
            continue
        med = {k: 1000 * v for k, v in t["median_s"].items() if isinstance(v, (int, float))}
        cnn = med.get("cnn_mc_s", med["cnn_s"]) if st == "unc" and np.isfinite(med.get("cnn_mc_s", np.nan)) \
            else med["cnn_s"]
        ours = cnn + med["graph_build_s"] + med["coarse_graph_s"] + med["coarse_search_s"] + med["corridor_k1_s"]
        rows.append(dict(setting=st, cnn_gpu_ms=cnn, cnn_cpu_1thread_ms=med.get("cnn_cpu"),
                         graph_build_ms=med["graph_build_s"], coarse_graph_ms=med["coarse_graph_s"],
                         coarse_search_ms=med["coarse_search_s"], corridor_search_ms=med["corridor_k1_s"],
                         full_map_search_ms=med["px_full_s"], pixel_astar_ms=med.get("astar_full_s"),
                         ours_one_route_ms=ours, full_map_one_route_ms=cnn + med["px_full_s"],
                         search_speedup=med["px_full_s"] / med["corridor_k1_s"],
                         gpu=t.get("env", {}).get("gpu"), cpu=t.get("env", {}).get("cpu")))
    if rows:
        out.table(pd.DataFrame(rows), "tab05_timing", "Median stage times per setting and speed-up of the search.",
                  "timing json per setting", "Median times per route (ms). Pixel A* uses a separate pure-Python "
                  "engine; its wall time is not comparable to the compiled search. For unc the GPU CNN time is the MC-dropout "
                  "time (all passes); the CPU CNN time is one pass.", digits=2)
    c = d.readout("cost")
    pp = d.per_pair("base")
    if c is not None:
        g = c[["run", "n_tiles", "n_nodes_mean", "n_nodes_median", "n_nodes_p10", "n_nodes_p90",
               "pixels_per_node_median", "n_edges_median"]].copy()
        if pp is not None:
            g["corridor_area_pct_median"] = 100 * pp["sp_k1|area_px"].median() / TILE_PX
            g["expansion_ratio_median"] = (pp["sp_k1|expansions"] / pp["px|expansions"]).median()
        out.table(g.rename(columns={"run": "setting"}), "tab06_graph_and_search",
                  "Graph size statistics and search area.", "readout cost.csv + per-pair csv (base)",
                  "Superpixel graph size per tile and corridor search area.")
    b = d.bennu("per_location")
    bs = d.bennu("summary")
    if b is not None and bs is not None:
        keep = ["n_tiles", "auroc_e012", "precision_hazard", "recall_hazard", "precision_safe", "sensitivity_safe",
                "accuracy", "miou", "prevalence", "pred_hazard_share"]
        t = b[["alias"] + [k for k in keep if k in b]].copy()
        t.insert(1, "D042_misregistered", t.alias.isin(d.drops))
        for _, r in bs.iterrows():
            t.loc[len(t)] = {"alias": r["aggregate"], **{k: r[k] for k in keep if k in r and k != "n_tiles"}}
        out.table(t, "tab07_map_quality", "CNN map metrics per site at p ≥ 0.5, plus pooled and mean rows.",
                  "map metrics per_location + summary", "CNN hazard-map quality (safe = positive class for "
                  "precision_safe / sensitivity_safe; AUROC on the E012 pixel sample).")
    # settings definition
    rows = []
    for st in SETTINGS:
        f = sorted(glob.glob(str(d.t / f"fp_{d.a.split}_{d.a.tag}_{st}_{d.a.split}_shard0of*_meta.json")))
        if f:
            mj = json.loads(Path(f[0]).read_text())
            d._use(Path(f[0]))
            rows.append(dict(setting=st, description=SET_LABEL[st], cost_family=mj.get("cost_family"),
                             cost_knob=mj.get("cost_knob"), budget_scale=mj.get("budget_scale"),
                             allocation=mj.get("allocation"), cnn_set=mj.get("cnn_set"),
                             cnn_ckpt_sha256=next(iter((mj.get("cnn_ckpt_sha256") or {"": ""}).values()))[:12]))
    if rows:
        out.table(pd.DataFrame(rows), "tab08_settings_definition", "What each cost setting is (from run metadata).",
                  "shard0 meta.json per setting", "Cost settings, fixed on val before the test run.")
    dataset_table(d, out)


def dataset_table(d: Data, out: Out):
    rows = []
    for split in ("train", "val", "test"):
        p = ROOT / f"data/processed/tile_manifest_physical_v3_{split}.csv"
        if not p.exists():
            continue
        d._use(p)
        man = pd.read_csv(p, usecols=["alias", "hazardous_frac", "nodata_frac", "pixel_size_m"])
        pairs = None
        pf = ROOT / f"results/pairs/pairs_{split}.csv"
        if split != "train" and pf.exists():
            d._use(pf)
            pairs = pd.read_csv(pf, usecols=["alias", "difficulty"])
        for alias, g in man.groupby("alias"):
            r = dict(split=split, location=alias, terrain=alias.split("_")[0], tiles=len(g),
                     hazard_share_mean=g.hazardous_frac.mean(), nodata_share_mean=g.nodata_frac.mean(),
                     pixel_size_m=g.pixel_size_m.median(),
                     note="excluded from CNN training (D010/D011)" if alias in TRAIN_EXCLUDED and split == "train"
                     else ("misregistered (D042/K016)" if alias in DROPS.get(split, []) else ""))
            if pairs is not None:
                q = pairs[pairs.alias == alias]
                r.update(pairs=len(q), hard_pair_share=(q.difficulty == "hard").mean() if len(q) else np.nan)
            rows.append(r)
    if rows:
        out.table(pd.DataFrame(rows), "tab09_dataset", "Tiles, pairs, hazard share and pixel size per split and site.",
                  "tile manifests + pairs files", "Dataset: HiRISE tiles (512 × 512 px) with DEM-derived hazard "
                  "labels, per split and site.")


def provenance(out: Out):
    rows = []
    for rel in sorted(out.inputs):
        p = ROOT / rel
        h = hashlib.sha256(p.read_bytes()).hexdigest() if p.stat().st_size < 2_000_000_000 else "too large"
        rows.append(dict(file=rel, bytes=p.stat().st_size, sha256=h))
    pd.DataFrame(rows).to_csv(out.tab_dir / "tab99_provenance.csv", index=False)
    out.index.append(("table", "tab99_provenance", "Every input file read, with size and sha256.", "this script"))


def readme(out: Out, a):
    lines = [f"# Paper figures and tables ({a.split} headline, tag {a.tag})", "",
             f"Made by `scripts/paper_figures.py`. Command: `{' '.join(sys.argv)}`", "",
             "Each figure: `figures/<name>.pdf` (vector, for LaTeX), `.png` (preview), `.csv` (plotted numbers).",
             "Each table: `tables/<name>.csv` and `.tex` (booktabs; needs `\\usepackage{booktabs,graphicx}`).", "",
             "| kind | name | what it shows | numbers from |", "|---|---|---|---|"]
    lines += [f"| {k} | {n} | {w} | {s} |" for k, n, w, s in out.index]
    lines += ["", "## Not made by this script",
              "- Picture panels of real tiles (photo, true hazards, CNN map, superpixels + corridor, routes) need one "
              "CNN pass per tile (GPU, a few minutes). Run after the test runner has finished, on val tiles with "
              "the shipped graph:",
              "  `python scripts/fp_path_panels.py --graph_dir data/processed/graphs_A_ad_s0p5 "
              "--run_prefix results/tables/fp_val_ad_s0p5_base --out_dir results/figures/paper_panels_val`",
              "", "## Disclosures that must go with these numbers (START_HERE §4)",
              "- Settings and graph budget were chosen on val; val was reused for every choice; one CNN seed.",
              "- D042: two misregistered test sites; every headline also has the `without_dropped` row.",
              "- The test split was viewed during earlier development (E005).",
              "- The unc setting's shard 4 stopped once on an out-of-memory error and was resumed with the same "
              "frozen command (D040 rule 2); record this with E033.",
              "- Adaptive vs uniform (val_fig4) is a val result; the test run covers the adaptive graph only.",
              "- No timing on rover-class hardware; GPU/CPU are a desktop RTX 3060 Ti / Ryzen 5 5600X.", ""]
    (out.root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--tag", default="ad_s0p5", help="graph tag of the shipped pipeline (D047: ad_s0p5)")
    ap.add_argument("--readout", default="settings", help="readout name: fp_readout_<split>_<name>_*")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--pairs", default=None, help="default results/pairs/pairs_<split>.csv")
    ap.add_argument("--bennu_prefix", default=None,
                    help="map-metrics prefix in --tables (default fp_test_bennu / bennu_threshold_val)")
    ap.add_argument("--out_dir", default=None, help="default results/figures/paper_<split>")
    ap.add_argument("--formats", default="pdf,png")
    ap.add_argument("--no_val_design", action="store_true", help="skip the val graph-size / adaptive-vs-uniform figures")
    a = ap.parse_args()
    a.pairs = a.pairs or f"results/pairs/pairs_{a.split}.csv"
    a.bennu_prefix = a.bennu_prefix or ("fp_test_bennu" if a.split == "test" else "bennu_threshold_val")
    root = ROOT / (a.out_dir or f"results/figures/paper_{a.split}")
    if root.exists() and any(root.iterdir()):
        sys.exit(f"{root} is not empty; pass a new --out_dir (results are never overwritten)")
    fpf.style()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})   # editable text in the PDFs
    a.out = Out(root, [f.strip() for f in a.formats.split(",") if f.strip()])
    d = Data(a)
    for f in (fig_pipeline_diagram, fig_main_success, fig_gap, fig_settings, fig_per_site, fig_paired,
              fig_difficulty, fig_search_effort, fig_failures, fig_timing, fig_map_quality):
        f(d, a.out)
    tables(d, a.out)
    if not a.no_val_design:
        vargs = argparse.Namespace(tables=a.tables, pairs="results/pairs/pairs_val.csv", prefix="")
        vo = ValOut(a.out)
        for f in (fpf.fig1_size_curve, fpf.fig2_size_time, fpf.fig3_search_area, fpf.fig4_matched_delta):
            f(vargs, vo)
    provenance(a.out)
    readme(a.out, a)
    n = {k: sum(1 for i in a.out.index if i[0] == k) for k in ("figure", "table", "skipped")}
    print(f"\n{n['figure']} figures, {n['table']} tables, {n['skipped']} skipped -> {root}")


if __name__ == "__main__":
    main()
