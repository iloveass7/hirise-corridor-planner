"""Per-stage figures for the thesis (final pipeline only), drawn from stored results and val tiles.

Nothing is trained, tuned or scored anew. Tile figures re-run the frozen CNN on val tiles and assert that the result
reproduces the stored run; chart figures read finished tables and assert the numbers that the thesis quotes.
Test data: only finished test tables, plus the photos and labels of the 14 tiles in results/diagnostics/test_qc_v3.

Run in the momo env (fig_momo_maps needs timm):
  python scripts/thesis_figures.py --out_dir Paper/PA-GNN_Supervisor_Report_FINAL/thesis/images [--only labels,training]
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
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BLUE, ORANGE, AQUA, YELLOW, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
INK, INK2, GRID = "#1f1f1e", "#52514c", "#e4e3df"
GDIR, CKPT = "data/processed/graphs_A_ad_s0p5", "checkpoints/cnn_recipe2_s42_best.pt"
MOMO = "checkpoints/momo_vitb16_s42_best.pt"
WALK = "Craters_017719_r13056_c2816#13"          # the tile and pair of the existing success panel
LONG = "Volcanic_046700_r1792_c256#17"           # a long val route that bends (existing failure panel)
PLAIN = "Valleys_042016_r2560_c3584"             # a tile without refinement (checked: 100 regions)
TAB = ROOT / "results/tables"
DROP_VAL, DROP_TEST = ["Canyon Walls_059382"], ["Canyon Walls_074900", "Valleys_029246"]
W = 6.3                                          # text width, inches

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.edgecolor": "#9a9992", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "lines.linewidth": 1.6, "savefig.dpi": 220, "pdf.fonttype": 42})


class Ctx:
    """Lazy loader of val tiles (one CNN pass each, cached)."""

    def __init__(self, out):
        self.out, self._T, self._m = out, {}, None

    def save(self, fig, name):
        fig.savefig(self.out / f"{name}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("figure", name, flush=True)

    def val(self):
        if self._m is None:
            from scripts.corridor_p0 import read_set, resolve_cfg
            from src.evaluation.cnn_maps import CnnMapper
            from src.planning.astar import load_planning_config
            self.cfg = resolve_cfg("val", GDIR)
            self.man, self.pairs = read_set(self.cfg)
            self.params, self._m = load_planning_config(), CnnMapper()
        return self._m

    def tile(self, stem):
        m = self.val()
        if stem not in self._T:
            from scripts.corridor_p0 import load_tile
            self._T[stem] = load_tile(self.cfg, self.man[stem], stem, m, self.params, "recipe2")
        return self._T[stem]

    def pair(self, pid):
        stem = pid.split("#")[0]
        T = self.tile(stem)
        p = next(q for q in self.pairs[stem] if q["pair_id"] == pid)
        return T, (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))


def bare(a, title=None):
    a.set_xticks([]), a.set_yticks([]), a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    if title:
        a.set_title(title)


def gray(a, img, **k):
    lo, hi = np.percentile(img[np.isfinite(img)], [1, 99])
    a.imshow(img, cmap="gray", vmin=lo, vmax=hi, **k)


def over(a, mask, color, alpha):
    a.imshow(np.ma.masked_where(~mask, np.ones(mask.shape)), cmap=ListedColormap([color]), alpha=alpha,
             interpolation="nearest")


def ends(a, s, g):
    a.plot([s[1]], [s[0]], "o", color=INK, ms=6, mec="white", mew=1)
    a.plot([g[1]], [g[0]], "*", color=INK, ms=11, mec="white", mew=1)


def bar(fig, im, a, label):
    c = fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
    c.set_label(label, fontsize=7), c.ax.tick_params(labelsize=6.5), c.outline.set_visible(False)


def stored(prefix, n):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(TAB / f"{prefix}_shard*of{n}_per_pair.csv")))],
                     ignore_index=True)


# ------------------------------------------------------------------------------------------------ data chapter
def fig_dataset_sites(c):
    d = pd.read_csv(ROOT / "results/figures/paper_test/tables/tab09_dataset.csv")
    terr = sorted(d.terrain.unique())
    fig, ax = plt.subplots(figsize=(W, 2.9))
    for k, (sp, col, mk) in enumerate([("train", BLUE, "o"), ("val", ORANGE, "s"), ("test", AQUA, "^")]):
        for used, lab in ((True, {"train": "train (used)", "val": "validation", "test": "test"}[sp]),
                          (False, "train (excluded)")):
            q = d[(d.split == sp) & (d.note.fillna("").str.contains("excluded") != used)]
            if len(q):
                ax.scatter([terr.index(t) + (k - 1) * 0.2 for t in q.terrain], 100 * q.hazard_share_mean,
                           s=14 + q.tiles / 22, marker=mk, color=col if used else "white",
                           edgecolor="white" if used else col, linewidth=0.8, label=lab, zorder=3, clip_on=False)
    ax.set_xticks(range(len(terr)), terr), ax.set_ylabel("mean hazard share of tiles (%)")
    ax.set_ylim(bottom=0), ax.grid(axis="x", visible=False)
    h, l = ax.get_legend_handles_labels()
    leg = ax.legend(h, l, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    for x in leg.legend_handles:
        x.set_sizes([28])
    n = d.groupby("split").tiles.sum().to_dict()
    assert n == {"train": 19075, "val": 3820, "test": 9741} and len(d) == 50, n
    c.save(fig, "th_dataset_sites")


def fig_test_sites(c):
    q = pd.read_csv(ROOT / "results/diagnostics/test_qc_v3/test_sites_typical_tile.csv")
    m = pd.read_csv(ROOT / "data/processed/tile_manifest_physical_v3_test.csv")
    m["stem"] = [Path(p).stem for p in m.image_npy]
    m["key"] = m.alias + "_r" + m.row.astype(str) + "_c" + m.col.astype(str)
    fig, ax = plt.subplots(3, 5, figsize=(W, 4.9))
    for a in ax.ravel():
        bare(a)
    for a, r in zip(ax.ravel(), q.itertuples()):
        rec = m[m.key == r.stem].iloc[0]
        assert abs(rec.hazardous_frac - r.hazardous_frac) < 1e-3, r.stem
        img = np.load(rec.image_npy).astype(float)
        gray(a, img)
        over(a, (np.load(rec.hazard_npy) > 0) & np.load(rec.valid_npy).astype(bool), RED, 0.5)
        a.set_title(r.alias.replace("_", "\n") + ("*" if r.alias in DROP_TEST else "") + f" ({100 * r.hazardous_frac:.1f}%)",
                    fontsize=6.5, fontweight="normal")
    fig.subplots_adjust(hspace=0.30, wspace=0.05)
    c.save(fig, "th_test_sites")


def fig_labels(c):
    import rasterio
    from rasterio.windows import Window
    from src.data.dem_processing import compute_roughness, compute_slope
    stem = WALK.split("#")[0]
    T, rec = c.tile(stem), c.man[stem]
    v = pd.read_csv(ROOT / "data/raw/mars_terrain_vault.csv").set_index("alias").loc[rec["alias"]]
    r0, c0, P = int(rec["row"]), int(rec["col"]), 16
    with rasterio.open(ROOT / "data/raw/dem" / v.dtm_path) as ds:
        z = ds.read(1, window=Window(c0 - P, r0 - P, 512 + 2 * P, 512 + 2 * P)).astype(np.float32)
        px = abs(ds.transform.a)
    ok = z > -1e6
    sl = compute_slope(z.copy(), ok, px)[P:-P, P:-P]
    ro = compute_roughness(z.copy(), ok, 7)[P:-P, P:-P]
    haz = (sl >= 20) | (ro >= 2.0)
    same = float((haz == (T["hazard"] > 0))[T["valid"]].mean())
    print(f"  label rebuild agrees with stored label on {100 * same:.4f} % of valid pixels, pixel {px:.3f} m")
    assert same > 0.9999
    risk = np.load(rec["risk_npy"]).astype(float)
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.3))
    z = z[P:-P, P:-P]
    gray(ax[0, 0], T["image"]), bare(ax[0, 0], "(a) HiRISE tile")
    im = ax[0, 1].imshow(z - z.min(), cmap="Blues"), bare(ax[0, 1], "(b) elevation")
    bar(fig, im[0], ax[0, 1], "m above tile minimum")
    im = ax[0, 2].imshow(sl, cmap="Oranges", vmin=0, vmax=40), bare(ax[0, 2], "(c) slope")
    bar(fig, im[0], ax[0, 2], "degrees")
    im = ax[1, 0].imshow(ro, cmap="Oranges", vmin=0, vmax=2), bare(ax[1, 0], "(d) roughness")
    bar(fig, im[0], ax[1, 0], "m")
    im = ax[1, 1].imshow(risk, cmap="Oranges", vmin=0, vmax=1), bare(ax[1, 1], "(e) risk target $r^*$")
    bar(fig, im[0], ax[1, 1], "")
    gray(ax[1, 2], T["image"]), bare(ax[1, 2], "(f) hazard target $H^*$")
    both = [((sl >= 20) & (ro < 2), ORANGE), ((sl >= 20) & (ro >= 2), RED), ((sl < 20) & (ro >= 2), BLUE)]
    for mk, col in both:
        over(ax[1, 2], mk & T["valid"], col, 0.75)
    for (mk, col), lab in zip(both, ("slope only", "both", "roughness only")):
        ax[1, 2].plot([], [], "s", color=col, label=f"{lab} ({100 * (mk & T['valid']).sum() / T['valid'].sum():.1f}%)")
    ax[1, 2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), fontsize=6.5, handletextpad=0.1)
    for a in (ax[0, 0], ax[1, 2]):                            # keep all six panels the same size
        cb = fig.colorbar(im[0], ax=a, fraction=0.046, pad=0.02)
        cb.ax.set_visible(False)
    fig.tight_layout(w_pad=0.6)
    c.save(fig, "th_labels")


# --------------------------------------------------------------------------------------------- hazard prediction
def fig_training(c):
    d = pd.read_csv(ROOT / "data/processed/cnn_recipe2_s42_train_log.csv")
    key = "val_pr_auc_loc_mean"
    best = int(d.loc[d[key].idxmax(), "epoch"])
    assert best == 23 and int(d.epoch.max()) == 38, (best, d.epoch.max())
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.1))
    ax[0].plot(d.epoch, d.train_focal, color=BLUE, label="train")
    ax[0].plot(d.epoch, d.val_focal, color=ORANGE, label="validation")
    ax[0].set_title("(a) focal loss"), ax[0].legend(fontsize=7, loc="lower left"), ax[0].set_ylim(0, 0.055)
    ax[1].plot(d.epoch, d[key], color=BLUE, label="site mean")
    ax[1].plot(d.epoch, d.val_pr_auc, color=ORANGE, label="pooled")
    ax[1].set_title("(b) validation PR-AUC"), ax[1].set_ylim(0, 0.75), ax[1].legend(fontsize=7, ncol=2, loc="upper left")
    sites = [k for k in d.columns if k.startswith("val_auroc_") and "loc" not in k]
    for k in sites:
        ax[2].plot(d.epoch, d[k], color="#b9b8b2", lw=0.8)
    ax[2].plot(d.epoch, d[sites].mean(axis=1), color=BLUE, label="mean of 7 sites")
    ax[2].plot([], [], color="#b9b8b2", lw=0.8, label="one site")
    ax[2].set_title("(c) validation AUROC"), ax[2].legend(fontsize=7, loc="lower right"), ax[2].set_ylim(0.4, 1)
    for a in ax:
        a.axvline(best, color=INK2, lw=0.8), a.set_xlabel("epoch")
    ax[0].text(best + 0.6, 0.002, "epoch 23\nkept", fontsize=6.5)
    fig.tight_layout(w_pad=0.8)
    c.save(fig, "th_training")


def typical_val(c):
    m = pd.read_csv(ROOT / "data/processed/tile_manifest_physical_v3_val.csv")
    out = []
    for al, d in m.groupby("alias", sort=True):
        q = d[d.nodata_frac == 0]
        q = q if len(q) else d
        i = (q.hazardous_frac - d.hazardous_frac.mean()).abs().idxmin()
        r = m.loc[i]
        out.append((al, f"{al}_r{r.row}_c{r.col}"))
    return out


def fig_predictions(c):
    tl = typical_val(c)
    fig, ax = plt.subplots(3, 7, figsize=(W, 3.0))
    for j, (al, stem) in enumerate(tl):
        T = c.tile(stem)
        gray(ax[0, j], T["image"]), gray(ax[1, j], T["image"])
        over(ax[1, j], (T["hazard"] > 0) & T["valid"], RED, 0.6)
        im = ax[2, j].imshow(T["prob"], cmap="Oranges", vmin=0, vmax=1)
        for i in range(3):
            bare(ax[i, j])
        ax[0, j].set_title(al.replace("_", "\n") + ("*" if al in DROP_VAL else ""), fontsize=6.5, fontweight="normal")
    for i, t in enumerate(("image", "DEM hazard", "CNN map")):
        ax[i, 0].set_ylabel(t, fontsize=7.5)
    fig.tight_layout(w_pad=0.2, h_pad=0.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01)
    cb.set_label("predicted hazard probability", fontsize=7), cb.outline.set_visible(False), cb.ax.tick_params(labelsize=6.5)
    c.save(fig, "th_predictions")


def fig_reliability(c):
    from scripts.route_caution_zones import N_BINS, ece_from_counts
    H = {}
    for f in sorted(glob.glob(str(TAB / "fp_caution_test_shard*of5_hist.npz"))):
        for a, h in np.load(f).items():
            H[a] = H.get(a, 0) + h
    tot = sum(H.values())
    e = ece_from_counts(tot[0], tot[1])
    assert len(H) == 14 and abs(e - 0.159) < 5e-4, e
    n = 20
    idx = np.arange(N_BINS) * n // N_BINS
    mid = (np.arange(N_BINS) + 0.5) / N_BINS
    neg, pos = (np.bincount(idx, tot[k], n) for k in (0, 1))
    p = np.bincount(idx, (tot[0] + tot[1]) * mid, n) / np.maximum(neg + pos, 1)
    ok = neg + pos > 1000
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
    ax[0].plot([0, 1], [0, 1], color="#b9b8b2", lw=1), ax[0].text(0.63, 0.68, "perfect calibration", fontsize=6.5, rotation=38, color=INK2)
    ax[0].plot(p[ok], (pos / np.maximum(neg + pos, 1))[ok], "o-", color=BLUE, ms=4, mec="white", mew=0.6)
    ax[0].set_xlabel("predicted probability"), ax[0].set_ylabel("share of hazard pixels")
    ax[0].set_title(f"(a) route pixels, ECE {e:.3f}"), ax[0].set_xlim(0, 1), ax[0].set_ylim(0, 1)
    ax[1].bar((np.arange(n) + 0.5) / n, 100 * (neg + pos) / tot.sum(), width=0.042, color=BLUE)
    ax[1].set_xlabel("predicted probability"), ax[1].set_ylabel("share of route pixels (%)"), ax[1].set_title("(b) where the routes run")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    c.save(fig, "th_reliability")


def fig_momo_sites(c):
    d = pd.read_csv(TAB / "momo_alone_val_per_location.csv")
    p = d[d.model.isin(["old", "new"])].pivot(index="alias", columns="model", values="auroc").sort_values("old")
    assert abs(p.old.mean() - 0.781) < 5e-4 and abs(p.new.mean() - 0.736) < 5e-4, p.mean()
    fig, ax = plt.subplots(figsize=(W * 0.82, 2.3))
    y = np.arange(len(p))
    ax.hlines(y, p.min(axis=1), p.max(axis=1), color="#b9b8b2", lw=1.2)
    ax.plot(p.old, y, "o", color=BLUE, ms=7, mec="white", label="Candidate A (11.7 M parameters)")
    ax.plot(p.new, y, "s", color=ORANGE, ms=6.5, mec="white", label="MOMO (89.6 M parameters)")
    ax.set_yticks(y, [a + ("*" if a in DROP_VAL else "") for a in p.index]), ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUROC on validation pixels"), ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.15, 1.0), fontsize=7.5)
    c.save(fig, "th_momo_sites")


def fig_momo_maps(c):
    tl = typical_val(c)
    fig, ax = plt.subplots(3, 7, figsize=(W, 3.0))
    for j, (al, stem) in enumerate(tl):
        T = c.tile(stem)
        q = c.val().prob(T["image"], MOMO)
        gray(ax[0, j], T["image"]), over(ax[0, j], (T["hazard"] > 0) & T["valid"], RED, 0.6)
        ax[1, j].imshow(T["prob"], cmap="Oranges", vmin=0, vmax=1)
        im = ax[2, j].imshow(q, cmap="Oranges", vmin=0, vmax=1)
        for i in range(3):
            bare(ax[i, j])
        ax[0, j].set_title(al.replace("_", "\n") + ("*" if al in DROP_VAL else ""), fontsize=6.5, fontweight="normal")
    for i, t in enumerate(("DEM hazard", "Candidate A", "MOMO")):
        ax[i, 0].set_ylabel(t, fontsize=7.5)
    fig.tight_layout(w_pad=0.2, h_pad=0.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01)
    cb.set_label("predicted hazard probability", fontsize=7), cb.outline.set_visible(False), cb.ax.tick_params(labelsize=6.5)
    c.save(fig, "th_momo_maps")


# ------------------------------------------------------------------------------------------------------ planning
def fig_partition(c):
    from skimage.segmentation import find_boundaries
    from src.graph.adaptive_slic import compute_terrain_complexity
    T, U = c.tile(WALK.split("#")[0]), c.tile(PLAIN)
    assert T["n"] == 124 and U["n"] == 100, (T["n"], U["n"])
    k = compute_terrain_complexity(T["prob"])
    fig, ax = plt.subplots(1, 4, figsize=(W, 1.95))
    ax[0].imshow(T["prob"], cmap="Oranges", vmin=0, vmax=1), bare(ax[0], "(a) CNN map")
    im = ax[1].imshow(k, cmap="Oranges", vmin=0, vmax=1), bare(ax[1], r"(b) block mean $\kappa_b$")
    for i, j in np.argwhere(k > 0.60):
        ax[1].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.6))
    for a, t, n in ((ax[2], T, "(c) refined"), (ax[3], U, "(d) not refined")):
        gray(a, t["image"]), over(a, find_boundaries(t["pm"], mode="thick"), "#ffffff", 0.9)
        bare(a, f"{n} ({t['n']})")
    for a in ax:
        a.title.set_fontsize(6.8)
    fig.tight_layout(w_pad=0.3)
    c.save(fig, "th_partition")
    print(f"  blocks with kappa > 0.60: {(k > 0.6).sum()} of 256")


def fig_corridor(c):
    from skimage.segmentation import find_boundaries
    from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, mcp_search, polyline,
                                       regions_on_points)
    T, s, g = c.pair(LONG)
    cg = build_coarse_graph(T["pm"], T["cost_pred"])
    nodes = coarse_path(cg, s, g)
    pts = polyline(cg, nodes, s, g)
    seed = regions_on_points(cg.pm, pts)
    m0, m1 = corridor_mask(cg.pm, cg.nbr, seed, 0), corridor_mask(cg.pm, cg.nbr, seed, 1)
    r = mcp_search(T["cost_pred"], s, g, m1)
    ref = stored("fp_val_ad_s0p5_base_val", 5).set_index("pair_id").loc[LONG]
    assert int(m1.sum()) == int(ref["sp_k1|area_px"]) and r.expansions == int(ref["sp_k1|expansions"])
    edge = find_boundaries(T["pm"], mode="inner")
    fig, ax = plt.subplots(2, 2, figsize=(W * 0.86, W * 0.93))
    for a, t in zip(ax.ravel(), ("(a) coarse route on regions", "(b) regions under the line",
                                 f"(c) one-ring corridor, {100 * m1.mean():.0f}%", "(d) pixel route")):
        gray(a, T["image"]), bare(a, t)
    C = cg.centroids
    for u, v in cg.G.edges:
        if u < v:
            ax[0, 0].plot([C[u, 1], C[v, 1]], [C[u, 0], C[v, 0]], color="white", lw=0.7)
    ax[0, 0].plot(C[:, 1], C[:, 0], ".", color="white", ms=3)
    ax[0, 0].plot(C[nodes, 1], C[nodes, 0], "o-", color=BLUE, lw=1.8, ms=4, mec="white", mew=0.6)
    P = np.array(pts)
    for a, mk in ((ax[0, 1], m0), (ax[1, 0], m1), (ax[1, 1], m1)):
        over(a, mk, BLUE, 0.35), over(a, edge, "#ffffff", 0.6)
    for a in (ax[0, 1], ax[1, 0]):
        a.plot(P[:, 1], P[:, 0], color=INK, lw=1.2)
    q = np.array(r.path)
    over(ax[1, 1], (T["hazard"] > 0) & T["valid"], RED, 0.4)
    ax[1, 1].plot(q[:, 1], q[:, 0], color=ORANGE, lw=2)
    for a in ax.ravel():
        ends(a, s, g)
    fig.subplots_adjust(wspace=0.03, hspace=0.09)
    c.save(fig, "th_corridor_steps")
    print(f"  {len(nodes)} coarse regions, seed {len(seed)}")


def fig_expansions(c):
    from skimage.graph import MCP_Geometric
    from src.planning.corridor import build_coarse_graph, coarse_path, corridor_mask, polyline, regions_on_points
    T, s, g = c.pair(LONG)
    cost = T["cost_pred"].astype(float)
    cg = build_coarse_graph(T["pm"], T["cost_pred"])
    m = corridor_mask(cg.pm, cg.nbr, regions_on_points(cg.pm, polyline(cg, coarse_path(cg, s, g), s, g)), 1)
    ref = stored("astar_final_val", 10).set_index("pair_id").loc[LONG]
    fig, ax = plt.subplots(1, 4, figsize=(W, 2.0))
    rr, cc = np.indices(cost.shape)
    for k, (full, star, nm, col) in enumerate([(True, False, "Dijkstra, full map", "dij_full"), (True, True, "A*, full map", "astar_full"),
                                               (False, False, "Dijkstra, corridor", "dij_k1"), (False, True, "A*, corridor", "astar_k1")]):
        sub = cost if full else np.where(m, cost, np.inf)
        cum, _ = MCP_Geometric(sub, fully_connected=True).find_costs([s])
        dr, dc = np.abs(rr - g[0]), np.abs(cc - g[1])
        lo = cost[np.ones_like(m) if full else m].min()
        h = lo * (np.maximum(dr, dc) + (np.sqrt(2) - 1) * np.minimum(dr, dc)) if star else 0.0
        closed = np.isfinite(cum) & (cum + h <= cum[g] * (1 + 1e-12))
        n = int(closed.sum())
        assert abs(n - int(ref[col])) <= (max(3, 0.002 * ref[col])), (nm, n, int(ref[col]))
        a = ax[k]
        gray(a, T["image"], alpha=0.6), over(a, closed, ORANGE if star else BLUE, 0.45), ends(a, s, g)
        bare(a, f"{nm}\n{int(ref[col]):,} cells")
        a.title.set_fontsize(7.5)
    fig.tight_layout(w_pad=0.3)
    c.save(fig, "th_expansions")


def fig_settings_tile(c):
    from scripts.corridor_p0 import cost_pred_for
    from src.planning.corridor import build_coarse_graph, coarse_path, corridor_mask, mcp_search, polyline, regions_on_points
    T, s, g = c.pair(LONG)
    mc = c.val().prob_mc(T["cnn_image"], T["ckpt"], n=10, seed=0)
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.35))
    im = ax[0].imshow(mc.mean(0), cmap="Oranges", vmin=0, vmax=1), bare(ax[0], r"(a) MC mean $\bar q$")
    bar(fig, im[0], ax[0], "")
    im = ax[1].imshow(mc.std(0), cmap="Blues", vmin=0), bare(ax[1], r"(b) MC deviation $\sigma_q$")
    bar(fig, im[0], ax[1], "")
    gray(ax[2], T["image"], alpha=0.8), over(ax[2], (T["hazard"] > 0) & T["valid"], RED, 0.35), bare(ax[2], "(c) corridor routes")
    for nm, fam, kn, col, ls in (("dist", "scale", 0.5, YELLOW, "-"), ("base", "base", 1.0, BLUE, "-"),
                                 ("safe", "scale", 4.0, AQUA, "-"), ("unc", "ucb_mc", 1.0, ORANGE, "--")):
        cp = cost_pred_for(T, c.val(), T["ckpt"], fam, kn, c.params, mc=mc)
        cg = build_coarse_graph(T["pm"], cp)
        mk = corridor_mask(cg.pm, cg.nbr, regions_on_points(cg.pm, polyline(cg, coarse_path(cg, s, g), s, g)), 1)
        q = np.array(mcp_search(cp, s, g, mk).path)
        ax[2].plot(q[:, 1], q[:, 0], color=col, ls=ls, lw=1.5, label=nm)
    ends(ax[2], s, g)
    ax[2].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    fig.tight_layout(w_pad=0.5)
    c.save(fig, "th_settings_tile")


def fig_budget(c):
    F = ROOT / "results/figures/paper_test/figures"
    d, e = pd.read_csv(F / "val_fig1_size_curve.csv"), pd.read_csv(F / "val_fig3_search_area.csv")
    d = d[(d.scope == "all") & d.series.str.contains("SLIC")]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    for s, col, mk in (("adaptive", BLUE, "o"), ("uniform", ORANGE, "s")):
        for a, t, y in ((ax[0], d, "success_pooled"), (ax[1], e, "corridor_area_pct_median")):
            q = t[t.series.str.contains(s)].sort_values("n_nodes_mean")
            a.plot(q.n_nodes_mean, q[y], mk + "-", color=col, ms=5, mec="white", mew=0.6, label=f"{s} SLIC")
    ax[0].set_ylabel("hazard-free success"), ax[0].set_title("(a) success"), ax[0].set_ylim(0.37, 0.41)
    ax[1].set_ylabel("corridor area (% of tile)"), ax[1].set_title("(b) searched area"), ax[1].set_ylim(bottom=0)
    for a in ax:
        a.set_xlabel("mean regions per tile")
    ax[1].legend(fontsize=7.5)
    fig.tight_layout()
    c.save(fig, "th_budget")


# ------------------------------------------------------------------------------------------------------- results
def fig_effort(c):
    d = stored("astar_final_test", 10)
    assert len(d) == 194820
    a, b = d.dij_full / d.dij_k1, d.astar_full / d.astar_k1
    assert abs(a.median() - 2.84) < 5e-3 and abs(b.median() - 1.58) < 5e-3, (a.median(), b.median())
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    bins = np.linspace(0.5, 6, 56)
    for x, col, lab in ((a, BLUE, "Dijkstra"), (b, ORANGE, "A*")):
        ax[0].hist(np.clip(x, bins[0], bins[-1]), bins, histtype="step", color=col, lw=1.6,
                   weights=np.full(len(x), 100 / len(x)), label=f"{lab}: median {x.median():.2f}")
    ax[0].set_xlabel("full-map / corridor cells closed"), ax[0].set_ylabel("share of routes (%)")
    ax[0].set_title("(a) saving from the corridor"), ax[0].legend(fontsize=7)
    q = 100 * d.area_k1 / 512 ** 2
    assert abs(q.median() - 24.6) < 0.05
    ax[1].hist(q, 60, color=BLUE, weights=np.full(len(q), 100 / len(q)))
    ax[1].axvline(q.median(), color=INK, lw=1), ax[1].text(q.median() + 0.8, ax[1].get_ylim()[1] * 0.92, "median 24.6%", fontsize=7)
    ax[1].set_xlabel("corridor area (% of tile)"), ax[1].set_title("(b) corridor area")
    for x in ax:
        x.grid(axis="x", visible=False)
    fig.tight_layout()
    c.save(fig, "th_effort")


def fig_replanning(c):
    t = json.load(open(TAB / "astar_final_test_timing.json"))["median_s"]
    r = json.load(open(TAB / "astar_final_test_readout.json"))["all"]
    pre = 1000 * r["once_per_tile_s"]
    n = np.arange(1, 61)
    be = r["break_even"]
    fa, fd = 1000 * t["c_astar_full_s"], 1000 * t["c_dij_full_s"]
    ka = fa - 1000 * be["corridor_astar_vs_full_astar"]["saving_s"]
    assert be["corridor_astar_vs_full_astar"]["routes"] == 29 and be["corridor_dij_vs_full_dij"]["routes"] == 8
    fig, ax = plt.subplots(figsize=(W * 0.72, 2.5))
    ax.plot(n, n * fd, color=ORANGE, label="full-map Dijkstra")
    ax.plot(n, n * fa, color=AQUA, label="full-map A*")
    ax.plot(n, pre + n * ka, color=BLUE, label="corridor A* with preprocessing")
    x = pre / (fa - ka)
    ax.plot([x], [x * fa], "o", color=INK, ms=5, mec="white")
    ax.annotate("from 29 routes", (x, x * fa), xytext=(x + 2, x * fa - 110), fontsize=7.5)
    x = pre / (fd - ka)
    ax.plot([x], [x * fd], "o", color=INK, ms=5, mec="white")
    ax.annotate("from 8 routes", (x, x * fd), xytext=(x + 2.5, x * fd - 60), fontsize=7.5)
    ax.set_xlim(0, 60), ax.set_ylim(0, 800), ax.set_xlabel("routes planned on one tile"), ax.set_ylabel("total planning time (ms)")
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.12, 1.0), ncol=3, columnspacing=1.0)
    print(f"  pre {pre:.1f} ms, corridor A* {ka:.2f} ms, full A* {fa:.2f}, full Dijkstra {fd:.2f}; crossings {pre / (fa - ka):.2f}, {pre / (fd - ka):.2f}")
    c.save(fig, "th_replanning")


def fig_tolerance(c):
    d = stored("fp_caution_test", 5)
    assert len(d) == 194820
    s = pd.read_csv(TAB / "fp_caution_test_summary.csv")
    s = s[s.scope == "all"].set_index(["group", "metric"]).pooled
    x = np.arange(0, 50.5, 0.5)
    fig, ax = plt.subplots(figsize=(W * 0.72, 2.5))
    for k, col, lab, ls in (("oracle", AQUA, "oracle", "-"), ("px", ORANGE, "full-map search", "-"), ("sp_k1", BLUE, "corridor", "--"),
                            ("straight", YELLOW, "straight line", "-")):
        h = np.sort(d[f"{k}|hazard_len_m"].to_numpy())
        y = np.searchsorted(h, x + 1e-6, side="right") / len(h)
        for t in (0, 5, 10):
            assert abs(y[2 * t] - s[k, f"within_{t}m"]) < 1e-6, (k, t)
        ax.plot(x, y, color=col, ls=ls, label=lab)
    ax.set_ylim(0, 1), ax.set_xlim(0, 50), ax.set_xlabel("tolerated hazard length on the route (m)"), ax.set_ylabel("share of routes")
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)
    c.save(fig, "th_tolerance")


def fig_caution(c, pid="Craters_017719_r10240_c1792#00"):
    from src.evaluation import caution_zones as cz
    from src.evaluation.path_scoring import rasterize_polyline, score_path
    from src.planning.corridor import build_coarse_graph, coarse_path, corridor_mask, mcp_search, polyline, regions_on_points
    T, s, g = c.pair(pid)
    cg = build_coarse_graph(T["pm"], T["cost_pred"])
    mk = corridor_mask(cg.pm, cg.nbr, regions_on_points(cg.pm, polyline(cg, coarse_path(cg, s, g), s, g)), 1)
    p = mcp_search(T["cost_pred"], s, g, mk).path
    ref = stored("fp_caution_val", 5).set_index("pair_id").loc[pid]
    sc = score_path(p, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
    assert abs(sc["hazard_len_m"] - ref["sp_k1|hazard_len_m"]) < 1e-6
    rr, cc = rasterize_polyline(p)
    hz = ((T["hazard"] > 0) & T["valid"])[rr, cc]
    pr = T["prob"][rr, cc]
    x = np.r_[0.0, np.cumsum(cz.step_lengths(rr, cc))] * T["px_m"]
    f = cz.zone_mask(pr, 0.20)
    z = cz.zone_stats(f, hz, *cz.crossings(rr, cc, hz, T["px_m"]))
    assert z["zones"] == int(ref["t0.20|zones"]) and z["caught"] == int(ref["t0.20|caught"])
    print(f"  {pid}: hazard {sc['hazard_len_m']:.1f} m, crossings {z['n_cross']}, caught {z['caught']}, zones {z['zones']}, with hazard {z['zones_true']}, flagged {100 * f.mean():.0f}%")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(width_ratios=[1, 1.75]))
    gray(ax[0], T["image"], alpha=0.85), over(ax[0], (T["hazard"] > 0) & T["valid"], RED, 0.4), bare(ax[0], "(a) route and zones")
    ax[0].plot(cc, rr, color=BLUE, lw=1.4)
    for a, b in cz.runs(f):
        ax[0].plot(cc[a:b], rr[a:b], color=YELLOW, lw=3)
    ends(ax[0], s, g)
    for k, (a, b) in enumerate(cz.runs(f)):
        ax[1].axvspan(x[a], x[b - 1], color=YELLOW, alpha=0.35, lw=0, label="caution zone" if k == 0 else None)
    ax[1].plot(x, pr, color=BLUE, lw=1.2, label="CNN probability")
    ax[1].axhline(0.20, color=INK2, lw=0.8)
    for k, (a, b) in enumerate(cz.runs(hz)):
        ax[1].plot([x[a], max(x[b - 1], x[a] + 4)], [-0.03, -0.03], color=RED, lw=4, solid_capstyle="butt", label="true hazard" if k == 0 else None)
    ax[1].set_ylim(-0.06, pr.max() * 1.35), ax[1].set_xlim(0, x[-1])
    ax[1].set_xlabel("distance along the route (m)"), ax[1].set_title("(b) along the route")
    ax[1].legend(fontsize=7, ncol=3, loc="upper right")
    fig.tight_layout()
    c.save(fig, "th_caution")


FIGS = {k[4:]: v for k, v in list(globals().items()) if k.startswith("fig_") and callable(v)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    c, bad = Ctx(out), []
    for k in (a.only.split(",") if a.only else FIGS):
        try:
            FIGS[k](c)
        except Exception as e:                                   # report every failure, not just the first
            bad.append(k)
            print(f"FAILED {k}: {type(e).__name__}: {e}", flush=True)
    sys.exit(f"failed: {bad}" if bad else 0)


if __name__ == "__main__":
    main()
