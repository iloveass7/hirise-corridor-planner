"""Picture panels of real val tiles for the final pipeline (plan 2026-11-02): photo, true hazards, CNN map,
superpixels + corridor, and the routes (ours, full-map pixel search, oracle, straight line).

Routes are re-planned with the same code, graph and CNN as the corridor run. The planner is deterministic, so each
re-planned route must reproduce the stored per-pair numbers; every panel's check is written to
<out_dir>/panels_check.csv (success and cost on the true map vs the run's per-pair csv).

GPU job (one CNN pass per tile): run it only when no other heavy job is running (K030).

  python scripts/fp_path_panels.py                       # 1 success + 1 failure per val site
  python scripts/fp_path_panels.py --pair_ids "<id>,<id>"
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.corridor_p0 import load_tile, read_set, resolve_cfg  # noqa: E402
from src.evaluation.cnn_maps import CnnMapper  # noqa: E402
from src.evaluation.path_scoring import score_path  # noqa: E402
from src.planning.astar import load_planning_config  # noqa: E402
from src.planning.corridor import (build_coarse_graph, coarse_path, corridor_mask, mcp_search,  # noqa: E402
                                   polyline, regions_on_points)

BLUE, ORANGE, AQUA, YELLOW, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
INK, INK2, SURF = "#1f1f1e", "#52514c", "#fcfcfb"
DROP = "Canyon Walls_059382"


def routes(T, s, g):
    """Same planners as corridor_p0.plan_pair for keys oracle, px and sp_k1, plus the straight segment."""
    o = mcp_search(T["cost_true"], s, g)
    px = mcp_search(T["cost_pred"], s, g)
    cg = build_coarse_graph(T["pm"], T["cost_pred"])
    nodes = coarse_path(cg, s, g)
    ours, mask = None, np.zeros_like(T["pm"], bool)
    if nodes is not None:
        pts = polyline(cg, nodes, s, g)
        mask = corridor_mask(cg.pm, cg.nbr, regions_on_points(cg.pm, pts), 1)
        ours = mcp_search(T["cost_pred"], s, g, mask).path
    return dict(oracle=o.path, px=px.path, sp_k1=ours, straight=[s, g]), mask


def pick(pp: pd.DataFrame, per_site: int, seed: int) -> pd.DataFrame:
    """Per site: `per_site` routes that are hazard-free and `per_site` that fail although the oracle succeeds."""
    rng = np.random.default_rng(seed)
    out = []
    for alias, d in pp.groupby("alias", sort=True):
        ok = d[d["sp_k1|success"] == 1.0]
        bad = d[(d["sp_k1|success"] == 0.0) & (d["oracle|success"] == 1.0)]
        for name, cand in (("success", ok), ("failure", bad)):
            if len(cand):
                idx = rng.choice(len(cand), size=min(per_site, len(cand)), replace=False)
                out.append(cand.iloc[np.sort(idx)].assign(case=name))
    return pd.concat(out, ignore_index=True)


def draw(T, rt, mask, meta, scored, png: Path):
    img = T["image"]
    lo, hi = np.percentile(img[np.isfinite(img)], [1, 99])
    haz = np.ma.masked_where(~((T["hazard"] > 0) & T["valid"]), np.ones_like(img))
    nodata = np.ma.masked_where(T["valid"], np.ones_like(img))
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 10.2), facecolor=SURF)
    for a in ax.ravel():
        a.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        a.set_xticks([]), a.set_yticks([])
    a = ax[0, 0]
    a.imshow(haz, cmap=matplotlib.colors.ListedColormap([RED]), alpha=0.5)
    a.imshow(nodata, cmap=matplotlib.colors.ListedColormap(["#9a9992"]), alpha=0.6)
    a.set_title("(a) HiRISE tile + DEM-truth hazards (red)", loc="left", fontsize=10)
    a = ax[0, 1]
    im = a.imshow(T["prob"], cmap="Oranges", vmin=0, vmax=1)
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.02, label="CNN hazard probability")
    a.set_title("(b) CNN hazard map (from the photo only)", loc="left", fontsize=10)
    a = ax[1, 0]
    a.imshow(np.ma.masked_where(~mask, np.ones_like(img)), cmap=matplotlib.colors.ListedColormap([BLUE]), alpha=0.35)
    a.imshow(np.ma.masked_where(~find_boundaries(T["pm"], mode="inner"), np.ones_like(img)),
             cmap=matplotlib.colors.ListedColormap(["#ffffff"]), alpha=0.8)
    a.set_title(f"(c) {T['n']} superpixels + 1-ring corridor (blue, {100 * mask.mean():.0f} % of tile)",
                loc="left", fontsize=10)
    a = ax[1, 1]
    a.imshow(haz, cmap=matplotlib.colors.ListedColormap([RED]), alpha=0.3)
    style = dict(oracle=(AQUA, "-", "oracle (true map)"), px=(ORANGE, "--", "full-map pixel search"),
                 straight=(YELLOW, ":", "straight line"), sp_k1=(BLUE, "-", "ours (corridor)"))
    for k in ("oracle", "px", "straight", "sp_k1"):
        if rt[k] is None:
            continue
        col, ls, lab = style[k]
        r, c = np.array(rt[k]).T
        flag = "hazard-free" if scored[k]["success"] == 1.0 else f"{scored[k]['hazard_len_m']:.0f} m in hazard"
        a.plot(c, r, color=col, ls=ls, lw=2.2 if k == "sp_k1" else 1.8, label=f"{lab}: {flag}")
    (sr, sc), (gr, gc) = rt["straight"]
    a.plot([sc], [sr], "o", color=INK, ms=8, markeredgecolor="white")
    a.plot([gc], [gr], "*", color=INK, ms=13, markeredgecolor="white")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), fontsize=8.5, frameon=False, ncol=1)
    a.set_title("(d) Routes, start ● goal ★", loc="left", fontsize=10)
    site = meta["alias"] + (" (misregistered site)" if meta["alias"] == DROP else "")
    fig.suptitle(f"{site} — tile {meta['stem']} — pair {meta['pair_id']} ({meta['case']})", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.savefig(png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph_dir", default="data/processed/graphs_A_ad_s1p0")
    ap.add_argument("--cnn_set", default="recipe2")
    ap.add_argument("--run_prefix", default="results/tables/fp_val_ad_s1p0_base",
                    help="corridor run whose per-pair numbers the re-planned routes must reproduce")
    ap.add_argument("--out_dir", default="results/figures/fp_val_paths")
    ap.add_argument("--per_site", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pair_ids", default=None, help="comma list instead of the per-site pick")
    args = ap.parse_args()

    files = sorted(glob.glob(str(ROOT / f"{args.run_prefix}_val_shard*of*_per_pair.csv")))
    if not files:
        sys.exit(f"no per-pair csvs for {args.run_prefix}")
    cols = ["pair_id", "stem", "alias", "sp_k1|success", "oracle|success", "px|success",
            "sp_k1|cost_true", "px|cost_true", "oracle|cost_true"]
    pp = pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)
    if args.pair_ids:
        sel = pp[pp.pair_id.isin(args.pair_ids.split(","))].assign(case="chosen")
    else:
        sel = pick(pp, args.per_site, args.seed)
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    pngs = [out / f"panel_{r.alias.replace(' ', '_')}_{r.case}_{r.pair_id.replace('#', '-')}.png"
            for r in sel.itertuples()]
    clash = [p for p in pngs + [out / "panels_check.csv"] if p.exists()]
    if clash:
        sys.exit(f"Refusing to overwrite {clash[0]} (choose a new --out_dir)")

    cfg = resolve_cfg("val", args.graph_dir)
    params = load_planning_config()
    man, pairs = read_set(cfg)
    mapper = CnnMapper()
    checks, tiles = [], {}
    for (r, png) in zip(sel.itertuples(), pngs):
        if r.stem not in tiles:
            tiles = {r.stem: load_tile(cfg, man[r.stem], r.stem, mapper, params, args.cnn_set)}
        T = tiles[r.stem]
        p = next(q for q in pairs[r.stem] if q["pair_id"] == r.pair_id)
        s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        rt, mask = routes(T, s, g)
        scored = {k: (score_path(v, T["cost_true"], T["hazard"], T["valid"], T["px_m"]) if v is not None
                      else dict(success=float("nan"), cost=float("nan"), hazard_len_m=float("nan")))
                  for k, v in rt.items()}
        row = dict(pair_id=r.pair_id, alias=r.alias, case=r.case, png=png.name)
        ok = True
        for k in ("sp_k1", "px", "oracle"):
            want_s = float(pp.loc[pp.pair_id == r.pair_id, f"{k}|success"].iloc[0])
            want_c = float(pp.loc[pp.pair_id == r.pair_id, f"{k}|cost_true"].iloc[0])
            got_s, got_c = scored[k]["success"], scored[k]["cost"]
            same = (got_s == want_s) and abs(got_c - want_c) <= 1e-9 * max(abs(want_c), 1e-12)
            ok &= same
            row.update({f"{k}_success_run": want_s, f"{k}_success_replanned": got_s,
                        f"{k}_cost_run": want_c, f"{k}_cost_replanned": got_c})
        row["straight_success"] = scored["straight"]["success"]
        row["reproduces_run"] = ok
        checks.append(row)
        draw(T, rt, mask, dict(alias=r.alias, stem=r.stem, pair_id=r.pair_id, case=r.case), scored, png)
        print(f"{png.name}  reproduces run: {ok}", flush=True)
    pd.DataFrame(checks).to_csv(out / "panels_check.csv", index=False)
    n_bad = sum(not c["reproduces_run"] for c in checks)
    print(f"{len(checks)} panels in {out}; {n_bad} did not reproduce the run's numbers")


if __name__ == "__main__":
    main()
