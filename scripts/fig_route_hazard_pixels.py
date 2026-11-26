"""
fig_route_hazard_pixels.py
--------------------------
Map figure for the pixel tolerance (D052): real routes drawn on the image with every hazard pixel they cross marked,
and which limits each route passes. Display only: it reads finished results and changes no setting.

Selection rule (fixed, not by eye): corridor (sp_k1) routes of the chosen split, misregistered sites left out, split
into four bands by hazard pixels crossed: 0, 1-10, 11-30, more than 30. In each band the route at the band's median
hazard-pixel count is taken; ties go to the route length nearest the band's median route length, then to pair_id;
each panel is from a different site. The oracle route of the same pair is drawn for comparison.

Every drawn route is re-planned and must reproduce the stored pixel counts of fp_pixtol_<split>; otherwise it stops.
Writes PNG + PDF + csv into results/figures/route_hazard_pixels_<split>/ and refuses a non-empty folder.

Run from project root (env research):
    python scripts/fig_route_hazard_pixels.py --split test --final_test
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import pixel_tolerance as pt  # noqa: E402

BLUE, RED, INK, MUTED, GREY = "#2a78d6", "#e34948", "#0b0b0b", "#52514e", "#3a3a38"
DROP = {"val": ("Canyon Walls_059382",), "test": ("Canyon Walls_074900", "Valleys_029246")}
BANDS = [("no hazard pixel", 0, 0), ("1 to 10 hazard pixels", 1, 10), ("11 to 30 hazard pixels", 11, 30),
         ("more than 30 hazard pixels", 31, 10 ** 9)]
NICE = {"strict": "strict (0 px)", "le_10px": "≤10 px", "le_20px": "≤20 px", "le_30px": "≤30 px",
        "le_10pct": "≤10 %", "le_20pct": "≤20 %", "le_50pct": "≤50 %"}


def pick(d: pd.DataFrame, split: str) -> list[tuple[str, pd.Series]]:
    d = d[~d.alias.isin(DROP[split])]
    out, used = [], set()
    for name, lo, hi in BANDS:
        b = d[(d["sp_k1|hazard_px"] >= lo) & (d["sp_k1|hazard_px"] <= hi) & ~d.alias.isin(used)].copy()
        b["dh"] = (b["sp_k1|hazard_px"] - b["sp_k1|hazard_px"].median()).abs()
        b["dl"] = (b["sp_k1|route_px"] - b["sp_k1|route_px"].median()).abs()
        r = b.sort_values(["dh", "dl", "pair_id"]).iloc[0]
        out.append((name, r))
        used.add(r.alias)
    return out


def replan(split: str, final_test: bool, pair_ids: list[str]) -> dict:
    from scripts import corridor_p0 as cp
    from src.evaluation.path_scoring import rasterize_polyline
    from src.planning.astar import load_planning_config
    from src.planning.corridor import coarse_path, corridor_mask, mcp_search, polyline, regions_on_points
    cfg = cp.resolve_cfg(split, "data/processed/graphs_A_ad_s0p5")
    man, pairs = cp.read_set(cfg)
    where = {p["pair_id"]: (stem, p) for stem, ps in pairs.items() for p in ps}
    mapper, params, out = cp.CnnMapper(), load_planning_config(), {}
    for pid in pair_ids:
        stem, p = where[pid]
        T = cp.load_tile(cfg, man[stem], stem, mapper, params, "recipe2", allow_test=final_test)
        cg = cp.build_coarse(T, ("sp",))[0][1]
        s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        seed = regions_on_points(cg.pm, polyline(cg, coarse_path(cg, s, g), s, g))
        routes = {"sp_k1": mcp_search(T["cost_pred"], s, g, corridor_mask(cg.pm, cg.nbr, seed, 1)).path,
                  "oracle": mcp_search(T["cost_true"], s, g).path}
        hz = (np.asarray(T["hazard"]) > 0) & np.asarray(T["valid"], bool)
        out[pid] = dict(T=T, s=s, g=g, hz=hz, routes={k: rasterize_polyline(v) for k, v in routes.items()})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--final_test", action="store_true", help="needed for --split test (display of finished results)")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final_test:
        sys.exit("--split test needs --final_test")
    out = ROOT / "results" / "figures" / f"route_hazard_pixels_{args.split}"
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to write into a non-empty folder: {out}")
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / f"results/tables/fp_pixtol_{args.split}_shard*_per_pair.csv")))],
                  ignore_index=True)
    chosen = pick(d, args.split)
    R = replan(args.split, args.final_test, [r.pair_id for _, r in chosen])
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 14.2), facecolor="white")
    rows = []
    for ax, (band, r) in zip(axes.ravel(), chosen):
        q = R[r.pair_id]
        T, hz = q["T"], q["hz"]
        got = {}
        for m in ("sp_k1", "oracle"):
            rr, cc = q["routes"][m]
            got[m] = (pt.route_pixels(rr, cc), int(np.unique(rr[hz[rr, cc]] * 100003 + cc[hz[rr, cc]]).size))
            want = (int(r[f"{m}|route_px"]), int(r[f"{m}|hazard_px"]))
            if got[m] != want:
                sys.exit(f"{r.pair_id} {m}: re-planned {got[m]} != stored {want}")
        img = np.asarray(T["image"])
        ax.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99), interpolation="nearest")
        over = np.zeros((*hz.shape, 4))
        over[hz] = (*matplotlib.colors.to_rgb(RED), 0.28)
        ax.imshow(over, interpolation="nearest")
        orr, occ = q["routes"]["oracle"]
        ax.plot(occ, orr, color="white", lw=3.4, zorder=3)
        ax.plot(occ, orr, color=GREY, lw=1.6, ls=(0, (3, 2)), zorder=4)
        rr, cc = q["routes"]["sp_k1"]
        ax.plot(cc, rr, color="white", lw=4.2, zorder=5)
        ax.plot(cc, rr, color=BLUE, lw=2.2, zorder=6)
        h = hz[rr, cc]
        ax.scatter(cc[h], rr[h], s=26, c=RED, edgecolors="white", linewidths=0.9, zorder=7)
        for (pr, pc), mk, lab in ((q["s"], "^", "start"), (q["g"], "s", "goal")):
            ax.plot(pc, pr, mk, ms=10, mfc="white", mec=INK, mew=1.5, zorder=9)
            ax.annotate(lab, (pc, pr), xytext=(0, 13 if pr > 40 else -14), textcoords="offset points", ha="center",
                        va="center", fontsize=8.5, color=INK, zorder=10,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        bar = 100.0 / T["px_m"]
        ax.plot([16, 16 + bar], [496, 496], color="white", lw=5, zorder=8)
        ax.plot([16, 16 + bar], [496, 496], color=INK, lw=2.4, zorder=9)
        ax.text(16 + bar / 2, 486, "100 m", ha="center", va="bottom", fontsize=8, color=INK, zorder=10,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
        ax.set_xticks([])
        ax.set_yticks([])
        n_px, n_h = got["sp_k1"]
        ok = {k: bool(v[0]) for k, v in pt.within([n_h], [n_px]).items()}
        passed = [NICE[k] for k in pt.limit_names() if ok[k]]
        failed = [NICE[k] for k in pt.limit_names() if not ok[k]]
        ax.set_title(f"{band.capitalize()}: {r.alias.replace('_', ' ')} ({T['px_m']:.0f} m pixels)\n"
                     f"corridor route {n_px} px, {n_h} hazard px ({100 * n_h / n_px:.1f} %); "
                     f"oracle {got['oracle'][0]} px, {got['oracle'][1]} hazard px", fontsize=9.5, loc="left", color=INK)
        ax.text(0.01, -0.012, "passes: " + (", ".join(passed) if passed else "none") + "\nfails: "
                + (", ".join(failed) if failed else "none"), transform=ax.transAxes, fontsize=8.5, color=MUTED,
                va="top", ha="left")
        rows.append({"band": band, "pair_id": r.pair_id, "alias": r.alias, "pixel_m": T["px_m"], "route_px": n_px,
                     "hazard_px": n_h, "hazard_share": n_h / n_px, "oracle_route_px": got["oracle"][0],
                     "oracle_hazard_px": got["oracle"][1], "passes": " ".join(passed), "fails": " ".join(failed)})
    handles = [Line2D([], [], color=BLUE, lw=2.6, label="corridor route (CNN A, shipped system)"),
               Line2D([], [], ls="", marker="o", ms=7, mfc=RED, mec="white", label="hazard pixel crossed by the route"),
               Line2D([], [], color=GREY, lw=1.8, ls=(0, (3, 2)), label="oracle route (planned on the true map)"),
               Patch(fc=RED, alpha=0.28, label="true hazard (DEM: slope ≥ 20° or roughness ≥ 2 m)"),
               Line2D([], [], ls="", marker="^", ms=9, mfc="white", mec=INK, label="start"),
               Line2D([], [], ls="", marker="s", ms=8, mfc="white", mec=INK, label="goal")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f"{args.split.upper()}: routes and the hazard pixels they cross (one route per band, picked by a fixed rule)",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.075, 1, 0.975), h_pad=7.0)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"route_hazard_pixels_{args.split}"
    fig.savefig(out / f"{stem}.png", dpi=170, facecolor="white")
    fig.savefig(out / f"{stem}.pdf", facecolor="white")
    with open(out / f"{stem}.csv", "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(pd.DataFrame(rows).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
