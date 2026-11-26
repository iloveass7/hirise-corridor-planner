"""
fig_caution_zones.py
--------------------
Example maps of the D049 caution zones (E051, VAL ONLY): CNN A route, caution zones at t = 0.25, true hazards.

The examples are chosen by a fixed rule, not by eye. Over all val routes with at least one true crossing (the
misregistered site Canyon Walls_059382 left out), gain = share of crossings caught by the zones minus the share caught
by the random-shift baseline. Three rows: the 95th, 50th and 5th percentile of gain ("good", "typical", "poor"). The
pair nearest to that gain is taken; ties go to the flagged share nearest to the median flagged share, then to pair_id;
each row is from a different site.

Every route is re-planned and must reproduce the stored counts of fp_caution_val_*; otherwise it stops.
Writes PNG + PDF + a csv of the chosen pairs into results/figures/caution_zones_val/ and refuses a non-empty folder.

Run from project root (env research):  python scripts/fig_caution_zones.py
"""
from __future__ import annotations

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

from src.evaluation import caution_zones as cz  # noqa: E402

T = 0.25
K = f"t{T:.2f}"
DROP = "Canyon Walls_059382"
OUT = ROOT / "results" / "figures" / "caution_zones_val"
BLUE, ORANGE, RED, INK, MUTED = "#2a78d6", "#eb6834", "#e34948", "#0b0b0b", "#52514e"
CASES = (("good", 0.95), ("typical", 0.50), ("poor", 0.05))


def pick(d: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    d = d[(d.n_cross > 0) & (d.alias != DROP)].copy()
    d["gain"] = (d[f"{K}|caught"] - d[f"{K}|rand_caught"]) / d.n_cross
    d["share"] = d[f"{K}|flag_px"] / d.n_px
    med = d["share"].median()
    out, used = [], set()
    for name, q in CASES:
        c = d[~d.alias.isin(used)].copy()
        c["dg"], c["ds"] = (c["gain"] - d["gain"].quantile(q)).abs().round(6), (c["share"] - med).abs().round(6)
        r = c.sort_values(["dg", "ds", "pair_id"]).iloc[0]
        out.append((name, r))
        used.add(r.alias)
    return out


def replan(pair_ids: list[str]) -> dict:
    from scripts import corridor_p0 as cp
    from src.evaluation.path_scoring import rasterize_polyline
    from src.planning.astar import load_planning_config
    from src.planning.corridor import coarse_path, corridor_mask, mcp_search, polyline, regions_on_points
    cfg = cp.resolve_cfg("val", "data/processed/graphs_A_ad_s0p5")
    man, pairs = cp.read_set(cfg)
    where = {p["pair_id"]: (stem, p) for stem, ps in pairs.items() for p in ps}
    mapper, params, out = cp.CnnMapper(), load_planning_config(), {}
    for pid in pair_ids:
        stem, p = where[pid]
        tile = cp.load_tile(cfg, man[stem], stem, mapper, params, "recipe2")
        cg = cp.build_coarse(tile, ("sp",))[0][1]
        s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        seed = regions_on_points(cg.pm, polyline(cg, coarse_path(cg, s, g), s, g))
        res = mcp_search(tile["cost_pred"], s, g, corridor_mask(cg.pm, cg.nbr, seed, 1))
        rr, cc = rasterize_polyline(res.path)
        hz = (np.asarray(tile["hazard"]) > 0) & np.asarray(tile["valid"], bool)
        out[pid] = dict(tile=tile, rr=rr, cc=cc, hz=hz, stem=stem, s=s, g=g)
    return out


def draw_route(ax, rr, cc, flag, lw=1.9):
    ax.plot(cc, rr, color="white", lw=lw + 2.0, solid_capstyle="round", zorder=3)
    ax.plot(cc, rr, color=BLUE, lw=lw, solid_capstyle="round", zorder=4)
    for a, b in cz.runs(flag):
        ax.plot(cc[a:b], rr[a:b], color="white", lw=lw + 4.6, solid_capstyle="round", zorder=5)
        ax.plot(cc[a:b], rr[a:b], color=ORANGE, lw=lw + 2.6, solid_capstyle="round", zorder=6)


def base(ax, img, s, g, px_m):
    ax.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99), interpolation="nearest")
    for (r, c), o, mk, lab in ((s, g, "^", "start"), (g, s, "s", "goal")):
        ax.plot(c, r, mk, ms=9, mfc="white", mec=INK, mew=1.4, zorder=9)
        dx = -10 if c > 440 else (10 if c < 70 else (10 if c >= o[1] else -10))       # away from the route, inside the panel
        dy = 12 if r < o[0] else -12
        if r < 25:
            dy = -12
        elif r > 480:
            dy = 12
        ax.annotate(lab, (c, r), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, zorder=10,
                    ha="left" if dx > 0 else "right", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    bar = 100.0 / px_m
    ax.plot([18, 18 + bar], [494, 494], color="white", lw=5, zorder=8)
    ax.plot([18, 18 + bar], [494, 494], color=INK, lw=2.4, zorder=9)
    ax.text(18 + bar / 2, 484, "100 m", ha="center", va="bottom", fontsize=8, color=INK, zorder=10,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"refusing to write into a non-empty folder: {OUT}")
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / "results/tables/fp_caution_val_shard*_per_pair.csv")))],
                  ignore_index=True)
    chosen = pick(d)
    R = replan([r.pair_id for _, r in chosen])
    fig, axes = plt.subplots(len(chosen), 2, figsize=(10.2, 5.1 * len(chosen) + 0.8), facecolor="white")
    rows, zrows = [], []
    for i, (name, r) in enumerate(chosen):
        q = R[r.pair_id]
        tile, rr, cc, hz = q["tile"], q["rr"], q["cc"], q["hz"]
        prob = np.asarray(tile["prob"])[rr, cc]
        flag, h = cz.zone_mask(prob, T), hz[rr, cc]
        cr, ln = cz.crossings(rr, cc, h, tile["px_m"])
        st = cz.zone_stats(flag, h, cr, ln)
        want = (int(r.n_px), int(r.n_cross), int(r[f"{K}|flag_px"]), int(r[f"{K}|caught"]), int(r[f"{K}|zones"]))
        got = (len(rr), len(cr), st["flag_px"], st["caught"], st["zones"])
        if got != want:
            sys.exit(f"{r.pair_id}: re-planned {got} != stored {want}")
        zones = cz.zone_table(flag, prob, h, rr, cc, tile["px_m"])
        zrows += [{"case": name, "pair_id": r.pair_id, "zone": j + 1, **z} for j, z in enumerate(zones)]
        left, right = axes[i]
        base(left, tile["image"], q["s"], q["g"], tile["px_m"])
        draw_route(left, rr, cc, flag)
        sh, cv = np.array(q["s"]), np.array(q["g"])
        nx, ny = (cv - sh)[::-1] * np.array([-1.0, 1.0]) if len(zones) else (0.0, 0.0)   # normal of start -> goal (x, y)
        norm = max(float(np.hypot(nx, ny)), 1e-9)
        for j, (za, zb) in enumerate(cz.runs(flag)):
            m, side = (za + zb - 1) // 2, 1 if j % 2 == 0 else -1
            left.annotate(str(j + 1), (cc[m], rr[m]), xytext=(side * 17 * nx / norm, -side * 17 * ny / norm),
                          textcoords="offset points", fontsize=8, color=INK, ha="center", va="center", zorder=10,
                          arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=0, shrinkB=0),
                          bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=ORANGE, lw=1.0))
        base(right, tile["image"], q["s"], q["g"], tile["px_m"])
        over = np.zeros((*hz.shape, 4))
        over[hz] = (*matplotlib.colors.to_rgb(RED), 0.55)
        right.imshow(over, interpolation="nearest", zorder=2)
        draw_route(right, rr, cc, np.zeros(len(rr), bool))
        cum = np.r_[0, np.cumsum(flag)]
        for a, b in cr:
            m, hit = (a + b - 1) // 2, cum[b] > cum[a]
            right.plot(cc[m], rr[m], "o" if hit else "X", ms=8 if hit else 10, mfc="white" if hit else INK,
                       mec=INK if hit else "white", mew=1.5, zorder=8)
        left.set_title(f"{name.capitalize()} case: {r.alias.replace('_', ' ')}\nroute {r.route_m:.0f} m, {len(zones)} caution zone"
                       f"{'s' if len(zones) != 1 else ''} over {100 * st['flag_px'] / len(rr):.0f} % of it"
                       + (f", likelihood {min(z['likelihood_mean'] for z in zones):.2f}" + (f" to {max(z['likelihood_mean'] for z in zones):.2f}" if len(zones) > 1 else "") if zones else ""), fontsize=10,
                       loc="left", color=INK)
        right.set_title(f"true hazards: {st['caught']} of {len(cr)} crossings caught\nsame flags placed at random: "
                        f"{r[f'{K}|rand_caught']:.1f} of {len(cr)}", fontsize=10, loc="left", color=INK)
        rows.append({"case": name, "pair_id": r.pair_id, "alias": r.alias, "tile": q["stem"], "gain": r.gain,
                     "gain_percentile": dict(CASES)[name], "flagged_share": r.share, "n_crossings": len(cr),
                     "caught": st["caught"], "caught_random": r[f"{K}|rand_caught"], "zones": st["zones"],
                     "hazard_len_m": r["sp_k1|hazard_len_m"]})
    handles = [Line2D([], [], color=BLUE, lw=2.4, label="route (CNN A, corridor)"),
               Line2D([], [], color=ORANGE, lw=4.5, label=f"caution zone (hazard likelihood ≥ {T:.2f}, ±5 px)"),
               Line2D([], [], ls="", marker="^", ms=9, mfc="white", mec=INK, label="start"),
             Line2D([], [], ls="", marker="s", ms=8, mfc="white", mec=INK, label="goal"),
             Patch(fc=RED, alpha=0.55, label="true hazard (DEM)"),
               Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=INK, label="crossing caught by a zone"),
               Line2D([], [], ls="", marker="X", ms=10, mfc=INK, mec="white", label="crossing missed")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.text(0.01, 0.995, "Left: what the system outputs. Right: what was there. Numbers = caution zones in route order (details in the csv).",
             fontsize=9, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "caution_zones_val_examples.png", dpi=160)
    fig.savefig(OUT / "caution_zones_val_examples.pdf")
    with open(OUT / "caution_zones_val_examples.csv", "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if zrows:
        with open(OUT / "caution_zones_val_examples_zones.csv", "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(zrows[0]))
            w.writeheader()
            w.writerows(zrows)
    print(pd.DataFrame(rows).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
