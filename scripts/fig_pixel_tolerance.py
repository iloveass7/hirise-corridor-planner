"""
fig_pixel_tolerance.py
----------------------
Figures for the hazard-tolerance results (D049 metres, D052 pixels; E051/E052/E056/E057), from FINISHED csv files only.

  tolerance_<split>.png/.pdf   share of routes within each limit (pixels; share of the route) for the straight line,
                               full-map search, the corridor and the oracle, with 95 % location-bootstrap intervals
  table_<split>.png            the same numbers as a table image, plus pixels per route
  tolerance_<split>.csv        the plotted numbers

Writes into results/figures/pixel_tolerance/ and refuses a non-empty folder.
Run from project root (env research):  python scripts/fig_pixel_tolerance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures" / "pixel_tolerance"
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = [("straight", "Straight line", "#eb6834", "s"), ("px", "Full-map search", "#1baf7a", "D"),
          ("sp_k1", "Corridor (ours)", "#2a78d6", "o"), ("oracle", "Oracle (true map)", "#52514e", "^")]
PIX = [("strict", "0"), ("le_10px", "≤ 10"), ("le_20px", "≤ 20"), ("le_30px", "≤ 30")]
PCT = [("strict", "0 %"), ("le_10pct", "≤ 10 %"), ("le_20pct", "≤ 20 %"), ("le_50pct", "≤ 50 %")]
N_SITES = {"val": 7, "test": 14}
N_PAIRS = {"val": "76,400", "test": "194,820"}


def panel(ax, a, limits, title, xlabel):
    x = list(range(len(limits)))
    for key, name, col, mk in SERIES:
        y = [a.loc[(key, k)].pooled for k, _ in limits]
        lo = [a.loc[(key, k)].pooled - a.loc[(key, k)].pooled_lo for k, _ in limits]
        hi = [a.loc[(key, k)].pooled_hi - a.loc[(key, k)].pooled for k, _ in limits]
        dash = (0, (4, 3)) if key == "oracle" else "-"
        off = {"straight": -0.09, "px": 0.03, "sp_k1": -0.03, "oracle": 0.09}[key]
        xs = [i + off for i in x]
        ax.errorbar(xs, y, yerr=[lo, hi], color=col, lw=0, elinewidth=1.2, capsize=0, zorder=2)
        ax.plot(xs, y, color=col, lw=2, ls=dash, marker=mk, ms=8 if key != "px" else 7,
                mfc=col if key != "px" else SURF, mec=SURF if key != "px" else col, mew=1.6 if key == "px" else 2,
                zorder=3, label=name)
    ax.set_xticks(x, [b for _, b in limits])
    ax.set_xlim(-0.4, len(limits) - 0.4)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    # no direct labels: the corridor and full-map lines overlap, and the straight line sits within 0.02 of them;
    # the legend plus the table image carry identity.


def table_image(split, a, pix, path):
    rows = []
    for key, name, *_ in SERIES:
        rows.append([name] + [f"{a.loc[(key, k)].pooled:.3f}" for k, _ in PIX[:1] + PIX[1:] + PCT[1:]]
                    + [f"{pix.loc[(key, 'route_px_mean')].pooled:.0f}", f"{pix.loc[(key, 'hazard_px_mean')].pooled:.1f}",
                       f"{pix.loc[(key, 'percentiles')].hazard_px_median:.0f}",
                       f"{pix.loc[(key, 'percentiles')].routes_with_any_hazard:.3f}"])
    cols = ["Route", "Strict", "≤ 10 px", "≤ 20 px", "≤ 30 px", "≤ 10 %", "≤ 20 %", "≤ 50 %",
            "Route px\n(mean)", "Hazard px\n(mean)", "Hazard px\n(median)", "Routes with\nany hazard"]
    fig, ax = plt.subplots(figsize=(13.2, 2.6), facecolor=SURF)
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", colLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    t.scale(1, 1.75)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURF)
        if r == 0:
            cell.set_text_props(color=MUTED, fontweight="bold")
            cell.set_height(cell.get_height() * 1.35)
        elif rows[r - 1][0].startswith("Corridor"):
            cell.set_text_props(color=INK, fontweight="bold")
        if c == 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"
    t.auto_set_column_width(list(range(len(cols))))
    ax.set_title(f"{split.upper()}: share of routes within each hazard limit (pooled over {N_PAIRS[split]} pairs, "
                 f"{N_SITES[split]} sites) and pixels per route", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURF)
    plt.close(fig)


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"refusing to write into a non-empty folder: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("test", "val"):
        s = pd.read_csv(ROOT / f"results/tables/fp_pixtol_{split}_summary.csv")
        a = s[s.scope == "all"].set_index(["method", "limit"])
        p = pd.read_csv(ROOT / f"results/tables/fp_pixtol_{split}_pixels.csv")
        pix = p[p.scope == "all"].set_index(["method", "statistic"])
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), facecolor=SURF, sharey=True)
        panel(axes[0], a, PIX, "Limit in hazard pixels per route", "hazard pixels on the route")
        panel(axes[1], a, PCT, "Limit as a share of the route's pixels", "hazard pixels ÷ route pixels")
        axes[0].set_ylabel("share of routes within the limit", color=MUTED, fontsize=9)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9)
        fig.suptitle(f"{split.upper()}: hazard tolerance by route type (CNN A; pooled over {N_PAIRS[split]} pairs, "
                     f"{N_SITES[split]} sites; bars = 95 % location-bootstrap interval)", x=0.01, ha="left",
                     fontsize=11, color=INK)
        fig.text(0.01, 0.905, "0 = strict success, the main score. Limits were chosen after the metre results (D052). "
                 "One pixel is 1 m, or 2 m at 2 m-DTM sites.", fontsize=8.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.07, 1, 0.9))
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"tolerance_{split}.{ext}", dpi=200, facecolor=SURF)
        plt.close(fig)
        table_image(split, a, pix, OUT / f"table_{split}.png")
        rows = [{"split": split, "method": k, "limit": lim, "pooled": a.loc[(k, lim)].pooled, "lo": a.loc[(k, lim)].pooled_lo,
                 "hi": a.loc[(k, lim)].pooled_hi, "site_mean": a.loc[(k, lim)].site_mean}
                for k, *_ in SERIES for lim, _ in PIX + PCT[1:]]
        pd.DataFrame(rows).to_csv(OUT / f"tolerance_{split}.csv", index=False)
    print("written", sorted(x.name for x in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
