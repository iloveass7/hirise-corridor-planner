"""
plot_riskaverse_p1.py — E027 figure: hazard-free success vs median path-length ratio per cost family
(full-tile pixel search on the CNN map, all 38,200 val pairs pooled, every knob value).

Run from project root:
    python scripts/plot_riskaverse_p1.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results/tables/riskaverse_p1_curves.csv"
OUT = ROOT / "results/figures/riskaverse_p1_success_vs_length.png"
SERIES = [("scale", "Cautious scale (no uncertainty)", "#2a78d6", "o"),
          ("mean", "Ensemble mean, cautious scale", "#eb6834", "s"),
          ("ucb", "Ensemble UCB (mean + κ·std)", "#1baf7a", "^"),
          ("ucb_mc", "MC-dropout UCB", "#eda100", "D")]
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e6e5e0"

rows = [r for r in csv.DictReader(open(SRC)) if r["planner"] == "px"]
base = next(r for r in rows if r["family"] == "base")
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
ax.set_facecolor("#fcfcfb")
fig.patch.set_facecolor("#fcfcfb")
for fam, label, colr, mk in SERIES:
    pts = sorted(((float(r["len_median"]), float(r["success"]), float(r["knob"])) for r in rows if r["family"] == fam),
                 key=lambda t: t[2])
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs, ys, color=colr, lw=2, marker=mk, ms=7, mec="#fcfcfb", mew=2, label=label, zorder=3)
    ax.annotate(label.split(" (")[0], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK)
ax.scatter([float(base["len_median"])], [float(base["success"])], s=70, color=INK, zorder=4, label="Baseline (E026 cost)")
ax.annotate("baseline", (float(base["len_median"]), float(base["success"])), xytext=(-8, -12),
            textcoords="offset points", ha="right", fontsize=8, color=INK)
ax.set_xlabel("Median path length ÷ oracle path length", color=MUTED)
ax.set_ylabel("Hazard-free success (true map)", color=MUTED)
ax.set_title("More caution barely helps; adding uncertainty hurts\n(oracle on the true map: 0.715)",
             fontsize=10, color=INK, loc="left")
ax.grid(color=GRID, lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=8)
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_xlim(0.87, 1.06)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(OUT)
print(OUT)
