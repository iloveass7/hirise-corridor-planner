"""
plot_paths_v2.py
----------------
Re-plan and draw A* paths (CNN-only baseline vs GNN) on selected tiles, and
save the waypoint lists. Uses the same planner, start/goal, node risks and
DEM-based HCR as scripts/evaluate_dem_v2.py.

Tiles are chosen by a fixed rule (evenly strided over the sorted graph files,
or explicit --stems), never by their results.

Per tile, writes:
  {out_dir}/{split}/{stem}.png   — 4 panels: image, DEM risk (NoData grey),
                                   baseline node risk, GNN node risk; both
                                   paths drawn, DEM-hazardous waypoints marked
  {out_dir}/{split}/{stem}.json  — waypoints (row, col, node, tier, risk) + metrics

Run from project root:
    python scripts/plot_paths_v2.py \
        --graph_dir data/processed/graphs_noleak_e7 \
        --gnn_ckpt checkpoints/gnn_noleak_s42.pt --seed 42 \
        --split val --n 8
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_dem_v2 import MANIFEST_CSV, load_gnn, nearest_node, path_metrics  # noqa: E402
from src.planning.astar import PhysicsAwareAStar  # noqa: E402
from src.uncertainty.mc_dropout import MCDropoutEstimator  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("plot_paths_v2")
logging.getLogger("src.planning.astar").setLevel(logging.ERROR)


def waypoints(traj) -> list[dict]:
    if traj is None or not traj.success:
        return []
    # row = wp.y, col = wp.x (pipeline.run_stage8 convention)
    return [{"row": float(w.y), "col": float(w.x), "node": int(w.node_id),
             "tier": int(w.tier), "risk": float(w.risk)} for w in traj.waypoints]


def draw_path(ax, wps, risk, valid, thr, color, label, lw, ls):
    if not wps:
        return
    r = np.array([w["row"] for w in wps])
    c = np.array([w["col"] for w in wps])
    ax.plot(c, r, ls, color=color, lw=lw, label=label, alpha=0.9)
    ax.plot(c, r, "o", color=color, ms=3)
    ri, ci = r.astype(int), c.astype(int)
    haz = (valid[ri, ci]) & (risk[ri, ci] > thr)
    ax.plot(c[haz], r[haz], "x", color=color, ms=8, mew=2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw baseline vs GNN A* paths on selected tiles")
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--gnn_ckpt", required=True)
    ap.add_argument("--seed", type=int, required=True, help="Training seed (also seeds MC Dropout)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=8, help="Number of evenly strided tiles")
    ap.add_argument("--offset", type=int, default=0, help="Start index for the stride")
    ap.add_argument("--stems", nargs="*", default=None, help="Explicit tile stems instead of --n")
    ap.add_argument("--with_uncertainty", action="store_true",
                    help="Plan the GNN path with MC Dropout variance (as variant gnn_*_unc)")
    ap.add_argument("--mc_passes", type=int, default=5)
    ap.add_argument("--start", nargs=2, type=int, default=[50, 50], help="row col")
    ap.add_argument("--goal", nargs=2, type=int, default=[460, 460], help="row col")
    ap.add_argument("--hazard_threshold", type=float, default=0.7)
    ap.add_argument("--out_dir", default="results/figures/paths_v2")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    thr = args.hazard_threshold
    graph_dir = Path(args.graph_dir)
    graph_dir = graph_dir if graph_dir.is_absolute() else PROJECT_ROOT / graph_dir
    out_dir = Path(args.out_dir)
    out_dir = (out_dir if out_dir.is_absolute() else PROJECT_ROOT / out_dir) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_CSV) as f:
        manifest = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}

    files = sorted((graph_dir / args.split).glob("*.pt"))
    if args.stems:
        files = [graph_dir / args.split / f"{s}.pt" for s in args.stems]
        rule = f"explicit stems {args.stems}"
    else:
        step = max(1, len(files) // args.n)
        files = files[args.offset::step][: args.n]
        rule = f"every {step}th sorted file from index {args.offset}"
    log.info("Selected %d %s tiles (%s)", len(files), args.split, rule)

    ckpt_path = Path(args.gnn_ckpt)
    model = load_gnn(ckpt_path if ckpt_path.is_absolute() else PROJECT_ROOT / ckpt_path, device)
    est = MCDropoutEstimator(model, n_passes=args.mc_passes, device=device, max_time_ms=float("inf"))
    planner = PhysicsAwareAStar(use_physics_heuristic=True)
    gnn_label = f"GNN s{args.seed}" + (" + unc" if args.with_uncertainty else "")

    for t_idx, f in enumerate(files):
        data = torch.load(str(f), weights_only=False)
        stem = f.stem
        rec = manifest[stem]
        image = np.load(rec["image_npy"]).astype(np.float32)
        risk = np.load(rec["risk_npy"]).astype(np.float32)
        valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)

        pm = data.pixel_membership.numpy().astype(np.int64)
        h = data.x[:, 5].numpy().astype(np.float32)
        with torch.no_grad():
            p = model(data.x.to(device), data.edge_index.to(device)).cpu().numpy().astype(np.float32)
        var = None
        if args.with_uncertainty:
            torch.manual_seed(args.seed * 1_000_003 + t_idx)
            var = est.estimate_node_uncertainty(data)["risk_var"].numpy()

        pos = data.pos.numpy()
        s_node, g_node = nearest_node(pos, *args.start), nearest_node(pos, *args.goal)
        plans = {}
        for name, risks, unc in (("baseline", h, None), ("gnn", p, var)):
            traj = None if s_node == g_node else planner.plan_from_data(
                data, s_node, g_node, node_risks=risks, node_uncertainties=unc, hazard_threshold=thr)
            plans[name] = (traj, waypoints(traj), path_metrics(traj, risk, valid, thr))

        # --- Figure ---
        fig, axes = plt.subplots(1, 4, figsize=(20, 5.4))
        dem = np.ma.masked_where(~valid, risk)
        cmap = plt.get_cmap("RdYlGn_r").copy()
        cmap.set_bad("0.6")
        panels = [
            (image, "gray", None, "Image"),
            (dem, cmap, (0, 1), f"DEM risk (grey = NoData), hazard > {thr}"),
            (h[pm], "RdYlGn_r", (0, 1), "Baseline: node-mean H_learned"),
            (p[pm], "RdYlGn_r", (0, 1), f"{gnn_label}: node risk"),
        ]
        for ax, (img, cm, lim, title) in zip(axes, panels):
            im = ax.imshow(img, cmap=cm, vmin=None if lim is None else lim[0],
                           vmax=None if lim is None else lim[1])
            ax.set_title(title, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            if lim is not None:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            # Baseline wide and underneath, GNN dashed on top, so identical paths stay visible
            draw_path(ax, plans["baseline"][1], risk, valid, thr, "#1f77b4", "Baseline", 5.0, "-")
            draw_path(ax, plans["gnn"][1], risk, valid, thr, "#d400d4", gnn_label, 1.8, "--")
            ax.plot(args.start[1], args.start[0], "s", color="white", mec="black", ms=8)
            ax.plot(args.goal[1], args.goal[0], "*", color="white", mec="black", ms=12)
        axes[0].legend(loc="lower left", fontsize=8)
        mb, mg = plans["baseline"][2], plans["gnn"][2]
        same = [w["node"] for w in plans["baseline"][1]] == [w["node"] for w in plans["gnn"][1]]
        fig.suptitle(
            f"{args.split} | {stem} | x = waypoint on DEM hazard | "
            f"Baseline HCR {mb['hcr']:.3f} PLR {mb['plr']:.3f} | "
            f"{gnn_label} HCR {mg['hcr']:.3f} PLR {mg['plr']:.3f}"
            + (" | identical paths" if same else ""), fontsize=10)
        fig.tight_layout()
        png = out_dir / f"{stem}.png"
        fig.savefig(png, dpi=110)
        plt.close(fig)

        with open(out_dir / f"{stem}.json", "w") as fh:
            json.dump({
                "stem": stem, "split": args.split, "selection_rule": rule,
                "start_rc": args.start, "goal_rc": args.goal,
                "start_node": s_node, "goal_node": g_node,
                "gnn_ckpt": args.gnn_ckpt, "seed": args.seed,
                "with_uncertainty": args.with_uncertainty,
                "baseline": {"waypoints": plans["baseline"][1], "metrics": mb},
                "gnn": {"waypoints": plans["gnn"][1], "metrics": mg},
                "identical_paths": same,
            }, fh, indent=2)
        log.info("%s | baseline HCR %.3f (%d wp) | GNN HCR %.3f (%d wp) -> %s",
                 stem, mb["hcr"], len(plans["baseline"][1]), mg["hcr"], len(plans["gnn"][1]), png)


if __name__ == "__main__":
    main()
