"""
diag_heuristic.py — Measure A* heuristic scale vs true cost-to-go (fix plan 1.1).

For N evenly strided val graphs: build the planner graph exactly as
src/planning/astar.build_networkx_graph does (risk = node-mean H_learned,
feature 5, i.e. the E005 baseline input), compute the TRUE cost-to-go to the
goal for every node with Dijkstra on the reversed graph, and compare it with
the heuristic h(n):

  ratio(n) = h(n) / d*(n)      (admissible ⇔ ratio ≤ 1 for every n)

Also runs A* (start (50,50) → goal (460,460), as evaluate_dem_v2.py) and
reports its path cost / optimal cost and expanded nodes.

Run from project root:
    python scripts/diag_heuristic.py --graph_dir data/processed/graphs_noleak_e7 --n 50 \
        --heuristic physics_weighted_legacy --out results/tables/phase1_val_diag_heuristic_legacy.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx

from src.planning.astar import PhysicsAwareAStar, build_networkx_graph


def nearest_node(pos, r, c):
    return int(np.argmin((pos[:, 0] - c) ** 2 + (pos[:, 1] - r) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", default="data/processed/graphs_noleak_e7")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--heuristic", default="physics_weighted_legacy")
    ap.add_argument("--heuristic_weight", type=float, default=None)
    ap.add_argument("--start", nargs=2, type=int, default=[50, 50])
    ap.add_argument("--goal", nargs=2, type=int, default=[460, 460])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.split == "test":
        sys.exit("fix plan rule 3: no development on the test split")

    files = sorted((PROJECT_ROOT / args.graph_dir / args.split).glob("*.pt"))
    files = files[:: max(1, len(files) // args.n)][: args.n]
    kw = {"heuristic": args.heuristic}
    if args.heuristic_weight is not None:
        kw["heuristic_weight"] = args.heuristic_weight
    planner = PhysicsAwareAStar(**kw)

    rows = []
    for f in files:
        data = torch.load(str(f), weights_only=False)
        risks = data.x[:, 5].numpy().astype(np.float32)
        G, nd = build_networkx_graph(data, risks, None)
        pos = data.pos.numpy()
        s, g = nearest_node(pos, *args.start), nearest_node(pos, *args.goal)
        if s == g:
            continue
        d_star = nx.single_source_dijkstra_path_length(G.reverse(copy=False), g, weight="cost")
        h = planner.heuristic_fn(G, nd, g)
        nodes = [n for n in d_star if n != g]
        ratio = np.array([h(n) / d_star[n] for n in nodes])
        traj, stats = planner.plan(G, nd, s, g, return_stats=True)
        rows.append({
            "stem": f.stem, "n_nodes": G.number_of_nodes(),
            "h_start": h(s), "true_cost_start": d_star[s], "ratio_start": h(s) / d_star[s],
            "ratio_max_all_nodes": float(ratio.max()), "frac_nodes_overestimated": float((ratio > 1 + 1e-9).mean()),
            "astar_cost": traj.total_cost if traj else float("nan"),
            "astar_cost_over_opt": (traj.total_cost / d_star[s]) if traj else float("nan"),
            "expanded": stats["expanded"],
        })

    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    a = lambda k: np.array([r[k] for r in rows], dtype=float)
    print(f"{args.heuristic} (w={planner.heuristic_weight}) on {len(rows)} {args.split} graphs from {args.graph_dir}")
    for k in ("ratio_start", "ratio_max_all_nodes", "frac_nodes_overestimated", "astar_cost_over_opt", "expanded"):
        v = a(k)
        print(f"  {k:26s} median {np.median(v):10.4f}  min {v.min():10.4f}  max {v.max():10.4f}")
    print(f"  A* returned optimal cost (±1e-9) on {(np.abs(a('astar_cost_over_opt') - 1) < 1e-9).sum()}/{len(rows)} graphs")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
