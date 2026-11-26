"""
astar.py
--------
Stage 8 (blueprint §15) — A* path planner with uncertainty-weighted costs.

Edge cost:
  C(i,j) = exp(3 × risk_ij) × [0.6 × risk_ij + 0.25 × dist_ij + 0.15 × |S_i − S_j|]
  risk_ij = 0.5 × (p̂_i + p̂_j)

Uncertainty penalty:
  If U_i > 0.3, multiply all incident edge costs by (1 + 2.0 × U_i)

No hard node deactivation — soft cost scaling only.

Weights, uncertainty threshold/penalty and the heuristic are read from
configs/gnn.yaml (``planning:`` and ``uncertainty:`` blocks).

Heuristics (fix plan 1.2–1.3, configs/gnn.yaml planning.heuristic):
  admissible              h = c_min · ‖n − goal‖ / tile_diag (default; optimal paths)
  physics_weighted_legacy h = w · ‖n − goal‖_px · (1 + 0.4 p̂ + 0.1 S) (E005; ~10²× too large)
  euclidean_legacy        h = ‖n − goal‖_px
"""

from __future__ import annotations

import heapq
import math
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import networkx as nx
except ImportError:
    nx = None

import yaml

from src.planning.heuristics import (
    admissible_heuristic,
    euclidean_heuristic,
    physics_aware_heuristic,
)

log = logging.getLogger(__name__)

GNN_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "gnn.yaml"
HEURISTICS = ("admissible", "physics_weighted_legacy", "euclidean_legacy")


@lru_cache(maxsize=None)
def load_planning_config(config_path: str = str(GNN_CONFIG)) -> dict:
    """``planning:`` block of configs/gnn.yaml plus the uncertainty threshold."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    out = dict(cfg.get("planning", {}))
    out["uncertainty_threshold"] = cfg.get("uncertainty", {}).get("uncertainty_threshold", 0.3)
    return out


def _cost_params(cost_params: dict | None) -> dict:
    c = load_planning_config()
    base = {k: float(c[k]) for k in ("risk_weight", "dist_weight", "slope_weight", "risk_exp_scale")}
    base.update(cost_params or {})
    return base


@dataclass
class Waypoint:
    """Single waypoint along the planned path."""
    node_id: int
    x: float
    y: float
    risk: float
    uncertainty: float
    tier: int
    dominant_signal: str
    alpha: float


@dataclass
class Trajectory:
    """Complete planned path from start to goal."""
    waypoints: list[Waypoint]
    total_cost: float
    path_length: float
    straight_line_dist: float
    path_length_ratio: float
    hazard_crossing_rate: float
    success: bool


def build_networkx_graph(
    data: Any,
    node_risks: np.ndarray | None = None,
    node_uncertainties: np.ndarray | None = None,
    cost_params: dict | None = None,
    uncertainty_mode: str | None = None,
    uncertainty_k: float | None = None,
    uncertainty_scale: float | None = None,
) -> tuple[Any, dict[int, dict[str, Any]]]:
    """Convert PyG Data to NetworkX DiGraph with edge costs.

    Parameters
    ----------
    data               : PyG Data with .x, .edge_index, .pos
    node_risks         : (N,) GNN risk predictions (optional override)
    node_uncertainties : (N,) MC dropout variances (optional)
    cost_params        : overrides for risk_weight / dist_weight / slope_weight /
                         risk_exp_scale (default: configs/gnn.yaml planning)
    uncertainty_mode   : "continuous" (default, fix plan 4.1) — cost *= 1 + k · mean(u_norm_i, u_norm_j),
                         u_norm = clip(u / uncertainty_scale, 0, 1);
                         "threshold_legacy" — cost *= 1 + penalty · u_i if u_i > 0.3 (E005)
    uncertainty_k      : k (default: planning.uncertainty_k = 0 → off)
    uncertainty_scale  : normaliser from VAL statistics (required when k > 0)

    Returns
    -------
    G         : NetworkX DiGraph with 'cost' edge attributes.
                G.graph["tile_diag"] = distance normaliser (px);
                G.graph["c_min"] = min over edges of cost / (‖Δpos‖ / tile_diag),
                so cost(i, j) ≥ c_min · ‖pos_i − pos_j‖ / tile_diag on EVERY edge
                (by definition of the minimum) — the bound the admissible heuristic
                needs. It is computed from the final edge costs, so it holds for
                any weights, risk range and uncertainty multiplier. For risks ≥ 0
                and non-negative weights c_min ≥ dist_weight · exp(0) = 0.25.
    node_data : dict mapping node_id → feature dict
    """
    cp = _cost_params(cost_params)
    pc = load_planning_config()
    unc_thr = float(pc["uncertainty_threshold"])
    unc_pen = float(pc["uncertainty_penalty"])
    unc_mode = uncertainty_mode or pc.get("uncertainty_mode", "continuous")
    unc_k = float(pc.get("uncertainty_k", 0.0) if uncertainty_k is None else uncertainty_k)
    if unc_mode not in ("continuous", "threshold_legacy"):
        raise ValueError(f"Unknown uncertainty_mode {unc_mode!r}")
    if unc_mode == "continuous" and unc_k > 0 and node_uncertainties is not None and not uncertainty_scale:
        raise ValueError("continuous uncertainty penalty needs uncertainty_scale (from val statistics)")
    if nx is None:
        raise ImportError("networkx is required for path planning")

    N = data.x.size(0) if isinstance(data.x, torch.Tensor) else len(data.x)
    x_np = data.x.numpy() if isinstance(data.x, torch.Tensor) else np.array(data.x)
    pos_np = data.pos.numpy() if isinstance(data.pos, torch.Tensor) else np.array(data.pos)

    slopes = x_np[:, 2]
    h_final = x_np[:, 7]
    alpha_vals = x_np[:, 8]

    risks = np.asarray(node_risks, dtype=np.float32) if node_risks is not None else h_final
    uncertainties = np.asarray(node_uncertainties, dtype=np.float32) if node_uncertainties is not None else np.zeros(N, dtype=np.float32)

    tiers = np.zeros(N, dtype=np.int64)
    if hasattr(data, "tier") and data.tier is not None:
        tiers = data.tier.numpy() if isinstance(data.tier, torch.Tensor) else np.array(data.tier)

    node_data: dict[int, dict[str, Any]] = {}
    for i in range(N):
        node_data[i] = {
            "pos": (float(pos_np[i, 0]), float(pos_np[i, 1])),
            "risk": float(risks[i]),
            "slope": float(slopes[i]),
            "alpha": float(alpha_vals[i]),
            "uncertainty": float(uncertainties[i]),
            "tier": int(tiers[i]),
        }

    # Tile diagonal for distance normalisation
    tile_diag = max(math.sqrt(
        (pos_np[:, 0].max() - pos_np[:, 0].min()) ** 2 +
        (pos_np[:, 1].max() - pos_np[:, 1].min()) ** 2
    ), 1e-6)

    u_norm = (np.clip(uncertainties.astype(np.float64) / float(uncertainty_scale), 0.0, 1.0)
              if unc_mode == "continuous" and unc_k > 0 else None)

    G = nx.DiGraph(tile_diag=float(tile_diag))
    G.add_nodes_from(range(N))
    c_min = math.inf

    edge_index = data.edge_index.numpy() if isinstance(data.edge_index, torch.Tensor) else np.array(data.edge_index)

    for k in range(edge_index.shape[1]):
        i, j = int(edge_index[0, k]), int(edge_index[1, k])

        risk_ij = 0.5 * (float(risks[i]) + float(risks[j]))     # float64 throughout
        dx = float(pos_np[i, 0]) - float(pos_np[j, 0])
        dy = float(pos_np[i, 1]) - float(pos_np[j, 1])
        dist_ij = math.sqrt(dx * dx + dy * dy) / tile_diag
        slope_diff = abs(float(slopes[i]) - float(slopes[j]))

        cost = math.exp(cp["risk_exp_scale"] * risk_ij) * (
            cp["risk_weight"] * risk_ij + cp["dist_weight"] * dist_ij
            + cp["slope_weight"] * slope_diff
        )

        if unc_mode == "threshold_legacy":
            if uncertainties[i] > unc_thr:
                cost *= (1.0 + unc_pen * float(uncertainties[i]))
        elif unc_k > 0:
            cost *= 1.0 + unc_k * 0.5 * (u_norm[i] + u_norm[j])

        # float64: float32 risks would otherwise make costs and A* g-scores
        # accumulate in float32 (NumPy 2 promotion), giving order-dependent sums.
        cost = max(float(cost), 1e-10)
        G.add_edge(i, j, cost=cost)
        if dist_ij > 0:
            c_min = min(c_min, cost / dist_ij)

    G.graph["c_min"] = float(c_min) if math.isfinite(c_min) else 0.0
    return G, node_data


class PhysicsAwareAStar:
    """A* planner with physics-aware cost and uncertainty penalty.

    Parameters
    ----------
    heuristic             : "admissible" | "physics_weighted_legacy" | "euclidean_legacy"
                            (default: configs/gnn.yaml planning.heuristic = admissible)
    heuristic_weight      : WA* inflation w (default: planning.heuristic_weight = 1.0;
                            1.5 when the legacy keyword is used). Applied to the
                            admissible and physics_weighted_legacy heuristics.
    use_physics_heuristic : legacy keyword kept so E005 scripts reproduce:
                            True → physics_weighted_legacy (w = 1.5),
                            False → euclidean_legacy. Ignored if ``heuristic`` is given.
    risk_weight, slope_weight : physics_weighted_legacy coefficients
    """

    def __init__(self, heuristic: str | None = None, heuristic_weight: float | None = None,
                 use_physics_heuristic: bool | None = None,
                 risk_weight: float = 0.4, slope_weight: float = 0.1):
        cfg = load_planning_config()
        if heuristic is None and use_physics_heuristic is not None:
            heuristic = "physics_weighted_legacy" if use_physics_heuristic else "euclidean_legacy"
            if heuristic_weight is None:
                heuristic_weight = 1.5          # old constructor default
        if heuristic is None:
            heuristic = cfg.get("heuristic", "admissible")
        if heuristic not in HEURISTICS:
            raise ValueError(f"Unknown heuristic {heuristic!r}; choose from {HEURISTICS}")
        if heuristic_weight is None:
            heuristic_weight = float(cfg.get("heuristic_weight", 1.0))
        self.heuristic = heuristic
        self.heuristic_weight = float(heuristic_weight)
        self.use_physics_heuristic = heuristic == "physics_weighted_legacy"
        self.risk_weight = risk_weight
        self.slope_weight = slope_weight

    def heuristic_fn(self, G, node_data, goal: int):
        """h(n) for this planner's heuristic on graph G (built by build_networkx_graph)."""
        w = self.heuristic_weight
        if self.heuristic == "admissible":
            c_min, diag = G.graph["c_min"], G.graph["tile_diag"]
            return lambda n: w * admissible_heuristic(n, goal, node_data, c_min, diag)
        if self.heuristic == "physics_weighted_legacy":
            return lambda n: physics_aware_heuristic(
                n, goal, node_data, self.risk_weight, self.slope_weight, w)
        return lambda n: euclidean_heuristic(n, goal, node_data)

    def plan(self, G, node_data, start: int, goal: int,
             hazard_threshold: float | None = None, return_stats: bool = False):
        """Run A* search from start to goal on NetworkX graph.

        hazard_threshold applies to the planner's own risk input (predicted HCR);
        default: configs/base.yaml hazard.prediction_threshold.
        Returns the Trajectory (None if no path), or (Trajectory, {"expanded": n})
        when return_stats is True.
        """
        if hazard_threshold is None:
            from src.data.hazard_rule import load_hazard_rule
            hazard_threshold = load_hazard_rule().prediction_threshold
        traj, expanded = self._search(G, node_data, start, goal, hazard_threshold)
        return (traj, {"expanded": expanded}) if return_stats else traj

    def _search(self, G, node_data, start, goal, hazard_threshold):
        if start == goal:
            wp = self._make_waypoint(start, node_data)
            return Trajectory([wp], 0.0, 0.0, 0.0, 1.0,
                              1.0 if wp.risk > hazard_threshold else 0.0, True), 0

        h_func = self.heuristic_fn(G, node_data, goal)

        counter = 0
        open_set = [(h_func(start), counter, start)]
        came_from: dict[int, int] = {}
        g_score: dict[int, float] = {start: 0.0}
        closed: set[int] = set()

        while open_set:
            _, _, current = heapq.heappop(open_set)
            if current == goal:
                return self._reconstruct(came_from, current,
                                         g_score[current], node_data,
                                         hazard_threshold), len(closed)
            if current in closed:
                continue
            closed.add(current)

            for neighbour in G.successors(current):
                if neighbour in closed:
                    continue
                tentative_g = g_score[current] + G[current][neighbour]["cost"]
                if tentative_g < g_score.get(neighbour, float("inf")):
                    came_from[neighbour] = current
                    g_score[neighbour] = tentative_g
                    counter += 1
                    heapq.heappush(open_set, (tentative_g + h_func(neighbour),
                                              counter, neighbour))

        log.warning("A* failed: no path from %d to %d", start, goal)
        return None, len(closed)

    def plan_from_data(self, data, start: int, goal: int,
                       node_risks=None, node_uncertainties=None,
                       hazard_threshold: float | None = None, **graph_kw) -> Trajectory | None:
        """Build graph from PyG Data and run A*. graph_kw → build_networkx_graph."""
        G, node_data = build_networkx_graph(data, node_risks, node_uncertainties, **graph_kw)
        return self.plan(G, node_data, start, goal, hazard_threshold)

    def _make_waypoint(self, nid: int, nd_map: dict) -> Waypoint:
        nd = nd_map[nid]
        alpha = nd.get("alpha", 0.5)
        return Waypoint(
            node_id=nid, x=nd["pos"][0], y=nd["pos"][1],
            risk=nd["risk"], uncertainty=nd.get("uncertainty", 0.0),
            tier=nd.get("tier", 0),
            dominant_signal="physics" if alpha < 0.5 else "cnn",
            alpha=alpha,
        )

    def _reconstruct(self, came_from, current, total_cost,
                     node_data, hazard_threshold) -> Trajectory:
        path_ids = [current]
        while current in came_from:
            current = came_from[current]
            path_ids.append(current)
        path_ids.reverse()

        waypoints = [self._make_waypoint(nid, node_data) for nid in path_ids]

        path_length = sum(
            math.sqrt((waypoints[i].x - waypoints[i-1].x)**2 +
                       (waypoints[i].y - waypoints[i-1].y)**2)
            for i in range(1, len(waypoints))
        )

        dx = waypoints[-1].x - waypoints[0].x
        dy = waypoints[-1].y - waypoints[0].y
        straight = math.sqrt(dx*dx + dy*dy)
        plr = path_length / max(straight, 1e-6)
        n_haz = sum(1 for wp in waypoints if wp.risk > hazard_threshold)
        hcr = n_haz / max(len(waypoints), 1)

        return Trajectory(waypoints, total_cost, path_length, straight,
                          plr, hcr, True)


def select_start_goal(data, strategy: str = "corners") -> tuple[int, int]:
    """Select start/goal nodes. 'corners' = top-left → bottom-right."""
    pos = data.pos.numpy() if isinstance(data.pos, torch.Tensor) else np.array(data.pos)
    N = pos.shape[0]

    if strategy == "corners":
        dist_tl = np.sqrt(pos[:, 0]**2 + pos[:, 1]**2)
        start = int(np.argmin(dist_tl))
        dist_br = np.sqrt((pos[:, 0] - pos[:, 0].max())**2 +
                          (pos[:, 1] - pos[:, 1].max())**2)
        goal = int(np.argmin(dist_br))
        if start == goal:
            goal = int(np.argmax(dist_tl))
    elif strategy == "random":
        idx = np.random.default_rng().choice(N, 2, replace=False)
        start, goal = int(idx[0]), int(idx[1])
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return start, goal
