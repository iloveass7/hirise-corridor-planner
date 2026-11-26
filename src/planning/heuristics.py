"""
heuristics.py
-------------
Stage 8 (blueprint §15) — Physics-aware heuristic for A* search.

    h(n) = w * euclidean_distance(n, goal) × (1 + 0.4 × p̂_n + 0.1 × S_n)

Slightly inadmissible — guides search toward safer corridors in practice.
The risk and slope terms inflate the distance estimate for high-risk nodes,
biasing the search away from hazardous terrain early in expansion.

Phase 11 Upgrade: Added configurable weight `w` (default: 1.5) to implement 
Weighted A* (Bounded Suboptimal). This dramatically speeds up search at the
cost of guaranteed optimality, a standard technique in robot path planning.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def physics_aware_heuristic(
    node_id: int,
    goal_id: int,
    node_data: dict[int, dict[str, Any]],
    risk_weight: float = 0.4,
    slope_weight: float = 0.1,
    w: float = 1.5,
) -> float:
    """Compute physics-aware A* heuristic from node to goal.

    Parameters
    ----------
    node_id      : int — current node index
    goal_id      : int — goal node index
    node_data    : dict mapping node_id → dict with keys:
                   'pos' (x,y), 'risk' (p̂_i), 'slope' (S_i)
    risk_weight  : float — coefficient for risk term (default: 0.4)
    slope_weight : float — coefficient for slope term (default: 0.1)
    w            : float — WA* heuristic inflation weight (default: 1.5)

    Returns
    -------
    h : float — estimated cost-to-go (bounded suboptimal)
    """
    n = node_data[node_id]
    g = node_data[goal_id]

    # Euclidean distance between centroids
    dx = n["pos"][0] - g["pos"][0]
    dy = n["pos"][1] - g["pos"][1]
    dist = math.sqrt(dx * dx + dy * dy)

    # Inflate by local risk and slope
    risk = n.get("risk", 0.0)
    slope = n.get("slope", 0.0)

    h = dist * (1.0 + risk_weight * risk + slope_weight * slope)
    return w * h


def euclidean_heuristic(
    node_id: int,
    goal_id: int,
    node_data: dict[int, dict[str, Any]],
) -> float:
    """Pure Euclidean distance heuristic (admissible, for baseline B1).

    Parameters
    ----------
    node_id   : int — current node
    goal_id   : int — goal node
    node_data : dict mapping node_id → dict with 'pos' key

    Returns
    -------
    h : float — Euclidean distance
    """
    n = node_data[node_id]
    g = node_data[goal_id]

    dx = n["pos"][0] - g["pos"][0]
    dy = n["pos"][1] - g["pos"][1]
    return math.sqrt(dx * dx + dy * dy)


def admissible_heuristic(
    node_id: int,
    goal_id: int,
    node_data: dict[int, dict[str, Any]],
    c_min: float,
    tile_diag: float,
) -> float:
    """Admissible, consistent A* heuristic in edge-cost units (fix plan 1.2).

        h(n) = c_min · ‖pos_n − pos_goal‖ / tile_diag

    ``c_min`` and ``tile_diag`` come from the graph built by
    src.planning.astar.build_networkx_graph (G.graph["c_min"], G.graph["tile_diag"]):
    every edge satisfies cost(i, j) ≥ c_min · ‖pos_i − pos_j‖ / tile_diag.

    Proof. Consistency: for any edge (n, m), by the triangle inequality
    ‖n − g‖ ≤ ‖n − m‖ + ‖m − g‖, so
        h(n) ≤ c_min·‖n − m‖/D + h(m) ≤ cost(n, m) + h(m).
    h(goal) = 0. A consistent heuristic with h(goal) = 0 is admissible
    (induction along the optimal path), so h never overestimates and A* with a
    closed set returns optimal paths.
    """
    n = node_data[node_id]["pos"]
    g = node_data[goal_id]["pos"]
    return c_min * math.hypot(n[0] - g[0], n[1] - g[1]) / tile_diag
