"""
path_scoring.py
---------------
Score any planned path on the TRUE (DEM) map at pixel level (fix plan 2.2).

A path is a polyline of (row, col) points (e.g. start pixel → superpixel
centroids → goal pixel). It is rasterised into an 8-connected pixel chain and
scored with ONE cost function shared with the pixel-grid oracle
(src/planning/grid_astar.py).
"""

from __future__ import annotations

import numpy as np
from skimage.draw import line as _line


def rasterize_polyline(points) -> tuple[np.ndarray, np.ndarray]:
    """8-connected pixel chain through the given (row, col) points.

    Points are rounded to the nearest pixel; consecutive segments are drawn
    with Bresenham (skimage.draw.line) and joints are not repeated.
    """
    pts = [(int(round(float(r))), int(round(float(c)))) for r, c in points]
    if len(pts) == 1:
        return np.array([pts[0][0]]), np.array([pts[0][1]])
    rows, cols = [np.array([pts[0][0]])], [np.array([pts[0][1]])]
    for (r0, c0), (r1, c1) in zip(pts[:-1], pts[1:]):
        if (r0, c0) == (r1, c1):
            continue
        rr, cc = _line(r0, c0, r1, c1)
        rows.append(rr[1:])
        cols.append(cc[1:])
    return np.concatenate(rows).astype(np.int64), np.concatenate(cols).astype(np.int64)


# ---------------------------------------------------------------------------
# The ONE pixel-level cost function (oracle planning and path scoring)
# ---------------------------------------------------------------------------
#
# Per-pixel cost per unit length (px):
#     c(p) = exp(s · r_p) · (b + a · r_p) / L
# with s = risk_exp_scale, a = risk_weight, b = dist_weight (configs/gnn.yaml
# planning), r_p = TRUE DEM risk (hazard rule of the tile labels), L = tile
# diagonal in px. A move between 8-neighbours p, q of length l ∈ {1, √2} costs
#     l · (c(p) + c(q)) / 2          (= skimage.graph.MCP_Geometric).
#
# Relation to the superpixel graph cost exp(s r)(a r + b d + w ΔS), d = length/L:
#   * the distance term b·d is reproduced exactly (b·l/L per step at r = 0);
#   * the graph's risk term a·r is charged once per HOP regardless of hop
#     length; here it is charged per unit length (a·r·l/L), the continuum
#     analogue — hop-count dependence would make pixel paths incomparable;
#   * the image-texture term w·ΔS (x[:, 2], not DEM slope; K009) is excluded:
#     the true map has no image-texture component.
# Invalid (NoData) pixels get r = 1 (worst case) — passable at maximal cost —
# for BOTH the oracle and the scoring of planned paths, so the oracle remains
# a lower bound for every rasterised path (regret ≥ 0).

from math import sqrt as _sqrt


def pixel_cost_grid(risk: np.ndarray, valid: np.ndarray, params: dict | None = None,
                    tile_diag_px: float | None = None) -> np.ndarray:
    """Per-pixel cost per unit length (float64) from the TRUE risk map."""
    if params is None:
        from src.planning.astar import load_planning_config
        params = load_planning_config()
    s, a, b = float(params["risk_exp_scale"]), float(params["risk_weight"]), float(params["dist_weight"])
    H, W = risk.shape
    L = float(tile_diag_px) if tile_diag_px else _sqrt(H * H + W * W)
    r = np.where(np.asarray(valid, bool) & np.isfinite(risk), risk, 1.0).astype(np.float64)
    return np.exp(s * r) * (b + a * r) / L


def _step_lengths(rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    dr, dc = np.abs(np.diff(rr)), np.abs(np.diff(cc))
    if np.any(np.maximum(dr, dc) > 1):
        raise ValueError("pixel chain is not 8-connected")
    return np.where((dr == 1) & (dc == 1), _sqrt(2.0), np.where(dr + dc == 0, 0.0, 1.0))


def path_cost(cost: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> float:
    """Σ l · (c_p + c_q) / 2 along an 8-connected pixel chain."""
    if len(rr) < 2:
        return 0.0
    c = cost[rr, cc]
    return float(np.sum(_step_lengths(rr, cc) * 0.5 * (c[:-1] + c[1:])))


def score_path(points, cost: np.ndarray, hazard: np.ndarray, valid: np.ndarray,
               pixel_size_m: float = 1.0) -> dict:
    """Rasterise a polyline and score it on the true map.

    cost         : path_cost on the pixel cost grid
    hazard_len_m : Σ l · (h_p + h_q) / 2 over steps × pixel size (length inside
                   true-hazard pixels, half of each boundary step)
    hazard_px    : number of distinct path pixels that are true hazards
    invalid_px   : number of distinct path pixels without valid DEM
    success      : 1.0 if hazard_px == 0 (NoData pixels not counted as hazards)
    success_strict : 1.0 if hazard_px == 0 AND invalid_px == 0 (only verified-safe terrain)
    length_px    : path length in pixels
    """
    rr, cc = rasterize_polyline(points)
    h = ((np.asarray(hazard)[rr, cc] > 0) & np.asarray(valid, bool)[rr, cc]).astype(np.float64)
    if len(rr) > 1:
        lens = _step_lengths(rr, cc)
        haz_len = float(np.sum(lens * 0.5 * (h[:-1] + h[1:])))
        length = float(lens.sum())
    else:
        haz_len, length = 0.0, 0.0
    uniq = np.unique(rr * cost.shape[1] + cc)
    ur, uc = uniq // cost.shape[1], uniq % cost.shape[1]
    n_haz = int(((np.asarray(hazard)[ur, uc] > 0) & np.asarray(valid, bool)[ur, uc]).sum())
    n_inv = int((~np.asarray(valid, bool)[ur, uc]).sum())
    return {"cost": path_cost(cost, rr, cc), "hazard_len_m": haz_len * pixel_size_m,
            "hazard_px": n_haz, "invalid_px": n_inv, "success": float(n_haz == 0),
            "success_strict": float(n_haz == 0 and n_inv == 0), "length_px": length}


def true_node_inputs(data) -> dict[str, np.ndarray]:
    """TRUE-map node inputs for the reference superpixel planner (float32):

    planner      — mean true risk of the node's valid pixels (data.y)
    planner_frac — hazardous fraction of the node's valid pixels (data.y_haz_frac),
                   the like-for-like reference for probability-type maps (GNN
                   P(hazard), calibrated scores): map error measured against it does
                   not mix a change of scale into "map quality" (final review I1).
    Nodes without valid pixels get 1.0 (the invalid-pixel cost convention).
    """
    return {"planner": np.nan_to_num(data.y.numpy().astype(np.float32), nan=1.0),
            "planner_frac": np.nan_to_num(data.y_haz_frac.numpy().astype(np.float32), nan=1.0)}
