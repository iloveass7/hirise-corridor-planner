"""
astar_effort.py — Exact A* expansion counts and an instrumented A* (A* baseline plan, Task 2).

Settles whether a corridor planner's search-effort advantage survives against goal-directed
pixel A* (earlier comparisons were against Dijkstra only).

Cost model (identical to grid_astar / MCP_Geometric): a move between 8-neighbours p, q of
length l ∈ {1, √2} costs l · (cost[p] + cost[q]) / 2; non-finite or negative cells, and cells
outside ``mask``, are impassable. Heuristic h(n) = c_lo · octile(n, goal), c_lo = min cost over
enterable cells (consistent: every step costs ≥ l · c_lo).

  octile_h      heuristic over the whole grid
  effort        exact bracket on A* expansions from one MCP run: with g = cost-to-come from the
                start and C the optimal cost, A* must expand every node with g + h < C and may
                expand those with g + h ≤ C (ties), and no node with g + h > C:
                astar_lo = #{g + h < C} ≤ expansions ≤ astar_hi = #{g + h ≤ C}.
                dij = #{g ≤ C} is the Dijkstra count (same definition as corridor.mcp_search).
                Only cells MCP settled (finite g ≤ C) are counted. Ties: rel. tol 1e-12 · C.
  astar_count   pure-Python heap A* (use_h=False -> Dijkstra in the same engine) returning
                (C, expansions, seconds); expansion = a node popped while not yet closed.
                `seconds` times the search loop only (setup — heuristic table, tolist, state arrays — excluded).
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np
from skimage.graph import MCP_Geometric

_SQ2 = math.sqrt(2.0)
_NBRS = [(-1, -1, _SQ2), (-1, 0, 1.0), (-1, 1, _SQ2), (0, -1, 1.0),
         (0, 1, 1.0), (1, -1, _SQ2), (1, 0, 1.0), (1, 1, _SQ2)]
_TOL = 1e-12


def octile_h(shape: tuple[int, int], goal: tuple[int, int], c_lo: float) -> np.ndarray:
    """c_lo · octile distance to ``goal`` over the whole grid."""
    rr, cc = np.indices(shape)
    dr, dc = np.abs(rr - int(goal[0])), np.abs(cc - int(goal[1]))
    return c_lo * (np.maximum(dr, dc) + (_SQ2 - 1.0) * np.minimum(dr, dc))


def _enterable(cost: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    ok = np.isfinite(cost) & (cost >= 0)
    return ok if mask is None else ok & np.asarray(mask, dtype=bool)


def effort(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
           mask: np.ndarray | None = None) -> dict:
    cost = np.asarray(cost, dtype=np.float64)
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    ok = _enterable(cost, mask)
    c_lo = float(cost[ok].min()) if ok.any() else math.nan
    dead = {"C": math.inf, "dij": 0, "astar_lo": 0, "astar_hi": 0, "c_lo": c_lo, "seconds": 0.0}
    if not (ok[s] and ok[g]):
        return dead
    t0 = time.perf_counter()
    m = MCP_Geometric(np.where(ok, cost, np.inf), fully_connected=True)
    cum, _ = m.find_costs([s], [g])
    secs = time.perf_counter() - t0
    C = float(cum[g])
    if not math.isfinite(C):
        return {**dead, "seconds": secs}
    tol = _TOL * C
    settled = np.isfinite(cum) & (cum <= C + tol)       # cells MCP finalised (g ≤ C)
    f = cum + octile_h(cost.shape, g, c_lo)
    return {"C": C,
            "dij": int(np.count_nonzero(settled)),
            "astar_lo": int(np.count_nonzero(settled & (f < C - tol))),
            "astar_hi": int(np.count_nonzero(settled & (f <= C + tol))),
            "c_lo": c_lo, "seconds": secs}


def astar_count(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
                mask: np.ndarray | None = None, use_h: bool = True) -> tuple[float, int, float]:
    """Heap A* (same neighbours / step cost as grid_astar). Returns (C, expansions, seconds)."""
    cost = np.asarray(cost, dtype=np.float64)
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    ok = _enterable(cost, mask)
    if not (ok[s] and ok[g]):
        return math.inf, 0, 0.0
    H, W = cost.shape
    # setup (heuristic table, list conversions, state arrays) is NOT timed: ``seconds`` is search only
    c_lo = float(cost[ok].min())
    h = octile_h(cost.shape, g, c_lo).tolist() if use_h else None
    cl = cost.tolist()
    okl = ok.tolist()
    gs_ = np.full((H, W), np.inf).tolist()
    closed = [[False] * W for _ in range(H)]
    gs_[s[0]][s[1]] = 0.0
    heap = [((h[s[0]][s[1]] if use_h else 0.0), 0.0, s[0], s[1])]
    t0 = time.perf_counter()
    expansions = 0
    total = math.inf
    while heap:
        _, gv, r, c = heapq.heappop(heap)
        if closed[r][c]:
            continue
        closed[r][c] = True
        expansions += 1
        if (r, c) == g:
            total = gv
            break
        cr = cl[r][c]
        for dr, dc, ln in _NBRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and okl[rr][cc] and not closed[rr][cc]:
                ng = gv + ln * 0.5 * (cr + cl[rr][cc])
                if ng < gs_[rr][cc]:
                    gs_[rr][cc] = ng
                    heapq.heappush(heap, (ng + (h[rr][cc] if use_h else 0.0), ng, rr, cc))
    return total, expansions, time.perf_counter() - t0
