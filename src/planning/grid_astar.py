"""
grid_astar.py
-------------
8-connected minimum-cost paths on a 2-D cost grid (fix plan 2.1): the
pixel-level ORACLE planner.

Cost model (same as skimage.graph.MCP_Geometric and
src.evaluation.path_scoring.path_cost): ``cost[p]`` is the cost per unit
length inside pixel p; a move between 8-neighbours p, q of length
l ∈ {1, √2} costs l · (cost[p] + cost[q]) / 2. Non-finite or negative cells are
impassable.

Two engines with identical results (tests/test_grid_astar.py checks both
against scipy.sparse.csgraph Dijkstra):

  grid_astar — pure-Python heap A* with the octile-distance heuristic
               h(n) = c_lo · octile(n, goal), c_lo = min passable cell cost.
               Consistent: every step of length l costs ≥ l · c_lo and octile
               distance obeys the triangle inequality on the 8-grid. Reference
               implementation; ~1 s per 512×512 query.
  grid_mcp   — skimage.graph.MCP_Geometric (Cython Dijkstra, stops at the
               goal). Used for bulk evaluation.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from skimage.graph import MCP_Geometric

_SQ2 = math.sqrt(2.0)
_NBRS = [(-1, -1, _SQ2), (-1, 0, 1.0), (-1, 1, _SQ2), (0, -1, 1.0),
         (0, 1, 1.0), (1, -1, _SQ2), (1, 0, 1.0), (1, 1, _SQ2)]


def _passable(cost: np.ndarray) -> np.ndarray:
    return np.isfinite(cost) & (cost >= 0)


def grid_astar(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    """Return ((rows, cols), total_cost) or (None, inf) if unreachable."""
    cost = np.asarray(cost, dtype=np.float64)
    ok = _passable(cost)
    H, W = cost.shape
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    if not (ok[s] and ok[g]):
        return None, math.inf
    c_lo = float(cost[ok].min())

    def h(r, c):
        dr, dc = abs(r - g[0]), abs(c - g[1])
        return c_lo * ((dr + dc) + (_SQ2 - 2.0) * min(dr, dc))

    g_score = np.full((H, W), np.inf)
    parent = np.full((H, W), -1, dtype=np.int64)
    closed = np.zeros((H, W), dtype=bool)
    g_score[s] = 0.0
    heap = [(h(*s), 0.0, s[0], s[1])]
    while heap:
        _, gs, r, c = heapq.heappop(heap)
        if closed[r, c]:
            continue
        if (r, c) == g:
            break
        closed[r, c] = True
        cr = cost[r, c]
        for dr, dc, ln in _NBRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and ok[rr, cc] and not closed[rr, cc]:
                ng = gs + ln * 0.5 * (cr + cost[rr, cc])
                if ng < g_score[rr, cc]:
                    g_score[rr, cc] = ng
                    parent[rr, cc] = r * W + c
                    heapq.heappush(heap, (ng + h(rr, cc), ng, rr, cc))
    if not np.isfinite(g_score[g]):
        return None, math.inf
    path = [g[0] * W + g[1]]
    while path[-1] != s[0] * W + s[1]:
        path.append(int(parent.flat[path[-1]]))
    path = np.array(path[::-1])
    return (path // W, path % W), float(g_score[g])


def grid_mcp(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    """Same contract as grid_astar, via skimage.graph.MCP_Geometric."""
    cost = np.asarray(cost, dtype=np.float64)
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    ok = _passable(cost)
    if not (ok[s] and ok[g]):
        return None, math.inf
    m = MCP_Geometric(np.where(ok, cost, np.inf), fully_connected=True)
    cum, _ = m.find_costs([s], [g])
    total = float(cum[g])
    if not np.isfinite(total):
        return None, math.inf
    pts = np.array(m.traceback(g))
    return (pts[:, 0].astype(np.int64), pts[:, 1].astype(np.int64)), total
