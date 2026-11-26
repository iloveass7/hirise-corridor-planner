"""
theta_star.py — Theta* (any-angle A*) on a pixel cost grid (Way 2 W0 planner (vi), D021).

Cost model = the scorer's (src/evaluation/path_scoring.py): a segment a → b costs
path_cost(cost, Bresenham(a, b)) = Σ l · (c_p + c_q) / 2 along its 8-connected pixel chain,
so the returned cost equals score_path's cost of the returned polyline (joints are not
double counted). Every cell is passable (finite cost; NoData already has risk 1).

Basic Theta* (Nash et al.): when expanding s with parent p, a neighbour n is reached either
along the grid step s → n (path 1) or directly p → n (path 2, any angle); the cheaper one is
kept. Heuristic h(n) = c_lo · ‖n − goal‖ with c_lo = min cell cost (admissible: a chain
between two pixels is at least as long as their Euclidean distance and each unit of length
costs ≥ c_lo). Ties between path 1 and path 2 go to path 2 (fewer, longer segments).
Because every segment is scored as an 8-connected Bresenham chain, any Theta* path is an
8-connected chain, so its cost is ≥ the 8-connected oracle (MCP_Geometric) cost: under this
scorer Theta* measures the regret of realising an any-angle polyline, it cannot beat the
oracle (on uniform cost it ties). Not guaranteed optimal among any-angle polylines.

Pure Python + NumPy (no numba): ~10–40 s per 512 × 512 query — use on subsamples only.
"""
from __future__ import annotations

import heapq
import math

import numpy as np
from skimage.draw import line as _line

_SQ2 = math.sqrt(2.0)
_NBRS = [(-1, -1, _SQ2), (-1, 0, 1.0), (-1, 1, _SQ2), (0, -1, 1.0),
         (0, 1, 1.0), (1, -1, _SQ2), (1, 0, 1.0), (1, 1, _SQ2)]


def segment_cost(cost: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> float:
    """path_cost of the Bresenham chain from (r0, c0) to (r1, c1)."""
    if r0 == r1 and c0 == c1:
        return 0.0
    rr, cc = _line(r0, c0, r1, c1)
    c = cost[rr, cc]
    diag = (np.abs(np.diff(rr)) + np.abs(np.diff(cc))) == 2
    return float(np.sum(np.where(diag, _SQ2, 1.0) * 0.5 * (c[:-1] + c[1:])))


def theta_star(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    """Return (polyline [(r, c), ...] from start to goal, total cost); (None, inf) if unreachable."""
    cost = np.asarray(cost, dtype=np.float64)
    if not np.all(np.isfinite(cost)) or np.any(cost < 0):
        raise ValueError("theta_star expects a finite, non-negative cost grid")
    H, W = cost.shape
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    c_lo = float(cost.min())
    gr, gc = g

    def h(r, c):
        return c_lo * math.hypot(r - gr, c - gc)

    INF = math.inf
    g_score = np.full((H, W), INF)
    parent = np.full((H, W), -1, dtype=np.int64)
    closed = np.zeros((H, W), dtype=bool)
    g_score[s] = 0.0
    parent[s] = s[0] * W + s[1]
    heap = [(h(*s), s[0], s[1])]
    while heap:
        _, r, c = heapq.heappop(heap)
        if closed[r, c]:
            continue
        if (r, c) == g:
            break
        closed[r, c] = True
        gs = g_score[r, c]
        p = int(parent[r, c])
        pr, pc = p // W, p % W
        gp = g_score[pr, pc]
        cr = cost[r, c]
        for dr, dc, ln in _NBRS:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < H and 0 <= cc < W) or closed[rr, cc]:
                continue
            g1 = gs + ln * 0.5 * (cr + cost[rr, cc])
            best, bp = g1, r * W + c
            if (pr, pc) != (r, c):
                g2 = gp + segment_cost(cost, pr, pc, rr, cc)
                if g2 <= best:
                    best, bp = g2, p
            if best < g_score[rr, cc]:
                g_score[rr, cc] = best
                parent[rr, cc] = bp
                heapq.heappush(heap, (best + h(rr, cc), rr, cc))
    if not math.isfinite(g_score[g]):
        return None, INF
    pts = [g]
    while pts[-1] != s:
        q = int(parent[pts[-1]])
        pts.append((q // W, q % W))
    return pts[::-1], float(g_score[g])
