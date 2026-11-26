"""
corridor.py — Coarse-to-fine corridor planning primitives (corridor P0, D026).

Pieces shared by every partition (adaptive superpixels or a uniform grid):

  mcp_search        pixel min-cost search (skimage MCP_Geometric = Dijkstra that stops at
                    the goal; same cost model as grid_mcp / score_path), optionally restricted
                    to a mask, with an expansion count and its own wall time
  build_coarse_graph  region graph of a partition: touching edges (4-connectivity), edge
                    cost = segment_cost between region centroids on the PLANNING cost grid
  coarse_path       Dijkstra on that graph from the start pixel's region to the goal's
  polyline          start pixel → region centroids → goal pixel
  corridor_mask     seed regions + k rings of touching neighbours
  grid_partition    uniform square cells with about n_cells labels (P0e control)

Expansions = cells whose final cumulative cost is ≤ the goal's cost (the cells Dijkstra
settles before it reaches the goal); cells outside the mask (cost inf) are never counted.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import networkx as nx
import numpy as np
from skimage.graph import MCP_Geometric

from src.evaluation.path_scoring import rasterize_polyline
from src.graph.touching import touching_edges
from src.planning.theta_star import segment_cost


@dataclass
class SearchResult:
    path: list[tuple[int, int]] | None
    cost: float
    expansions: int
    seconds: float


def mcp_search(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
               mask: np.ndarray | None = None) -> SearchResult:
    """8-connected min-cost path; cells outside ``mask`` are impassable."""
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    if mask is None:
        r0, c0 = 0, 0
        sub = np.asarray(cost, dtype=np.float64)
    else:
        if not (mask[s] and mask[g]):
            return SearchResult(None, math.inf, 0, 0.0)
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        sub = np.where(mask[r0:r1, c0:c1], np.asarray(cost[r0:r1, c0:c1], dtype=np.float64), np.inf)
    ls, lg = (s[0] - r0, s[1] - c0), (g[0] - r0, g[1] - c0)
    t0 = time.perf_counter()
    m = MCP_Geometric(sub, fully_connected=True)
    cum, _ = m.find_costs([ls], [lg])
    total = float(cum[lg])
    pts = m.traceback(lg) if math.isfinite(total) else None
    secs = time.perf_counter() - t0
    if pts is None:
        return SearchResult(None, math.inf, 0, secs)
    exp = int(np.count_nonzero(np.isfinite(cum) & (cum <= total)))
    return SearchResult([(int(r) + r0, int(c) + c0) for r, c in pts], total, exp, secs)


@dataclass
class CoarseGraph:
    pm: np.ndarray
    centroids: np.ndarray            # (n, 2) int64, each inside its own region
    nbr: list[set[int]]
    G: nx.DiGraph                    # edge attribute "w"


def _centroids(pm: np.ndarray) -> np.ndarray:
    n = int(pm.max()) + 1
    rr, cc = np.indices(pm.shape)
    cnt = np.bincount(pm.ravel(), minlength=n).astype(np.float64)
    mr = np.bincount(pm.ravel(), rr.ravel(), n) / cnt
    mc = np.bincount(pm.ravel(), cc.ravel(), n) / cnt
    cen = np.stack([np.rint(mr), np.rint(mc)], 1).astype(np.int64)
    bad = np.flatnonzero(pm[cen[:, 0], cen[:, 1]] != np.arange(n))
    for k in bad:                                       # non-convex region: nearest own pixel
        r, c = np.nonzero(pm == k)
        j = int(np.argmin((r - mr[k]) ** 2 + (c - mc[k]) ** 2))
        cen[k] = (r[j], c[j])
    return cen


def build_coarse_graph(pm: np.ndarray, cost: np.ndarray) -> CoarseGraph:
    pm = np.asarray(pm, dtype=np.int64)
    n = int(pm.max()) + 1
    cen = _centroids(pm)
    pairs, _ = touching_edges(pm, 4)
    nbr: list[set[int]] = [set() for _ in range(n)]
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for a, b in pairs.tolist():
        nbr[a].add(b)
        nbr[b].add(a)
        G.add_edge(a, b, w=segment_cost(cost, *cen[a], *cen[b]))
        G.add_edge(b, a, w=segment_cost(cost, *cen[b], *cen[a]))
    return CoarseGraph(pm, cen, nbr, G)


def coarse_path(cg: CoarseGraph, start: tuple[int, int], goal: tuple[int, int]) -> list[int] | None:
    a, b = int(cg.pm[start]), int(cg.pm[goal])
    if a == b:
        return [a]
    try:
        return nx.dijkstra_path(cg.G, a, b, weight="w")
    except nx.NetworkXNoPath:
        return None


def polyline(cg: CoarseGraph, nodes: list[int], start, goal) -> list[tuple[int, int]]:
    return [tuple(start)] + [(int(cg.centroids[n][0]), int(cg.centroids[n][1])) for n in nodes] + [tuple(goal)]


def regions_on_points(pm: np.ndarray, points) -> set[int]:
    """Regions under the rasterised polyline (a pixel path rasterises to itself)."""
    rr, cc = rasterize_polyline(points)
    return set(np.unique(pm[rr, cc]).tolist())


def corridor_mask(pm: np.ndarray, nbr: list[set[int]], seed: set[int], k: int) -> np.ndarray:
    keep = set(seed)
    front = set(seed)
    for _ in range(k):
        front = set().union(*(nbr[n] for n in front)) - keep
        keep |= front
    lut = np.zeros(len(nbr), bool)
    lut[list(keep)] = True
    return lut[pm]


def grid_partition(shape: tuple[int, int], n_cells: int) -> np.ndarray:
    H, W = shape
    side = max(1, int(round(math.sqrt(H * W / max(n_cells, 1)))))
    ncols = -(-W // side)
    rr, cc = np.indices((H, W))
    return ((rr // side) * ncols + cc // side).astype(np.int64)
