"""
touching.py — Region-adjacency ("touching") edges of a superpixel partition (Way 2, B1 / R7).

Two superpixels i, j touch if some pixel of i and some pixel of j are neighbours in the
pixel grid (4-connectivity: horizontal/vertical; 8-connectivity adds diagonals). Built
vectorised: stack the label pairs of all neighbouring pixels, drop equal pairs, sort each
pair, np.unique(axis=0, return_counts=True) → undirected edges + shared-boundary length
(number of neighbouring pixel pairs).

Portal of an undirected touching edge (i, j) (D021): the 4-adjacent boundary pixel pair
(p_i in i, p_j in j) whose midpoint is nearest to the mean midpoint of all i–j boundary
pairs — symmetric in i and j.
"""
from __future__ import annotations

import numpy as np


def _neighbour_pairs(pm: np.ndarray, connectivity: int):
    """(label_a, label_b, flat_a, flat_b) for every neighbouring pixel pair (each once)."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    pm = np.asarray(pm).astype(np.int64)
    H, W = pm.shape
    flat = np.arange(H * W, dtype=np.int64).reshape(H, W)
    sl = [((slice(None), slice(None, -1)), (slice(None), slice(1, None))),     # horizontal
          ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))]     # vertical
    if connectivity == 8:
        sl += [((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),   # diag ↘
               ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)))]   # diag ↙
    la, lb, fa, fb = [], [], [], []
    for a, b in sl:
        la.append(pm[a].ravel()); lb.append(pm[b].ravel())
        fa.append(flat[a].ravel()); fb.append(flat[b].ravel())
    return np.concatenate(la), np.concatenate(lb), np.concatenate(fa), np.concatenate(fb)


def touching_edges(pixel_membership: np.ndarray, connectivity: int = 4):
    """Undirected touching edges of a label map.

    Returns
    -------
    pairs : (E, 2) int64, i < j, sorted lexicographically
    boundary_len : (E,) int64, number of neighbouring pixel pairs between i and j
    """
    la, lb, _, _ = _neighbour_pairs(pixel_membership, connectivity)
    m = la != lb
    p = np.stack([np.minimum(la[m], lb[m]), np.maximum(la[m], lb[m])], axis=1)
    if p.size == 0:
        return np.zeros((0, 2), np.int64), np.zeros(0, np.int64)
    pairs, counts = np.unique(p, axis=0, return_counts=True)
    return pairs.astype(np.int64), counts.astype(np.int64)


def to_edge_index(pairs: np.ndarray) -> np.ndarray:
    """(2, 2E) directed edge_index with both directions of every undirected pair."""
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    return np.concatenate([pairs.T, pairs[:, ::-1].T], axis=1)


def portals(pixel_membership: np.ndarray, pairs: np.ndarray):
    """Portal pixel pair per undirected 4-connectivity touching edge.

    Returns (E, 2, 2) int64: [k, 0] = (row, col) of p_i in pairs[k, 0];
    [k, 1] = (row, col) of p_j in pairs[k, 1]. Ties: lowest flat index of p_i, then p_j.
    """
    pm = np.asarray(pixel_membership).astype(np.int64)
    H, W = pm.shape
    la, lb, fa, fb = _neighbour_pairs(pm, 4)
    m = la != lb
    la, lb, fa, fb = la[m], lb[m], fa[m], fb[m]
    swap = la > lb                                   # orient so that fa lies in the smaller label
    lo, hi = np.where(swap, lb, la), np.where(swap, la, lb)
    f_lo, f_hi = np.where(swap, fb, fa), np.where(swap, fa, fb)
    n = int(pm.max()) + 1
    key = lo * n + hi
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    pkey = pairs[:, 0] * n + pairs[:, 1]
    order = np.lexsort((f_hi, f_lo, key))
    key, f_lo, f_hi = key[order], f_lo[order], f_hi[order]
    mid_r = 0.5 * (f_lo // W + f_hi // W)
    mid_c = 0.5 * (f_lo % W + f_hi % W)
    starts = np.searchsorted(key, pkey, side="left")
    ends = np.searchsorted(key, pkey, side="right")
    if np.any(ends <= starts):
        raise ValueError("a requested pair is not a 4-connectivity touching edge")
    cnt = (ends - starts).astype(np.float64)
    seg = np.repeat(np.arange(len(pkey)), ends - starts)
    idx = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)])
    mr = np.bincount(seg, weights=mid_r[idx], minlength=len(pkey)) / cnt
    mc = np.bincount(seg, weights=mid_c[idx], minlength=len(pkey)) / cnt
    d2 = (mid_r[idx] - mr[seg]) ** 2 + (mid_c[idx] - mc[seg]) ** 2
    out = np.zeros((len(pkey), 2, 2), np.int64)
    best = np.full(len(pkey), np.inf)
    pick = np.zeros(len(pkey), np.int64)
    # first minimum per segment (idx is sorted by f_lo, f_hi within a segment → tie rule)
    for k in range(len(pkey)):
        s, e = np.searchsorted(seg, k, "left"), np.searchsorted(seg, k, "right")
        j = s + int(np.argmin(d2[s:e]))
        best[k], pick[k] = d2[j], idx[j]
    out[:, 0, 0], out[:, 0, 1] = f_lo[pick] // W, f_lo[pick] % W
    out[:, 1, 0], out[:, 1, 1] = f_hi[pick] // W, f_hi[pick] % W
    return out
