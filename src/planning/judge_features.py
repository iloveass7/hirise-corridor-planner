"""
judge_features.py - label-free features of the corridor judge (D038; corridor-judge plan Task 3).

Every feature is computed from the image and the single location-blind CNN of a tile (p_full, MC-dropout
std s_mc), the superpixel map ``pm``, the stored graph ``x`` (x0..x10 = image + CNN only, see the Task 3
report) and the candidate paths themselves. No hazard, risk, valid (DEM NoData), true cost or graph label
may reach a feature: ``pred_view`` drops every FORBIDDEN key from a tile dict and no feature function has
a parameter named like one.

Conventions
-----------
* Paths are (row, col) point lists; statistics use the 8-connected pixel chain of
  ``rasterize_polyline``. ``length_px`` = sum of the chain's step lengths (1 or sqrt 2); a step is counted
  on the pixel it arrives at (so ``cnn_haz_frac`` of a straight path over p >= 0.5 is exactly 1).
* A not-found candidate row is all zeros except its one-hot; ``own_cost`` (nan / inf) is never read.
* ``cnn_cost_rel`` = cost / (min cost over the found candidates of the pair) - 1; it is 0 for every row of
  a pair with no usable found candidate, and when the minimum is not positive.
* ``iou_base`` = node-set Jaccard with the candidate whose key is the base variant; 1.0 for the base row
  itself when found; 0 when the base is not found (empty node set).
* Output is float32 and finite everywhere (non-finite values are zeroed as a last guard).
"""
from __future__ import annotations

import numpy as np

from src.evaluation.path_scoring import rasterize_polyline
from src.planning.judge_candidates import JUDGE_VARIANTS, Cand, cnn_cost, variant_key

FORBIDDEN = frozenset({"hazard", "risk", "valid", "cost_true", "y", "y_haz_frac", "tier",
                       "straight_hazard_px", "difficulty"})

NODE_FEATURES: tuple[str, ...] = tuple(f"x{i}" for i in range(11)) + (
    "p_max", "p_p90", "s_mc_mean", "s_mc_max", "area_frac")

_VAR_KEYS: tuple[str, ...] = tuple(variant_key(f, k) for f, k in JUDGE_VARIANTS)
_NUM_CAND: tuple[str, ...] = (
    "found", "len_ratio", "cnn_cost_norm", "cnn_cost_rel", "p_mean_path", "p_max_path", "p_p90_path",
    "cnn_haz_frac", "s_mc_mean_path", "s_mc_max_path", "corr_area_frac", "corr_node_frac", "iou_base")
CAND_FEATURES: tuple[str, ...] = _NUM_CAND + tuple(f"var:{k}" for k in _VAR_KEYS)

UNC_NODE = ("s_mc_mean", "s_mc_max")
UNC_CAND = ("s_mc_mean_path", "s_mc_max_path")

_HAZ_P = 0.5            # CNN hazard threshold of cnn_haz_frac (p_full >= 0.5)
_BASE_KEY = _VAR_KEYS[0]
_D_NORM = 512.0


def pred_view(T: dict) -> dict:
    """Shallow copy of a tile dict without any FORBIDDEN key: the only view feature code may see."""
    return {k: v for k, v in T.items() if k not in FORBIDDEN}


# --------------------------------------------------------------------------- node features
def _region_stats(pm_flat: np.ndarray, vals: np.ndarray, n: int):
    """Per-region (mean, max, p90, count) of ``vals`` via bincount and one lexsort (empty regions -> 0)."""
    cnt = np.bincount(pm_flat, minlength=n)[:n].astype(np.float64)
    mean = np.bincount(pm_flat, vals.astype(np.float64), n)[:n] / np.maximum(cnt, 1.0)
    order = np.lexsort((vals, pm_flat))                  # by region, then value
    sv = vals[order].astype(np.float64)
    ci = cnt.astype(np.int64)
    start = np.concatenate(([0], np.cumsum(ci)[:-1])).astype(np.int64)
    has = ci > 0
    pos = 0.9 * np.maximum(ci - 1, 0)                    # numpy 'linear' percentile
    lo = np.floor(pos).astype(np.int64)
    frac = pos - lo
    hi = np.minimum(lo + 1, np.maximum(ci - 1, 0))
    v_lo = sv[np.where(has, start + lo, 0)]
    v_hi = sv[np.where(has, start + hi, 0)]
    p90 = v_lo * (1.0 - frac) + v_hi * frac
    mx = sv[np.where(has, start + ci - 1, 0)]
    return mean, np.where(has, mx, 0.0), np.where(has, p90, 0.0), cnt


def node_features(x_stored: np.ndarray, pm: np.ndarray, maps: dict) -> np.ndarray:
    """(n, 16) float32: stored x0..x10 | p_max, p_p90 (of p_full) | s_mc_mean, s_mc_max | area_frac."""
    n = int(x_stored.shape[0])
    pmf = np.asarray(pm).ravel().astype(np.int64)
    if int(pmf.max()) + 1 != n:
        raise ValueError(f"pm has {int(pmf.max()) + 1} regions but x_stored has {n} rows")
    _, p_max, p_p90, cnt = _region_stats(pmf, np.asarray(maps["p_full"]).ravel(), n)
    s_mean, s_max, _, _ = _region_stats(pmf, np.asarray(maps["s_mc"]).ravel(), n)
    area = cnt / max(pmf.size, 1)
    out = np.concatenate([np.asarray(x_stored, np.float64), p_max[:, None], p_p90[:, None], s_mean[:, None],
                          s_max[:, None], area[:, None]], axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# --------------------------------------------------------------------------- candidate features
def _path_stats(path, maps: dict) -> dict:
    rr, cc = rasterize_polyline(path)
    p = np.asarray(maps["p_full"])[rr, cc].astype(np.float64)
    s = np.asarray(maps["s_mc"])[rr, cc].astype(np.float64)
    step = np.hypot(np.diff(rr), np.diff(cc)).astype(np.float64)
    length = float(step.sum())
    if length > 0:
        haz = float(step[p[1:] >= _HAZ_P].sum()) / length
    else:
        haz = float(p[0] >= _HAZ_P)
    return dict(length=length, p_mean=float(p.mean()), p_max=float(p.max()), p_p90=float(np.percentile(p, 90)),
                haz=haz, s_mean=float(s.mean()), s_max=float(s.max()))


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    u = len(sa | sb)
    return len(sa & sb) / u if u else 0.0


def candidate_features(cands: list[Cand], base_cost: np.ndarray, maps: dict, n_nodes: int,
                       dist_px: float) -> np.ndarray:
    """(len(cands), 24) float32; see the module docstring for the conventions."""
    H, W = np.asarray(maps["p_full"]).shape
    dist = float(dist_px) if np.isfinite(dist_px) and dist_px > 0 else 1.0
    costs = np.full(len(cands), np.nan)
    for i, c in enumerate(cands):
        if c.path is not None:
            costs[i] = cnn_cost(c.path, base_cost)
    usable = np.isfinite(costs)
    cmin = float(costs[usable].min()) if usable.any() else float("nan")
    base = next((c for c in cands if c.key == _BASE_KEY), None)

    col = {n: i for i, n in enumerate(CAND_FEATURES)}
    out = np.zeros((len(cands), len(CAND_FEATURES)), np.float64)
    for i, c in enumerate(cands):
        out[i, col[f"var:{c.key}"]] = 1.0
        if c.path is None:
            continue
        st = _path_stats(c.path, maps)
        r = out[i]
        r[col["found"]] = 1.0
        r[col["len_ratio"]] = st["length"] / dist
        if usable[i]:
            r[col["cnn_cost_norm"]] = costs[i] / dist
            if cmin > 0:
                r[col["cnn_cost_rel"]] = costs[i] / cmin - 1.0
        r[col["p_mean_path"]], r[col["p_max_path"]], r[col["p_p90_path"]] = st["p_mean"], st["p_max"], st["p_p90"]
        r[col["cnn_haz_frac"]] = st["haz"]
        r[col["s_mc_mean_path"]], r[col["s_mc_max_path"]] = st["s_mean"], st["s_max"]
        r[col["corr_area_frac"]] = c.area_px / max(H * W, 1)
        r[col["corr_node_frac"]] = len(c.nodes) / max(int(n_nodes), 1)
        if c.key == _BASE_KEY:
            r[col["iou_base"]] = 1.0
        elif base is not None and base.path is not None:
            r[col["iou_base"]] = _jaccard(c.nodes, base.nodes)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# --------------------------------------------------------------------------- pair inputs
def pair_node_inputs(centroids: np.ndarray, start_node: int, goal_node: int, s, g) -> np.ndarray:
    """(n, 4) float32: is_start, is_goal, d_start / 512, d_goal / 512 (centroids are (row, col) px)."""
    cen = np.asarray(centroids, np.float64)
    out = np.zeros((cen.shape[0], 4), np.float64)
    out[start_node, 0] = 1.0
    out[goal_node, 1] = 1.0
    out[:, 2] = np.hypot(cen[:, 0] - float(s[0]), cen[:, 1] - float(s[1])) / _D_NORM
    out[:, 3] = np.hypot(cen[:, 0] - float(g[0]), cen[:, 1] - float(g[1])) / _D_NORM
    return out.astype(np.float32)
