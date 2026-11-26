"""
caution_zones.py
----------------
Pure functions for D049: true hazard crossings of a route, caution zones from the CNN hazard likelihood along the
route, and the random-shift baseline. No file access, no model.

A route is an 8-connected pixel chain (rr, cc). All masks are 1-D along the chain.
"""
from __future__ import annotations

import numpy as np

THRESHOLDS = (0.20, 0.25)          # D049: fixed, not a CLI option
WIDEN_PX = 5                       # D049: path pixels on each side
TOLERANCES_M = (0.0, 5.0, 10.0)    # D049
LONG_CROSSING_M = 5.0
N_SHIFTS = 200
EPS_M = 1e-9                       # float guard for "<= X m"


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [a, b) index ranges of the maximal True runs."""
    edge = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, bool).astype(np.int8), 0]))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist()))


def step_lengths(rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
    dr, dc = np.abs(np.diff(rr)), np.abs(np.diff(cc))
    if len(dr) and np.max(np.maximum(dr, dc)) > 1:
        raise ValueError("route is not 8-connected")
    return np.where((dr == 1) & (dc == 1), np.sqrt(2.0), np.where(dr + dc == 0, 0.0, 1.0))


def crossings(rr, cc, hazard_along, px_m: float) -> tuple[list[tuple[int, int]], np.ndarray]:
    """(runs, length_m per run). Each step l between p and q gives l / 2 to the run of p if p is hazard and l / 2 to
    the run of q if q is hazard, so the lengths add up to path_scoring.score_path's hazard_len_m."""
    h = np.asarray(hazard_along, bool)
    rs = runs(h)
    if not rs:
        return [], np.zeros(0)
    half = 0.5 * step_lengths(rr, cc)
    per_px = np.zeros(len(h))
    per_px[:-1] += half
    per_px[1:] += half
    c = np.r_[0.0, np.cumsum(per_px)]
    return rs, np.array([(c[b] - c[a]) * px_m for a, b in rs])


def zone_mask(prob_along: np.ndarray, t: float, widen: int = WIDEN_PX) -> np.ndarray:
    """Pixels with likelihood >= t, widened by `widen` route pixels on each side."""
    hot = np.asarray(prob_along) >= t
    n = len(hot)
    c = np.r_[0, np.cumsum(hot)]
    lo = np.maximum(np.arange(n) - widen, 0)
    hi = np.minimum(np.arange(n) + widen + 1, n)
    return c[hi] > c[lo]


def _hits(mask_cum2: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    return mask_cum2[starts + length] > mask_cum2[starts]


def zone_stats(flag: np.ndarray, hazard_along: np.ndarray, cross_runs, cross_len, shifts: np.ndarray | None = None) -> dict:
    """Counts for one route and one threshold. With `shifts`, also the mean counts over circularly shifted flags.

    caught / long_caught: crossings (>= 5 m) with at least one flagged pixel; zones / zones_true: number of zones and
    of zones that contain a true hazard pixel; all_flagged: every crossing is flagged (True if there is none);
    hazard_px_in_zone: hazard pixels inside zones.
    """
    f, h = np.asarray(flag, bool), np.asarray(hazard_along, bool)
    n = len(f)
    zr = runs(f)
    long_ = np.asarray(cross_len) >= LONG_CROSSING_M - EPS_M
    cum = np.r_[0, np.cumsum(f)]
    caught = np.array([cum[b] > cum[a] for a, b in cross_runs], bool)
    ch = np.r_[0, np.cumsum(h)]
    out = {"n_px": n, "flag_px": int(f.sum()), "zones": len(zr),
           "zones_true": int(sum(ch[b] > ch[a] for a, b in zr)),
           "n_cross": len(cross_runs), "n_long": int(long_.sum()),
           "caught": int(caught.sum()), "long_caught": int((caught & long_).sum()) if len(caught) else 0,
           "all_flagged": float(caught.all()) if len(caught) else 1.0, "hazard_px_in_zone": int((f & h).sum())}
    if shifts is None:
        return out
    s = np.asarray(shifts, np.int64) % max(n, 1)
    f2, h2 = np.r_[0, np.cumsum(np.r_[f, f])], np.r_[0, np.cumsum(np.r_[h, h])]
    if cross_runs:
        hit = np.stack([_hits(f2, (a - s) % n, b - a) for a, b in cross_runs])     # (runs, shifts)
        out["rand_caught"] = float(hit.sum(0).mean())
        out["rand_long_caught"] = float(hit[long_].sum(0).mean()) if long_.any() else 0.0
        out["rand_all_flagged"] = float(hit.all(0).mean())
    else:
        out["rand_caught"] = out["rand_long_caught"] = 0.0
        out["rand_all_flagged"] = 1.0
    out["rand_zones_true"] = float(sum(_hits(h2, (a + s) % n, b - a).mean() for a, b in zr)) if zr else 0.0
    return out


def zone_table(flag, prob_along, hazard_along, rr, cc, px_m: float) -> list[dict]:
    """One row per zone: the output format of D049 (start/end metres along the route, ends, length, likelihood)."""
    f = np.asarray(flag, bool)
    dist = np.r_[0.0, np.cumsum(step_lengths(rr, cc))] * px_m
    p, h = np.asarray(prob_along), np.asarray(hazard_along, bool)
    return [{"start_m": float(dist[a]), "end_m": float(dist[b - 1]), "length_m": float(dist[b - 1] - dist[a]),
             "start_r": int(rr[a]), "start_c": int(cc[a]), "end_r": int(rr[b - 1]), "end_c": int(cc[b - 1]),
             "likelihood_mean": float(p[a:b].mean()), "likelihood_max": float(p[a:b].max()),
             "true_hazard_px": int(h[a:b].sum())} for a, b in runs(f)]


def within_tolerance(total_hazard_m: np.ndarray, x: float) -> np.ndarray:
    return np.asarray(total_hazard_m, float) <= x + EPS_M
