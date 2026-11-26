"""
hazard_buffer.py - margin around CNN-detected hazards and its site-level (split-conformal) calibration
(idea A, D041).

Operator (D041): H = isfinite(p) & (p >= t); G = finite pixels whose Euclidean distance to H is <= r
(distance_transform_edt of ~H, so r = 0 gives G = H and any r equals binary dilation with the D036 disk);
the buffered map is p with G set to 1.0. Coverage and marked fraction are pixel counts pooled per location.

Picks (D041, TRAIN only): pick_best = highest pooled success (ties: smaller marked, then lower index);
pick_calibrated(c) = smallest-marked buffer variant whose k-th smallest per-location coverage is >= c,
k = floor((n + 1) * alpha) over the n locations that have at least one valid hazard pixel.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

THRESHOLDS: tuple[float, ...] = (0.3, 0.5)
RADII: tuple[int, ...] = (0, 2, 4, 8, 12, 16)
NONE_KEY = "none"
TARGETS: tuple[float, ...] = (0.5, 0.7, 0.9)
ALPHA = 0.1


def buf_key(t: float, r: int) -> str:
    return f"buf|{t:g}|{int(r)}"


# D041 order: none, then buf|0.3|0..16, buf|0.5|0..16 (the tie-break order of both picks)
VARIANT_KEYS: tuple[str, ...] = (NONE_KEY,) + tuple(buf_key(t, r) for t in THRESHOLDS for r in RADII)
BUFFER_KEYS: tuple[str, ...] = VARIANT_KEYS[1:]


def buffer_masks(p: np.ndarray, t: float, radii=RADII) -> dict[int, np.ndarray]:
    """r -> G (bool) for one threshold; one distance transform serves every radius."""
    finite = np.isfinite(p)
    h = finite & (np.nan_to_num(p, nan=-1.0) >= t)
    if not h.any():
        return {int(r): np.zeros(p.shape, bool) for r in radii}
    dist = ndimage.distance_transform_edt(~h)
    return {int(r): (dist <= r) & finite for r in radii}


def all_masks(p: np.ndarray) -> dict[str, np.ndarray | None]:
    """VARIANT_KEYS -> G (None for 'none': the map is left unchanged)."""
    out: dict[str, np.ndarray | None] = {NONE_KEY: None}
    for t in THRESHOLDS:
        for r, g in buffer_masks(p, t).items():
            out[buf_key(t, r)] = g
    return out


def buffered_map(p: np.ndarray, g: np.ndarray | None) -> np.ndarray:
    """A new float32 map: p with the pixels of g set to 1.0 (p itself is never modified)."""
    b = np.array(p, dtype=np.float32, copy=True)
    if g is not None:
        b[g] = 1.0
    return b


def coverage_counts(g: np.ndarray | None, hazard: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    """Pixel counts of one tile: covered true hazards, true hazards, marked valid pixels, valid pixels."""
    hv = np.asarray(hazard).astype(bool) & valid
    n_haz, n_valid = int(hv.sum()), int(valid.sum())
    if g is None:
        return {"n_cov": 0, "n_haz": n_haz, "n_marked": 0, "n_valid": n_valid}
    return {"n_cov": int((g & hv).sum()), "n_haz": n_haz, "n_marked": int((g & valid).sum()), "n_valid": n_valid}


def conformal_k(n: int, alpha: float = ALPHA) -> int:
    """Rank (1-based) of the per-site coverage that bounds a new exchangeable site: floor((n + 1) alpha)."""
    return int(math.floor((n + 1) * alpha + 1e-12))


def kth_smallest(values: np.ndarray, k: int) -> float:
    """k-th smallest (1-based) of the finite values; -inf when k < 1 (no bound possible), nan if too few."""
    v = np.sort(np.asarray(values, float)[np.isfinite(values)])
    if k < 1:
        return -math.inf
    return float(v[k - 1]) if len(v) >= k else math.nan


def pick_best(success: dict[str, float], marked: dict[str, float], keys=VARIANT_KEYS) -> str:
    """Highest pooled success; ties -> smaller pooled marked fraction, then lower index in ``keys``."""
    return min(keys, key=lambda k: (-success[k], marked[k], keys.index(k)))


def pick_calibrated(coverage_by_loc: dict[str, np.ndarray], marked: dict[str, float], c: float,
                    alpha: float = ALPHA, keys=BUFFER_KEYS) -> dict:
    """D041 P_cal(c) over the buffer variants.

    coverage_by_loc[key]: per-location coverage, nan for a location without valid hazard pixels (excluded
    from n). Returns {"pick": key or None, "k", "n", "kth": {key: k-th smallest}, "max_kth"}.
    """
    n = int(np.isfinite(np.asarray(coverage_by_loc[keys[0]], float)).sum())
    k = conformal_k(n, alpha)
    kth = {key: kth_smallest(coverage_by_loc[key], k) for key in keys}
    ok = [key for key in keys if np.isfinite(kth[key]) and kth[key] >= c]
    pick = min(ok, key=lambda key: (marked[key], keys.index(key))) if ok and k >= 1 else None
    finite = [v for v in kth.values() if np.isfinite(v)]
    return {"pick": pick, "c": c, "alpha": alpha, "n": n, "k": k, "kth": kth,
            "max_kth": max(finite) if finite else math.nan}
