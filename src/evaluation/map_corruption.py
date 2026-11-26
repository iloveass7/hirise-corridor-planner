"""
map_corruption.py
-----------------
Controlled corruptions of the TRUE risk map (idea B, pre-registered in D036).

Each operator degrades the true risk map in one known way so that map quality
(AUROC) can be compared with path safety on maps whose error type is controlled.
The seven families and their levels are fixed in D036 and must not change after
computation:

    noise       additive Gaussian noise, sigma = level
    blur        Gaussian blur, sigma = level px
    shift       rigid shift by `level` px in a random per-tile direction
    miss_small  hazard components with area < level px are erased
    miss_large  a fraction `level` of components with area >= 256 px is erased
    erode       hazard shrunk by a disk of radius `level` px
    dilate      hazard grown by a disk of radius `level` px

Common rules (D036 OPERATORS): pixels with valid=False keep their original value;
inputs are never modified; the output is a new float32 array. "Erased" pixels get
`safe_fill_value` (median ORIGINAL risk over valid non-hazard pixels, 0.0 if none).
The hazard mask is `hazard & valid`.

NaN handling (operator detail D036 leaves open; recorded in E031): the v3 risk_npy
is NaN on every invalid pixel. blur and shift filter/shift a working copy in which
every pixel that is not (valid & finite) is set to `safe_fill_value`, and write the
result only into valid pixels, so NaN never leaks into valid pixels; invalid pixels
keep their original value (NaN stays NaN). miss_large uses round-half-up for the
number of removed components, n = floor(frac * n_large + 0.5).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# family -> levels. "true" is the identity; its single level is a placeholder (0.0).
FAMILIES: dict[str, tuple[float, ...]] = {
    "true": (0.0,),
    "noise": (0.1, 0.2, 0.4),
    "blur": (2, 4, 8),
    "shift": (5, 10, 15),
    "miss_small": (16, 64, 256),
    "miss_large": (0.25, 0.5),
    "erode": (2, 4),
    "dilate": (2, 4),
}

# Components smaller than this are never candidates for miss_large (D036).
LARGE_MIN_AREA = 256

# 8-connectivity for hazard components.
_EIGHT = np.ones((3, 3), dtype=bool)


def safe_fill_value(risk: np.ndarray, hazard: np.ndarray, valid: np.ndarray) -> float:
    """Median risk over valid non-hazard pixels (0.0 if there are none)."""
    sel = np.asarray(valid, dtype=bool) & ~np.asarray(hazard, dtype=bool)
    if not sel.any():
        return 0.0
    return float(np.median(risk[sel]))


def _disk(radius: float) -> np.ndarray:
    """Euclidean disk structuring element: offsets with dy^2 + dx^2 <= radius^2."""
    k = int(np.floor(radius))
    y, x = np.ogrid[-k:k + 1, -k:k + 1]
    return (y * y + x * x) <= radius * radius


def corrupt_risk(risk: np.ndarray, hazard: np.ndarray, valid: np.ndarray,
                 family: str, level: float, rng: np.random.Generator) -> np.ndarray:
    """Return a corrupted copy of `risk` (float32, same shape).

    risk   : (H, W) true risk, 1.0 exactly on hazard pixels
    hazard : (H, W) bool hazard mask
    valid  : (H, W) bool; False pixels are left at their original value
    family : key of FAMILIES; level: one of its levels
    rng    : np.random.Generator (used by noise, shift, miss_large only)
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown corruption family {family!r}; expected one of {list(FAMILIES)}")

    if float(level) not in [float(v) for v in FAMILIES[family]]:
        raise ValueError(f"level {level!r} is not a pre-registered level of {family!r}: "
                         f"{FAMILIES[family]}")

    risk = np.asarray(risk)
    valid = np.asarray(valid, dtype=bool)
    haz = np.asarray(hazard, dtype=bool) & valid
    out = risk.astype(np.float32, copy=True)          # always a new array
    fill = np.float32(safe_fill_value(risk, np.asarray(hazard, dtype=bool), valid))

    if family == "true":
        return out

    # Working copy for blur/shift: non-(valid & finite) pixels -> fill value.
    work = np.where(valid & np.isfinite(risk), risk, fill).astype(np.float32)

    if family == "noise":
        noise = rng.normal(0.0, float(level), size=risk.shape)   # one draw, full tile
        noisy = np.clip(risk + noise, 0.0, 1.0).astype(np.float32)
        out[valid] = noisy[valid]

    elif family == "blur":
        blurred = ndimage.gaussian_filter(work, sigma=float(level),
                                          mode="nearest")
        out[valid] = blurred[valid]

    elif family == "shift":
        theta = rng.uniform(0, 2 * np.pi)                       # FIRST draw
        d = float(level)
        shifted = ndimage.shift(work, (d * np.sin(theta), d * np.cos(theta)),
                                order=0, mode="nearest")
        out[valid] = shifted[valid]

    elif family == "miss_small":
        lab, n = ndimage.label(haz, structure=_EIGHT)
        if n:
            area = np.bincount(lab.ravel(), minlength=n + 1)
            small = np.flatnonzero(area[1:] < level) + 1
            out[np.isin(lab, small)] = fill

    elif family == "miss_large":
        lab, n = ndimage.label(haz, structure=_EIGHT)
        if n:
            area = np.bincount(lab.ravel(), minlength=n + 1)
            large = np.flatnonzero(area[1:] >= LARGE_MIN_AREA) + 1   # label order
            k = int(np.floor(float(level) * len(large) + 0.5))   # round half up
            if k > 0:
                pick = rng.choice(len(large), size=k, replace=False)
                out[np.isin(lab, large[pick])] = fill

    elif family == "erode":
        # border_value=1: tile edges are not hazard boundaries (controller ruling).
        kept = ndimage.binary_erosion(haz, structure=_disk(level), border_value=1)
        out[haz & ~kept] = fill

    elif family == "dilate":
        grown = ndimage.binary_dilation(haz, structure=_disk(level))
        out[grown & ~haz & valid] = 1.0

    return out
