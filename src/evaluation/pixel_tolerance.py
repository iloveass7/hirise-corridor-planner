"""
pixel_tolerance.py
------------------
D052: hazard tolerance counted in route pixels. Pure functions, no file access.

A route is within a limit if its hazard pixels (distinct route pixels that are valid and true hazard, as
path_scoring.score_path counts them) are at most N pixels, or at most a share of its distinct route pixels.
"""
from __future__ import annotations

import numpy as np

PIXEL_LIMITS = (10, 20, 30)               # D052: fixed, not a CLI option
SHARE_LIMITS = (0.10, 0.20, 0.50)         # D052: share of the route's distinct pixels
METHODS = ("straight", "px", "sp_k1", "oracle")


def limit_names() -> list[str]:
    return ["strict"] + [f"le_{n}px" for n in PIXEL_LIMITS] + [f"le_{int(round(s * 100))}pct" for s in SHARE_LIMITS]


def within(hazard_px, route_px) -> dict[str, np.ndarray]:
    """{limit name: bool array}. strict = no hazard pixel (= success)."""
    h = np.asarray(hazard_px, float)
    n = np.asarray(route_px, float)
    if np.any(h < 0) or np.any(h > n):
        raise ValueError("hazard pixels must lie between 0 and the route's pixels")
    out = {"strict": h == 0}
    for lim in PIXEL_LIMITS:
        out[f"le_{lim}px"] = h <= lim
    for s in SHARE_LIMITS:
        out[f"le_{int(round(s * 100))}pct"] = h <= s * n + 1e-9
    return out


def route_pixels(rr: np.ndarray, cc: np.ndarray) -> int:
    """Distinct pixels of a rasterised route."""
    return int(np.unique(np.asarray(rr, np.int64) * 100003 + np.asarray(cc, np.int64)).size)
