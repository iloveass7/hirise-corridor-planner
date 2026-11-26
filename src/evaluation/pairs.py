"""
pairs.py
--------
Seeded start–goal pair sampling for path evaluation (fix plan 1.5).

Both endpoints lie on valid, non-hazardous pixels (a start or goal on a
hazard would make a zero-hazard path impossible) and are at least
``min_dist`` pixels apart. A pair is ``easy`` if the straight segment between
the endpoints crosses no hazardous pixel, else ``hard``.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from src.evaluation.path_scoring import rasterize_polyline


def sample_pairs(
    valid: np.ndarray,
    hazard: np.ndarray,
    rng: np.random.Generator,
    n: int = 20,
    min_dist: float = 200.0,
    max_tries: int = 20_000,
    reject: Callable[[tuple[int, int], tuple[int, int]], bool] | None = None,
) -> list[dict]:
    """Return up to ``n`` pairs (fewer if ``max_tries`` draws do not find them)."""
    ok = np.asarray(valid, dtype=bool) & (np.asarray(hazard) == 0)
    cand = np.flatnonzero(ok)
    if cand.size < 2:
        return []
    W = ok.shape[1]
    out: list[dict] = []
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        a, b = rng.choice(cand, size=2, replace=False)
        s, g = (int(a // W), int(a % W)), (int(b // W), int(b % W))
        d = math.hypot(s[0] - g[0], s[1] - g[1])
        if d < min_dist or (reject is not None and reject(s, g)):
            continue
        rr, cc = rasterize_polyline([s, g])
        n_haz = int((np.asarray(hazard)[rr, cc] > 0).sum())
        out.append({"start_r": s[0], "start_c": s[1], "goal_r": g[0], "goal_c": g[1],
                    "dist_px": round(d, 3), "straight_hazard_px": n_haz,
                    "difficulty": "easy" if n_haz == 0 else "hard"})
    return out
