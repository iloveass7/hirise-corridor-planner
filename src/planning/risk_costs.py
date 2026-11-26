"""
risk_costs.py — Cautious (risk-averse) pixel costs on CNN-predicted maps (D028).

Families (knob grid in FAMILIES):
  base    r = p_full                          m = 1            (E026 pipeline cost)
  scale   r = p_full                          m = knob         plain caution, no uncertainty
  mean    r = p_mean (5-CNN val ensemble)     m = knob         averaged map, no uncertainty term
  ucb     r = clip(p_mean + κ·p_std, 0, 1)    κ = knob, m = 1  ensemble uncertainty
  ucb_mc  r = clip(p_mc + κ·s_mc, 0, 1)       κ = knob, m = 1  MC-dropout uncertainty
Cost = pixel_cost_grid formula exp(s·r)·(b + a·r)/L with s = risk_exp_scale · m.
"""
from __future__ import annotations

import numpy as np

from src.evaluation.path_scoring import pixel_cost_grid

FAMILIES: dict[str, list[float]] = {
    "base": [1.0],
    "scale": [1.5, 2.0, 3.0, 4.0, 6.0],
    "mean": [1.0, 1.5, 2.0, 3.0, 4.0],
    "ucb": [0.5, 1.0, 2.0, 4.0, 8.0],
    "ucb_mc": [0.5, 1.0, 2.0, 4.0, 8.0],
}
_SCALED = {"base", "scale", "mean"}


def risk_map(family: str, maps: dict[str, np.ndarray], knob: float) -> np.ndarray:
    if family in ("base", "scale"):
        r = maps["p_full"]
    elif family == "mean":
        r = maps["p_mean"]
    elif family == "ucb":
        r = np.clip(maps["p_mean"].astype(np.float64) + knob * maps["p_std"], 0.0, 1.0)
    elif family == "ucb_mc":
        r = np.clip(maps["p_mc"].astype(np.float64) + knob * maps["s_mc"], 0.0, 1.0)
    else:
        raise KeyError(family)
    return np.asarray(r, dtype=np.float64)


def scale_mult(family: str, knob: float) -> float:
    return float(knob) if family in _SCALED else 1.0


def cautious_cost(r: np.ndarray, params: dict, m: float) -> np.ndarray:
    p = {**params, "risk_exp_scale": float(params["risk_exp_scale"]) * m}
    return pixel_cost_grid(r, np.isfinite(r), p)
