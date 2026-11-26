"""
judge_candidates.py — the 11 non-learned 1-ring corridor candidates of the corridor judge (D038).

Every candidate comes from ONE location-blind CNN (train: the OOF fold CNN of the tile's location,
val: the pipeline CNN) plus 10-pass MC dropout with seed 0, and is built exactly as E027
(scripts/riskaverse_p1.py lines 143-162): variant cost = cautious_cost(risk_map(f, maps, k), params,
scale_mult(f, k)); the coarse graph is built on that variant's OWN cost; corridor = 1-ring around the
coarse path's regions; pixel MCP restricted to the corridor. The ensemble families (mean, ucb) are not
produced (leakage, D038). No candidate is ever planned on the true map.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.evaluation.cnn_maps import ckpt_for_location
from src.evaluation.path_scoring import path_cost, rasterize_polyline
from src.planning.corridor import (CoarseGraph, build_coarse_graph, coarse_path, mcp_search, polyline,
                                   regions_on_points)
from src.planning.risk_costs import cautious_cost, risk_map, scale_mult

JUDGE_VARIANTS: tuple[tuple[str, float], ...] = (
    ("base", 1.0),
    ("scale", 1.5), ("scale", 2.0), ("scale", 3.0), ("scale", 4.0), ("scale", 6.0),
    ("ucb_mc", 0.5), ("ucb_mc", 1.0), ("ucb_mc", 2.0), ("ucb_mc", 4.0), ("ucb_mc", 8.0),
)
MC_PASSES, MC_SEED = 10, 0
_SPLITS = ("train", "val")


def variant_key(family: str, knob: float) -> str:
    """E027 column naming without the metric: 'family|knob|k1'."""
    return f"{family}|{knob:g}|k1"


def judge_maps(image: np.ndarray, alias: str, split: str, mapper) -> dict[str, np.ndarray]:
    """p_full, p_mc, s_mc from the single location-blind CNN of ``ckpt_for_location(alias, split)``."""
    if split not in _SPLITS:
        raise ValueError(f"split {split!r} not allowed for judge maps (train/val only; test is never touched)")
    ckpt = ckpt_for_location(alias, split)
    p_full = mapper.prob(image, ckpt)
    mc = mapper.prob_mc(image, ckpt, MC_PASSES, MC_SEED)
    return {"p_full": p_full, "p_mc": mc.mean(0), "s_mc": mc.std(0)}


def variant_plans(pm: np.ndarray, maps: dict, params: dict) -> dict[str, tuple[np.ndarray, CoarseGraph]]:
    """key -> (pixel cost, coarse graph built on that cost), for the 11 variants (E027 lines 143-145)."""
    plans = {}
    for f, k in JUDGE_VARIANTS:
        cost = cautious_cost(risk_map(f, maps, k), params, scale_mult(f, k))
        plans[variant_key(f, k)] = (cost, build_coarse_graph(pm, cost))
    return plans


def corridor_nodes(nbr: list[set[int]], seed: set[int], k: int = 1) -> np.ndarray:
    """Region ids of ``seed`` plus k rings of touching neighbours (same BFS as corridor_mask), sorted int64."""
    keep = set(seed)
    front = set(seed)
    for _ in range(k):
        front = set().union(*(nbr[n] for n in front)) - keep
        keep |= front
    return np.array(sorted(keep), dtype=np.int64)


@dataclass
class Cand:
    key: str
    path: list[tuple[int, int]] | None
    nodes: np.ndarray            # sorted region ids of the corridor (empty if no coarse path)
    area_px: int                 # corridor area in pixels
    own_cost: float              # MCP cost on the candidate's own cost grid (nan: no coarse path, inf: MCP failed)


def plan_candidate(pm, cost, cg, s, g, key) -> Cand:
    """Coarse path -> polyline -> regions -> 1-ring corridor -> pixel MCP restricted to the corridor."""
    s, g = (int(s[0]), int(s[1])), (int(g[0]), int(g[1]))
    cn = coarse_path(cg, s, g)
    if cn is None:
        return Cand(key, None, np.empty(0, np.int64), 0, float("nan"))
    nodes = corridor_nodes(cg.nbr, regions_on_points(pm, polyline(cg, cn, s, g)), 1)
    mask = np.isin(pm, nodes)
    r = mcp_search(cost, s, g, mask)
    return Cand(key, r.path, nodes, int(mask.sum()), float(r.cost))


def cnn_cost(path, base_cost: np.ndarray) -> float:
    """path_cost on the base-variant cost grid (the rival's common yardstick); nan if the path is None."""
    if path is None:
        return math.nan
    rr, cc = rasterize_polyline(path)
    return path_cost(base_cost, rr, cc)
