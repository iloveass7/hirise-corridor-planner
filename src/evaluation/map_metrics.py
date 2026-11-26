"""
map_metrics.py
--------------
Map-quality metrics for risk maps, accumulated from fixed-width score
histograms (D036, "Map quality vs path safety").

* HistAUROC: per-group (e.g. per location) AUROC and PR-AUC from 4,096-bin
  histograms over [0, 1]. Histograms add, so shards can be accumulated
  independently, saved (to_arrays) and merged later.
* path_band_mask: the "corridor" pixels, i.e. everything within a Euclidean
  distance d of a set of pixel-level paths.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from scripts.eval_nodes_val import ap_from_hist, score_hist
from src.evaluation.path_scoring import rasterize_polyline

N_BINS = 4096


class HistAUROC:
    """Per-group AUROC / PR-AUC from positive and negative score histograms.

    A group is an int key (e.g. a location index). Scores are clipped to
    [0, 1] and binned as min(floor(N_BINS * v), N_BINS - 1) by
    scripts.eval_nodes_val.score_hist. add() raises ValueError on non-finite
    scores or on scores/labels of different length (callers mask first). AUROC counts ties within a bin as 1/2,
    so constant scores give 0.5. A group with no positives or no negatives
    (or never added) gives NaN for both metrics.
    """

    def __init__(self):
        self._pos: dict[int, np.ndarray] = {}
        self._neg: dict[int, np.ndarray] = {}

    def add(self, group: int, scores: np.ndarray, labels: np.ndarray) -> None:
        """Accumulate 1-D scores and boolean labels (True = positive) into `group`."""
        scores = np.asarray(scores, dtype=np.float64).ravel()
        labels = np.asarray(labels, dtype=bool).ravel()
        if scores.shape != labels.shape:
            raise ValueError(f"scores {scores.shape} and labels {labels.shape} differ")
        if not np.isfinite(scores).all():
            raise ValueError("scores contain non-finite values (NaN/inf); mask them first")
        group = int(group)
        pos, neg = score_hist(scores, labels, N_BINS)
        if group in self._pos:
            self._pos[group] += pos
            self._neg[group] += neg
        else:
            self._pos[group], self._neg[group] = pos, neg

    def merge(self, other: "HistAUROC") -> None:
        """Add the counts of another HistAUROC into this one (in place)."""
        for g in other._pos:
            if g in self._pos:
                self._pos[g] += other._pos[g]
                self._neg[g] += other._neg[g]
            else:
                self._pos[g], self._neg[g] = other._pos[g].copy(), other._neg[g].copy()

    def groups(self) -> list[int]:
        """Sorted group keys that have been added."""
        return sorted(self._pos)

    def auroc(self, group: int) -> float:
        """P(score_pos > score_neg) + 0.5 P(tie); NaN if a class is empty."""
        if int(group) not in self._pos:
            return float("nan")
        pos, neg = self._pos[int(group)], self._neg[int(group)]
        P, N = pos.sum(), neg.sum()
        if P == 0 or N == 0:
            return float("nan")
        below = np.cumsum(neg) - neg                  # negatives in strictly lower bins
        return float((pos * (below + 0.5 * neg)).sum() / (P * N))

    def prauc(self, group: int) -> float:
        """Average precision on the same histograms (ap_from_hist); NaN if a class is empty."""
        if int(group) not in self._pos:
            return float("nan")
        pos, neg = self._pos[int(group)], self._neg[int(group)]
        if pos.sum() == 0 or neg.sum() == 0:
            return float("nan")
        return float(ap_from_hist(pos, neg))

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Raw counts as (groups [G] int64, pos [G, N_BINS] float64, neg [G, N_BINS] float64).

        Groups are sorted ascending; G = 0 gives empty arrays of those shapes.
        """
        gs = self.groups()
        if not gs:
            return (np.zeros(0, np.int64), np.zeros((0, N_BINS)), np.zeros((0, N_BINS)))
        return (np.asarray(gs, np.int64),
                np.stack([self._pos[g] for g in gs]),
                np.stack([self._neg[g] for g in gs]))

    @classmethod
    def from_arrays(cls, groups, pos, neg) -> "HistAUROC":
        """Inverse of to_arrays (shapes [G], [G, N_BINS], [G, N_BINS])."""
        groups = np.asarray(groups).ravel()
        pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
        if pos.shape != (len(groups), N_BINS) or neg.shape != pos.shape:
            raise ValueError(f"expected [{len(groups)}, {N_BINS}] counts, got {pos.shape}, {neg.shape}")
        h = cls()
        for g, p, n in zip(groups, pos, neg):
            h._pos[int(g)], h._neg[int(g)] = p.copy(), n.copy()
        return h


def path_band_mask(paths, shape, d: int = 8) -> np.ndarray:
    """Pixels within Euclidean distance d of any path pixel (bool, `shape`).

    Each path is a list of (row, col) points, rasterised to an 8-connected
    chain (rasterize_polyline) and clipped to the image. The result is the
    union of the paths dilated by a disk of radius d (dy^2 + dx^2 <= d^2).
    No paths gives an all-False mask. The caller ANDs with its valid mask.
    """
    h, w = int(shape[0]), int(shape[1])
    on = np.zeros((h, w), dtype=bool)
    for path in paths:
        if len(path) == 0:
            continue
        rr, cc = rasterize_polyline(path)
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        on[rr[ok], cc[ok]] = True
    if not on.any():
        return on
    return distance_transform_edt(~on) <= d
