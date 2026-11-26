"""
pixel_baselines.py
------------------
Helpers for the pixel-level baselines on val (fix plan 5.4).

texture_features: hand-crafted image-only features per pixel (no DEM, no labels):
  intensity, local mean (15 px), Gaussian gradient magnitude (σ 1, 2, 4),
  local std (7, 15, 31 px), |LoG| (σ 2, 4).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_gradient_magnitude, gaussian_laplace, uniform_filter

TEXTURE_FEATURES = ["intensity", "mean15", "grad1", "grad2", "grad4",
                    "std7", "std15", "std31", "log2", "log4"]


def _local_std(img, w):
    m = uniform_filter(img, size=w, mode="reflect")
    m2 = uniform_filter(img * img, size=w, mode="reflect")
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def texture_features(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image, dtype=np.float64)
    feats = [img, uniform_filter(img, size=15, mode="reflect")]
    feats += [gaussian_gradient_magnitude(img, s, mode="reflect") for s in (1, 2, 4)]
    feats += [_local_std(img, w) for w in (7, 15, 31)]
    feats += [np.abs(gaussian_laplace(img, s, mode="reflect")) for s in (2, 4)]
    return np.stack(feats, axis=-1)


def sample_pixels(valid: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Flat indices of up to n distinct valid pixels."""
    idx = np.flatnonzero(np.asarray(valid, bool))
    if idx.size <= n:
        return idx
    return np.sort(rng.choice(idx, size=n, replace=False))


def recall_at_fpr(scores, labels, max_fpr: float) -> float:
    """Highest TPR among thresholds whose FPR <= max_fpr."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(np.asarray(labels, bool), scores)
    ok = fpr <= max_fpr + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0
