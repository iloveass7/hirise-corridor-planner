"""
uncertainty_eval.py
-------------------
Calibration and uncertainty-quality metrics (fix plan 4.2–4.4).

  ensemble_mean_std        seed-ensemble risk (mean) and uncertainty (sample std)
  fit_temperature          1-D NLL fit of T for p = sigmoid(z / T) (fit on val only)
  loo_location_temperature T fitted on all OTHER locations, applied to each one
                           (honest calibration estimates when val is also the
                           evaluation set)
  ece_equal_count          ECE with equal-count bins (+ reliability-diagram bins)
  sparsification           error curve when removing the most-uncertain nodes
                           first vs the oracle order (by true error); AUSE
  uncertainty_auroc        AUROC of uncertainty for detecting wrong predictions
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def ensemble_mean_std(probs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = np.stack([np.asarray(p, dtype=np.float64) for p in probs])
    return a.mean(0), a.std(0, ddof=1) if a.shape[0] > 1 else np.zeros(a.shape[1])


def _nll(z, y, T):
    s = z / T
    return float(np.mean(np.logaddexp(0.0, s) - y * s))      # BCE with logits, stable


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    r = minimize_scalar(lambda lt: _nll(z, y, np.exp(lt)), bounds=(-4.0, 4.0), method="bounded",
                        options={"xatol": 1e-6})
    return float(np.exp(r.x))


def loo_location_temperature(logits, labels, loc):
    """Per location: T fitted on the other locations; returns ({loc: T}, calibrated probs)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    loc = np.asarray(loc)
    out, temps = np.empty_like(z), {}
    for l in np.unique(loc):
        m = loc == l
        T = fit_temperature(z[~m], y[~m])
        temps[int(l)] = T
        out[m] = 1.0 / (1.0 + np.exp(-z[m] / T))
    return temps, out


def ece_equal_count(probs, labels, n_bins: int = 15):
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, n_bins)
    conf = np.array([p[c].mean() for c in chunks])
    acc = np.array([y[c].mean() for c in chunks])
    cnt = np.array([len(c) for c in chunks])
    ece = float(np.sum(cnt / cnt.sum() * np.abs(acc - conf)))
    return ece, {"confidence": conf, "frequency": acc, "count": cnt}


def sparsification(err, unc, n_points: int = 100) -> dict:
    """Mean error of the remaining nodes after removing fraction f (most uncertain first)."""
    err = np.asarray(err, dtype=np.float64)
    n = err.size
    fr = np.linspace(0.0, 0.99, n_points)

    def curve(order):
        cs = np.cumsum(err[order][::-1])[::-1]              # suffix sums in removal order
        keep = n - np.floor(fr * n).astype(int)
        start = n - keep
        return cs[start] / keep

    c = curve(np.argsort(-np.asarray(unc, dtype=np.float64), kind="stable"))
    o = curve(np.argsort(-err, kind="stable"))
    return {"fractions": fr, "curve": c, "oracle": o, "ause": float(np.trapezoid(c - o, fr))}


def uncertainty_auroc(unc, wrong) -> float:
    from sklearn.metrics import roc_auc_score
    w = np.asarray(wrong, bool)
    if w.all() or not w.any():
        return float("nan")
    return float(roc_auc_score(w, unc))


def threshold_for_recall(scores, labels, target_recall: float) -> tuple[float, float]:
    """Highest threshold t (predict hazard if score >= t) whose recall >= target (fix plan 6.2).

    t is the ceil(target · P)-th largest positive score; returns (t, achieved recall).
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, bool)
    pos = np.sort(s[y])[::-1]
    k = int(np.ceil(target_recall * pos.size - 1e-12))
    k = min(max(k, 1), pos.size)
    t = float(pos[k - 1])
    return t, float((pos >= t).mean())
