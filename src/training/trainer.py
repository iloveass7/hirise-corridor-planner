"""
trainer.py
----------
Stage 3 — CNN Risk Estimator trainer utility.

One training epoch and one validation epoch. Used by train_cnn.py.

Changes from prior phase:
- Loss component accumulation is now generic (works for both focal_tv and
  bce_dice_tv loss types). The trainer no longer hardcodes 'bce/dice'.
- Validation now accumulates per-pixel probabilities and labels across the
  whole epoch to compute PR-AUC and AUROC. These ranking metrics cannot
  be averaged per-batch.
- Per-batch threshold metrics (recall/precision/F1/mIoU) are still averaged
  across batches as before.

Recipe v2 (D043) additions, all off by default (defaults reproduce the
previous behaviour exactly):
- on_logits: loss on raw logits (train: model.forward_train, val:
  model.forward_logits); metrics / ranking buffers still see sigmoid(logits).
- aux_weight: auxiliary soft-risk BCE head term in training.
- per_location (validation): PR-AUC / AUROC per DEM location from the same
  subsampled pixel buffers as the pooled metrics, plus their unweighted mean.
"""

import logging

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.training.losses import (aux_risk_loss, compute_metrics,
                                 compute_pr_auc, compute_auroc)

log = logging.getLogger(__name__)


def per_location_ranking(
    probs: np.ndarray,
    labels: np.ndarray,
    loc: np.ndarray,
) -> tuple[dict[str, float], dict[str, float], float]:
    """PR-AUC and AUROC per location, and the unweighted mean PR-AUC.

    probs, labels, loc are aligned 1-D arrays (loc holds the location alias of
    each pixel). Returns (pr_auc_by_loc, auroc_by_loc, pr_auc_loc_mean).

    A location whose labels are all one class gets NaN (compute_pr_auc /
    compute_auroc convention). The mean is a plain average over the locations
    with a finite PR-AUC, so every location counts once regardless of how many
    pixels it contributed; NaN if no location has a finite PR-AUC.
    """
    loc = np.asarray(loc)
    pr: dict[str, float] = {}
    au: dict[str, float] = {}
    for name in np.unique(loc):
        m = loc == name
        pr[str(name)] = compute_pr_auc(probs[m], labels[m])
        au[str(name)] = compute_auroc(probs[m], labels[m])
    finite = [v for v in pr.values() if np.isfinite(v)]
    mean = float(np.mean(finite)) if finite else float("nan")
    return pr, au, mean


def _forward_loss(model, images, targets, validity, batch, loss_fn, on_logits, aux_weight):
    """Forward + loss for one training batch. Returns (loss tensor, components)."""
    if not on_logits:
        pred = model(images)
        return loss_fn(pred, targets, validity)

    hazard_logits, risk_logits = model.forward_train(images)
    loss, comps = loss_fn(hazard_logits, targets, validity)
    if aux_weight > 0:
        if risk_logits is None:
            raise ValueError("aux_weight > 0 but the model has no aux head (build_risk_model(aux_risk=True))")
        if "risk_soft" not in batch:
            raise ValueError("aux_weight > 0 but the batch has no 'risk_soft' (dataset keep_soft_risk=True)")
        risk_soft = batch["risk_soft"].to(images.device, non_blocking=True)
        aux = aux_weight * aux_risk_loss(risk_logits, risk_soft, validity)
        loss = loss + aux
        comps = {**comps, "aux": aux.item()}
    return loss, comps


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
    scaler: "torch.cuda.amp.GradScaler | None" = None,
    on_logits: bool = False,
    aux_weight: float = 0.0,
    grad_accum: int = 1,
) -> dict[str, float]:
    """Run one training epoch.

    Accumulates whatever components the loss function returns. For focal_tv
    that's {'focal', 'tv', 'total'}; for bce_dice_tv that's {'bce', 'dice',
    'tv', 'total'}. Caller inspects the keys.

    on_logits : call model.forward_train(images) and pass the hazard logits to
        loss_fn (which must be built with on_logits=True). Otherwise the model
        is called as before and loss_fn gets probabilities.
    aux_weight : if > 0, add aux_weight * aux_risk_loss(risk_logits,
        batch["risk_soft"], valid) to the optimised loss (needs on_logits and
        a model built with the aux head). The weighted value is reported as
        component 'aux'; loss_fn's own components, including 'total', do NOT
        include it, so train and val 'loss' stay comparable.
    grad_accum : optimiser step every grad_accum micro-batches (default 1 =
        one step per batch, the previous behaviour). Each micro-batch loss is
        divided by grad_accum before backward; unscale_ + clip_grad_norm_ +
        step run once per optimiser step. Micro-batches left over at the end
        of the epoch (n_batches % grad_accum) are discarded (zero_grad) and
        their count is logged. Reported components are the mean over every
        micro-batch forwarded, leftovers included (undivided losses).
    """
    if aux_weight > 0 and not on_logits:
        raise ValueError("aux_weight > 0 needs on_logits=True (the aux head comes from forward_train)")
    if int(grad_accum) != grad_accum or grad_accum < 1:
        raise ValueError(f"grad_accum must be an integer >= 1, got {grad_accum}")
    grad_accum = int(grad_accum)
    model.train()
    accum: dict[str, float] = {}
    n_batches = 0
    pending = 0                       # micro-batches backpropagated since the last optimiser step

    for batch in loader:
        images   = batch["image"].to(device, non_blocking=True)
        targets  = batch["risk"].to(device, non_blocking=True)
        validity = batch["valid"].to(device, non_blocking=True)

        if pending == 0:
            optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast('cuda'):
                loss, comps = _forward_loss(model, images, targets, validity, batch,
                                            loss_fn, on_logits, aux_weight)
            scaler.scale(loss / grad_accum if grad_accum > 1 else loss).backward()
        else:
            loss, comps = _forward_loss(model, images, targets, validity, batch,
                                        loss_fn, on_logits, aux_weight)
            (loss / grad_accum if grad_accum > 1 else loss).backward()
        pending += 1

        if pending == grad_accum:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            pending = 0

        # Generic component accumulation: works for any loss
        for k, v in comps.items():
            accum[k] = accum.get(k, 0.0) + v
        n_batches += 1

    if pending:
        optimizer.zero_grad(set_to_none=True)
        log.warning("train_one_epoch: discarded %d leftover micro-batch(es) at epoch end "
                    "(%d batches, grad_accum %d): no optimiser step on them", pending, n_batches, grad_accum)

    n_batches = max(n_batches, 1)
    result = {k: v / n_batches for k, v in accum.items()}
    # Normalise 'total' to 'loss' for downstream compatibility
    if "total" in result and "loss" not in result:
        result["loss"] = result["total"]
    return result


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
    hazard_threshold: float = 0.7,
    compute_ranking_metrics: bool = True,
    on_logits: bool = False,
    per_location: bool = False,
) -> dict[str, float]:
    """Run one validation epoch.

    Returns a flat dict containing:
      - Loss components (whatever loss_fn returns).
      - Threshold metrics: hazard_recall, hazard_precision, hazard_f1,
        safe_recall, mIoU  (averaged across batches).
      - Ranking metrics: pr_auc, auroc  (computed once over all val pixels).
      - With per_location (and ranking metrics on): pr_auc_per_location and
        auroc_per_location ({alias: float}, NaN where a location has a single
        class in the kept pixels) and pr_auc_loc_mean, the unweighted mean of
        the finite per-location PR-AUCs (see per_location_ranking), and
        n_loc_finite (int), how many locations that mean averages over (the
        rest were NaN and are dropped from it silently otherwise).

    on_logits : loss_fn gets model.forward_logits(images) (one forward pass per
        batch); metrics and ranking buffers get sigmoid of it.
    per_location : tag every kept pixel with its tile's batch["alias"] before
        the subsample and index the tags with the same idx, so the pooled
        metrics and the RNG sequence are identical to per_location=False.

    Notes
    -----
    PR-AUC and AUROC require all (prob, label) pairs from the entire epoch.
    We subsample to cap memory: at 19k tiles × 512² ≈ 5G pixels, we'd OOM
    if we kept everything. We keep 1 in N pixels per batch (random) so the
    final accumulator stays bounded around ~5M pixels.
    """
    model.eval()
    loss_accum: dict[str, float] = {}
    metric_accum = {
        "hazard_recall": 0.0,
        "hazard_precision": 0.0,
        "hazard_f1": 0.0,
        "safe_recall": 0.0,
        "mIoU": 0.0,
    }
    n_batches = 0

    # For ranking metrics, accumulate subsampled (prob, label) pairs.
    # Cap memory by random subsampling to ~5M total pixels.
    SUBSAMPLE_PER_BATCH = 20_000
    probs_buf: list[np.ndarray] = []
    labels_buf: list[np.ndarray] = []
    loc_buf: list[np.ndarray] = []              # int codes into loc_names, aligned with probs_buf
    loc_names: dict[str, int] = {}

    rng = np.random.default_rng(0)

    for batch in loader:
        images   = batch["image"].to(device, non_blocking=True)
        targets  = batch["risk"].to(device, non_blocking=True)
        validity = batch["valid"].to(device, non_blocking=True)

        if on_logits:
            pred = model.forward_logits(images)
            loss, comps = loss_fn(pred, targets, validity)
            pred = torch.sigmoid(pred)
        else:
            pred = model(images)
            loss, comps = loss_fn(pred, targets, validity)
        metrics = compute_metrics(pred, targets, validity,
                                  hazard_threshold=hazard_threshold)

        for k, v in comps.items():
            loss_accum[k] = loss_accum.get(k, 0.0) + v
        for k, v in metrics.items():
            metric_accum[k] = metric_accum.get(k, 0.0) + v

        if compute_ranking_metrics:
            p   = pred.squeeze(1) if pred.ndim == 4 else pred
            t   = targets.squeeze(1) if targets.ndim == 4 else targets
            v_m = validity.squeeze(1).bool() if validity.ndim == 4 else validity.bool()

            p_np = p.detach().float().cpu().numpy().ravel()
            l_np = (t.detach().float().cpu().numpy().ravel() > hazard_threshold).astype(np.uint8)
            v_np = v_m.detach().cpu().numpy().ravel()
            mask = v_np
            p_np = p_np[mask]
            l_np = l_np[mask]

            if per_location:
                aliases = batch["alias"]
                aliases = [aliases] if isinstance(aliases, str) else list(aliases)
                codes = np.array([loc_names.setdefault(a, len(loc_names)) for a in aliases])
                c_np = np.repeat(codes, v_np.size // len(aliases))[mask]   # tile-major, like ravel()

            if len(p_np) > SUBSAMPLE_PER_BATCH:
                idx = rng.choice(len(p_np), SUBSAMPLE_PER_BATCH, replace=False)
                p_np = p_np[idx]
                l_np = l_np[idx]
                if per_location:
                    c_np = c_np[idx]

            probs_buf.append(p_np)
            labels_buf.append(l_np)
            if per_location:
                loc_buf.append(c_np)

        n_batches += 1

    n_batches = max(n_batches, 1)
    result = {k: v / n_batches for k, v in loss_accum.items()}
    result.update({k: v / n_batches for k, v in metric_accum.items()})
    if "total" in result and "loss" not in result:
        result["loss"] = result["total"]

    if compute_ranking_metrics and probs_buf:
        all_probs  = np.concatenate(probs_buf)
        all_labels = np.concatenate(labels_buf)
        result["pr_auc"] = compute_pr_auc(all_probs, all_labels)
        result["auroc"]  = compute_auroc(all_probs, all_labels)
        if per_location:
            names = np.array(sorted(loc_names, key=loc_names.get), dtype=object)
            pr, au, mean = per_location_ranking(all_probs, all_labels, names[np.concatenate(loc_buf)])
            result["pr_auc_per_location"] = pr
            result["auroc_per_location"]  = au
            result["pr_auc_loc_mean"]     = mean
            result["n_loc_finite"]        = int(sum(np.isfinite(v) for v in pr.values()))
    else:
        result["pr_auc"] = float("nan")
        result["auroc"]  = float("nan")
        if per_location:
            result["pr_auc_per_location"] = {}
            result["auroc_per_location"]  = {}
            result["pr_auc_loc_mean"]     = float("nan")
            result["n_loc_finite"]        = 0

    return result