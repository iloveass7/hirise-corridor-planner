"""
losses.py
---------
Stage 3 compound loss functions.

Two loss variants supported (selected via cfg['loss']['type']):

  type: "bce_dice_tv"  (legacy — RiskLoss)
    L = L_BCE_weighted + 0.5·L_Dice + 0.1·L_TV

  type: "focal_tv"     (current — RiskLossFocal)
    L = L_Focal(α, γ) + tv_coeff · L_TV
    Replaces inert Dice term diagnosed in prior phase.
    α handles class imbalance, γ focuses on hard examples.
    Reference: Lin et al., "Focal Loss for Dense Object Detection" (ICCV 2017).

Validity mask excludes NoData pixels from all loss terms.

Also exports evaluation metrics used during validation:
  hazard_recall, hazard_precision, hazard_f1, safe_recall, mIoU  — threshold-based
  compute_pr_auc, compute_auroc                                  — ranking-based
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

HAZARD_THRESHOLD: float = 0.7    # target > this → hazardous pixel
HAZARD_WEIGHT:    float = 5.0    # legacy BCE weight (used only by RiskLoss)
DICE_COEFF:       float = 0.5    # legacy Dice coefficient (RiskLoss)
TV_COEFF:         float = 0.01   # smoothness prior (both losses)
FOCAL_ALPHA:      float = 0.75   # focal: weight on positives (1-α on negatives)
FOCAL_GAMMA:      float = 2.0    # focal: hard-example focusing


# ---------------------------------------------------------------------------
# Individual loss components
# ---------------------------------------------------------------------------

def weighted_bce_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor | None,
    hazard_threshold: float = HAZARD_THRESHOLD,
    hazard_weight: float = HAZARD_WEIGHT,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Weighted binary cross-entropy loss (legacy path)."""
    pred   = pred.squeeze(1) if pred.ndim == 4 else pred
    target = target.squeeze(1) if target.ndim == 4 else target
    pred   = pred.clamp(eps, 1.0 - eps)

    with torch.amp.autocast('cuda', enabled=False):
        bce = F.binary_cross_entropy(pred.float(), target.float(), reduction="none")

    weights = torch.where(target > hazard_threshold,
                          torch.full_like(target, hazard_weight),
                          torch.ones_like(target))
    loss = bce * weights

    if validity is not None:
        validity = validity.squeeze(1).float()
        valid_sum = validity.sum().clamp(min=1.0)
        loss = (loss * validity).sum() / valid_sum
    else:
        loss = loss.mean()
    return loss


def focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor | None,
    hazard_threshold: float = HAZARD_THRESHOLD,
    alpha: float = FOCAL_ALPHA,
    gamma: float = FOCAL_GAMMA,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Focal loss on binarised hazard target.

      L = -α · (1 - p_t)^γ · log(p_t)
    where p_t = p if y=1 else 1-p, and α weights the positive class.

    Notes
    -----
    - Target is binarised at `hazard_threshold` (matches Dice convention).
      This is intentional: the model predicts P(hazard), so the supervision
      should be a hazard indicator, not a soft risk score.
    - Validity mask excludes NoData pixels from both numerator and denominator.
    - Autocast disabled locally for numerical stability of log/pow.
    """
    pred   = pred.squeeze(1) if pred.ndim == 4 else pred
    target = target.squeeze(1) if target.ndim == 4 else target

    target_bin = (target > hazard_threshold).float()

    with torch.amp.autocast('cuda', enabled=False):
        p = pred.float().clamp(eps, 1.0 - eps)
        # p_t = p where y=1, else 1-p
        p_t = p * target_bin + (1.0 - p) * (1.0 - target_bin)
        # α_t = α where y=1, else 1-α
        alpha_t = alpha * target_bin + (1.0 - alpha) * (1.0 - target_bin)
        loss = -alpha_t * (1.0 - p_t).pow(gamma) * p_t.log()

    if validity is not None:
        validity = validity.squeeze(1).float()
        valid_sum = validity.sum().clamp(min=1.0)
        loss = (loss * validity).sum() / valid_sum
    else:
        loss = loss.mean()
    return loss


def focal_loss_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor | None,
    hazard_threshold: float = HAZARD_THRESHOLD,
    alpha: float = FOCAL_ALPHA,
    gamma: float = FOCAL_GAMMA,
) -> torch.Tensor:
    """Focal loss on raw logits (same maths and masking as `focal_loss`).

    Notes
    -----
    - `focal_loss` clamps p to [eps, 1-eps]; a saturated wrong pixel (p == 1.0
      after fp16 rounding) then has exactly zero gradient. Here the loss is
      computed from the logits (BCE-with-logits inside torchvision's
      sigmoid_focal_loss), so saturated pixels keep a gradient.
    - torchvision's alpha weights the positive class (alpha*y + (1-alpha)*(1-y)),
      the same convention as `focal_loss`.
    - Computed in fp32 with autocast disabled.
    """
    logits = logits.squeeze(1) if logits.ndim == 4 else logits
    target = target.squeeze(1) if target.ndim == 4 else target

    target_bin = (target > hazard_threshold).float()

    with torch.amp.autocast('cuda', enabled=False):
        loss = sigmoid_focal_loss(logits.float(), target_bin, alpha, gamma, reduction="none")

    if validity is not None:
        validity = validity.squeeze(1).float()
        valid_sum = validity.sum().clamp(min=1.0)
        loss = (loss * validity).sum() / valid_sum
    else:
        loss = loss.mean()
    return loss


def aux_risk_loss(
    risk_logits: torch.Tensor,
    risk_soft: torch.Tensor,
    validity: torch.Tensor | None,
) -> torch.Tensor:
    """Auxiliary BCE-with-logits against the continuous (soft) v3 risk.

    Mean over pixels that are valid AND have a finite soft-risk target. NaN
    targets are replaced before the BCE so they cannot reach the loss or the
    backward pass (a masked NaN would still give NaN gradients). Returns a zero
    that is still connected to the graph when no pixel qualifies.
    """
    risk_logits = risk_logits.squeeze(1) if risk_logits.ndim == 4 else risk_logits
    risk_soft   = risk_soft.squeeze(1) if risk_soft.ndim == 4 else risk_soft

    finite = torch.isfinite(risk_soft)
    mask = finite
    if validity is not None:
        mask = mask & (validity.squeeze(1) > 0.5)
    mask = mask.float()

    with torch.amp.autocast('cuda', enabled=False):
        target = torch.where(finite, risk_soft, torch.zeros_like(risk_soft)).float()
        bce = F.binary_cross_entropy_with_logits(risk_logits.float(), target, reduction="none")

    # masked mean; an empty mask gives 0 / 1 = 0 with the graph intact
    return (bce * mask).sum() / mask.sum().clamp(min=1.0)


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor | None,
    hazard_threshold: float = HAZARD_THRESHOLD,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Soft Dice loss on hazardous region (legacy path)."""
    pred   = pred.squeeze(1) if pred.ndim == 4 else pred
    target = target.squeeze(1) if target.ndim == 4 else target

    target_haz = (target > hazard_threshold).float()
    if validity is not None:
        validity = validity.squeeze(1).float()
        pred = pred * validity
        target_haz = target_haz * validity

    pred_flat = pred.flatten(1)
    targ_flat = target_haz.flatten(1)
    intersection = (pred_flat * targ_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + targ_flat.sum(dim=1)
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return (1.0 - dice).mean()


def total_variation_loss(pred: torch.Tensor) -> torch.Tensor:
    """Total variation regularisation for spatial smoothness."""
    if pred.ndim == 3:
        pred = pred.unsqueeze(1)
    diff_h = (pred[:, :, 1:, :] - pred[:, :, :-1, :]).abs()
    diff_w = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs()
    return diff_h.mean() + diff_w.mean()


# ---------------------------------------------------------------------------
# Compound losses
# ---------------------------------------------------------------------------

class RiskLoss(nn.Module):
    """Legacy compound loss: L_BCE_weighted + DICE_COEFF·L_Dice + TV_COEFF·L_TV.

    Kept for backward compatibility with prior runs. New runs should use
    RiskLossFocal.
    """

    def __init__(
        self,
        hazard_threshold: float = HAZARD_THRESHOLD,
        hazard_weight:    float = HAZARD_WEIGHT,
        dice_coeff:       float = DICE_COEFF,
        tv_coeff:         float = 0.1,    # legacy default
    ):
        super().__init__()
        self.hazard_threshold = hazard_threshold
        self.hazard_weight    = hazard_weight
        self.dice_coeff       = dice_coeff
        self.tv_coeff         = tv_coeff

    def forward(self, pred, target, validity=None):
        l_bce  = weighted_bce_loss(pred, target, validity,
                                   self.hazard_threshold, self.hazard_weight)
        l_dice = dice_loss(pred, target, validity, self.hazard_threshold)
        l_tv   = total_variation_loss(pred)
        total  = l_bce + self.dice_coeff * l_dice + self.tv_coeff * l_tv
        return total, {
            "bce":   l_bce.item(),
            "dice":  l_dice.item(),
            "tv":    l_tv.item(),
            "total": total.item(),
        }


class RiskLossFocal(nn.Module):
    """Focal + TV compound loss for hazard-imbalanced data.

      L = L_Focal(α, γ) + tv_coeff · L_TV

    Diagnosed prior issues addressed:
    - Inert Dice term removed (was contributing near-zero gradient).
    - Class-imbalance now handled by α (more principled than ad-hoc BCE weight).
    - Hard-example focusing via γ — addresses easy-negative dominance under
      hazard prevalences in the 10–25% range.

    Returns
    -------
    total_loss : scalar tensor
    components : dict with 'focal', 'tv', 'total' (for logging)
    """

    def __init__(
        self,
        hazard_threshold: float = HAZARD_THRESHOLD,
        focal_alpha:      float = FOCAL_ALPHA,
        focal_gamma:      float = FOCAL_GAMMA,
        tv_coeff:         float = TV_COEFF,
        on_logits:        bool  = False,
    ):
        super().__init__()
        self.hazard_threshold = hazard_threshold
        self.focal_alpha      = focal_alpha
        self.focal_gamma      = focal_gamma
        self.tv_coeff         = tv_coeff
        self.on_logits        = on_logits

    def forward(self, pred, target, validity=None):
        """`pred` is P(hazard), or raw logits when on_logits=True."""
        if self.on_logits:
            l_focal = focal_loss_logits(pred, target, validity,
                                        self.hazard_threshold,
                                        self.focal_alpha, self.focal_gamma)
            l_tv    = total_variation_loss(torch.sigmoid(pred))
        else:
            l_focal = focal_loss(pred, target, validity,
                                 self.hazard_threshold,
                                 self.focal_alpha, self.focal_gamma)
            l_tv    = total_variation_loss(pred)
        total   = l_focal + self.tv_coeff * l_tv
        return total, {
            "focal": l_focal.item(),
            "tv":    l_tv.item(),
            "total": total.item(),
        }


def build_loss(cfg: dict, on_logits: bool = False) -> nn.Module:
    """Factory: instantiate the loss specified by cfg['loss']['type'].

    Defaults to "focal_tv" if type is missing. Falls back to "bce_dice_tv"
    only when explicitly requested (for re-running legacy ablations).
    on_logits (recipe v2, D043; default off) builds the focal_tv loss on raw
    logits with the same config values; bce_dice_tv has no logits path.
    """
    loss_cfg = cfg.get("loss", {})
    kind = loss_cfg.get("type", "focal_tv").lower()

    if kind in ("focal_tv", "focal"):
        return RiskLossFocal(
            hazard_threshold = float(loss_cfg.get("hazard_threshold", HAZARD_THRESHOLD)),
            focal_alpha      = float(loss_cfg.get("focal_alpha",      FOCAL_ALPHA)),
            focal_gamma      = float(loss_cfg.get("focal_gamma",      FOCAL_GAMMA)),
            tv_coeff         = float(loss_cfg.get("tv_coeff",         TV_COEFF)),
            on_logits        = on_logits,
        )
    elif on_logits:
        raise ValueError(f"loss type {kind!r} has no logits path; on_logits needs 'focal_tv'")
    elif kind in ("bce_dice_tv", "legacy"):
        return RiskLoss(
            hazard_threshold = float(loss_cfg.get("hazard_threshold", HAZARD_THRESHOLD)),
            hazard_weight    = float(loss_cfg.get("hazard_weight",    HAZARD_WEIGHT)),
            dice_coeff       = float(loss_cfg.get("dice_coeff",       DICE_COEFF)),
            tv_coeff         = float(loss_cfg.get("tv_coeff",         0.1)),
        )
    else:
        raise ValueError(f"Unknown loss type: {kind!r}. Use 'focal_tv' or 'bce_dice_tv'.")


# ---------------------------------------------------------------------------
# Evaluation metrics — threshold-based (per-batch averageable)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    validity: torch.Tensor | None = None,
    hazard_threshold: float = HAZARD_THRESHOLD,
    pred_threshold:   float = 0.5,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Per-batch recall/precision/F1/mIoU. Threshold-dependent."""
    pred   = pred.squeeze(1) if pred.ndim == 4 else pred
    target = target.squeeze(1) if target.ndim == 4 else target

    if validity is not None:
        validity = validity.squeeze(1).bool()
    else:
        validity = torch.ones_like(target, dtype=torch.bool)

    pred_bin   = (pred   > pred_threshold).bool()
    target_haz = (target > hazard_threshold).bool()
    pred_bin   = pred_bin[validity]
    target_haz = target_haz[validity]

    tp = (pred_bin & target_haz).sum().float()
    fp = (pred_bin & ~target_haz).sum().float()
    fn = (~pred_bin & target_haz).sum().float()
    tn = (~pred_bin & ~target_haz).sum().float()

    hazard_recall    = tp / (tp + fn + eps)
    hazard_precision = tp / (tp + fp + eps)
    hazard_f1        = 2 * tp / (2 * tp + fp + fn + eps)
    safe_recall      = tn / (tn + fp + eps)
    iou_haz  = tp / (tp + fp + fn + eps)
    iou_safe = tn / (tn + fn + fp + eps)
    miou     = (iou_haz + iou_safe) / 2.0

    return {
        "hazard_recall":    hazard_recall.item(),
        "hazard_precision": hazard_precision.item(),
        "hazard_f1":        hazard_f1.item(),
        "safe_recall":      safe_recall.item(),
        "mIoU":             miou.item(),
    }


# ---------------------------------------------------------------------------
# Evaluation metrics — ranking-based (need full epoch accumulation)
# ---------------------------------------------------------------------------

def compute_pr_auc(probs: np.ndarray, labels: np.ndarray) -> float:
    """Precision-recall AUC. The right metric for imbalanced hazard data.

    Parameters
    ----------
    probs  : 1D array of P(hazard) in [0,1]
    labels : 1D array of {0,1} ground-truth hazard

    Returns
    -------
    float in [0,1]. Returns NaN if all labels are identical.
    """
    from sklearn.metrics import average_precision_score
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(average_precision_score(labels, probs))


def compute_auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC. Reported alongside PR-AUC for comparability with prior runs."""
    from sklearn.metrics import roc_auc_score
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(roc_auc_score(labels, probs))