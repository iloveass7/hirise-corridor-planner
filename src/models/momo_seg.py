"""
momo_seg.py
-----------
MOMO (kerner-lab, CVPR 2026) ViT-B/16 + UNetFormer as a second hazard segmenter (D045).

    MomoSegmenter(weights).forward(x: (B,1,H,W) in [0,1]) -> (B,1,H,W) probabilities

Same contract as the CNN (src/models/risk_model.py): single-channel [0,1] in, probabilities out.
The MOMO-specific input handling (per-image min-max, 3 identical channels, ImageNet mean/std) is
done inside forward, so callers feed the same tensors they feed the CNN.

timm / einops / third_party.momo are imported lazily inside MomoSegmenter.__init__, so importing
this module (and src.models.load_segmenter) works in the `research` env, which has no timm.
Weights come from the tensors-only file written by scripts/convert_momo_ckpt.py and are loaded with
weights_only=True; nothing is downloaded (no timm pretrained=True path).
"""
from __future__ import annotations

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)      # same constants as third_party/momo/transforms_ref.py

_RANGE_FLOOR = 1e-6
# Encoder tensors the segmenter does not use: MAE pre-training decoder + mask token.
_UNUSED_PREFIXES = ("decoder_", "mask_token")
_HEAD_KEYS = {"head.weight", "head.bias"}


def momo_preprocess(x: torch.Tensor) -> torch.Tensor:
    """(B,1,H,W) -> (B,3,H,W): per-image min-max, 3 identical channels, ImageNet mean/std.

    Differs from the upstream eval path only in that upstream truncates the min-max image to uint8
    (max |diff| <= 1/255/0.224 in normalised units); here it stays float so gradients flow.
    A constant image gives an all-zero min-max image (range floored at 1e-6) instead of upstream's NaN.
    """
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"momo_preprocess expects (B,1,H,W), got {tuple(x.shape)}")
    lo = x.amin(dim=(1, 2, 3), keepdim=True)
    hi = x.amax(dim=(1, 2, 3), keepdim=True)
    x = (x - lo) / (hi - lo).clamp_min(_RANGE_FLOOR)
    x = x.expand(-1, 3, -1, -1)
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def _load_encoder_weights(encoder: nn.Module, weights: str) -> dict:
    """Mirror of upstream create_finetune_model_vit: drop mismatched head, interpolate pos_embed,
    load_state_dict(strict=False). Raises if anything other than the expected keys is off."""
    from third_party.momo.pos_embed import interpolate_pos_embed

    blob = torch.load(str(weights), map_location="cpu", weights_only=True)
    ck = dict(blob["model"] if "model" in blob else blob)
    own = encoder.state_dict()
    for k in list(ck):
        if k.startswith("head.") and (k not in own or ck[k].shape != own[k].shape):
            del ck[k]
    interpolate_pos_embed(encoder, ck)
    msg = encoder.load_state_dict(ck, strict=False)
    report = {"missing": list(msg.missing_keys), "unexpected": list(msg.unexpected_keys)}
    bad_missing = [k for k in report["missing"] if k not in _HEAD_KEYS]
    bad_unexpected = [k for k in report["unexpected"] if not k.startswith(_UNUSED_PREFIXES)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"MOMO weights do not fit the encoder: missing={bad_missing[:5]} "
                           f"unexpected={bad_unexpected[:5]}")
    return report


class MomoSegmenter(nn.Module):
    """ViT-B/16 encoder (MOMO MAE weights) + UNetFormer decoder, 1 hazard logit per pixel."""

    def __init__(self, weights: str | None, img_size: int = 512, dropout: float = 0.1):
        super().__init__()
        from third_party.momo.models_vit import vit_customized
        from third_party.momo.unetformer import Segmentation_ViT_UNetFormer

        self.img_size = img_size
        self.encoder = vit_customized(img_size=img_size, patch_size=16, in_chans=3, num_classes=0,
                                      embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
                                      global_pool=False, drop_path_rate=0.1)
        self.load_report: dict = {"missing": [], "unexpected": []}
        if weights is not None:
            self.load_report = _load_encoder_weights(self.encoder, weights)
        self.encoder.head = nn.Identity()
        # window 8 divides the 32x32 token grid (512 px / 16); window 4 divides the 128^2 stage
        self.seg = Segmentation_ViT_UNetFormer(self.encoder, 768, num_classes=1, decoder_channels=64,
                                               window_size=8, dropout=dropout)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.seg(momo_preprocess(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))

    def forward_train(self, x: torch.Tensor):
        return self.forward_logits(x), None


def build_momo(run_meta: dict | None) -> MomoSegmenter:
    """Architecture only (weights=None); the state comes from the checkpoint's "model"."""
    run_meta = run_meta or {}
    return MomoSegmenter(None, img_size=int(run_meta.get("img_size", 512)),
                         dropout=float(run_meta.get("dropout", 0.1)))
