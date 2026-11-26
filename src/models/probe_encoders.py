"""
probe_encoders.py
-----------------
Frozen encoders for the linear hazard probe (E038, scripts/frozen_probe.py).

Every encoder is returned frozen (no parameter requires grad) and in eval mode, with
forward(x (B, 1, 512, 512) in [0, 1]) -> (B, C, h, w) and an attribute out_channels.

  "mbv3_imagenet"     : MobileNetV3-Large IMAGENET1K_V2 + adapt_first_conv(1); concat of
                        features[3] (24 ch, s4 = 128²) and features[16] (960 ch, s32)
                        upsampled bilinearly to s4 → C = 984.
  "mbv3_mae:<path>"   : the same backbone with the `features` weights of a MAE v2 export
                        (src/models/mae_dense.py export_encoder_checkpoint), loaded strictly.

PROBE_ENCODERS maps the name before ':' to a builder taking the part after it ("" if none);
the MOMO plan adds "vitb16_imagenet" and "vitb16_momo:<path>".

recalibrate_bn re-estimates the BatchNorm running statistics on the probe's train tiles before
the probe is fitted (the ImageNet stats come from RGB photos, MAE v2's from HiRISE mixed with
the fill regions), so the probe measures features rather than BN-statistics fit.
"""

from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from src.models.encoder import adapt_first_conv

MBV3_S4_INDEX = 3       # features[3]: last stride-4 block (24 ch)
MBV3_S4_CHANNELS = 24
MBV3_S32_CHANNELS = 960


def _freeze(module: nn.Module) -> nn.Module:
    module.requires_grad_(False)
    return module.eval()


def _mbv3_features(imagenet: bool) -> nn.Sequential:
    backbone = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if imagenet else None)
    adapt_first_conv(backbone, in_channels=1)
    return backbone.features


class MobileNetProbeEncoder(nn.Module):
    """features[3] (s4) ⊕ bilinear-upsampled features[16] (s32) → (B, 984, H/4, W/4)."""

    out_channels: int = MBV3_S4_CHANNELS + MBV3_S32_CHANNELS

    def __init__(self, features: nn.Sequential):
        super().__init__()
        self.features = features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s4 = self.features[:MBV3_S4_INDEX + 1](x)
        s32 = self.features[MBV3_S4_INDEX + 1:](s4)
        up = F.interpolate(s32, size=s4.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([s4, up], dim=1)


def _build_mbv3_imagenet(arg: str) -> nn.Module:
    if arg:
        raise ValueError(f"mbv3_imagenet takes no argument, got {arg!r}")
    return _freeze(MobileNetProbeEncoder(_mbv3_features(imagenet=True)))


def _build_mbv3_mae(arg: str) -> nn.Module:
    if not arg:
        raise ValueError("mbv3_mae needs a checkpoint: 'mbv3_mae:<path to the MAE v2 export>'")
    path = Path(arg)
    if not path.is_file():
        raise FileNotFoundError(f"MAE checkpoint not found: {path}")
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    prefix = "backbone.features."
    state = {k[len(prefix):]: v for k, v in ck["encoder_state_dict"].items() if k.startswith(prefix)}
    features = _mbv3_features(imagenet=False)
    features.load_state_dict(state, strict=True)      # every one of the 308 entries, nothing else
    return _freeze(MobileNetProbeEncoder(features))


PROBE_ENCODERS: dict[str, Callable[[str], nn.Module]] = {
    "mbv3_imagenet": _build_mbv3_imagenet,
    "mbv3_mae": _build_mbv3_mae,
}


def build_probe_encoder(name: str) -> nn.Module:
    """Frozen eval-mode encoder for `name` ("key" or "key:<arg>"); see PROBE_ENCODERS."""
    key, _, arg = name.partition(":")
    if key not in PROBE_ENCODERS:
        raise ValueError(f"unknown probe encoder {key!r}; known: {sorted(PROBE_ENCODERS)}")
    return PROBE_ENCODERS[key](arg)


@torch.no_grad()
def recalibrate_bn(encoder: nn.Module, loader: Iterable, device: torch.device | str | None = None) -> int:
    """Re-estimate every BatchNorm's running stats on `loader`; weights are not touched.

    Reset the running stats, set momentum=None (cumulative average over the batches), run one
    no-grad train-mode pass, then restore the momenta and put the encoder back in eval mode.
    Batches may be tensors or dicts with "image". Returns the number of batches seen
    (0 for an encoder without BatchNorm, e.g. a LayerNorm ViT, which skips this step).
    """
    bns = [m for m in encoder.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    momenta = [b.momentum for b in bns]
    for b in bns:
        b.reset_running_stats()
        b.momentum = None
    n = 0
    encoder.train()
    try:
        for batch in loader:
            x = batch["image"] if isinstance(batch, dict) else batch
            encoder(x.to(device) if device is not None else x)
            n += 1
    finally:
        for b, m in zip(bns, momenta):
            b.momentum = m
        encoder.eval()
    if n == 0:
        raise ValueError("recalibrate_bn got an empty loader: the running stats would stay reset")
    return n
