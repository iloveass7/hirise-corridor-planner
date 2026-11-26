"""
mae_dense.py
------------
Stage 0 v2 (D044): dense masked autoencoder that pretrains the MobileNetV3-Large
encoder of the stage-3 RiskEstimator on real HiRISE tiles.

Replaces the defective v1 (K035, docs/mae_audit.md: the backbone never got a
gradient, A1, and every masked patch was rebuilt from its own embedding, A2).
v1 files stay untouched as the record of the defect.

Design (docs/superpowers/plans/2026-10-31-mae-fix.md §3, pinned):
  Masking : 32×32-px patches (16×16 grid = the backbone's stride-32 grid), ratio 0.6
            → exactly 154 of 256 masked per image, uniform at random.
  Fill    : masked pixels = mean of that image's visible pixels (no hidden information).
  Encoder : mobilenet_v3_large(IMAGENET1K_V2) + adapt_first_conv(1), kept as self.features
            (same module and key names as RiskEstimator.features).
  Taps    : features[3] s4 (24 ch), [6] s8 (40), [12] s16 (112), [16] s32 (960).
  Tokens  : one learned (1, C, 1, 1) mask token per tap (N(0, 0.02)), written over the
            masked positions of that tap's map (mask upsampled by nearest).
  Decoder : 1×1 conv 960→256; 3 × [bilinear ×2, concat skip, (3×3 conv, BN, ReLU) ×2]
            → 128 / 64 / 32 ch at s4; 1×1 conv 32→16; PixelShuffle(4) → (B, 1, 512, 512).
  Loss    : MSE vs the per-patch-normalised target ((t − mean) / sqrt(var + 1e-6),
            population var, 32×32 patches), mean over masked patches only, fp32.

Disclosed limitation (§3): BatchNorm statistics and the squeeze-excite global pools
see the mean-filled regions (no sparse BN as in SparK). Not a leak: the fill depends
only on visible pixels (tests/test_mae_dense.py, hidden-pixel test).
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from src.models.encoder import adapt_first_conv
from src.utils.atomic_save import atomic_torch_save

# Last block of each stride stage of torchvision 0.20.1 mobilenet_v3_large.features
# (verified 2026-10-31 at 512²: 128², 64², 32², 16²).
TAP_INDICES: tuple = (3, 6, 12, 16)
TAP_CHANNELS: tuple = (24, 40, 112, 960)
NORM_EPS: float = 1e-6


# ---------------------------------------------------------------------------
# Patch masks
# ---------------------------------------------------------------------------

def make_patch_mask(batch: int, grid: int, ratio: float,
                    generator: torch.Generator | None = None, device="cpu") -> torch.Tensor:
    """(batch, grid, grid) bool mask, True = masked; exactly round(ratio * grid²) True per sample.

    Drawn on the CPU (so a CPU generator gives the same mask on any device), then moved.
    """
    n_patches = grid * grid
    n_masked = int(round(ratio * n_patches))
    if not 0 <= n_masked <= n_patches:
        raise ValueError(f"mask ratio {ratio} gives {n_masked} of {n_patches} patches")
    order = torch.rand(batch, n_patches, generator=generator).argsort(dim=1)
    mask = torch.zeros(batch, n_patches, dtype=torch.bool)
    mask.scatter_(1, order[:, :n_masked], True)
    return mask.view(batch, grid, grid).to(device)


def upsample_mask(mask: torch.Tensor, size: int) -> torch.Tensor:
    """(B, g, g) bool → (B, 1, size, size) bool, nearest neighbour (each cell → a size/g block)."""
    g = mask.shape[-1]
    if size % g:
        raise ValueError(f"size {size} is not a multiple of the mask grid {g}")
    f = size // g
    return mask.repeat_interleave(f, dim=1).repeat_interleave(f, dim=2).unsqueeze(1)


# ---------------------------------------------------------------------------
# Fill and loss
# ---------------------------------------------------------------------------

def masked_input(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x (B, 1, H, W) with the masked pixels set to the mean of that image's visible pixels.

    The fill is a function of the visible pixels only, so the hidden pixels cannot reach
    the encoder (Review Focus 1). torch.where (not a product) keeps a NaN/inf in a hidden
    pixel out of the sum.
    """
    if x.shape[-2] != x.shape[-1]:
        raise ValueError(f"square tiles expected, got {tuple(x.shape)}")
    up = upsample_mask(mask, x.shape[-1])
    vis = ~up
    n_vis = vis.flatten(1).sum(1).clamp(min=1).to(x.dtype)
    mean = torch.where(vis, x, torch.zeros_like(x)).flatten(1).sum(1) / n_vis       # (B,)
    return torch.where(up, mean.view(-1, 1, 1, 1), x)


def _patchify(t: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, C, H, W) → (B, (H/p)·(W/p), C·p·p), patches in row-major grid order (= mask.flatten(1))."""
    B, C, H, W = t.shape
    if H % patch or W % patch:
        raise ValueError(f"tile {H}x{W} is not a multiple of the patch {patch}")
    t = t.reshape(B, C, H // patch, patch, W // patch, patch)
    return t.permute(0, 2, 4, 1, 3, 5).reshape(B, (H // patch) * (W // patch), C * patch * patch)


def _unpatchify(p: torch.Tensor, patch: int, H: int, W: int) -> torch.Tensor:
    """Inverse of _patchify for C = 1: (B, N, p·p) → (B, 1, H, W)."""
    B = p.shape[0]
    p = p.reshape(B, H // patch, W // patch, 1, patch, patch)
    return p.permute(0, 3, 1, 4, 2, 5).reshape(B, 1, H, W)


def _patch_stats(target: torch.Tensor, patch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(patches, per-patch mean, per-patch sqrt(population var + NORM_EPS)) of the target, fp32."""
    tp = _patchify(target.float(), patch)
    mean = tp.mean(dim=-1, keepdim=True)
    var = tp.var(dim=-1, unbiased=False, keepdim=True)
    return tp, mean, torch.sqrt(var + NORM_EPS)


def patch_norm_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, patch: int) -> torch.Tensor:
    """§3 loss: MSE against the per-patch-normalised target, mean over MASKED patches only.

    target patch → (t − mean) / sqrt(var + 1e-6), population variance (MAE norm_pix_loss).
    Computed in fp32 with autocast off. Predicting 0 everywhere gives var/(var+1e-6) ≈ 1;
    a constant patch (black collar, var = 0) gives a finite loss (Review Focus 5).
    Masked patches are selected by indexing, so visible patches cannot change the value.
    """
    m = mask.flatten(1).to(pred.device)
    if not bool(m.any()):
        raise ValueError("no masked patch: the loss is undefined")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        tp, mean, std = _patch_stats(target, patch)
        per_patch = ((_patchify(pred.float(), patch) - (tp - mean) / std) ** 2).mean(dim=-1)   # (B, N)
        return per_patch[m].mean()


def unnormalise_with_target_stats(pred: torch.Tensor, target: torch.Tensor, patch: int) -> torch.Tensor:
    """pred · std + mean with the TARGET patch's own mean/std (panels only).

    Brightness and contrast then come from the truth, so a panel shows only the spatial
    structure of the prediction (audit A5): it is not evidence of a good reconstruction.
    """
    H, W = target.shape[-2:]
    with torch.no_grad():
        _, mean, std = _patch_stats(target, patch)
        return _unpatchify(_patchify(pred.float(), patch) * std + mean, patch, H, W)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class _UpBlock(nn.Module):
    """Bilinear ×2 (to the skip's size), concat skip, (3×3 conv, BN, ReLU) × 2."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class LightUNetDecoder(nn.Module):
    """§3 decoder: 1×1 conv 960→256; 3 up blocks → 128 / 64 / 32 ch at s4;
    1×1 conv 32→16; PixelShuffle(4) → (B, 1, 512, 512). Discarded after pretraining."""

    def __init__(self, tap_channels: tuple = TAP_CHANNELS):
        super().__init__()
        c4, c8, c16, c32 = tap_channels
        self.proj = nn.Conv2d(c32, 256, 1)
        self.up = nn.ModuleList([_UpBlock(256, c16, 128), _UpBlock(128, c8, 64), _UpBlock(64, c4, 32)])
        self.head = nn.Conv2d(32, 16, 1)
        self.shuffle = nn.PixelShuffle(4)

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        s4, s8, s16, s32 = taps
        y = self.proj(s32)
        y = self.up[0](y, s16)
        y = self.up[1](y, s8)
        y = self.up[2](y, s4)
        return self.shuffle(self.head(y))


class DenseMaskedAutoencoder(nn.Module):
    """Dense-CNN masked autoencoder (SparK / ConvNeXt V2 FCMAE style) on MobileNetV3-Large.

    forward(x, mask=None):
      1. mask (B, 16, 16) drawn with make_patch_mask if not given;
      2. masked_input: hidden pixels → visible-pixel mean (no hidden information enters);
      3. self.features runs on the filled image; forward hooks on features[i], i ∈ TAP_INDICES,
         record the four tap maps (the hooks return None, so the backbone's own stream is
         unchanged: the encoder computes what it computes in stage 3);
      4. at each tap, masked positions (mask upsampled by nearest) → that tap's mask token;
      5. LightUNetDecoder → pred (B, 1, 512, 512) in per-patch-normalised units;
      6. loss = patch_norm_mse(pred, x, mask, mask_patch) in fp32.

    `features` has the same module and key names as RiskEstimator.features (308 entries),
    so export_encoder_checkpoint writes what RiskEstimator.load_mae_encoder reads.
    """

    def __init__(self, mask_ratio: float = 0.6, mask_patch: int = 32, imagenet_init: bool = True):
        super().__init__()
        if mask_patch <= 0 or mask_patch % 32:
            raise ValueError(f"mask_patch must be a positive multiple of the backbone stride 32 "
                             f"(every tap cell must lie in exactly one patch), got {mask_patch}")
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
        self.mask_ratio = mask_ratio
        self.mask_patch = mask_patch

        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if imagenet_init else None
        backbone = mobilenet_v3_large(weights=weights)
        adapt_first_conv(backbone, in_channels=1)
        self.features = backbone.features

        self.mask_tokens = nn.ParameterList(
            [nn.Parameter(torch.empty(1, c, 1, 1).normal_(0.0, 0.02)) for c in TAP_CHANNELS])
        self.decoder = LightUNetDecoder(TAP_CHANNELS)

        self._taps: dict[int, torch.Tensor] = {}
        for i in TAP_INDICES:
            self.features[i].register_forward_hook(self._make_hook(i))

    def _make_hook(self, i: int):
        def hook(module, inputs, output):
            self._taps[i] = output          # returns None: the backbone stream is unchanged
        return hook

    def tap_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Backbone tap maps [s4 (24), s8 (40), s16 (112), s32 (960)] for an (already filled) input."""
        self._taps = {}
        self.features(x)
        taps = [self._taps[i] for i in TAP_INDICES]
        self._taps = {}
        return taps

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None,
                generator: torch.Generator | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x (B, 1, H, W) → (loss scalar fp32, pred (B, 1, H, W), mask (B, H/p, W/p) bool)."""
        B, _, H, W = x.shape
        if H != W or H % self.mask_patch:
            raise ValueError(f"square tiles with side a multiple of {self.mask_patch} expected, "
                             f"got {tuple(x.shape)}")
        if mask is None:
            mask = make_patch_mask(B, H // self.mask_patch, self.mask_ratio, generator, device=x.device)
        mask = mask.to(device=x.device, dtype=torch.bool)

        taps = self.tap_features(masked_input(x, mask))
        filled = [torch.where(upsample_mask(mask, f.shape[-1]), tok.to(f.dtype).expand_as(f), f)
                  for f, tok in zip(taps, self.mask_tokens)]
        pred = self.decoder(filled)
        loss = patch_norm_mse(pred.float(), x.float(), mask, self.mask_patch)
        return loss, pred, mask

    def export_encoder_checkpoint(self, path: str | Path, meta: dict) -> None:
        """Write the encoder in the stage-3 format RiskEstimator.load_mae_encoder reads:
        {"encoder_state_dict": {"backbone.features.<k>": tensor}, "mae_meta": meta}
        (all 308 features entries, BN buffers included; decoder and mask tokens are dropped).
        Atomic (K031); an existing file is refused, never overwritten."""
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        state = {"backbone.features." + k: v.detach().cpu().clone()
                 for k, v in self.features.state_dict().items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_torch_save({"encoder_state_dict": state, "mae_meta": meta}, path)
