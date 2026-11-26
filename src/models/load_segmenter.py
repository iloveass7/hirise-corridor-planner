"""
load_segmenter.py
-----------------
One loader for every segmentation checkpoint written by scripts/train_cnn.py.

    load_segmenter(ckpt, device) -> eval-mode nn.Module,  forward(x: (B,1,H,W) in [0,1]) -> (B,1,H,W) probabilities

The architecture is read from ck["run_meta"]["arch"]; checkpoints without run_meta (e.g.
checkpoints/cnn_epoch_0007.pt) are the DeepLabV3+/MobileNetV3 model ("deeplab_mbv3").
New architectures register a builder in ARCH_BUILDERS: builder(ck) -> module with the weights loaded.

Ensembles (D045): `ckpt` may also be a spec string over two or more checkpoints, each loaded on its
own (so members may have different archs, e.g. the pipeline CNN + MOMO), always in eval mode, no grad:
    "ens:<a.pt>+<b.pt>"       EnsembleMean       mean of member probabilities
    "ensmax:<a.pt>+<b.pt>"    EnsembleMax        elementwise max of member probabilities
    "enslogit:<a.pt>+<b.pt>"  EnsembleLogitMean  sigmoid(mean of logit(clip(p, 1e-6, 1 - 1e-6))), float64 inside
Member paths are resolved like single checkpoints (`resolve`, if given, is applied to each member,
never to the whole spec string).
The combination rules are also exposed as pure functions on member probability tensors (fuse_mean,
fuse_max, fuse_logit_mean; FUSIONS by ckpt_meta kind) for callers that already hold the member maps
(scripts/momo_paths.py); the Ensemble* modules call exactly these.

Checkpoints are loaded with weights_only=True (plain python types + tensors only); a checkpoint
that holds other objects fails loudly instead of unpickling arbitrary code.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch

from src.models.risk_model import build_risk_model

DEFAULT_ARCH = "deeplab_mbv3"
NATIVE_ARCH = "deeplab_mbv3_native2"
LOGIT_CLIP = 1e-6


def _build_deeplab_mbv3(ck: dict) -> torch.nn.Module:
    model = build_risk_model()
    model.load_state_dict(ck["model"])          # strict
    return model


def _build_deeplab_mbv3_native2(ck: dict) -> torch.nn.Module:
    model = build_risk_model(input_factor=2)    # 1024^2 image -> 512^2 maps
    model.load_state_dict(ck["model"])          # strict
    return model


def _build_momo_vitb16(ck: dict) -> torch.nn.Module:
    from src.models.momo_seg import build_momo     # lazy: needs timm/einops (momo env), not the research env
    model = build_momo(ck.get("run_meta"))
    model.load_state_dict(ck["model"])          # strict
    return model


ARCH_BUILDERS: dict[str, Callable[[dict], torch.nn.Module]] = {
    DEFAULT_ARCH: _build_deeplab_mbv3,
    NATIVE_ARCH: _build_deeplab_mbv3_native2,
    "momo_vitb16": _build_momo_vitb16,
}


# --------------------------------------------------------------------------- ensembles
def fuse_mean(probs: list[torch.Tensor]) -> torch.Tensor:
    """Mean of the member probabilities, in their dtype."""
    return sum(probs) / len(probs)


def fuse_max(probs: list[torch.Tensor]) -> torch.Tensor:
    """Elementwise max of the member probabilities, in their dtype."""
    return torch.stack(probs).amax(0)


def fuse_logit_mean(probs: list[torch.Tensor]) -> torch.Tensor:
    """sigmoid(mean(logit(clip(p, 1e-6, 1 - 1e-6)))) in float64 (returned as float64), so the clip is
    exactly [1e-6, 1 - 1e-6] (float32 cannot hold 1 - 1e-6)."""
    logits = [torch.logit(p.double().clamp(LOGIT_CLIP, 1.0 - LOGIT_CLIP)) for p in probs]
    return torch.sigmoid(sum(logits) / len(logits))


# ckpt_meta kind -> pure combination rule (the kinds of ENSEMBLE_KINDS below)
FUSIONS: dict[str, Callable[[list[torch.Tensor]], torch.Tensor]] = {
    "ens_mean": fuse_mean,
    "ens_logit": fuse_logit_mean,
    "ens_max": fuse_max,
}


class _Ensemble(torch.nn.Module):
    """Frozen members: always eval mode, forward under no_grad, member outputs in float32."""

    def __init__(self, members: list[torch.nn.Module]):
        super().__init__()
        if len(members) < 2:
            raise ValueError(f"an ensemble needs >= 2 members, got {len(members)}")
        self.members = torch.nn.ModuleList(members)
        self.train(False)

    def train(self, mode: bool = True):
        super().train(mode)
        for m in self.members:                  # .train() on the ensemble never reaches the members
            m.eval()
        return self

    def member_probs(self, x: torch.Tensor) -> list[torch.Tensor]:
        for m in self.members:
            if m.training:
                m.eval()
        with torch.no_grad():
            return [m(x).float() for m in self.members]

    def combine(self, probs: list[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.combine(self.member_probs(x))


class EnsembleMean(_Ensemble):
    def combine(self, probs):
        return fuse_mean(probs)


class EnsembleMax(_Ensemble):
    def combine(self, probs):
        return fuse_max(probs)


class EnsembleLogitMean(_Ensemble):
    """Clip, logit, mean and sigmoid in float64, so the clip is exactly [1e-6, 1 - 1e-6] (float32 cannot
    hold 1 - 1e-6); the result is cast back to float32."""

    def combine(self, probs):
        return fuse_logit_mean(probs).float()


# prefix -> (ckpt_meta kind, module)
ENSEMBLE_KINDS: dict[str, tuple[str, type]] = {
    "ens:": ("ens_mean", EnsembleMean),
    "ensmax:": ("ens_max", EnsembleMax),
    "enslogit:": ("ens_logit", EnsembleLogitMean),
}


def parse_ensemble_spec(spec) -> tuple[str, type, list[str]] | None:
    """'<prefix><a>+<b>[+...]' -> (kind, module class, member paths); None for a plain checkpoint path."""
    if not isinstance(spec, str):
        return None
    for prefix, (kind, cls) in ENSEMBLE_KINDS.items():
        if spec.startswith(prefix):
            members = [m.strip() for m in spec[len(prefix):].split("+")]
            if len(members) < 2 or any(not m for m in members):
                raise ValueError(f"ensemble spec {spec!r} needs >= 2 non-empty members joined by '+'")
            if any(parse_ensemble_spec(m) is not None for m in members):
                raise ValueError(f"nested ensemble specs are not supported: {spec!r}")
            return kind, cls, members
    return None


def load_segmenter(ckpt: str | Path, device: str | torch.device = "cpu",
                   resolve: Callable[[str], str | Path] | None = None) -> torch.nn.Module:
    spec = parse_ensemble_spec(ckpt)
    if spec is not None:
        _, cls, members = spec
        return cls([load_segmenter(m, device, resolve) for m in members]).to(device)
    path = resolve(ckpt) if resolve is not None else ckpt
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    arch = (ck.get("run_meta") or {}).get("arch", DEFAULT_ARCH)
    if arch not in ARCH_BUILDERS:
        raise ValueError(f"unknown arch {arch!r}")
    return ARCH_BUILDERS[arch](ck).eval().to(device)
