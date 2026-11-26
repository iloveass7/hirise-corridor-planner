"""
cnn_maps.py — Leak-safe per-tile CNN probability maps (corridor P0, D026).

ckpt_for_location: val tiles → the pipeline CNN (D014); train tiles → ONLY the OOF fold CNN
that never saw the tile's location (D020, results/tables/oof_cnn_folds.csv). The test split
is refused unless allow_test=True (final test, --final_test; val-only development otherwise).

CnnMapper.prob reproduces the forward pass of scripts/precompute_graphs.py (grayscale
(1, 1, H, W) input, eval mode, no_grad), so its per-region means equal the graphs' stored
node feature x[:, 5].
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from src.data.native_tiles import image_lookup, load_image_npy, native_manifest_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FULL_CKPT = "checkpoints/cnn_v3clean_s42_best.pt"
FOLD_CKPT = "checkpoints/cnn_v3clean_oof_f{k}_s42_best.pt"
FOLDS_CSV = "results/tables/oof_cnn_folds.csv"
# CNN sets (D043): name -> (full checkpoint, OOF fold-checkpoint pattern with {k}). The default
# "e019" is today's FULL_CKPT / FOLD_CKPT, so finished experiments rerun unchanged.
CNN_SETS: dict[str, tuple[str, str]] = {
    "e019": (FULL_CKPT, FOLD_CKPT),
    "recipe2": ("checkpoints/cnn_recipe2_s42_best.pt", "checkpoints/cnn_recipe2_oof_f{k}_s42_best.pt"),
    "recipe2_maev2": ("checkpoints/cnn_recipe2_maev2_s42_best.pt",
                      "checkpoints/cnn_recipe2_maev2_oof_f{k}_s42_best.pt"),
    # cnn native (1024 px input at 2x the DTM grid, 512 px output). Fold CNNs do not exist: train use fails
    # loudly (missing checkpoint), as for the B sets. There are no native test tiles.
    "native": ("checkpoints/cnn_native_s42_best.pt", "checkpoints/cnn_native_oof_f{k}_s42_best.pt"),
    "native_final": ("checkpoints/cnn_native_s42_epoch_0008.pt", "checkpoints/cnn_native_oof_f{k}_s42_best.pt"),
}
CNN_IMAGE_SETS = {"native", "native_final"}  # sets whose CNN input is native-manifest image


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache(maxsize=4)
def _folds(folds_csv: str) -> dict[str, int]:
    p = Path(folds_csv)
    p = p if p.is_absolute() else PROJECT_ROOT / p
    with open(p) as f:
        return {r["alias"]: int(r["fold"]) for r in csv.DictReader(f)}


def ckpt_for_location(alias: str, split: str, folds_csv: str = FOLDS_CSV, cnn_set: str = "e019",
                      allow_test: bool = False) -> str:
    full, fold = CNN_SETS[cnn_set]                                # KeyError for an unknown set
    if split == "val":
        return full
    if split == "test" and allow_test:                            # final test only (--final_test)
        return full
    if split == "train":
        return fold.format(k=_folds(folds_csv)[alias])           # KeyError if not in a fold
    raise ValueError(f"split {split!r} not allowed (val-only development; test is used once)")


_NATIVE_LOOKUPS: dict[tuple[str, str], dict] = {}


def _native_lookup(split: str, cnn_set: str = "native") -> dict:
    """(alias, row, col) -> native image path for a split, read once per (split, manifest path)."""
    tag = "native_final" if cnn_set == "native_final" else None
    path = native_manifest_path(split, tag) if tag else native_manifest_path(split)
    key = (split, str(path))
    if key not in _NATIVE_LOOKUPS:
        _NATIVE_LOOKUPS[key] = image_lookup(path)
    return _NATIVE_LOOKUPS[key]


def cnn_input_image(rec: dict, split: str, cnn_set: str) -> np.ndarray:
    """The image the CNN of ``cnn_set`` takes for one tile record.

    Sets outside CNN_IMAGE_SETS: the tile's 512 px image, np.load(rec["image_npy"]).astype(float32) (bit-identical
    to the old inline code). "native": the 1024 px native tile of the same (alias, row, col); a missing tile raises
    KeyError (no fallback to the 512 px image); split "test" raises ValueError (no native test tiles).
    """
    if cnn_set not in CNN_IMAGE_SETS:
        return np.load(rec["image_npy"]).astype(np.float32)
    if split == "test" and cnn_set != "native_final":
        raise ValueError("only cnn_set='native_final' is allowed on test")
    key = (rec["alias"], int(rec["row"]), int(rec["col"]))
    return load_image_npy(_native_lookup(split, cnn_set)[key])


class CnnMapper:
    def __init__(self, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self._models: dict[str, torch.nn.Module] = {}

    def _model(self, ckpt: str) -> torch.nn.Module:
        """A checkpoint path or an ensemble spec ("ens:<a.pt>+<b.pt>", "ensmax:...", "enslogit:...",
        src/models/load_segmenter.py); relative paths (each member of a spec on its own) are resolved
        from the project root."""
        if ckpt not in self._models:
            from src.models.load_segmenter import load_segmenter
            self._models[ckpt] = load_segmenter(ckpt, self.device, resolve=_abs)
        return self._models[ckpt]

    def prob(self, image: np.ndarray, ckpt: str) -> np.ndarray:
        x = torch.from_numpy(np.asarray(image, np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self._model(ckpt)(x)[0, 0].cpu().numpy().astype(np.float32)

    def prob_stack(self, image: np.ndarray, ckpts: list[str]) -> np.ndarray:
        """(n, H, W) probabilities of several checkpoints (D028 val ensemble)."""
        return np.stack([self.prob(image, c) for c in ckpts])

    def prob_mc(self, image: np.ndarray, ckpt: str, n: int = 10, seed: int = 0) -> np.ndarray:
        """(n, H, W) MC-dropout passes: only nn.Dropout runs in train mode, BatchNorm stays in eval."""
        model = self._model(ckpt)
        drops = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
        x = torch.from_numpy(np.asarray(image, np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
        torch.manual_seed(seed)
        out = []
        try:
            for m in drops:
                m.train()
            with torch.no_grad():
                for _ in range(n):
                    out.append(model(x)[0, 0].cpu().numpy().astype(np.float32))
        finally:
            model.eval()
        return np.stack(out)


VAL_ENSEMBLE = [FULL_CKPT] + [FOLD_CKPT.format(k=k) for k in range(4)]


def ensemble_ckpts(alias: str, split: str, cnn_set: str = "e019") -> list[str]:
    """5-CNN data-subsample ensemble; only on val are all members blind to the location (D028)."""
    if split != "val":
        raise ValueError(f"ensemble only defined for val tiles (fold CNNs saw train locations); got {split!r}")
    if cnn_set == "e019":
        return list(VAL_ENSEMBLE)
    full, fold = CNN_SETS[cnn_set]                                # KeyError for an unknown set
    return [full] + [fold.format(k=k) for k in range(4)]
