"""
train_cnn.py
------------
Stage 3 — CNN Semantic Risk Estimator training runner.

Configuration (configs/cnn.yaml):
  Model     : MobileNetV3-Large + DeepLabV3+ (init from MAE Stage 0)
  Loss      : Focal(α=0.75, γ=2.0) + 0.01·TV   (default — see configs/cnn.yaml)
              Legacy BCE+Dice+TV still available via loss.type: bce_dice_tv
  Optimizer : AdamW with differential LRs (encoder --encoder_lr, default 1e-5; decoder 1e-3)
  Schedule  : 5-epoch linear warmup → cosine annealing
  Batch     : 8
  Epochs    : max 60
  Selection : best val_<monitor> (default: config early_stopping.monitor = val_pr_auc)

Run options (docs/cnn_retrain.md, D013). With no new flags everything resolves to the
July run (legacy target risk > 0.7, data/splits + data/processed/tiles, outputs
checkpoints/cnn_*.pt, data/processed/cnn_train_log.csv, results/stage3/):
  --target v3           target = v3 hazard mask (hazard_npy == 1) from the v3 manifests
  --manifest_train/_val manifests for --target v3 (default tile_manifest_physical_v3_*.csv)
  --exclude_locations   comma list of train locations to drop (e.g. D010/D011 clean set)
  --run_name NAME       outputs checkpoints/NAME_{best,latest,epoch_XXXX}.pt,
                        data/processed/NAME_train_log.csv, results/stage3_<NAME minus cnn_>/,
                        results/logs/NAME.log
  --seed N              seeds Python, NumPy, torch, CUDA and the shuffling generator
  --max_train_tiles / --max_val_tiles / --max_epochs   smoke-run limits
  --periodic_every N    per-epoch checkpoint every N epochs (default: config
                        checkpoints.periodic_every = 1; 0 = none); <prefix>_latest.pt is
                        still written every epoch
The run refuses to start if any of its output files already exist (unless --resume).

Recipe v2 flags (D043). Each default is the E019 recipe:
  --encoder_lr LR       encoder (model.features) LR; default 1e-5, recipe v2 1e-4
  --loss_on_logits      focal loss on raw logits (train forward_train, val forward_logits)
  --aux_risk_weight W   weight of the auxiliary soft-risk head; default 0.0 (no head);
                        > 0 needs --loss_on_logits and --target v3
  --select_on           pooled_pr_auc (default; monitor val_pr_auc from the config) or
                        per_location_pr_auc (monitor val_pr_auc_loc_mean, mode max)
  --mae_checkpoint PATH MAE init for --init mae; default configs/cnn.yaml model.mae_checkpoint.
                        A missing file is an error (build_risk_model would only warn and
                        fall back to a non-MAE init)
MOMO flags (D045). Each default is the E019 recipe:
  --arch                deeplab_mbv3 (default), deeplab_mbv3_native2 (cnn native: 1024^2 image ->
                        512^2 output; needs --target v3, --loss_on_logits, native manifests) or
                        momo_vitb16 (ViT-B/16 + UNetFormer,
                        src/models/momo_seg.py; needs the momo env, --init imagenet,
                        --momo_weights, --loss_on_logits, --periodic_every 0, no aux head;
                        AdamW weight decay 0.05, not the config's)
  --momo_weights PATH   tensors-only MOMO encoder weights (scripts/convert_momo_ckpt.py);
                        required iff --arch momo_vitb16; run_meta init_mode = "momo_weights"
  --decoder_lr LR       decoder (and aux head) LR; default 1e-3
  --layer_decay D       ViT layer-wise LR decay, lr = encoder_lr * D^(13 - layer id); default
                        1.0 (= none, the only value allowed for deeplab_mbv3); MOMO uses 0.65
  --batch_size N        default configs/cnn.yaml training.batch_size (8); train and val loaders
  --grad_accum K        optimiser step every K batches (default 1)
  For momo_vitb16 the cosine schedule ends at eta_min 0 (the decayed encoder groups start
  below the CNN's 1e-6); the CNN keeps eta_min 1e-6.
These ten and "arch" are stored in run_meta and must match on --resume (a run_meta
without them, i.e. an older run, counts as the defaults). Every val pass also logs
per-location PR-AUC / AUROC (val_pr_auc_<alias>, val_auroc_<alias>) and their mean
val_pr_auc_loc_mean. Checkpoints keep "model" loadable into build_risk_model() (strict);
the aux head, when on, is saved separately under "aux_head".
A non-finite epoch mean train loss stops the run with exit code 4 (EXIT_NONFINITE_TRAIN_LOSS)
before that epoch overwrites <prefix>_latest.pt, so the run can be resumed from the last
healthy epoch.

Run from the pa-gnn/ directory:
    python scripts/train_cnn.py [--resume] [--init {mae,imagenet,random}] [run options]
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import csv
import json
import logging
import math
import platform
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.label_generation import TilePair, build_dataset
from src.data.manifest_dataset import (
    HazardTargetTilePair, filter_locations, limit_records, location_counts, manifest_prevalence,
    read_manifest,
)
from src.models.risk_model import build_risk_model
from src.training.losses import build_loss
from src.training.trainer import train_one_epoch, validate_one_epoch
from src.utils.atomic_save import atomic_torch_save
from torch.utils.data import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train_cnn")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

CONFIG_PATH  = PROJECT_ROOT / "configs" / "cnn.yaml"
SPLITS_DIR   = PROJECT_ROOT / "data" / "splits"
TILES_DIR    = PROJECT_ROOT / "data" / "processed" / "tiles"
V3_MANIFEST_TRAIN = PROJECT_ROOT / "data" / "processed" / "tile_manifest_physical_v3_train.csv"
V3_MANIFEST_VAL   = PROJECT_ROOT / "data" / "processed" / "tile_manifest_physical_v3_val.csv"

# Clean train set (same list as scripts/cnn_head_refit_v3.py, E016).
CLEAN_TRAIN_EXCLUDE = {
    "Volcanic_006712": "K022 / D010: failed DTM (stereo noise, triangulation facets)",
    "Canyon Walls_067718": "K022 / D010: failed DTM (flat interpolated triangles)",
    "Canyon Walls_036307": "D011 (criterion D010 c): stereo-noise hillshade, 59 % hazard",
}

_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class RunPaths:
    """Every file a training run writes. prefix 'cnn' = the July run's names."""
    prefix: str
    ckpt_dir: Path
    log_csv: Path
    results_dir: Path
    text_log: Path | None

    @property
    def best(self) -> Path:
        return self.ckpt_dir / f"{self.prefix}_best.pt"

    @property
    def latest(self) -> Path:
        return self.ckpt_dir / f"{self.prefix}_latest.pt"

    def epoch_ckpt(self, epoch: int) -> Path:
        return self.ckpt_dir / f"{self.prefix}_epoch_{epoch:04d}.pt"

    @property
    def pred_dir(self) -> Path:
        return self.results_dir / "predictions"

    @property
    def loss_curve(self) -> Path:
        return self.results_dir / "cnn_loss_curve.png"


def resolve_run_paths(run_name: str | None, root: Path = PROJECT_ROOT) -> RunPaths:
    """None → the July run's paths; a run name → run-specific paths.

    Names that would collide with the July files (cnn, cnn_best, cnn_latest,
    cnn_epoch_*) or escape the output directories are refused.
    """
    root = Path(root)
    if run_name is None:
        return RunPaths("cnn", root / "checkpoints", root / "data" / "processed" / "cnn_train_log.csv",
                        root / "results" / "stage3", None)
    if (not _RUN_NAME_RE.match(run_name) or run_name in ("cnn", "cnn_best", "cnn_latest")
            or run_name.startswith("cnn_epoch_")):
        raise ValueError(f"invalid or reserved run name: {run_name!r}")
    short = run_name[4:] if run_name.startswith("cnn_") else run_name
    return RunPaths(run_name, root / "checkpoints",
                    root / "data" / "processed" / f"{run_name}_train_log.csv",
                    root / "results" / f"stage3_{short}",
                    root / "results" / "logs" / f"{run_name}.log")


def check_outputs_free(paths: RunPaths, resume: bool) -> None:
    """Refuse to start a fresh run over existing outputs; --resume needs <prefix>_latest.pt.

    The July run (prefix 'cnn') is closed: resuming it would rewrite cnn_latest.pt,
    cnn_train_log.csv and results/stage3/, so it is refused too.
    """
    if resume and paths.prefix == "cnn":
        raise FileExistsError("refusing to resume the July run (cnn_* outputs are reserved); "
                              "use --run_name for a new run")
    if resume:
        if not paths.latest.exists():
            raise FileNotFoundError(f"--resume given but {paths.latest} does not exist")
        return
    existing = [p for p in (paths.best, paths.latest, paths.log_csv, paths.text_log)
                if p is not None and p.exists()]
    if paths.ckpt_dir.is_dir():
        existing += sorted(paths.ckpt_dir.glob(f"{paths.prefix}_epoch_*.pt"))
    if paths.results_dir.is_dir() and any(paths.results_dir.iterdir()):
        existing.append(paths.results_dir)
    if existing:
        shown = "\n  ".join(str(p) for p in existing[:10])
        raise FileExistsError(
            f"refusing to overwrite {len(existing)} existing output(s) of run '{paths.prefix}':\n  {shown}\n"
            f"Pick a new --run_name, or pass --resume to continue this run.")


ARCH = "deeplab_mbv3"     # default run_meta["arch"]; src/models/load_segmenter.py dispatches on it
MOMO_ARCH = "momo_vitb16"
NATIVE_ARCH = "deeplab_mbv3_native2"   # cnn native: 2x-resolution image, output = input / 2 (src/models/load_segmenter.py)
ARCHS = (ARCH, MOMO_ARCH, NATIVE_ARCH)
DECODER_LR = 1e-3
CONFIG_BATCH_SIZE = 8     # configs/cnn.yaml training.batch_size when run_meta has no batch_size
MOMO_WEIGHT_DECAY = 0.05  # D045 / E041: one AdamW weight decay for MOMO (0 for ndim <= 1, pos_embed, cls_token)

# Recipe v2 (D043) and MOMO (D045) flags with their E019 defaults. A run_meta written before these
# flags existed lacks the keys; check_resume_matches reads a missing key as its default.
RECIPE_DEFAULTS = {"encoder_lr": 1e-5, "loss_on_logits": False, "aux_risk_weight": 0.0,
                   "select_on": "pooled_pr_auc", "mae_checkpoint": None, "arch": ARCH,
                   "momo_weights": None, "decoder_lr": DECODER_LR, "layer_decay": 1.0,
                   "batch_size": CONFIG_BATCH_SIZE, "grad_accum": 1, "input_factor": 1}

_RESUME_MUST_MATCH = ("target", "seed", "init_mode", "exclude_locations", "manifest_train",
                      "manifest_val", "max_train_tiles", "max_val_tiles") + tuple(RECIPE_DEFAULTS)

EXIT_NONFINITE_TRAIN_LOSS = 4     # health stop: epoch mean train loss is NaN / inf


def portable_path(p, root: Path = PROJECT_ROOT) -> str | None:
    """Path as stored in run_meta: relative to the project root (posix) when it lies under it,
    else absolute posix; relative inputs are taken from the root. None stays None. Keeps a
    resume working after the repo moves or on another machine."""
    if p is None:
        return None
    p = Path(p)
    if not p.is_absolute():
        p = Path(root) / p
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


def check_resume_matches(saved_meta: dict | None, current_meta: dict,
                         missing_defaults: dict | None = None, root: Path = PROJECT_ROOT) -> None:
    """--resume must use the same data/target/seed/recipe flags as the run it continues
    (only the loop length, --max_epochs, and --periodic_every may change).

    A key absent from a run_meta takes its RECIPE_DEFAULTS value, overridden by
    missing_defaults (the caller passes the config MAE path there: before --mae_checkpoint
    the MAE init always came from configs/cnn.yaml). mae_checkpoint is compared after
    portable_path on both sides, so an absolute and a root-relative spelling of the same
    file match.
    """
    if saved_meta is None:
        raise ValueError("checkpoint has no run_meta; cannot verify the resume flags")
    defaults = {**RECIPE_DEFAULTS, **(missing_defaults or {})}

    def get(meta, k):
        v = meta[k] if k in meta else defaults.get(k)
        return portable_path(v, root) if k in ("mae_checkpoint", "momo_weights") else v

    diff = {k: (get(saved_meta, k), get(current_meta, k)) for k in _RESUME_MUST_MATCH
            if get(saved_meta, k) != get(current_meta, k)}
    if diff:
        raise ValueError(f"--resume flags differ from the checkpointed run (saved, now): {diff}")


def input_factor_of(arch: str) -> int:
    """Image side / label side: 2 for the native arch, else 1."""
    return 2 if arch == NATIVE_ARCH else 1


def check_input_factor(records: list[dict], factor: int) -> None:
    """The first record's image must be factor x the side of its risk map (header read only);
    refuses an A run on a native manifest and a native run on a v3 manifest."""
    if not records:
        raise ValueError("no records to check the input factor on")
    r = records[0]
    img = np.load(r["image_npy"], mmap_mode="r").shape
    risk = np.load(r["risk_npy"], mmap_mode="r").shape
    if len(img) != 2 or len(risk) != 2 or img[0] != factor * risk[0] or img[1] != factor * risk[1]:
        raise ValueError(f"input factor {factor} expects image side = {factor} x risk side, but "
                         f"{r['image_npy']} is {tuple(img)} and {r['risk_npy']} is {tuple(risk)}")


def check_recipe_flags(target: str, init_mode: str, loss_on_logits: bool, aux_risk_weight: float,
                       mae_checkpoint: str | None, periodic_every: int | None,
                       encoder_lr: float = RECIPE_DEFAULTS["encoder_lr"], arch: str = ARCH,
                       momo_weights: str | None = None, decoder_lr: float = DECODER_LR,
                       layer_decay: float = 1.0, batch_size: int | None = None,
                       grad_accum: int = 1) -> None:
    """Refuse flag values / combinations that would fail late or be silently ignored."""
    if not math.isfinite(encoder_lr) or encoder_lr <= 0:
        raise ValueError(f"--encoder_lr must be finite and > 0, got {encoder_lr}")
    if not math.isfinite(decoder_lr) or decoder_lr <= 0:
        raise ValueError(f"--decoder_lr must be finite and > 0, got {decoder_lr}")
    if not math.isfinite(layer_decay) or not 0 < layer_decay <= 1:
        raise ValueError(f"--layer_decay must be in (0, 1], got {layer_decay}")
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"--batch_size must be >= 1, got {batch_size}")
    if grad_accum < 1:
        raise ValueError(f"--grad_accum must be >= 1, got {grad_accum}")
    if arch not in ARCHS:
        raise ValueError(f"unknown --arch {arch!r}; use one of {list(ARCHS)}")
    if arch == MOMO_ARCH:
        if aux_risk_weight > 0:
            raise ValueError("--arch momo_vitb16 has no aux head: --aux_risk_weight must be 0")
        if not loss_on_logits:
            raise ValueError("--arch momo_vitb16 needs --loss_on_logits (focal loss on the decoder logits)")
        if init_mode != "imagenet":
            raise ValueError(f"--arch momo_vitb16 needs --init imagenet (weights come from --momo_weights), "
                             f"got --init {init_mode}")
        if momo_weights is None:
            raise ValueError("--arch momo_vitb16 needs --momo_weights")
        if periodic_every != 0:
            raise ValueError("--arch momo_vitb16 needs --periodic_every 0 (a full checkpoint is ~1 GB)")
    else:
        if momo_weights is not None:
            raise ValueError(f"--momo_weights is only used with --arch {MOMO_ARCH}")
        if layer_decay != 1.0:
            raise ValueError(f"--layer_decay is only used with --arch {MOMO_ARCH} (deeplab_mbv3 needs 1.0)")
        if arch == NATIVE_ARCH:
            if target != "v3":
                raise ValueError(f"--arch {NATIVE_ARCH} needs --target v3 (native manifests are v3 manifests)")
            if not loss_on_logits:
                raise ValueError(f"--arch {NATIVE_ARCH} needs --loss_on_logits")
    if not math.isfinite(aux_risk_weight) or aux_risk_weight < 0:
        raise ValueError(f"--aux_risk_weight must be finite and >= 0 (0 = off), got {aux_risk_weight}")
    if aux_risk_weight > 0 and not loss_on_logits:
        raise ValueError("--aux_risk_weight > 0 needs --loss_on_logits (the aux head comes from forward_train)")
    if aux_risk_weight > 0 and target != "v3":
        raise ValueError("--aux_risk_weight > 0 needs --target v3 (the soft risk comes from the v3 tiles)")
    if mae_checkpoint is not None and init_mode != "mae":
        raise ValueError(f"--mae_checkpoint is only used with --init mae (got --init {init_mode})")
    if periodic_every is not None and periodic_every < 0:
        raise ValueError(f"--periodic_every must be >= 0, got {periodic_every}")


def monitor_for(select_on: str) -> str:
    """History-row key the best checkpoint is selected on."""
    keys = {"pooled_pr_auc": "val_pr_auc", "per_location_pr_auc": "val_pr_auc_loc_mean"}
    if select_on not in keys:
        raise ValueError(f"unknown select_on {select_on!r}; use one of {sorted(keys)}")
    return keys[select_on]


def _mae_path(flag: str | None, cfg: dict, root: Path = PROJECT_ROOT) -> Path:
    p = Path(flag if flag is not None
             else (cfg.get("model") or {}).get("mae_checkpoint", "checkpoints/mae_best.pt"))
    return p if p.is_absolute() else Path(root) / p


def check_mae_v2_export(path: Path) -> dict:
    """An explicit --mae_checkpoint must be a Stage 0 v2 export (it carries "mae_meta").

    checkpoints/mae_best.pt (v1) holds ImageNet weights (K035), so passing it would silently
    turn candidate B into candidate A. Returns the export's mae_meta.
    """
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    meta = ck.get("mae_meta") if isinstance(ck, dict) else None
    if not isinstance(meta, dict):
        raise ValueError(f"{path} has no 'mae_meta': not a Stage 0 v2 export "
                         "(scripts/train_mae_v2.py); the v1 mae_best.pt is ImageNet weights (K035)")
    return meta


def resolve_mae_checkpoint(flag: str | None, cfg: dict, root: Path = PROJECT_ROOT) -> Path:
    """--mae_checkpoint if given, else configs/cnn.yaml model.mae_checkpoint; relative paths
    are taken from the project root. A missing file raises instead of letting
    build_risk_model warn and fall back to a non-MAE init."""
    p = _mae_path(flag, cfg, root)
    if not p.is_file():
        raise FileNotFoundError(f"MAE checkpoint not found: {p}")
    return p


def build_optimizer(model: torch.nn.Module, encoder_lr: float, weight_decay: float,
                    decoder_lr: float = DECODER_LR) -> torch.optim.Optimizer:
    """AdamW, encoder (model.features) at encoder_lr, decoder at decoder_lr; the aux head,
    when present, is a third group at decoder_lr (default runs keep the two E019 groups)."""
    groups = [
        {"params": model.features.parameters(), "lr": encoder_lr},
        {"params": model.decoder.parameters(),  "lr": decoder_lr},
    ]
    if getattr(model, "aux_head", None) is not None:
        groups.append({"params": model.aux_head.parameters(), "lr": decoder_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


_VIT_LAYER0 = ("cls_token", "pos_embed")
_VIT_NO_DECAY = ("cls_token", "pos_embed")


def vit_layer_id(name: str, depth: int) -> int:
    """MAE / BEiT layer id: patch_embed, cls_token, pos_embed -> 0; blocks.i -> i + 1; norm -> depth + 1.
    Any other parameter name raises (it would otherwise get an arbitrary LR)."""
    if name in _VIT_LAYER0 or name.startswith("patch_embed."):
        return 0
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1
    if name.startswith("norm."):
        return depth + 1
    raise ValueError(f"no ViT layer id for encoder parameter {name!r}")


def vit_param_groups(encoder: torch.nn.Module, base_lr: float, layer_decay: float,
                     weight_decay: float) -> list[dict]:
    """Layer-wise LR decay groups over encoder.named_parameters() (ViT-B: depth 12, top id 13):
    lr = base_lr * layer_decay^(13 - id); weight_decay 0 for ndim <= 1 and for pos_embed / cls_token.
    One group per (layer id, decay / no decay), ordered by layer id; each carries "layer_id"."""
    depth = len(encoder.blocks)
    top = depth + 1
    buckets: dict[tuple[int, bool], list] = {}
    for name, p in encoder.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim <= 1 or name in _VIT_NO_DECAY
        buckets.setdefault((vit_layer_id(name, depth), no_decay), []).append(p)
    return [{"params": ps, "lr": base_lr * layer_decay ** (top - lid),
             "weight_decay": 0.0 if no_decay else weight_decay, "layer_id": lid}
            for (lid, no_decay), ps in sorted(buckets.items())]


def build_momo_optimizer(model: torch.nn.Module, encoder_lr: float, decoder_lr: float,
                         layer_decay: float) -> torch.optim.AdamW:
    """AdamW, weight decay MOMO_WEIGHT_DECAY (0.05) throughout, as in MAE / BEiT param_groups_lrd:
    vit_param_groups(model.encoder, encoder_lr, layer_decay, 0.05) + two decoder groups at decoder_lr
    (ndim <= 1 -> weight_decay 0, else 0.05), tagged "layer_id": None. The decoder side is every
    parameter of model.named_parameters() that is not an encoder parameter (MomoSegmenter shares the
    encoder as model.seg.encoder; named_parameters lists each tensor once, as encoder.*). Asserts that
    every trainable parameter is in exactly one group. The config weight decay is not used."""
    groups = vit_param_groups(model.encoder, encoder_lr, layer_decay, MOMO_WEIGHT_DECAY)
    enc_ids = {id(p) for p in model.encoder.parameters()}
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if any(n.startswith("encoder.") != (id(p) in enc_ids) for n, p in named):
        raise AssertionError("encoder parameters are not exactly the encoder.* names")
    dec = [p for n, p in named if id(p) not in enc_ids]
    for no_decay in (False, True):
        ps = [p for p in dec if (p.ndim <= 1) == no_decay]
        if ps:
            groups.append({"params": ps, "lr": decoder_lr, "weight_decay": 0.0 if no_decay else MOMO_WEIGHT_DECAY,
                           "layer_id": None})
    ids = [id(p) for g in groups for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for _, p in named}:
        raise AssertionError("optimiser groups do not cover every trainable parameter exactly once")
    return torch.optim.AdamW(groups, weight_decay=MOMO_WEIGHT_DECAY)


def build_scheduler(optimizer: torch.optim.Optimizer, max_epochs: int, eta_min: float):
    """5-epoch linear warmup (from 0.1x) -> cosine annealing to eta_min over max_epochs - 5."""
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs - 5, eta_min=eta_min
    )
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=5)
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine_scheduler], milestones=[5]
    )


def eta_min_for(arch: str) -> float:
    """CNN: 1e-6 (E019). MOMO: 0, so no layer-decayed group (patch_embed 1e-4 * 0.65^13 ~ 3.7e-7)
    is raised toward a common floor."""
    return 0.0 if arch == MOMO_ARCH else 1e-6


def resolve_momo_weights(flag: str, root: Path = PROJECT_ROOT) -> Path:
    p = Path(flag)
    p = p if p.is_absolute() else Path(root) / p
    if not p.is_file():
        raise FileNotFoundError(f"MOMO weights not found: {p}")
    return p


def split_aux_state(state: dict) -> tuple[dict, dict]:
    """(state without aux_head.*, the aux_head.* entries). Keys keep their full names."""
    model_state = {k: v for k, v in state.items() if not k.startswith("aux_head.")}
    aux_state = {k: v for k, v in state.items() if k.startswith("aux_head.")}
    return model_state, aux_state


def model_checkpoint_state(model: torch.nn.Module) -> dict:
    """{"model": state loadable strict into build_risk_model()} plus {"aux_head": ...} when the
    model has the aux head, so src/models/load_segmenter.py never sees aux keys."""
    model_state, aux_state = split_aux_state(model.state_dict())
    return {"model": model_state, "aux_head": aux_state} if aux_state else {"model": model_state}


def load_model_state(model: torch.nn.Module, ck: dict) -> None:
    """Inverse of model_checkpoint_state (strict: an aux model needs ck["aux_head"])."""
    model.load_state_dict({**ck["model"], **ck.get("aux_head", {})})


def flatten_val_metrics(val_metrics: dict) -> dict:
    """val_<k> history columns from validate_one_epoch output, scalars only.

    'loss' / 'total' are skipped (the row holds val_loss). The per-location dicts become
    val_pr_auc_<alias> / val_auroc_<alias>; a column name that already exists raises.
    """
    expand = {"pr_auc_per_location": "pr_auc", "auroc_per_location": "auroc"}
    out = {f"val_{k}": v for k, v in val_metrics.items()
           if k not in ("loss", "total") and k not in expand}
    for k, prefix in expand.items():
        for alias, v in val_metrics.get(k, {}).items():
            col = f"val_{prefix}_{alias}"
            if col in out:
                raise ValueError(f"per-location column {col!r} collides with an existing metric")
            out[col] = v
    return out


def check_train_loss_finite(epoch: int, train_loss: float) -> None:
    """Health stop (not a result rule): a NaN / inf epoch mean train loss ends the run."""
    if not math.isfinite(train_loss):
        log.error("Epoch %d: mean train loss is %s; stopping (exit %d). The latest checkpoint still "
                  "holds the last healthy epoch: inspect, then --resume.", epoch, train_loss,
                  EXIT_NONFINITE_TRAIN_LOSS)
        raise SystemExit(EXIT_NONFINITE_TRAIN_LOSS)


def is_periodic_epoch(epoch: int, every: int, last_epoch: int) -> bool:
    """Per-epoch checkpoint every `every` epochs and at the last one; every == 0 → never."""
    return every > 0 and (epoch % every == 0 or epoch == last_epoch)


def seed_everything(seed: int | None) -> "torch.Generator | None":
    """Seed Python, NumPy, torch (CPU + CUDA); return a seeded generator for shuffling.

    DataLoader workers are seeded by torch from the loader generator (base_seed +
    worker_id for `random` and torch, a derived seed for NumPy), so passing the
    returned generator to the train DataLoader also fixes the augmentation streams.
    seed None → nothing is seeded (the July run set no seed).
    """
    if seed is None:
        return None
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.Generator().manual_seed(seed)


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        log.warning("Config not found at %s, using defaults", config_path)
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def environment_info(device: torch.device) -> dict:
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "platform": platform.platform(),
    }
    return info


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_datasets(target: str, manifest_train, manifest_val, exclude_locations,
                   max_train_tiles, max_val_tiles, keep_soft_risk: bool = False):
    """Return (train_ds, val_ds, dataset_cls, data_info).

    legacy: data/splits + data/processed/tiles, target risk > hazard_threshold (July run).
    v3    : manifests, target hazard_npy == 1 (HazardTargetTilePair), validity valid_npy.
    keep_soft_risk (v3 only): the train set also returns "risk_soft" for the aux head.
    """
    if keep_soft_risk and target != "v3":
        raise ValueError("keep_soft_risk needs --target v3")
    info = {"target": target}
    if target == "legacy":
        if manifest_train or manifest_val:
            raise ValueError("--manifest_train/--manifest_val are only used with --target v3; "
                             "the legacy target reads data/splits + data/processed/tiles")
        train_recs = build_dataset("train", SPLITS_DIR, TILES_DIR).records
        val_recs = build_dataset("val", SPLITS_DIR, TILES_DIR).records
        cls = TilePair
        info.update(source=f"{SPLITS_DIR} + {TILES_DIR}")
    elif target == "v3":
        mt = Path(manifest_train) if manifest_train else V3_MANIFEST_TRAIN
        mv = Path(manifest_val) if manifest_val else V3_MANIFEST_VAL
        train_recs = read_manifest(mt, "train")
        val_recs = read_manifest(mv, "val")
        overlap = {r["alias"] for r in train_recs} & {r["alias"] for r in val_recs}
        if overlap:
            raise ValueError(f"train and val manifests share locations: {sorted(overlap)}")
        cls = HazardTargetTilePair
        info.update(manifest_train=str(mt), manifest_val=str(mv))
    else:
        raise ValueError(f"unknown target {target!r}")

    n_train_all = len(train_recs)
    train_recs, dropped = filter_locations(train_recs, exclude_locations,
                                           protected={r["alias"] for r in val_recs})
    train_recs = limit_records(train_recs, max_train_tiles)
    val_recs = limit_records(val_recs, max_val_tiles)

    info.update(
        train_tiles_before_exclusion=n_train_all,
        excluded_tiles=dropped,
        train_tiles=len(train_recs), train_locations=len(location_counts(train_recs)),
        val_tiles=len(val_recs), val_locations=len(location_counts(val_recs)),
        train_per_location=location_counts(train_recs), val_per_location=location_counts(val_recs),
    )
    if target == "v3":
        info["train_prevalence_manifest"] = manifest_prevalence(train_recs)
        info["val_prevalence_manifest"] = manifest_prevalence(val_recs)
    train_ds = (cls(train_recs, split="train", keep_soft_risk=True) if keep_soft_risk
                else cls(train_recs, split="train"))
    return train_ds, cls(val_recs, split="val"), cls, info


@torch.no_grad()
def measure_target_prevalence(dataset, hazard_threshold: float, batch_size: int, num_workers: int) -> float:
    """Share of valid pixels whose training target is positive, as the loss sees it."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    pos = val = 0.0
    for b in loader:
        v = b["valid"].bool()
        pos += ((b["risk"] > hazard_threshold) & v).sum().item()
        val += v.sum().item()
    return pos / max(val, 1.0)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

@torch.no_grad()
def save_prediction_samples(model, val_dataset, device, epoch, pred_dir: Path,
                            target_title: str = "Target (DEM risk)", n=5):
    """Save image | target | prediction triptychs for visual inspection."""
    pred_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    indices = random.sample(range(len(val_dataset)), min(n, len(val_dataset)))
    fig, axes = plt.subplots(len(indices), 3, figsize=(12, 4 * len(indices)))
    if len(indices) == 1:
        axes = [axes]

    for row, idx in enumerate(indices):
        sample = val_dataset[idx]
        image  = sample["image"].unsqueeze(0).to(device)
        target = sample["risk"].numpy()
        pred   = model(image)[0, 0].cpu().numpy()
        img_np = image[0, 0].cpu().numpy()

        for col, (data, title, cmap) in enumerate([
            (img_np,  "Image",      "gray"),
            (target,  target_title, "RdYlGn_r"),
            (pred,    "H_learned",  "RdYlGn_r"),
        ]):
            ax = axes[row][col]
            im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(title if row == 0 else "", fontsize=10)
            ax.axis("off")

    plt.suptitle(f"Stage 3 Predictions — Epoch {epoch}", fontsize=12)
    plt.tight_layout()
    out = pred_dir / f"preds_epoch_{epoch:04d}.png"
    plt.savefig(str(out), dpi=100, bbox_inches="tight")
    plt.close()
    log.info("Predictions saved: %s", out.name)
    model.train()


def save_loss_curves(history: list[dict], monitor_key: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    epochs = [r["epoch"] for r in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].plot(epochs, [r["train_loss"] for r in history], label="train", color="#2196F3")
    axes[0].plot(epochs, [r["val_loss"]   for r in history], label="val",   color="#FF5722")
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # PR-AUC (primary monitor for focal_tv)
    axes[1].plot(epochs, [r.get("val_pr_auc", float("nan")) for r in history], color="#4CAF50")
    axes[1].set_title(f"Val PR-AUC{' (monitor)' if monitor_key == 'val_pr_auc' else ''}")
    if monitor_key == "val_pr_auc_loc_mean":       # --select_on per_location_pr_auc
        axes[1].plot(epochs, [r.get("val_pr_auc_loc_mean", float("nan")) for r in history],
                     color="#4CAF50", linestyle="--", label="per-location mean (monitor)")
        axes[1].plot([], [], color="#4CAF50", label="pooled")
        axes[1].legend()
    axes[1].set_xlabel("Epoch"); axes[1].set_ylim(0, 1); axes[1].grid(True, alpha=0.3)

    # AUROC alongside
    axes[2].plot(epochs, [r.get("val_auroc", float("nan")) for r in history], color="#9C27B0")
    axes[2].set_title("Val AUROC")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylim(0, 1); axes[2].grid(True, alpha=0.3)

    plt.suptitle("Stage 3 — CNN Training Curves", fontsize=13)
    plt.tight_layout()
    plt.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Loss curves saved: %s", out)


def write_log_csv(history: list[dict], path: Path) -> None:
    # Use union of all keys across rows (different epochs may differ on
    # NaN-only ranking metrics in edge cases)
    all_keys = sorted({k for r in history for k in r.keys()})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        for r in history:
            writer.writerow(r)


@torch.no_grad()
def validate_per_location(model, loss_fn, device, batch_size, num_workers, val_records, dataset_cls,
                          on_logits: bool = False):
    """Per-location val metrics so we can see whether val locations agree.

    on_logits must match the loss (--loss_on_logits): a logits loss fed probabilities
    would log wrong per-location val losses."""
    by_alias = {}
    for rec in val_records:
        by_alias.setdefault(rec["alias"], []).append(rec)

    per_loc = {}
    for alias, recs in by_alias.items():
        ds = dataset_cls(recs, split="val")
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
        m = validate_one_epoch(model, loader, loss_fn, device,
                               compute_ranking_metrics=True, on_logits=on_logits)
        per_loc[alias] = m
        log.info("    [val:%-20s n=%4d] recall=%.3f prec=%.3f f1=%.3f "
                 "mIoU=%.3f pr_auc=%.3f auroc=%.3f",
                 alias, len(recs), m["hazard_recall"], m["hazard_precision"],
                 m["hazard_f1"], m["mIoU"],
                 m.get("pr_auc", float("nan")),
                 m.get("auroc",  float("nan")))
    return per_loc


# ---------------------------------------------------------------------------
# Main training
# ---------------------------------------------------------------------------

def _is_better(new: float, best: float, mode: str) -> bool:
    """Compare with NaN-safety."""
    if math.isnan(new):
        return False
    if math.isnan(best):
        return True
    return new > best if mode == "max" else new < best


def train_cnn(init_mode: str = "mae", resume: bool = False, device_str: str = "auto",
              target: str = "legacy", manifest_train=None, manifest_val=None,
              exclude_locations=(), run_name: str | None = None, seed: int | None = None,
              max_train_tiles: int | None = None, max_val_tiles: int | None = None,
              max_epochs: int | None = None, encoder_lr: float = RECIPE_DEFAULTS["encoder_lr"],
              loss_on_logits: bool = False, aux_risk_weight: float = 0.0,
              select_on: str = "pooled_pr_auc", mae_checkpoint: str | None = None,
              periodic_every: int | None = None, arch: str = ARCH, momo_weights: str | None = None,
              decoder_lr: float = DECODER_LR, layer_decay: float = 1.0, batch_size: int | None = None,
              grad_accum: int = 1) -> None:

    # Flag and MAE-path errors are raised before any output file (incl. the text log) exists.
    check_recipe_flags(target, init_mode, loss_on_logits, aux_risk_weight, mae_checkpoint, periodic_every,
                       encoder_lr=encoder_lr, arch=arch, momo_weights=momo_weights, decoder_lr=decoder_lr,
                       layer_decay=layer_decay, batch_size=batch_size, grad_accum=grad_accum)
    monitor_for(select_on)
    cfg = load_config(CONFIG_PATH)
    mae_ckpt = resolve_mae_checkpoint(mae_checkpoint, cfg) if init_mode == "mae" else None
    mae_meta = check_mae_v2_export(mae_ckpt) if mae_checkpoint is not None else None
    is_momo = arch == MOMO_ARCH
    momo_path = resolve_momo_weights(momo_weights) if is_momo else None
    init_record = "momo_weights" if is_momo else init_mode      # run_meta / checkpoint init_mode

    paths = resolve_run_paths(run_name)
    check_outputs_free(paths, resume)
    if paths.text_log is not None:
        paths.text_log.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(paths.text_log, mode="a" if resume else "w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        logging.getLogger().addHandler(fh)

    generator = seed_everything(seed)

    train_cfg = cfg.get("training", {})
    loss_cfg  = cfg.get("loss", {})
    dl_cfg    = cfg.get("dataloader", {})
    ckpt_cfg  = cfg.get("checkpoints", {})
    es_cfg    = cfg.get("early_stopping", {})

    LR            = float(train_cfg.get("lr", 1e-4))
    WEIGHT_DECAY  = float(train_cfg.get("weight_decay", 1e-4))
    CFG_BATCH     = int(train_cfg.get("batch_size", 8))
    BATCH_SIZE    = CFG_BATCH if batch_size is None else int(batch_size)
    MAX_EPOCHS    = int(train_cfg.get("max_epochs", 60))
    GRAD_CLIP     = float(train_cfg.get("grad_clip", 1.0))
    USE_AMP       = bool(train_cfg.get("use_amp", True))
    PATIENCE      = int(es_cfg.get("patience", 10))
    if select_on == "pooled_pr_auc":    # E019: monitor from the config (val_pr_auc)
        MONITOR      = str(es_cfg.get("monitor", monitor_for(select_on)))
        MONITOR_MODE = str(es_cfg.get("mode", "max"))
    else:
        MONITOR      = monitor_for(select_on)
        MONITOR_MODE = "max"
    NUM_WORKERS   = int(dl_cfg.get("num_workers", 1))
    PERIODIC_N    = int(ckpt_cfg.get("periodic_every", 1)) if periodic_every is None else int(periodic_every)
    HAZARD_TH     = float(loss_cfg.get("hazard_threshold", 0.7))
    # --max_epochs only stops the loop early (smoke runs); the LR schedule keeps MAX_EPOCHS.
    LAST_EPOCH    = MAX_EPOCHS if max_epochs is None else min(MAX_EPOCHS, int(max_epochs))

    # --- Device ---
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    log.info("Device: %s", device)

    env = environment_info(device)
    log.info("Environment: %s", env)
    log.info("Run: name=%s (prefix %s) | seed=%s | resume=%s | outputs: best=%s latest=%s "
             "log_csv=%s results=%s text_log=%s",
             run_name, paths.prefix, seed, resume, paths.best, paths.latest,
             paths.log_csv, paths.results_dir, paths.text_log)

    paths.ckpt_dir.mkdir(parents=True, exist_ok=True)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    paths.log_csv.parent.mkdir(parents=True, exist_ok=True)

    # --- Data ---
    log.info("Loading datasets (target=%s)...", target)
    train_ds, val_ds, dataset_cls, data_info = build_datasets(
        target, manifest_train, manifest_val, list(exclude_locations), max_train_tiles, max_val_tiles,
        keep_soft_risk=aux_risk_weight > 0)
    for alias, n in data_info["excluded_tiles"].items():
        log.info("  Excluded train location %-22s %5d tiles", alias, n)
    if target == "v3":
        data_info["val_prevalence_measured"] = measure_target_prevalence(
            val_ds, HAZARD_TH, BATCH_SIZE, NUM_WORKERS)
        if abs(data_info["val_prevalence_measured"] - data_info["val_prevalence_manifest"]) > 1e-3:
            raise RuntimeError(
                f"val target prevalence as fed to the loss ({data_info['val_prevalence_measured']:.4f}) "
                f"differs from the manifest hazard share ({data_info['val_prevalence_manifest']:.4f}): "
                f"wrong target or validity mask")
    log.info("DATA | target=%s | manifests: train=%s val=%s | train: %d tiles / %d locations "
             "(%d before exclusion) | val: %d tiles / %d locations | positive-pixel prevalence: "
             "train=%s (manifest) val=%s (manifest) / %s (measured on the loss target)",
             target, data_info.get("manifest_train", "-"), data_info.get("manifest_val", "-"),
             data_info["train_tiles"], data_info["train_locations"],
             data_info["train_tiles_before_exclusion"],
             data_info["val_tiles"], data_info["val_locations"],
             f"{data_info['train_prevalence_manifest']:.4f}" if "train_prevalence_manifest" in data_info else "n/a",
             f"{data_info['val_prevalence_manifest']:.4f}" if "val_prevalence_manifest" in data_info else "n/a",
             f"{data_info['val_prevalence_measured']:.4f}" if "val_prevalence_measured" in data_info else "n/a")

    input_factor = input_factor_of(arch)
    check_input_factor(train_ds.records, input_factor)
    check_input_factor(val_ds.records, input_factor)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              drop_last=True, persistent_workers=NUM_WORKERS > 0,
                              generator=generator)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              persistent_workers=NUM_WORKERS > 0)

    log.info("Train: %d tiles  |  Val: %d tiles", len(train_ds), len(val_ds))

    run_meta = {
        "run_name": run_name, "target": target, "seed": seed, "init_mode": init_record,
        "exclude_locations": list(exclude_locations),
        "manifest_train": data_info.get("manifest_train"), "manifest_val": data_info.get("manifest_val"),
        "max_train_tiles": max_train_tiles, "max_val_tiles": max_val_tiles, "max_epochs": max_epochs,
        # recipe v2 (D043); all of these must match on --resume (see RECIPE_DEFAULTS)
        "encoder_lr": encoder_lr, "loss_on_logits": loss_on_logits, "aux_risk_weight": aux_risk_weight,
        "select_on": select_on, "mae_checkpoint": portable_path(mae_ckpt),   # root-relative posix
        "arch": arch,
        # MOMO (D045); must match on --resume too
        "momo_weights": portable_path(momo_path), "decoder_lr": decoder_lr, "layer_decay": layer_decay,
        "batch_size": BATCH_SIZE, "grad_accum": grad_accum,
        "input_factor": input_factor,
        "periodic_every": PERIODIC_N,     # informational; may change on --resume
    }
    log.info("Recipe: arch=%s | encoder_lr=%g decoder_lr=%g layer_decay=%g | loss_on_logits=%s | "
             "aux_risk_weight=%g | select_on=%s (monitor %s, %s) | mae_checkpoint=%s | momo_weights=%s | "
             "batch_size=%d grad_accum=%d | periodic_every=%d",
             arch, encoder_lr, decoder_lr, layer_decay, loss_on_logits, aux_risk_weight, select_on, MONITOR,
             MONITOR_MODE, run_meta["mae_checkpoint"], run_meta["momo_weights"], BATCH_SIZE, grad_accum,
             PERIODIC_N)
    n_micro = len(train_loader)
    log.info("Train: %d batches of %d per epoch -> %d optimiser steps (grad_accum %d, %d leftover "
             "micro-batch(es) discarded per epoch)", n_micro, BATCH_SIZE, n_micro // grad_accum, grad_accum,
             n_micro % grad_accum)
    meta_name = "run_meta.json" if not resume else f"run_meta_resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(paths.results_dir / meta_name, "w", encoding="utf-8") as f:
        json.dump({**run_meta, "resume": resume, "argv": sys.argv, "config": cfg,
                   "environment": env, "data": data_info,
                   "code_state": "uncommitted working tree (see git status)",
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2, default=str)

    # --- Model --- (mae_ckpt was resolved and checked to exist at the top)
    aux_risk = aux_risk_weight > 0
    if is_momo:
        from src.models.momo_seg import MomoSegmenter        # lazy: timm / einops (momo env)
        model = MomoSegmenter(str(momo_path))
        log.info("MOMO ViT-B/16 + UNetFormer from %s: missing %s, %d unexpected (MAE decoder) keys",
                 run_meta["momo_weights"], model.load_report["missing"], len(model.load_report["unexpected"]))
    elif init_mode == "mae":
        model = build_risk_model(mae_checkpoint=mae_ckpt, aux_risk=aux_risk, input_factor=input_factor)
        if mae_meta is not None:
            log.info("MAE v2 export: run %s, epoch %s", (mae_meta.get("run_meta") or {}).get("run_name"),
                     mae_meta.get("epoch"))
    elif init_mode == "imagenet":
        model = build_risk_model(pretrained_imagenet=True, aux_risk=aux_risk, input_factor=input_factor)
        log.info("Ablation: ImageNet pretrained init")
    else:
        model = build_risk_model(aux_risk=aux_risk, input_factor=input_factor)
        log.info("Ablation: Random init")
    model = model.to(device)

    # --- Loss (factory picks focal_tv or bce_dice_tv from config) ---
    loss_fn = build_loss(cfg, on_logits=loss_on_logits)
    log.info("Loss: %s on_logits=%s  (config: %s)", type(loss_fn).__name__, loss_on_logits,
             {k: v for k, v in loss_cfg.items()})

    # --- Optimizer & Scheduler ---
    # Differential LRs: encoder at --encoder_lr (default 1e-5, the E019 value), decoder (and
    # aux head) at DECODER_LR = 1e-3. The small encoder LR was chosen to protect an
    # MAE-pretrained encoder, but the MAE stage is defective (docs/mae_audit.md), so it is a
    # flag now (recipe v2: 1e-4). NOTE: this overrides train_cfg.lr — that field is currently
    # unused. Report these LRs in the methodology section.
    # MOMO: layer-wise decayed ViT groups + decoder group; cosine to eta_min 0 (eta_min_for).
    if is_momo:
        optimizer = build_momo_optimizer(model, encoder_lr, decoder_lr, layer_decay)
        enc_groups = [g for g in optimizer.param_groups if g["layer_id"] is not None]
        log.info("Optimiser: %d encoder groups (lr %.3g .. %.3g) + %d decoder groups (lr %g); weight decay "
                 "%g (0 for ndim <= 1, pos_embed, cls_token; configs/cnn.yaml weight_decay not used)",
                 len(enc_groups), min(g["lr"] for g in enc_groups), max(g["lr"] for g in enc_groups),
                 len(optimizer.param_groups) - len(enc_groups), decoder_lr, MOMO_WEIGHT_DECAY)
    else:
        optimizer = build_optimizer(model, encoder_lr, WEIGHT_DECAY, decoder_lr=decoder_lr)
    scheduler = build_scheduler(optimizer, MAX_EPOCHS, eta_min_for(arch))

    # --- AMP scaler ---
    scaler = torch.amp.GradScaler('cuda') if USE_AMP and device.type == "cuda" else None

    # --- Resume ---
    start_epoch = 1
    best_metric = float("nan")
    no_improve  = 0
    history: list[dict] = []

    latest_ckpt = paths.latest
    if resume:
        log.info("Resuming from %s (RNG state is NOT restored; epochs after the resume are "
                 "not bit-identical to an uninterrupted run)", latest_ckpt)
        ckpt = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
        # a run_meta from before --mae_checkpoint: the MAE init was the config path
        # a run_meta from before --batch_size: the batch size was the config's
        missing = {"batch_size": CFG_BATCH}
        if init_mode == "mae":     # a run_meta from before --mae_checkpoint: the MAE init was the config path
            missing["mae_checkpoint"] = portable_path(_mae_path(None, cfg))
        check_resume_matches(ckpt.get("run_meta"), run_meta, missing_defaults=missing)
        load_model_state(model, ckpt)           # re-attaches ckpt["aux_head"] when present
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric",
                       ckpt.get("best_miou",
                        ckpt.get("best_recall", float("nan"))))
        no_improve  = ckpt.get("no_improve", 0)
        history     = ckpt.get("history", [])
        log.info("Resumed from epoch %d, best %s=%.4f",
                 start_epoch - 1, MONITOR, best_metric)
        if no_improve >= PATIENCE:
            # the run had already early-stopped (it died before "training complete"):
            # training another epoch could overwrite best, so only the final outputs are written
            log.info("Already early-stopped at epoch %d (no improvement for %d epochs); "
                     "skipping training.", start_epoch - 1, no_improve)
            start_epoch = LAST_EPOCH + 1

    # --- Training loop ---
    log.info("=" * 60)
    log.info("Stage 3 CNN Training: arch=%s, init=%s, epochs=%d (loop stops after %d), batch=%d x accum %d, "
             "monitor=%s (%s)", arch, init_record, MAX_EPOCHS, LAST_EPOCH, BATCH_SIZE, grad_accum,
             MONITOR, MONITOR_MODE)
    log.info("=" * 60)

    for epoch in range(start_epoch, LAST_EPOCH + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn,
                                        device, GRAD_CLIP, scaler,
                                        on_logits=loss_on_logits, aux_weight=aux_risk_weight,
                                        grad_accum=grad_accum)
        t_train = time.time() - t0
        # Health stop before this epoch touches any checkpoint. "loss" excludes the weighted
        # aux term (reported as "aux"), so the optimised sum is checked.
        check_train_loss_finite(epoch, train_metrics["loss"] + train_metrics.get("aux", 0.0))
        # per_location only adds logged columns; the pooled metrics are unchanged by it.
        val_metrics   = validate_one_epoch(model, val_loader, loss_fn, device,
                                           hazard_threshold=HAZARD_TH,
                                           compute_ranking_metrics=True,
                                           on_logits=loss_on_logits, per_location=True)
        scheduler.step()

        elapsed = time.time() - t0
        if device.type == "cuda":
            log.info("Epoch %02d: peak GPU memory %.0f MiB (torch.cuda.max_memory_allocated); val %.1fs "
                     "for %d tiles", epoch, torch.cuda.max_memory_allocated(device) / 2 ** 20,
                     elapsed - t_train, len(val_ds))
        val_pr_auc = val_metrics.get("pr_auc", float("nan"))
        val_auroc  = val_metrics.get("auroc",  float("nan"))
        val_recall = val_metrics.get("hazard_recall", float("nan"))
        val_miou   = val_metrics.get("mIoU", float("nan"))
        val_loc    = val_metrics.get("pr_auc_loc_mean", float("nan"))
        n_fin      = val_metrics.get("n_loc_finite")
        if n_fin is not None and n_fin < data_info["val_locations"]:
            log.warning("Epoch %02d: val_pr_auc_loc_mean averages %d of %d val locations "
                        "(the rest have a NaN PR-AUC: single-class or absent in the kept pixels)",
                        epoch, n_fin, data_info["val_locations"])

        log.info(
            "Epoch %02d/%d | train_loss=%.4f | val_loss=%.4f | "
            "val_pr_auc=%.4f val_pr_auc_loc_mean=%.4f val_auroc=%.4f val_recall=%.4f val_mIoU=%.4f "
            "| %.1fs (train %.1fs)",
            epoch, MAX_EPOCHS,
            train_metrics["loss"], val_metrics["loss"],
            val_pr_auc, val_loc, val_auroc, val_recall, val_miou, elapsed, t_train,
        )

        # Record (flat dict of scalars — generic over loss components)
        row = {"epoch": epoch, "init": init_record,
               "train_loss": train_metrics["loss"],
               "val_loss":   val_metrics["loss"]}
        for k, v in train_metrics.items():
            if k not in ("loss", "total"):
                row[f"train_{k}"] = v
        row.update(flatten_val_metrics(val_metrics))
        history.append(row)

        # --- Best checkpoint (by the --select_on monitor) ---
        monitor_value = row.get(MONITOR, float("nan"))
        if _is_better(monitor_value, best_metric, MONITOR_MODE):
            best_metric = monitor_value
            no_improve  = 0
            best_path   = paths.best
            atomic_torch_save({
                **model_checkpoint_state(model),     # "model" (no aux keys) [+ "aux_head"]
                "epoch": epoch,
                "monitor": MONITOR,
                "best_metric": best_metric,
                "val_metrics": val_metrics,
                "init_mode": init_record,
                "run_meta": run_meta,
            }, str(best_path))
            log.info("  ✓ New best checkpoint (%s=%.4f)", MONITOR, best_metric)
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == LAST_EPOCH:
            log.info("  Per-location val:")
            validate_per_location(model, loss_fn, device, BATCH_SIZE, NUM_WORKERS,
                                  val_ds.records, dataset_cls, on_logits=loss_on_logits)

        # --- Periodic checkpoint (power-cut insurance; --periodic_every 0 = none) ---
        if is_periodic_epoch(epoch, PERIODIC_N, LAST_EPOCH):
            periodic_path = paths.epoch_ckpt(epoch)
            atomic_torch_save({
                **model_checkpoint_state(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_metric": best_metric,
                "monitor": MONITOR,
                "no_improve": no_improve,
                "history": history,
                "run_meta": run_meta,
            }, str(periodic_path))

        # --- Latest (always written, for resume) ---
        atomic_torch_save({
            **model_checkpoint_state(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "monitor": MONITOR,
            "no_improve": no_improve,
            "history": history,
            "run_meta": run_meta,
        }, str(latest_ckpt))

        # CSV log rewritten every epoch (the full history is also in <prefix>_latest.pt)
        write_log_csv(history, paths.log_csv)

        # --- Prediction visualisation every 10 epochs ---
        if epoch % 10 == 0 or epoch == LAST_EPOCH:
            save_prediction_samples(model, val_ds, device, epoch, paths.pred_dir,
                                    target_title="Target (v3 hazard)" if target == "v3"
                                    else "Target (DEM risk)", n=5)

        # --- Early stopping ---
        if no_improve >= PATIENCE:
            log.info("Early stopping: no improvement in %s for %d epochs.",
                     MONITOR, PATIENCE)
            break

    # --- Final outputs ---
    save_loss_curves(history, monitor_key=MONITOR, out=paths.loss_curve)

    if history:
        write_log_csv(history, paths.log_csv)
    log.info("Training log: %s", paths.log_csv)

    log.info("=" * 60)
    log.info("Stage 3 training complete.")
    log.info("  Best %s             : %.4f", MONITOR, best_metric)
    log.info("  Best checkpoint        : %s", paths.best)
    log.info("  Used by Stage 4 (fusion) and Stage 5 (graph).")
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _comma_list(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 — CNN Risk Estimator Training")
    parser.add_argument("--init", default="mae",
                        choices=["mae", "imagenet", "random"],
                        help="Encoder init: mae (default), imagenet (ablation), random (ablation)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoints/<run prefix>_latest.pt (cnn_latest.pt without --run_name)")
    parser.add_argument("--device", default="auto", help="'auto', 'cuda', or 'cpu'")
    parser.add_argument("--target", default="legacy", choices=["legacy", "v3"],
                        help="legacy (default): risk > loss.hazard_threshold on data/processed/tiles; "
                             "v3: hazard_npy == 1 from the v3 manifests")
    parser.add_argument("--manifest_train", default=None,
                        help=f"train manifest for --target v3 (default {V3_MANIFEST_TRAIN.name})")
    parser.add_argument("--manifest_val", default=None,
                        help=f"val manifest for --target v3 (default {V3_MANIFEST_VAL.name})")
    parser.add_argument("--exclude_locations", type=_comma_list, default=[],
                        help="comma-separated train location aliases to drop "
                             "(clean set: 'Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307')")
    parser.add_argument("--run_name", default=None,
                        help="run-specific output names (default: the July run's cnn_* paths)")
    parser.add_argument("--seed", type=int, default=None, help="global seed (default: none, as in July)")
    parser.add_argument("--max_train_tiles", type=int, default=None, help="smoke runs: strided train subset")
    parser.add_argument("--max_val_tiles", type=int, default=None, help="smoke runs: strided val subset")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="smoke runs: stop after N epochs (the LR schedule still uses configs/cnn.yaml max_epochs)")
    parser.add_argument("--periodic_every", type=int, default=None,
                        help="per-epoch checkpoint every N epochs (default: configs/cnn.yaml "
                             "checkpoints.periodic_every = 1; 0 = none). <prefix>_latest.pt is always written")
    # Recipe v2 (D043); each default is the E019 recipe.
    parser.add_argument("--encoder_lr", type=float, default=RECIPE_DEFAULTS["encoder_lr"],
                        help="encoder LR (default 1e-5 as in E019; recipe v2: 1e-4); decoder stays 1e-3")
    parser.add_argument("--loss_on_logits", action="store_true",
                        help="focal loss on raw logits instead of clamped probabilities (recipe v2: on)")
    parser.add_argument("--aux_risk_weight", type=float, default=RECIPE_DEFAULTS["aux_risk_weight"],
                        help="weight of the auxiliary soft-risk head (default 0 = no head; recipe v2: 0.5); "
                             "> 0 needs --loss_on_logits and --target v3")
    parser.add_argument("--select_on", default=RECIPE_DEFAULTS["select_on"],
                        choices=["pooled_pr_auc", "per_location_pr_auc"],
                        help="best-checkpoint metric: pooled_pr_auc (default, val_pr_auc) or "
                             "per_location_pr_auc (val_pr_auc_loc_mean, max)")
    parser.add_argument("--mae_checkpoint", default=None,
                        help="MAE checkpoint for --init mae (default: configs/cnn.yaml model.mae_checkpoint); "
                             "a missing file is an error")
    # MOMO (D045); each default is the E019 recipe.
    parser.add_argument("--arch", default=ARCH, choices=list(ARCHS),
                        help="deeplab_mbv3 (default), deeplab_mbv3_native2 (cnn native; --target v3, --loss_on_logits) or momo_vitb16 (momo env; --init imagenet, --momo_weights, "
                             "--loss_on_logits, --periodic_every 0, no aux head; AdamW weight decay 0.05)")
    parser.add_argument("--momo_weights", default=None,
                        help="tensors-only MOMO encoder weights (checkpoints/external/momo_vitb16_tensors.pt); "
                             "required iff --arch momo_vitb16")
    parser.add_argument("--decoder_lr", type=float, default=RECIPE_DEFAULTS["decoder_lr"],
                        help="decoder (and aux head) LR (default 1e-3)")
    parser.add_argument("--layer_decay", type=float, default=RECIPE_DEFAULTS["layer_decay"],
                        help="ViT layer-wise LR decay (default 1.0 = none; MOMO 0.65); momo_vitb16 only")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="train / val batch size (default: configs/cnn.yaml training.batch_size = 8)")
    parser.add_argument("--grad_accum", type=int, default=RECIPE_DEFAULTS["grad_accum"],
                        help="optimiser step every N batches (default 1)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    train_cnn(init_mode=args.init, resume=args.resume, device_str=args.device,
              target=args.target, manifest_train=args.manifest_train, manifest_val=args.manifest_val,
              exclude_locations=args.exclude_locations, run_name=args.run_name, seed=args.seed,
              max_train_tiles=args.max_train_tiles, max_val_tiles=args.max_val_tiles,
              max_epochs=args.max_epochs, encoder_lr=args.encoder_lr,
              loss_on_logits=args.loss_on_logits, aux_risk_weight=args.aux_risk_weight,
              select_on=args.select_on, mae_checkpoint=args.mae_checkpoint,
              periodic_every=args.periodic_every, arch=args.arch, momo_weights=args.momo_weights,
              decoder_lr=args.decoder_lr, layer_decay=args.layer_decay, batch_size=args.batch_size,
              grad_accum=args.grad_accum)
