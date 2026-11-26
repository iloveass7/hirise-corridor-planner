"""
train_mae_v2.py
---------------
Stage 0 v2 (D044, E037): dense masked pretraining of the MobileNetV3-Large encoder
(src/models/mae_dense.py) on the label-free clean train tiles (src/data/ssl_tiles.py).

Design: docs/superpowers/plans/2026-10-31-mae-fix.md §3 (pinned values).
  Corpus    : tile_manifest_physical_v3_train.csv minus D010/D011 (16,345 tiles), minus the
              monitor set (every 50th tile, 327); no val / test image is read.
  Optimiser : AdamW betas (0.9, 0.95); encoder `features` at --encoder_lr (1e-4), decoder +
              mask tokens at --decoder_lr (1e-3); weight decay --weight_decay (0.05) on conv
              weights only (not BN, biases, mask tokens); --warmup_epochs (5) linear from ×0.1,
              then cosine to 1e-6 (set per epoch from lr_at); grad clip 1.0; AMP on CUDA.
  Monitor   : fixed masks (torch.Generator().manual_seed(0)), eval mode, no gradients. Logged
              only; the checkpoint is the LAST epoch (no selection on any loss).
  Drift     : ‖θ − θ_ImageNet‖ / ‖θ_ImageNet‖ over the `features` parameters (no BN buffers),
              logged as encoder_drift; and the same over the NO-decay `features` parameters only
              (BN weights/biases, conv biases), logged as encoder_drift_nodecay. AdamW's decoupled
              weight decay alone moves the decayed weights, so only the no-decay drift can show a
              frozen / disconnected encoder (ruling M5).
  Health    : health_check(history) stops the run (exit 3) on
                - a NaN/inf train or monitor loss at any epoch: the state goes to
                  <run>_latest_unhealthy.pt and <run>_latest.pt keeps the last healthy epoch (M6);
                - a monitor loss at epoch 5 not below epoch 1's, or encoder_drift_nodecay at
                  epoch 5 < 1e-4: <run>_latest.pt is written first, then the run stops.
              These are health stops, not result rules: stop and ask the owner.
  Exit codes: 0 done; 3 health stop; 5 deterministic refusal (outputs exist / run finished,
              --resume flags differ, bad flags, export check failed): retrying cannot help.

Outputs (refused if any exists, unless --resume):
  checkpoints/<run>_last.pt     encoder export (stage-3 format), written at the end
  checkpoints/<run>_latest.pt   full state, every epoch (for --resume)
  checkpoints/<run>_latest_unhealthy.pt  state of a non-finite-loss stop (never resumed from)
  data/processed/<run>_log.csv  epoch, train_loss, monitor_loss, encoder_drift,
                                encoder_drift_nodecay, lr_encoder, lr_decoder, time_s
  results/mae_v2/<run>/run_meta.json, panels_epoch_XXXX.png (every 10 epochs and the last)
  results/logs/<run>.log
--max_tiles (strided pretrain + monitor subset) is for smoke runs; the run name must contain
"smoke". On --resume the flags must match the checkpointed run (num_workers / device may change).

Run from the pa-gnn/ directory:
    python scripts/train_mae_v2.py --run_name mae_v2_s42 --epochs N [--resume]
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
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_cnn import CLEAN_TRAIN_EXCLUDE, V3_MANIFEST_TRAIN, environment_info, portable_path, seed_everything
from src.data.manifest_dataset import limit_records, location_counts
from src.data.ssl_tiles import ImageOnlyTiles, ssl_records
from src.models.mae_dense import (DenseMaskedAutoencoder, make_patch_mask, masked_input,
                                  unnormalise_with_target_stats, upsample_mask)
from src.models.risk_model import build_risk_model
from src.utils.atomic_save import atomic_torch_save

log = logging.getLogger("train_mae_v2")

MONITOR_EVERY = 50
MONITOR_MASK_SEED = 0
MIN_LR = 1e-6
WARMUP_START = 0.1
GRAD_CLIP = 1.0
BETAS = (0.9, 0.95)
PANEL_EVERY = 10
N_PANEL_TILES = 4
HEALTH_EPOCH = 5            # end of warm-up: the monitor / drift health checks read this epoch
MIN_DRIFT_NODECAY = 1e-4    # ruling M5: epoch-5 stop on the no-decay drift (weight decay cannot fake it)
EXIT_HEALTH_STOP = 3
EXIT_FATAL = 5              # deterministic refusal: scripts/run_mae_v2.sh does not retry it
DONE_MARKER = "MAE v2 pretraining complete."     # scripts/run_mae_v2.sh greps the log for it

LOG_COLUMNS = ["epoch", "train_loss", "monitor_loss", "encoder_drift", "encoder_drift_nodecay",
               "lr_encoder", "lr_decoder", "time_s"]
# Flags that must match on --resume (everything that changes data, model, schedule or masks).
_RESUME_MUST_MATCH = ("epochs", "batch_size", "encoder_lr", "decoder_lr", "weight_decay", "warmup_epochs",
                      "mask_ratio", "mask_patch", "seed", "max_tiles", "manifest", "exclude_locations",
                      "monitor_every")
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


# ---------------------------------------------------------------------------
# Paths and guards
# ---------------------------------------------------------------------------

class FatalRunError(Exception):
    """A deterministic refusal: the same command fails the same way, so the runner must not
    retry it (main() exits EXIT_FATAL)."""


class RunRefused(FatalRunError, FileExistsError):
    """Outputs exist (fresh start) or the run is already finished (--resume with <run>_last.pt)."""


class ResumeMismatch(FatalRunError, ValueError):
    """--resume flags differ from the checkpointed run."""


class ArgsRefused(FatalRunError, ValueError):
    """Bad flag values."""


class ExportCheckError(FatalRunError, RuntimeError):
    """The encoder export does not load the trained tensors into RiskEstimator."""


@dataclass(frozen=True)
class MaeRunPaths:
    """Every file a MAE v2 run writes."""
    run: str
    last: Path
    latest: Path
    log_csv: Path
    results_dir: Path
    text_log: Path

    def panel(self, epoch: int) -> Path:
        return self.results_dir / f"panels_epoch_{epoch:04d}.png"

    @property
    def latest_unhealthy(self) -> Path:
        """State of a non-finite-loss stop; <run>_latest.pt keeps the last healthy epoch (M6)."""
        return self.latest.with_name(f"{self.run}_latest_unhealthy.pt")


def resolve_paths(run_name: str, root: Path = PROJECT_ROOT) -> MaeRunPaths:
    if not run_name or not _RUN_NAME_RE.match(run_name):
        raise ArgsRefused(f"invalid run name: {run_name!r}")
    root = Path(root)
    return MaeRunPaths(run_name,
                       root / "checkpoints" / f"{run_name}_last.pt",
                       root / "checkpoints" / f"{run_name}_latest.pt",
                       root / "data" / "processed" / f"{run_name}_log.csv",
                       root / "results" / "mae_v2" / run_name,
                       root / "results" / "logs" / f"{run_name}.log")


def check_outputs_free(paths: MaeRunPaths, resume: bool) -> None:
    """Refuse to start over existing outputs; --resume needs <run>_latest.pt and no <run>_last.pt
    (a run with an encoder export is finished)."""
    if resume:
        if not paths.latest.exists():
            raise FileNotFoundError(f"--resume given but {paths.latest} does not exist")
        if paths.last.exists():
            raise RunRefused(f"{paths.last} exists: run '{paths.run}' is finished")
        return
    existing = [p for p in (paths.last, paths.latest, paths.latest_unhealthy, paths.log_csv, paths.text_log)
                if p.exists()]
    if paths.results_dir.is_dir() and any(paths.results_dir.iterdir()):
        existing.append(paths.results_dir)
    if existing:
        shown = "\n  ".join(str(p) for p in existing)
        raise RunRefused(f"refusing to overwrite {len(existing)} existing output(s) of run "
                         f"'{paths.run}':\n  {shown}\nPick a new --run_name, or pass --resume.")


def check_args(args: argparse.Namespace) -> None:
    """Refuse flag values that would fail late or be silently wrong."""
    resolve_paths(args.run_name)
    if args.max_tiles is not None:
        if "smoke" not in args.run_name:
            raise ArgsRefused(f"--max_tiles is for smoke runs: the run name must contain 'smoke' "
                             f"(got {args.run_name!r})")
        if args.max_tiles < 1:
            raise ArgsRefused(f"--max_tiles must be >= 1, got {args.max_tiles}")
    for k in ("epochs", "batch_size"):
        if getattr(args, k) < 1:
            raise ArgsRefused(f"--{k} must be >= 1, got {getattr(args, k)}")
    if args.warmup_epochs < 0 or args.num_workers < 0:
        raise ArgsRefused("--warmup_epochs and --num_workers must be >= 0")
    for k in ("encoder_lr", "decoder_lr"):
        v = getattr(args, k)
        if not math.isfinite(v) or v <= 0:
            raise ArgsRefused(f"--{k} must be finite and > 0, got {v}")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ArgsRefused(f"--weight_decay must be finite and >= 0, got {args.weight_decay}")
    if not 0.0 < args.mask_ratio < 1.0:
        raise ArgsRefused(f"--mask_ratio must be in (0, 1), got {args.mask_ratio}")
    if args.mask_patch <= 0 or args.mask_patch % 32 or 512 % args.mask_patch:
        raise ArgsRefused(f"--mask_patch must be a multiple of 32 that divides 512, got {args.mask_patch}")


def run_meta_from_args(args: argparse.Namespace, manifest: Path = V3_MANIFEST_TRAIN,
                       exclude=tuple(CLEAN_TRAIN_EXCLUDE)) -> dict:
    return {"run_name": args.run_name, "epochs": args.epochs, "batch_size": args.batch_size,
            "encoder_lr": args.encoder_lr, "decoder_lr": args.decoder_lr,
            "weight_decay": args.weight_decay, "warmup_epochs": args.warmup_epochs,
            "mask_ratio": args.mask_ratio, "mask_patch": args.mask_patch, "seed": args.seed,
            "max_tiles": args.max_tiles, "manifest": portable_path(manifest),
            "exclude_locations": sorted(exclude), "monitor_every": MONITOR_EVERY,
            "num_workers": args.num_workers, "device": args.device,
            "betas": list(BETAS), "min_lr": MIN_LR, "grad_clip": GRAD_CLIP,
            "imagenet_init": True, "checkpoint_rule": "last epoch, no selection (D044)"}


def check_resume_matches(saved_meta: dict | None, current_meta: dict) -> None:
    if saved_meta is None:
        raise ResumeMismatch("checkpoint has no run_meta; cannot verify the resume flags")
    diff = {k: (saved_meta.get(k), current_meta.get(k)) for k in _RESUME_MUST_MATCH
            if saved_meta.get(k) != current_meta.get(k)}
    if diff:
        raise ResumeMismatch(f"--resume flags differ from the checkpointed run (saved, now): {diff}")


# ---------------------------------------------------------------------------
# Optimiser, schedule, drift, health
# ---------------------------------------------------------------------------

def param_groups_no_decay(model: DenseMaskedAutoencoder, encoder_lr: float = 1e-4,
                          decoder_lr: float = 1e-3, weight_decay: float = 0.05) -> list[dict]:
    """AdamW groups: {encoder `features`, decoder + mask tokens} × {decay, no decay}.

    No decay for parameters with ndim <= 1 (BN weights/biases, conv biases) and the mask
    tokens. Every parameter is in exactly one group; "base_lr" is kept for lr_at.
    """
    token_ids = {id(t) for t in model.mask_tokens}
    groups = []
    for name, lr, params in (("encoder", encoder_lr, list(model.features.parameters())),
                             ("decoder", decoder_lr,
                              list(model.decoder.parameters()) + list(model.mask_tokens))):
        decay = [p for p in params if p.ndim > 1 and id(p) not in token_ids]
        no_decay = [p for p in params if p.ndim <= 1 or id(p) in token_ids]
        for suffix, ps, wd in (("decay", decay, weight_decay), ("no_decay", no_decay, 0.0)):
            if ps:
                groups.append({"name": f"{name}_{suffix}", "params": ps, "lr": lr, "base_lr": lr,
                               "weight_decay": wd})
    covered = [id(p) for g in groups for p in g["params"]]
    if len(covered) != len(set(covered)) or set(covered) != {id(p) for p in model.parameters()}:
        raise RuntimeError("parameter groups do not cover every parameter exactly once")
    return groups


def lr_at(epoch: int, base_lr: float, epochs: int, warmup_epochs: int, min_lr: float = MIN_LR) -> float:
    """LR for 1-based `epoch`: linear warm-up from ×0.1 over warmup_epochs (as LinearLR(0.1, warmup)),
    then cosine from base_lr towards min_lr over the remaining epochs (as CosineAnnealingLR)."""
    if epoch <= warmup_epochs:
        return base_lr * (WARMUP_START + (1.0 - WARMUP_START) * (epoch - 1) / warmup_epochs)
    span = max(epochs - warmup_epochs, 1)
    t = (epoch - warmup_epochs - 1) / span
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * t))


def features_reference(model: DenseMaskedAutoencoder) -> dict:
    """Copy of the `features` parameters (weights and biases, no BN buffers) at start = ImageNet."""
    return {n: p.detach().clone() for n, p in model.features.named_parameters()}


def _relative_drift(pairs, ref_state: dict) -> float:
    num = den = 0.0
    for n, p in pairs:
        r = ref_state[n].to(p.device, torch.float64)
        num += float(((p.double() - r) ** 2).sum())
        den += float((r ** 2).sum())
    return math.sqrt(num) / math.sqrt(den) if den > 0 else float("nan")


@torch.no_grad()
def encoder_drift(model: DenseMaskedAutoencoder, ref_state: dict) -> float:
    """‖θ − θ_ref‖ / ‖θ_ref‖ over the `features` parameters only (BN running buffers excluded).
    Includes the decayed conv weights, which AdamW's decoupled decay moves even without a gradient."""
    return _relative_drift(model.features.named_parameters(), ref_state)


@torch.no_grad()
def encoder_drift_nodecay(model: DenseMaskedAutoencoder, ref_state: dict) -> float:
    """Relative L2 drift over the NO-decay `features` parameters only: the ndim <= 1 ones (BN
    weights/biases, conv biases), i.e. the encoder part of param_groups_no_decay's wd=0 group.
    With weight decay off these move only through gradient steps, so a frozen or disconnected
    encoder gives exactly 0 (ruling M5)."""
    return _relative_drift(((n, p) for n, p in model.features.named_parameters() if p.ndim <= 1), ref_state)


def nonfinite_reason(history: list[dict]) -> str | None:
    """A NaN / inf train or monitor loss at any epoch (ruling M6, minor 3), else None."""
    for r in history:
        for k in ("train_loss", "monitor_loss"):
            if not math.isfinite(float(r[k])):
                return f"{k.replace('_', ' ')} is {r[k]} at epoch {r['epoch']}"
    return None


def health_check(history: list[dict]) -> str | None:
    """Reason to stop and ask the owner, or None (§3 health stops; not result rules).

    - the train or monitor loss is NaN or inf at any epoch (nonfinite_reason);
    - once epoch 5 exists: its monitor loss is not below epoch 1's;
    - once epoch 5 exists: its encoder_drift_nodecay is < 1e-4 (the encoder is not moving;
      ruling M5 — encoder_drift is logged only, weight decay alone moves it).
    """
    reason = nonfinite_reason(history)
    if reason:
        return reason
    by_epoch = {int(r["epoch"]): r for r in history}
    if HEALTH_EPOCH in by_epoch and 1 in by_epoch:
        m1, m5 = float(by_epoch[1]["monitor_loss"]), float(by_epoch[HEALTH_EPOCH]["monitor_loss"])
        if not m5 < m1:
            return f"monitor loss at epoch {HEALTH_EPOCH} ({m5:.6f}) is not below epoch 1's ({m1:.6f})"
    if HEALTH_EPOCH in by_epoch:
        d5 = float(by_epoch[HEALTH_EPOCH]["encoder_drift_nodecay"])
        if not d5 >= MIN_DRIFT_NODECAY:
            return (f"encoder_drift_nodecay at epoch {HEALTH_EPOCH} is {d5:.3g} < {MIN_DRIFT_NODECAY:g}: "
                    f"the encoder is not moving")
    return None


# ---------------------------------------------------------------------------
# Epoch loops
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, scaler, device, use_amp: bool) -> float:
    """Mean step loss over the epoch (NaN/inf steps included, so health_check sees them)."""
    model.train()
    losses, block = [], []
    for step, x in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss, _, _ = model(x)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
        block.append(losses[-1])
        if len(block) == 20:
            log.info("    steps %5d-%5d | mean train loss %.4f", step - 19, step, sum(block) / 20)
            block = []
    if block:
        log.info("    steps %5d-%5d | mean train loss %.4f", len(losses) - len(block) + 1, len(losses),
                 sum(block) / len(block))
    return sum(losses) / len(losses) if losses else float("nan")


@torch.no_grad()
def monitor_loss(model, loader, masks: torch.Tensor, device, use_amp: bool) -> float:
    """Tile-weighted mean loss on the monitor set with its fixed masks; eval mode, no gradients."""
    model.eval()
    total, n, offset = 0.0, 0, 0
    for x in loader:
        b = x.shape[0]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss, _, _ = model(x.to(device), masks[offset:offset + b].to(device))
        total += float(loss) * b
        n += b
        offset += b
    return total / max(n, 1)


@torch.no_grad()
def save_panels(model, monitor_ds, masks: torch.Tensor, device, epoch: int, out: Path, mask_patch: int) -> None:
    """original | masked input | input with the masked patches replaced by the prediction.

    The prediction is un-normalised with the TARGET patch's own mean/std, so brightness comes
    from the truth: the panel shows spatial structure only (audit A5), and says so.
    """
    model.eval()
    k = min(N_PANEL_TILES, len(monitor_ds))
    x = torch.stack([monitor_ds[i] for i in range(k)]).to(device)
    m = masks[:k].to(device)
    _, pred, _ = model(x, m)
    up = upsample_mask(m, x.shape[-1])
    composite = torch.where(up, unnormalise_with_target_stats(pred, x, mask_patch).clamp(0, 1), x)
    shown = masked_input(x, m)
    fig, axes = plt.subplots(k, 3, figsize=(12, 4 * k), squeeze=False)
    titles = ("original", "masked input (visible-mean fill)",
              "masked patches = prediction\n(un-normalised with the TRUE patch mean/std:\nstructure only, brightness from the truth)")
    for row in range(k):
        for col, img in enumerate((x[row, 0], shown[row, 0], composite[row, 0])):
            ax = axes[row][col]
            ax.imshow(img.float().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_title(titles[col] if row == 0 else "", fontsize=9)
            ax.axis("off")
    plt.suptitle(f"MAE v2 monitor tiles, epoch {epoch}", fontsize=12)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=100, bbox_inches="tight")
    plt.close()
    log.info("Panels saved: %s", out)


def write_log_csv(history: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        w.writeheader()
        for r in history:
            w.writerow({k: r[k] for k in LOG_COLUMNS})
    os.replace(tmp, path)


def verify_export(path: Path, model: DenseMaskedAutoencoder) -> None:
    """Load the export through the stage-3 factory and check it holds exactly the trained tensors."""
    r = build_risk_model(mae_checkpoint=path)
    rs = r.features.state_dict()
    bad = [k for k, v in model.features.state_dict().items() if not torch.equal(rs[k], v.detach().cpu())]
    if bad:
        raise ExportCheckError(f"{path} does not load the trained encoder into RiskEstimator: {bad[:5]}")
    log.info("Export check: %s loads into RiskEstimator with all %d features tensors identical",
             path.name, len(rs))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace, root: Path = PROJECT_ROOT, manifest: Path = V3_MANIFEST_TRAIN,
          exclude=tuple(CLEAN_TRAIN_EXCLUDE)) -> None:
    """One run. root / manifest / exclude exist for the synthetic CPU test only; the defaults are
    the §3 corpus and the project's output directories."""
    check_args(args)                                   # before any output file exists
    paths = resolve_paths(args.run_name, root)
    check_outputs_free(paths, args.resume)

    paths.text_log.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(paths.text_log, mode="a" if args.resume else "w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s",
                                      datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(fh)
    try:
        _train(args, paths, Path(manifest), list(exclude))
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()


def _train(args: argparse.Namespace, paths: MaeRunPaths, manifest: Path, exclude: list) -> None:
    generator = seed_everything(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto"
                          else args.device)
    use_amp = device.type == "cuda"
    env = environment_info(device)
    log.info("Device: %s | AMP: %s", device, use_amp)
    log.info("Environment: %s", env)

    # --- Data (train-split image tiles only; read_manifest refuses any other split) ---
    pretrain, monitor = ssl_records(manifest, exclude, monitor_every=MONITOR_EVERY)
    n_pre_all, n_mon_all = len(pretrain), len(monitor)
    if args.max_tiles is not None:
        pretrain = limit_records(pretrain, args.max_tiles)
        monitor = limit_records(monitor, args.max_tiles)
    if len(pretrain) < args.batch_size:
        raise ArgsRefused(f"{len(pretrain)} pretrain tiles < batch size {args.batch_size}: no full batch")
    log.info("DATA | %s minus %s | pretrain %d tiles / %d locations (of %d) | monitor %d tiles (of %d)",
             manifest.name, sorted(exclude), len(pretrain),
             len(location_counts(pretrain)), n_pre_all, len(monitor), n_mon_all)

    train_ds = ImageOnlyTiles(pretrain, augment=True)
    monitor_ds = ImageOnlyTiles(monitor, augment=False)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, pin_memory=pin,
                              persistent_workers=args.num_workers > 0, generator=generator)
    monitor_loader = DataLoader(monitor_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=pin,
                                persistent_workers=args.num_workers > 0)
    grid = 512 // args.mask_patch
    monitor_masks = make_patch_mask(len(monitor_ds), grid, args.mask_ratio,
                                    torch.Generator().manual_seed(MONITOR_MASK_SEED))

    run_meta = run_meta_from_args(args, manifest, exclude)
    data_info = {"pretrain_tiles": len(pretrain), "monitor_tiles": len(monitor),
                 "pretrain_tiles_full": n_pre_all, "monitor_tiles_full": n_mon_all,
                 "pretrain_per_location": location_counts(pretrain),
                 "monitor_per_location": location_counts(monitor)}
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    paths.latest.parent.mkdir(parents=True, exist_ok=True)
    meta_name = ("run_meta.json" if not args.resume
                 else f"run_meta_resume_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(paths.results_dir / meta_name, "w", encoding="utf-8") as f:
        json.dump({**run_meta, "resume": args.resume, "argv": sys.argv, "environment": env,
                   "data": data_info,
                   "outputs": {**{k: str(v) for k, v in vars(paths).items()},
                               "latest_unhealthy": str(paths.latest_unhealthy)},
                   "code_state": "uncommitted working tree (see git status)",
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2, default=str)

    # --- Model, optimiser ---
    model = DenseMaskedAutoencoder(mask_ratio=args.mask_ratio, mask_patch=args.mask_patch,
                                   imagenet_init=True).to(device)
    ref_state = features_reference(model)              # ImageNet `features` parameters, before any step
    log.info("DenseMaskedAutoencoder: %.2fM parameters (features %.2fM)",
             sum(p.numel() for p in model.parameters()) / 1e6,
             sum(p.numel() for p in model.features.parameters()) / 1e6)
    optimizer = torch.optim.AdamW(param_groups_no_decay(model, args.encoder_lr, args.decoder_lr,
                                                        args.weight_decay), betas=BETAS)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, history = 1, []
    if args.resume:
        log.info("Resuming from %s (RNG state is NOT restored; epochs after the resume are not "
                 "bit-identical to an uninterrupted run)", paths.latest)
        ck = torch.load(str(paths.latest), map_location=device, weights_only=False)
        check_resume_matches(ck.get("run_meta"), run_meta)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, history = ck["epoch"] + 1, ck["history"]
        reason = health_check(history)
        if reason:
            log.error("HEALTH STOP (from the checkpointed history): %s. Stop and ask the owner (exit %d).",
                      reason, EXIT_HEALTH_STOP)
            raise SystemExit(EXIT_HEALTH_STOP)
        log.info("Resumed after epoch %d", start_epoch - 1)

    log.info("=" * 60)
    log.info("MAE v2 pretraining: epochs=%d batch=%d encoder_lr=%g decoder_lr=%g wd=%g warmup=%d "
             "mask %.2f x %dpx | steps/epoch %d", args.epochs, args.batch_size, args.encoder_lr,
             args.decoder_lr, args.weight_decay, args.warmup_epochs, args.mask_ratio, args.mask_patch,
             len(train_loader))
    log.info("=" * 60)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        for g in optimizer.param_groups:
            g["lr"] = lr_at(epoch, g["base_lr"], args.epochs, args.warmup_epochs)
        lr_enc = lr_at(epoch, args.encoder_lr, args.epochs, args.warmup_epochs)
        lr_dec = lr_at(epoch, args.decoder_lr, args.epochs, args.warmup_epochs)

        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        mon = monitor_loss(model, monitor_loader, monitor_masks, device, use_amp)
        drift = encoder_drift(model, ref_state)
        drift_nd = encoder_drift_nodecay(model, ref_state)
        row = {"epoch": epoch, "train_loss": train_loss, "monitor_loss": mon, "encoder_drift": drift,
               "encoder_drift_nodecay": drift_nd, "lr_encoder": lr_enc, "lr_decoder": lr_dec,
               "time_s": time.time() - t0}
        history.append(row)
        log.info("Epoch %02d/%d | train_loss=%.4f | monitor_loss=%.4f | encoder_drift=%.5f | "
                 "encoder_drift_nodecay=%.5f | lr enc %.3g dec %.3g | %.1fs", epoch, args.epochs,
                 train_loss, mon, drift, drift_nd, lr_enc, lr_dec, row["time_s"])

        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "history": history, "run_meta": run_meta}
        bad = nonfinite_reason(history)
        if bad:
            # M6: never overwrite the last healthy <run>_latest.pt with a non-finite epoch.
            atomic_torch_save(state, str(paths.latest_unhealthy))
            write_log_csv(history, paths.log_csv)
            log.error("HEALTH STOP after epoch %d: %s. This epoch's state is in %s; %s still holds the "
                      "last healthy epoch. Stop and ask the owner (exit %d).", epoch, bad,
                      paths.latest_unhealthy.name, paths.latest.name, EXIT_HEALTH_STOP)
            raise SystemExit(EXIT_HEALTH_STOP)

        atomic_torch_save(state, str(paths.latest))
        write_log_csv(history, paths.log_csv)
        if epoch % PANEL_EVERY == 0 or epoch == args.epochs:
            save_panels(model, monitor_ds, monitor_masks, device, epoch, paths.panel(epoch), args.mask_patch)

        reason = health_check(history)
        if reason:
            log.error("HEALTH STOP after epoch %d: %s. %s holds this epoch; stop and ask the owner "
                      "(exit %d).", epoch, reason, paths.latest.name, EXIT_HEALTH_STOP)
            raise SystemExit(EXIT_HEALTH_STOP)

    # --- Last-epoch encoder export (no selection) ---
    final = history[-1] if history else {}
    model.export_encoder_checkpoint(paths.last, {
        "run_meta": run_meta, "epoch": int(final.get("epoch", 0)),
        "final": {k: float(v) for k, v in final.items()},
        "format": "stage-3 encoder (backbone.features.*), last epoch"})
    log.info("Encoder export: %s", paths.last)
    verify_export(paths.last, model)
    log.info("=" * 60)
    log.info(DONE_MARKER)
    log.info("  Encoder checkpoint (last epoch): %s", paths.last)
    log.info("  Log: %s", paths.log_csv)
    log.info("=" * 60)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 0 v2 — dense MAE pretraining of the CNN encoder (D044)")
    p.add_argument("--run_name", required=True, help="output prefix, e.g. mae_v2_s42")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--encoder_lr", type=float, default=1e-4)
    p.add_argument("--decoder_lr", type=float, default=1e-3, help="decoder + mask tokens")
    p.add_argument("--weight_decay", type=float, default=0.05, help="conv weights only")
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--mask_ratio", type=float, default=0.6)
    p.add_argument("--mask_patch", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_tiles", type=int, default=None,
                   help="smoke runs only (run name must contain 'smoke'): strided pretrain / monitor subset")
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>_latest.pt")
    p.add_argument("--device", default="auto", help="'auto', 'cuda' or 'cpu'")
    return p.parse_args(argv)


def main(argv=None, **train_kwargs) -> None:
    """CLI entry: a FatalRunError (deterministic refusal) exits EXIT_FATAL, so the K030 retry loop in
    scripts/run_mae_v2.sh stops instead of repeating it; a health stop exits EXIT_HEALTH_STOP;
    anything else (e.g. a CUDA / host-memory crash) propagates (exit 1) and is retried.
    train_kwargs (root / manifest / exclude) exist for the synthetic CPU test only."""
    try:
        train(parse_args(argv), **train_kwargs)
    except FatalRunError as e:
        log.error("FATAL (%s, not retryable, exit %d): %s", type(e).__name__, EXIT_FATAL, e)
        raise SystemExit(EXIT_FATAL) from e


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
                        datefmt="%H:%M:%S")
    main()
