"""
frozen_probe.py
---------------
E038 (MAE fix plan, Task 7): frozen-encoder linear hazard probe on held-out TRAIN locations.
Descriptive and cheap; it never touches val (read_manifest refuses any non-train row).

  Folds   : results/tables/oof_cnn_folds.csv (D020). Train = the first --train_tiles_per_location
            tiles (manifest order) of every location of the other folds; test = all tiles of the
            --test_fold locations. D010/D011 locations are dropped (they are in no fold).
  Encoder : src/models/probe_encoders.py (frozen, eval). For a CNN encoder the BatchNorm running
            stats are first re-estimated on the probe's train tiles (recalibrate_bn).
  Head    : 1×1 conv C → 1 on the frozen features, logits upsampled bilinearly to 512²; trained
            with focal_loss_logits (validity = valid_npy, target = v3 hazard), AdamW lr 1e-3,
            batch 8, --epochs passes.
  Scoring : E012-style pixel sample per test tile (e012_pixels: up to --px_per_tile valid pixels,
            rng default_rng([seed, t_idx]), t_idx = tile index in manifest order within the test
            set; truth = v3 hazard). Per test location: AUROC and PR-AUC on the pooled pixels.

Outputs (refused if either exists): <prefix>_per_location.csv (alias, n_px, prevalence, auroc,
pr_auc) and <prefix>_meta.json.
Disclosures for the read-out: MAE v2 saw the test-fold IMAGES (no labels) during pretraining,
ImageNet did not; a linear probe measures linear separability, not fine-tuned performance;
there are only ~6-7 test locations.

Run from the pa-gnn/ directory:
    python scripts/frozen_probe.py --encoder mbv3_imagenet --test_fold 0 \
        --out_prefix results/tables/frozen_probe_f0_mbv3_imagenet
"""
import argparse
import csv
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cnn_label_mismatch import e012_pixels
from scripts.train_cnn import CLEAN_TRAIN_EXCLUDE, V3_MANIFEST_TRAIN, environment_info, seed_everything
from src.data.manifest_dataset import HazardTargetTilePair, read_manifest
from src.models.probe_encoders import build_probe_encoder, recalibrate_bn
from src.training.losses import focal_loss_logits

log = logging.getLogger("frozen_probe")

FOLDS_CSV = PROJECT_ROOT / "results" / "tables" / "oof_cnn_folds.csv"
CSV_COLUMNS = ["alias", "n_px", "prevalence", "auroc", "pr_auc"]
DISCLOSURES = [
    "MAE v2 saw the test-fold images (without labels) during pretraining; ImageNet did not.",
    "A linear probe measures linear separability of frozen features, not fine-tuned performance.",
    "Only the test-fold locations (~6-7) are scored; location-level uncertainty is large.",
]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def read_folds(folds_csv) -> dict[str, tuple[str, int]]:
    """alias -> (terrain, fold) from the OOF folds table."""
    with open(folds_csv, newline="") as f:
        return {r["alias"]: (r["terrain"], int(r["fold"])) for r in csv.DictReader(f)}


def probe_records(manifest, folds_csv, test_fold: int, train_tiles_per_location: int,
                  exclude=tuple(CLEAN_TRAIN_EXCLUDE)) -> tuple[list[dict], list[dict]]:
    """(train, test) records. Only a train manifest is accepted (read_manifest raises ValueError
    on a val or test row), so the probe can never read val.

    train = first `train_tiles_per_location` records of each location of the other folds, in
    manifest order; test = every record of the `test_fold` locations. Locations in `exclude`
    (D010/D011) are dropped.
    """
    records = read_manifest(manifest, "train")
    folds = read_folds(folds_csv)
    drop = set(exclude)
    test_aliases = {a for a, (_, k) in folds.items() if k == test_fold and a not in drop}
    train_aliases = {a for a, (_, k) in folds.items() if k != test_fold and a not in drop}
    if not test_aliases:
        raise ValueError(f"fold {test_fold} has no locations in {folds_csv}")
    present = {r["alias"] for r in records}
    missing = sorted((test_aliases | train_aliases) - present)
    if missing:
        raise ValueError(f"fold locations not in {manifest}: {missing}")
    test = [r for r in records if r["alias"] in test_aliases]
    train, taken = [], {}
    for r in records:
        a = r["alias"]
        if a in train_aliases and taken.get(a, 0) < train_tiles_per_location:
            train.append(r)
            taken[a] = taken.get(a, 0) + 1
    if {r["image_npy"] for r in train} & {r["image_npy"] for r in test}:
        raise RuntimeError("probe train and test tiles overlap")
    return train, test


def out_paths(prefix) -> tuple[Path, Path]:
    prefix = str(prefix)
    return Path(f"{prefix}_per_location.csv"), Path(f"{prefix}_meta.json")


def check_outputs_free(prefix) -> None:
    existing = [p for p in out_paths(prefix) if p.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite: {[str(p) for p in existing]}")


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

def _features(encoder, x, device, use_amp: bool) -> torch.Tensor:
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        return encoder(x.to(device, non_blocking=True)).float()


def _logits(head: nn.Module, feat: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(head(feat), size=size, mode="bilinear", align_corners=False)


def train_head(encoder, loader, out_channels: int, epochs: int, lr: float, device, use_amp: bool) -> tuple[nn.Module, list]:
    """1×1 conv C → 1 on the frozen features, focal loss on logits; returns (head, epoch mean losses)."""
    head = nn.Conv2d(out_channels, 1, 1).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        total, n = 0.0, 0
        for b in loader:
            feat = _features(encoder, b["image"], device, use_amp)
            logits = _logits(head, feat, b["image"].shape[-2:])
            loss = focal_loss_logits(logits, b["risk"].to(device), b["valid"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * b["image"].shape[0]
            n += b["image"].shape[0]
        losses.append(total / max(n, 1))
        log.info("  head epoch %d/%d | focal loss %.5f", epoch, epochs, losses[-1])
    return head.eval(), losses


@torch.no_grad()
def score_test(encoder, head, test_records: list[dict], batch_size: int, num_workers: int, device,
               use_amp: bool, px_per_tile: int, seed: int) -> list[dict]:
    """Per-location rows (alias, n_px, prevalence, auroc, pr_auc) on the E012 pixel sample."""
    loader = DataLoader(HazardTargetTilePair(test_records, split="val"), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)
    scores, truths = {}, {}
    t_idx = 0
    for b in loader:
        prob = torch.sigmoid(_logits(head, _features(encoder, b["image"], device, use_amp),
                                     b["image"].shape[-2:])).cpu().numpy()
        for j in range(prob.shape[0]):
            rec = test_records[t_idx]
            idx, truth, _ = e012_pixels(rec["valid_npy"], rec["risk_npy"], rec["hazard_npy"],
                                        t_idx, px_per_tile, seed)
            scores.setdefault(rec["alias"], []).append(prob[j, 0].ravel()[idx])
            truths.setdefault(rec["alias"], []).append(truth)
            t_idx += 1
    rows = []
    for alias in sorted(scores):
        s, y = np.concatenate(scores[alias]), np.concatenate(truths[alias]).astype(bool)
        both = 0 < y.sum() < y.size
        rows.append({"alias": alias, "n_px": int(y.size),
                     "prevalence": float(y.mean()) if y.size else float("nan"),
                     "auroc": float(roc_auc_score(y, s)) if both else float("nan"),
                     "pr_auc": float(average_precision_score(y, s)) if both else float("nan")})
    return rows


def main(args: argparse.Namespace, exclude=tuple(CLEAN_TRAIN_EXCLUDE)) -> list[dict]:
    """`exclude` exists for the synthetic CPU test only; the default is D010/D011."""
    check_outputs_free(args.out_prefix)                 # before any compute
    t_start = time.time()
    seed_everything(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto"
                          else args.device)
    use_amp = device.type == "cuda"

    train, test = probe_records(args.manifest, args.folds_csv, args.test_fold,
                                args.train_tiles_per_location, exclude)
    train_aliases = sorted({r["alias"] for r in train})
    test_aliases = sorted({r["alias"] for r in test})
    log.info("Probe: encoder %s | train %d tiles / %d locations | test fold %d: %d tiles / %d locations %s",
             args.encoder, len(train), len(train_aliases), args.test_fold, len(test), len(test_aliases),
             test_aliases)

    encoder = build_probe_encoder(args.encoder).to(device)
    train_ds = HazardTargetTilePair(train, split="val")    # split="val" = no augmentation; rows are train-split
    n_bn = recalibrate_bn(encoder, DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                                              num_workers=args.num_workers), device)
    log.info("BN recalibration: %s", f"{n_bn} batches" if n_bn else "skipped (no BatchNorm)")

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        generator=torch.Generator().manual_seed(args.seed))
    head, losses = train_head(encoder, loader, encoder.out_channels, args.epochs, args.lr, device, use_amp)
    rows = score_test(encoder, head, test, args.batch_size, args.num_workers, device, use_amp,
                      args.px_per_tile, args.seed)
    for r in rows:
        log.info("  %-22s n_px=%7d prev=%.4f auroc=%.4f pr_auc=%.4f", r["alias"], r["n_px"],
                 r["prevalence"], r["auroc"], r["pr_auc"])
    au = [r["auroc"] for r in rows if math.isfinite(r["auroc"])]
    pr = [r["pr_auc"] for r in rows if math.isfinite(r["pr_auc"])]

    csv_path, meta_path = out_paths(args.out_prefix)
    check_outputs_free(args.out_prefix)                 # again: nothing appeared while computing
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"experiment": "E038 frozen-encoder probe", "args": vars(args), "argv": sys.argv,
                   "encoder": args.encoder, "out_channels": encoder.out_channels,
                   "bn_recalibrated": n_bn > 0, "bn_recalibration_batches": n_bn,
                   "n_train_tiles": len(train), "train_locations": train_aliases,
                   "n_test_tiles": len(test), "test_locations": test_aliases,
                   "head": "1x1 conv C->1, bilinear to 512, focal_loss_logits, AdamW",
                   "head_train_loss_per_epoch": losses,
                   "mean_auroc_over_locations": float(np.mean(au)) if au else float("nan"),
                   "mean_pr_auc_over_locations": float(np.mean(pr)) if pr else float("nan"),
                   "pixels": f"E012 sample: up to {args.px_per_tile}/tile, seed {args.seed}, truth v3 hazard",
                   "disclosures": DISCLOSURES, "environment": environment_info(device),
                   "runtime_s": time.time() - t_start,
                   "code_state": "uncommitted working tree (see git status)",
                   "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2, default=str)
    log.info("Wrote %s and %s (mean AUROC over %d locations: %s)", csv_path, meta_path, len(au),
             f"{np.mean(au):.4f}" if au else "n/a")
    return rows


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E038 frozen-encoder linear hazard probe (train locations only)")
    p.add_argument("--encoder", required=True, help="mbv3_imagenet | mbv3_mae:<path> (src/models/probe_encoders.py)")
    p.add_argument("--folds_csv", default=str(FOLDS_CSV))
    p.add_argument("--manifest", default=str(V3_MANIFEST_TRAIN), help="train manifest (non-train rows are refused)")
    p.add_argument("--test_fold", type=int, default=0)
    p.add_argument("--train_tiles_per_location", type=int, default=30)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--px_per_tile", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--out_prefix", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
                        datefmt="%H:%M:%S")
    main(parse_args())
