"""
aux_grad_balance.py — fix the auxiliary soft-risk loss weight lambda before the recipe-v2 run (D043).

The soft-risk BCE gradient (p - y) is never zero where the v3 risk is uncertain, while the
focal gradient is damped by gamma = 2 on easy pixels, so lambda = 0.5 may let the shared decoder
mostly learn the auxiliary regression. This tool measures, on TRAIN batches only,

    r = ||grad L_aux|| / ||grad L_main||   over the parameters of model.decoder.decode_conv

where L_main is the loss the hazard head is trained on (focal + TV coefficient * TV, i.e. what
RiskLossFocal returns) and L_aux = aux_risk_loss (unweighted BCE against the soft v3 risk).

Protocol: recipe-v2 model (ImageNet init, aux head on, seed 42), v3 clean train set (the
train_cnn.CLEAN_TRAIN_EXCLUDE locations dropped), seeded shuffled batches of 8, the recipe-v2
optimiser (encoder lr 1e-4, decoder / aux head lr 1e-3) with lambda = 0 for the updates, so every
update optimises focal + TV only and r is measured along the lambda = 0 trajectory. The ratio is
measured, never trained on. On CUDA the forward and the update use fp16 AMP as the real run does
(fp32 does not fit batch 8 on an 8 GB GPU); the losses are fp32 and both are scaled alike before
the backward, so r is unaffected by the scaling. No checkpoint is written. The real run's
learning-rate scheduler is deliberately omitted (constant LR), so r is measured on the
lambda = 0 trajectory under that simplification and is a caveat on the chosen lambda, not a
property of the final run's schedule.

Window: one full epoch (2,043 batches) by default. Focal gradients shrink as pixels become easy
while the BCE gradient does not, so r grows during training; lambda is chosen from the median r
over the LAST quarter of the batches (--late_fraction 0.25), and the all-batch median is reported.

Rule (choose_lambda): lambda = 0.5 if median(r) <= 2; otherwise the largest of
{0.5, 0.2, 0.1, 0.05, 0.02} with lambda * median(r) <= 1, so the auxiliary gradient never exceeds
the main task's at the shared layers. If none qualifies (median(r) > 50) it returns 0.02 and
prints a warning: the rule is then not met and the owner has to decide.

Run from project root (not run by the test-suite on real data):
    python scripts/aux_grad_balance.py --out_json results/tables/aux_grad_balance.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.risk_model import build_risk_model
from src.training.losses import aux_risk_loss, build_loss
from src.training.trainer import train_one_epoch

LAMBDA_CANDIDATES = (0.5, 0.2, 0.1, 0.05, 0.02)   # descending; the rule takes the largest that fits
SEED = 42
BATCH_SIZE = 8
ENCODER_LR = 1e-4


# --------------------------------------------------------------------------- pure helpers
def choose_lambda(median_r: float) -> float:
    """lambda = 0.5 if median_r <= 2; else the largest candidate with lambda * median_r <= 1.
    If none qualifies (median_r > 50): 0.02 and a printed warning."""
    if math.isnan(median_r):
        raise ValueError("median_r is NaN")
    for lam in LAMBDA_CANDIDATES:
        if lam * median_r <= 1.0 + 1e-12:
            return lam
    print(f"WARNING: median r = {median_r:.3g}: even lambda = {LAMBDA_CANDIDATES[-1]} gives "
          f"lambda * r > 1; returning {LAMBDA_CANDIDATES[-1]} but the rule is not met")
    return LAMBDA_CANDIDATES[-1]


def summarize(ratios) -> dict:
    r = np.asarray(ratios, np.float64)
    q25, med, q75 = np.percentile(r, [25, 50, 75])
    return {"n": int(r.size), "median": float(med), "q25": float(q25), "q75": float(q75),
            "iqr": float(q75 - q25), "min": float(r.min()), "max": float(r.max())}


def late_ratios(ratios, late_fraction: float) -> list[float]:
    """The last ceil(late_fraction * n) ratios (at least one): the deciding window."""
    if not 0.0 < late_fraction <= 1.0:
        raise ValueError(f"late_fraction must be in (0, 1], got {late_fraction}")
    k = max(1, math.ceil(late_fraction * len(ratios)))
    return list(ratios[-k:])


def check_out_json_free(path) -> None:
    if path is not None and Path(path).exists():
        raise FileExistsError(f"refusing to overwrite {path}")


# --------------------------------------------------------------------------- measurement
GRAD_SCALE = 1024.0   # both losses are scaled alike under AMP (no fp16 underflow); cancels in r


def grad_ratio(model, batch: dict, loss_fn, amp: bool = False, micro_batch: int | None = None) -> float:
    """||grad L_aux|| / ||grad L_main|| over model.decoder.decode_conv for one batch.

    One train-mode forward, two separate backward passes (torch.autograd.grad, so .grad of
    every parameter is left untouched); no optimizer step. Parameters do not change; BatchNorm
    running statistics do advance (train-mode forward). inf if the main gradient is exactly 0.
    amp=True runs the forward under fp16 autocast as the real run does (the losses themselves
    are fp32); both losses are multiplied by GRAD_SCALE before the backward, which cancels in r.
    micro_batch=k splits the batch into chunks of k tiles and sums the chunk gradients weighted by
    chunk size (memory: one 256-channel 512^2 gradient per chunk instead of per batch). This is the
    batch gradient up to the per-chunk valid-pixel normalisation and BatchNorm batch statistics.
    """
    model.train()
    dev = next(model.parameters()).device
    params = [p for p in model.decoder.decode_conv.parameters() if p.requires_grad]
    n = batch["image"].shape[0]
    step = n if not micro_batch else min(int(micro_batch), n)
    scale = GRAD_SCALE if amp else 1.0
    g_main = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    g_aux = [torch.zeros_like(p, dtype=torch.float64) for p in params]

    for s in range(0, n, step):
        sl = slice(s, s + step)
        images = batch["image"][sl].to(dev)
        targets = batch["risk"][sl].to(dev)
        validity = batch["valid"][sl].to(dev)
        risk_soft = batch["risk_soft"][sl].to(dev)
        w = images.shape[0] / n
        with torch.amp.autocast("cuda", enabled=amp):
            hazard_logits, risk_logits = model.forward_train(images)
            main, _ = loss_fn(hazard_logits, targets, validity)
            aux = aux_risk_loss(risk_logits, risk_soft, validity)
        # the two losses share the decoder graph: keep it for the first pass, free it after the second
        for acc, loss, retain in ((g_main, main, True), (g_aux, aux, False)):
            grads = torch.autograd.grad(loss * scale, params, retain_graph=retain)
            for a, g in zip(acc, grads):
                a.add_(g.double(), alpha=w)
        del hazard_logits, risk_logits, main, aux, grads

    def norm(acc):
        return torch.sqrt(sum((a ** 2).sum() for a in acc)).item()

    nm, na = norm(g_main), norm(g_aux)
    return na / nm if nm > 0 else float("inf")


def measure_ratios(model, loader, loss_fn, optimizer, device, n_batches: int,
                   grad_clip: float = 1.0, scaler=None, micro_batch: int | None = None) -> list[float]:
    """r for the first n_batches of `loader`; after each, one update with lambda = 0 (focal + TV
    only), through the same train_one_epoch step the recipe-v2 run uses. With a GradScaler both
    the measurement forward and the update use AMP, as the real run does (fits batch 8 on 8 GB)."""
    ratios = []
    for i, batch in enumerate(loader):
        if len(ratios) >= n_batches:
            break
        ratios.append(grad_ratio(model, batch, loss_fn, amp=scaler is not None, micro_batch=micro_batch))
        train_one_epoch(model, [batch], optimizer, loss_fn, device, grad_clip=grad_clip,
                        scaler=scaler, on_logits=True, aux_weight=0.0)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n_batches} batches | median r so far {float(np.median(ratios)):.4g}",
                  flush=True)
    return ratios


# --------------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n_batches", type=int, default=None,
                    help="default: one full epoch of the clean train set (2,043 batches)")
    ap.add_argument("--ratio_micro_batch", type=int, default=2,
                    help="tiles per chunk for the ratio's backward passes (memory); the update step stays batch 8")
    ap.add_argument("--late_fraction", type=float, default=0.25,
                    help="lambda is chosen from the median r over this last fraction of the batches")
    ap.add_argument("--device", default="auto", help="'auto', 'cuda' or 'cpu'")
    ap.add_argument("--num_workers", type=int, default=None, help="default: configs/cnn.yaml dataloader")
    ap.add_argument("--out_json", default=None, help="write the ratios and the choice here (new file only)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_json = None if args.out_json is None else (
        Path(args.out_json) if Path(args.out_json).is_absolute() else PROJECT_ROOT / args.out_json)
    try:
        check_out_json_free(out_json)
    except FileExistsError as e:
        sys.exit(str(e))

    from torch.utils.data import DataLoader
    from scripts import train_cnn as tc

    cfg = tc.load_config(tc.CONFIG_PATH)
    train_cfg = cfg.get("training", {})
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    num_workers = int(cfg.get("dataloader", {}).get("num_workers", 1)) if args.num_workers is None \
        else args.num_workers
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)

    generator = tc.seed_everything(SEED)
    train_ds, _, _, info = tc.build_datasets("v3", None, None, list(tc.CLEAN_TRAIN_EXCLUDE),
                                             None, None, keep_soft_risk=True)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers,
                        pin_memory=device.type == "cuda", drop_last=True, generator=generator)
    model = build_risk_model(pretrained_imagenet=True, aux_risk=True).to(device)
    loss_fn = build_loss(cfg, on_logits=True)
    optimizer = tc.build_optimizer(model, ENCODER_LR, weight_decay)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None   # as the real run
    n_batches = len(loader) if args.n_batches is None else args.n_batches
    print(f"device {device} | AMP {scaler is not None} | {info['train_tiles']} train tiles "
          f"({info['train_tiles_before_exclusion']} before exclusion) | batch {BATCH_SIZE} | seed {SEED} | "
          f"{n_batches} batches", flush=True)
    print(f"excluded tiles per location: {info['excluded_tiles']}", flush=True)

    ratios = measure_ratios(model, loader, loss_fn, optimizer, device, n_batches, grad_clip, scaler,
                            micro_batch=args.ratio_micro_batch)
    s = summarize(ratios)
    late = late_ratios(ratios, args.late_fraction)
    s_late = summarize(late)
    # focal gradients shrink as pixels become easy while the soft-risk BCE gradient does not,
    # so r grows during training: choose lambda from the late batches, not the start
    lam = choose_lambda(s_late["median"])
    print(f"r over decoder.decode_conv, all {s['n']} batches: median {s['median']:.4g} | "
          f"IQR [{s['q25']:.4g}, {s['q75']:.4g}] (width {s['iqr']:.4g}) | "
          f"min {s['min']:.4g} max {s['max']:.4g}")
    print(f"r over the last {s_late['n']} batches (deciding): median {s_late['median']:.4g} | "
          f"IQR [{s_late['q25']:.4g}, {s_late['q75']:.4g}]")
    print(f"chosen lambda = {lam}  (rule: largest of {list(LAMBDA_CANDIDATES)} with lambda * median r <= 1; "
          f"0.5 if median r <= 2)")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "x", encoding="utf-8") as f:
            json.dump({**s, "late": {**s_late, "fraction": args.late_fraction},
                       "chosen_lambda": lam, "chosen_from": "late median", "ratios": ratios, "seed": SEED, "batch_size": BATCH_SIZE,
                       "encoder_lr": ENCODER_LR, "decoder_lr": tc.DECODER_LR, "device": str(device), "amp": scaler is not None, "ratio_micro_batch": args.ratio_micro_batch,
                       "excluded_locations": sorted(tc.CLEAN_TRAIN_EXCLUDE),
                       "excluded_tiles": info["excluded_tiles"],
                       "train_tiles": info["train_tiles"], "code": "uncommitted working tree"}, f, indent=2)
        print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
