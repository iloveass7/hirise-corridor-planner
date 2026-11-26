"""
cnn_head_refit_v3.py — Step 2 of the CNN label-mismatch check: refit ONLY the final
classification layer on v3 labels. Runs regardless of the Step 1 verdict (the legacy
truth is nested inside v3, so Step 1 alone cannot show that retraining would not help).

Model: checkpoints/cnn_epoch_0007.pt, everything frozen and in eval mode (BatchNorm
running stats, ASPP dropout off). The final layer is decoder.head[0], a 1x1 Conv
256 -> 1 followed by Sigmoid, so refitting it == logistic regression on the 256-d
per-pixel decoder features. We cache those features at sampled pixels and fit a
Linear(256, 1) initialised from the existing head weights, with the training loss
(src.training.losses.focal_loss, alpha 0.75, gamma 2.0; the 0.01 TV term is
dropped because it needs full maps, not pixel samples).

Train data : CLEAN train set = train split of data/processed/tile_manifest.csv minus the
             locations excluded from all new training (D010 (b), D011; K022):
             Volcanic_006712, Canyon Walls_067718, Canyon Walls_036307 (--exclude_locations;
             names are checked against the manifest; recorded in meta, report, checkpoints).
             Per seed, --n_train_tiles
             tiles x --train_px_per_tile valid pixels; v3 truth computed from the
             slope/roughness rasters (as E012 did for its train pixels). Val locations
             are checked to be absent from the train sample.
Epochs     : decided on TRAIN ONLY, no val selection. After each epoch the loss on the
             whole train sample is computed; training stops at the first epoch e with
             |L_e - L_{e-3}| / L_{e-3} < 1 % (L_0 = loss of the original head), capped at
             --max_epochs (flagged if the cap is hit). Val is touched once, afterwards.
Hold-out   : per seed, round(20 %) of the clean train LOCATIONS (seeded) are held out from
             both fits; --n_holdout_tiles tiles from them give a held-out-train loss.
Convergence: TRAIN ONLY, pre-set before any val numbers (docs/decision_log.md D012). Per seed
             the focal loss + l2 * ||w||^2 is minimised by full-batch float64 L-BFGS from the
             original head (cap 2,000 iterations; converged only if it stops on its own
             tolerance), for l2 in {1e-4, 1e-3, 1e-2, 1e-1}; l2 chosen by held-out-train loss.
             gap = (L_stopped - L_lbfgs) / L_stopped, both unregularised focal train losses
             from the same function on the same train sample.
               all gaps <= 1 %  -> the stopped heads decide (L-BFGS heads not evaluated on val)
               any gap  >  1 %  -> stopped fit is under-trained: the L-BFGS heads are ALSO
                                   evaluated on val and THEY decide; both are reported —
                                   unless the GUARD fails (any seed's L-BFGS head not converged,
                                   or its held-out-train loss worse than the stopped head's):
                                   then final decision = owner_decides_full_retrain.
             Pre-set owner action (D012): owner_decides_full_retrain -> full CNN retrain.
Final eval : the E012 val pixels (2048 / tile, seed 0) against the v3 truth, original
             head vs refit heads; pooled (location bootstrap CIs) and per location
             (approximate CIs: tile bootstrap within the location).
Seeds      : 42, 123, 7 (train-tile sample, pixel sample, batch order).

Rule (fixed in advance), on the seed-mean AUROC gain (refit - original) of the deciding
heads, point estimates:
  no_full_retrain            pooled gain <= 0.01 AND no location gain > 0.03
  owner_decides_full_retrain otherwise (stop and report)
The rule is also evaluated per seed (sensitivity, reported, not deciding).

Checkpoints (new names; refuses to overwrite): {ckpt_dir}/{ckpt_stem}_s{seed}.pt (stopped)
and {ckpt_dir}/{ckpt_stem}_lbfgs_s{seed}.pt (L-BFGS) with the full CNN state_dict (only
decoder.head.0.* changed) — loadable like cnn_epoch_0007.pt.

Run from project root:
    python scripts/cnn_head_refit_v3.py --step1_prefix results/tables/cnn_label_mismatch_val \
        --out_prefix results/tables/cnn_label_mismatch_val_step2
Smoke run (3 val tiles/location, 20 train tiles, at most 5 epochs, 100 resamples, CPU):
    python scripts/cnn_head_refit_v3.py --smoke --device cpu \
        --step1_prefix results/tables/smoke/cnn_label_mismatch_val \
        --out_prefix results/tables/smoke/cnn_label_mismatch_val_step2 \
        --ckpt_dir results/smoke/checkpoints
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cnn_label_mismatch import (
    EPS, _abs, boot_curves, e012_pixels, exact_metrics, load_cnn, select_tiles, write_csv,
)
from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p
from src.data.hazard_rule import compute_hazard_mask, load_hazard_rule
from src.evaluation.pixel_baselines import sample_pixels

HEAD_KEYS = ("decoder.head.0.weight", "decoder.head.0.bias")
LOC_CI = "approximate (tile bootstrap)"
# Clean train set: train DTMs excluded from all new training (docs/decision_log.md D010 (b),
# D011; docs/known_issues.md K022). Same list as scripts/run_phase3_ablation.sh.
CLEAN_TRAIN_EXCLUDE = {
    "Volcanic_006712": "K022 / D010: failed DTM (stereo noise, triangulation facets)",
    "Canyon Walls_067718": "K022 / D010: failed DTM (flat interpolated triangles)",
    "Canyon Walls_036307": "D011 (criterion D010 c): stereo-noise hillshade, 59 % hazard",
}


# --------------------------------------------------------------------------- helpers
def filter_train(rows: list[dict], exclude) -> tuple[list[dict], dict]:
    """Drop train rows whose location alias is in `exclude`. Every excluded alias must exist
    in `rows` (a typo would silently keep a broken DTM). Returns (kept rows, record)."""
    exclude = list(dict.fromkeys(exclude))
    present = {r["alias"] for r in rows}
    missing = [a for a in exclude if a not in present]
    if missing:
        raise ValueError(f"excluded locations not in the train manifest: {missing}")
    drop = set(exclude)
    kept = [r for r in rows if r["alias"] not in drop]
    count = lambda rs: dict(sorted(Counter(r["alias"] for r in rs).items()))
    return kept, {"excluded_locations": {a: CLEAN_TRAIN_EXCLUDE.get(a, "user-specified") for a in exclude},
                  "excluded_tiles": count([r for r in rows if r["alias"] in drop]),
                  "n_excluded_tiles": len(rows) - len(kept), "n_train_tiles_total": len(rows),
                  "kept_locations": count(kept), "n_kept_tiles": len(kept)}



def final_verdict(pooled_gain: float, loc_gain: dict, tol_pooled: float = 0.01,
                  tol_loc: float = 0.03) -> dict:
    """Prespecified Step 2 rule on point estimates (gain = refit - original AUROC)."""
    finite = {k: v for k, v in loc_gain.items() if np.isfinite(v)}
    worst_alias = max(finite, key=finite.get) if finite else None
    if not np.isfinite(pooled_gain):
        verdict = "undetermined"
    elif pooled_gain <= tol_pooled + EPS and all(v <= tol_loc + EPS for v in finite.values()):
        verdict = "no_full_retrain"
    else:
        verdict = "owner_decides_full_retrain"
    return {"verdict": verdict, "pooled_gain": float(pooled_gain), "worst_location": worst_alias,
            "worst_location_gain": float(finite[worst_alias]) if finite else float("nan"),
            "locations_over_tol": sorted(k for k, v in finite.items() if v > tol_loc + EPS),
            "locations_nan": sorted(k for k in loc_gain if k not in finite),
            "tol_pooled": tol_pooled, "tol_loc": tol_loc}


def plateau_epoch(losses, rel_tol: float = 0.01, window: int = 3):
    """First epoch e >= window with |L_e - L_{e-window}| / L_{e-window} < rel_tol, where
    losses[e] is the train loss after e epochs (losses[0] = before training). None if never."""
    for e in range(window, len(losses)):
        prev = losses[e - window]
        if prev > 0 and abs(losses[e] - prev) / prev < rel_tol:
            return e
    return None


class HeadInput:
    """Forward hook that keeps the input of decoder.head[0] (B, 256, H, W)."""

    def __init__(self, model):
        self.feat = None
        self.handle = model.decoder.head[0].register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.feat = inputs[0]


def features_at(model, hook: HeadInput, img: np.ndarray, idx: np.ndarray, dev):
    """(features (n, 256) float32 CPU, model probability (n,)) at flat pixel indices idx."""
    import torch
    with torch.no_grad():
        prob = model(torch.from_numpy(img)[None, None].to(dev))[0, 0].reshape(-1)
        f = hook.feat[0].reshape(hook.feat.shape[1], -1)
        it = torch.from_numpy(np.asarray(idx, np.int64)).to(dev)
        return f[:, it].T.float().cpu(), prob[it].float().cpu()


def head_params(model):
    """(w (256,), b scalar) of decoder.head[0] as float64 numpy."""
    conv = model.decoder.head[0]
    return (conv.weight.detach().cpu().double().numpy().reshape(-1),
            float(conv.bias.detach().cpu().double().numpy()[0]))


def apply_head(feat, w, b, chunk: int = 1 << 17) -> np.ndarray:
    """sigmoid(feat @ w + b) in float64, chunked."""
    from scipy.special import expit
    w = np.asarray(w, np.float64)
    z = np.empty(len(feat))
    for i in range(0, len(feat), chunk):
        z[i:i + chunk] = np.asarray(feat[i:i + chunk], np.float64) @ w + b
    return expit(z)


def fit_head(Xtr, ytr, w0, b0, seed: int, max_epochs: int, lr: float, batch: int,
             weight_decay: float, alpha: float, gamma: float, device="cpu",
             rel_tol: float = 0.01, window: int = 3):
    """Refit Linear(256,1) (init w0, b0) with the project focal loss on TRAIN data only.
    Stops at plateau_epoch of the whole-train-sample loss, or at max_epochs.
    Returns (w, b, n_epochs, history, plateau_reached)."""
    import torch
    from src.training.losses import focal_loss
    torch.manual_seed(seed)
    lin = torch.nn.Linear(Xtr.shape[1], 1).to(device)
    with torch.no_grad():
        lin.weight.copy_(torch.as_tensor(w0, dtype=torch.float32).view(1, -1))
        lin.bias.fill_(float(b0))
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=weight_decay)
    Xt = torch.as_tensor(Xtr)
    yt = torch.as_tensor(np.asarray(ytr, np.float32))
    g = torch.Generator().manual_seed(seed)

    def full_loss() -> float:
        tot = 0.0
        with torch.no_grad():
            for i in range(0, Xt.shape[0], 1 << 16):
                p = torch.sigmoid(lin(Xt[i:i + (1 << 16)].to(device).float()).squeeze(1))
                yb = yt[i:i + (1 << 16)].to(device)
                tot += float(focal_loss(p, yb, None, hazard_threshold=0.5, alpha=alpha, gamma=gamma)) * yb.numel()
        return tot / Xt.shape[0]

    losses = [full_loss()]
    hist = [{"epoch": 0, "train_loss": losses[0]}]
    stop = None
    for ep in range(1, max_epochs + 1):
        perm = torch.randperm(Xt.shape[0], generator=g)
        for i in range(0, perm.numel(), batch):
            j = perm[i:i + batch]
            p = torch.sigmoid(lin(Xt[j].to(device).float()).squeeze(1))
            loss = focal_loss(p, yt[j].to(device), None, hazard_threshold=0.5, alpha=alpha, gamma=gamma)
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(full_loss())
        hist.append({"epoch": ep, "train_loss": losses[-1]})
        stop = plateau_epoch(losses, rel_tol, window)
        if stop is not None:
            break
    w = lin.weight.detach().cpu().double().numpy().reshape(-1)
    b = float(lin.bias.detach().cpu().double().numpy()[0])
    return w, b, len(losses) - 1, hist, stop is not None


def train_loss(X, y, w, b, alpha: float, gamma: float, device="cpu") -> float:
    """Mean focal loss of the head (w, b) on (X, y) — the one loss used for the convergence gap."""
    import torch
    from src.training.losses import focal_loss
    wt = torch.as_tensor(np.asarray(w), dtype=torch.float32, device=device)
    yt = torch.as_tensor(np.asarray(y, np.float32))
    tot, n = 0.0, len(X)
    with torch.no_grad():
        for i in range(0, n, 1 << 16):
            z = torch.as_tensor(X[i:i + (1 << 16)]).to(device).float() @ wt + float(b)
            yb = yt[i:i + (1 << 16)].to(device)
            tot += float(focal_loss(torch.sigmoid(z), yb, None, hazard_threshold=0.5,
                                    alpha=alpha, gamma=gamma)) * yb.numel()
    return tot / n


def focal_f64(p, y, alpha: float, gamma: float, eps: float = 1e-6):
    """src.training.losses.focal_loss (mean, no validity mask) computed in the input dtype —
    that function casts to float32, which is too coarse for an L-BFGS tolerance stop."""
    p = p.clamp(eps, 1.0 - eps)
    p_t = p * y + (1.0 - p) * (1.0 - y)
    a_t = alpha * y + (1.0 - alpha) * (1.0 - y)
    return (-a_t * (1.0 - p_t).pow(gamma) * p_t.log()).mean()


def lbfgs_head(Xtr, ytr, w0, b0, alpha: float, gamma: float, device="cpu", max_iter: int = 2000,
               l2: float = 0.0, tol_grad: float = 1e-8, tol_change: float = 1e-12):
    """Minimise focal loss + l2 * ||w||^2 (bias not penalised) by full-batch L-BFGS in float64
    from (w0, b0). converged = L-BFGS stopped on its own tolerance (gradient or no progress),
    not on the iteration / evaluation cap. Returns (w, b, info)."""
    import torch
    X = torch.as_tensor(Xtr).to(device).double()
    y = torch.as_tensor(np.asarray(ytr, np.float64)).to(device)
    w = torch.tensor(np.asarray(w0, np.float64), device=device, requires_grad=True)
    b = torch.tensor([float(b0)], dtype=torch.float64, device=device, requires_grad=True)
    max_eval = int(max_iter * 1.25)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, max_eval=max_eval,
                            tolerance_grad=tol_grad, tolerance_change=tol_change, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = focal_f64(torch.sigmoid(X @ w + b), y, alpha, gamma) + l2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    st = opt.state[w]
    n_iter, n_eval = int(st.get("n_iter", max_iter)), int(st.get("func_evals", max_eval))
    obj = float(closure())
    gmax = float(torch.max(w.grad.abs().max(), b.grad.abs().max()))
    info = {"l2": l2, "n_iter": n_iter, "func_evals": n_eval, "objective": obj, "max_abs_grad": gmax,
            "converged": n_iter < max_iter and n_eval < max_eval}
    del X, y
    return w.detach().cpu().numpy(), float(b.detach().cpu().numpy()[0]), info


def holdout_split(locations, frac: float, rng) -> list[str]:
    """Seeded hold-out of round(frac * n) whole locations (at least 1, at most n - 1)."""
    locs = sorted(set(locations))
    k = min(max(1, int(round(frac * len(locs)))), len(locs) - 1)
    return sorted(rng.choice(locs, size=k, replace=False).tolist())


def choose_l2(holdout_loss: dict) -> float:
    """L2 strength with the lowest held-out-train loss (ties -> stronger regularisation)."""
    return min(holdout_loss, key=lambda l2: (holdout_loss[l2], -l2))


def convergence_rule(gaps: dict, tol: float = 0.01) -> str:
    """Pre-set rule: 'lbfgs' if any seed's relative train-loss gap > tol, else 'stopped'."""
    return "lbfgs" if any(g > tol + EPS for g in gaps.values()) else "stopped"


def lbfgs_guard(seed_checks: dict) -> tuple[bool, list[str]]:
    """Pre-set guard (D012): the L-BFGS heads may decide only if every seed's chosen L-BFGS head
    converged AND its held-out-train loss is not worse than the stopped head's."""
    why = []
    for s, c in seed_checks.items():
        if not c["lbfgs_converged"]:
            why.append(f"seed {s}: L-BFGS did not converge")
        if c["holdout_loss_lbfgs"] > c["holdout_loss_stopped"]:
            why.append(f"seed {s}: L-BFGS held-out-train loss {c['holdout_loss_lbfgs']:.6f} > "
                       f"stopped {c['holdout_loss_stopped']:.6f}")
    return not why, why


def combine_decision(deciding: str, guard_ok: bool, verdicts: dict) -> tuple[str, str]:
    """(final decision, reason). deciding in {'stopped','lbfgs'}; verdicts maps
    'seed_mean' / 'seed_mean_lbfgs' -> final_verdict dict."""
    if deciding == "stopped":
        return verdicts["seed_mean"]["verdict"], "all train-loss gaps <= 1 %: stopped heads decide"
    if not guard_ok:
        return "owner_decides_full_retrain", "gap > 1 % but guard failed: L-BFGS heads cannot decide (D012)"
    return verdicts["seed_mean_lbfgs"]["verdict"], "gap > 1 % and guard passed: L-BFGS heads decide"


def headed_state_dict(state: dict, w, b) -> dict:
    """Copy of a CNN state_dict with only decoder.head.0.{weight,bias} replaced."""
    import torch
    out = {k: v.detach().cpu().clone() for k, v in state.items()}
    W0, B0 = out[HEAD_KEYS[0]], out[HEAD_KEYS[1]]
    out[HEAD_KEYS[0]] = torch.as_tensor(np.asarray(w), dtype=W0.dtype).view_as(W0)
    out[HEAD_KEYS[1]] = torch.as_tensor([b], dtype=B0.dtype).view_as(B0)
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step1_prefix", default="results/tables/cnn_label_mismatch_val",
                    help="read for the combined report and a cross-check only (no gate)")
    ap.add_argument("--train_manifest", default="data/processed/tile_manifest.csv")
    ap.add_argument("--val_manifest", default="data/processed/tile_manifest_physical_v3_val.csv")
    ap.add_argument("--cnn_ckpt", default="checkpoints/cnn_epoch_0007.pt")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7])
    ap.add_argument("--exclude_locations", nargs="*", default=list(CLEAN_TRAIN_EXCLUDE),
                    help="train locations to drop (default: clean train set, D010/D011, K022); "
                         "pass with no names to keep all")
    ap.add_argument("--n_train_tiles", type=int, default=800)
    ap.add_argument("--train_px_per_tile", type=int, default=1024)
    ap.add_argument("--px_per_tile", type=int, default=2048, help="E012 val sampling")
    ap.add_argument("--pixel_seed", type=int, default=0, help="E012 val sampling")
    ap.add_argument("--max_epochs", type=int, default=50)
    ap.add_argument("--plateau_rel_tol", type=float, default=0.01)
    ap.add_argument("--plateau_window", type=int, default=3)
    ap.add_argument("--lbfgs_max_iter", type=int, default=2000)
    ap.add_argument("--l2_grid", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1])
    ap.add_argument("--holdout_frac", type=float, default=0.2, help="share of clean train LOCATIONS held out")
    ap.add_argument("--n_holdout_tiles", type=int, default=200)
    ap.add_argument("--gap_tol", type=float, default=0.01,
                    help="pre-set: relative train-loss gap above which the L-BFGS heads decide")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--focal_alpha", type=float, default=0.75)
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_tiles_per_location", type=int, default=None)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--ckpt_stem", default="cnn_epoch_0007_headv3")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    if args.smoke:
        args.max_tiles_per_location = args.max_tiles_per_location or 3
        args.n_train_tiles = min(args.n_train_tiles, 20)
        args.n_holdout_tiles = min(args.n_holdout_tiles, 10)
        args.max_epochs = min(args.max_epochs, 5)
        args.n_boot = min(args.n_boot, 100)
    partial = bool(args.max_tiles_per_location)
    if partial and ("smoke" not in args.out_prefix or "smoke" not in args.ckpt_dir):
        sys.exit("partial runs must write to an out_prefix AND ckpt_dir containing 'smoke'")

    prefix = _abs(args.out_prefix)
    ckpt_dir = _abs(args.ckpt_dir)
    ckpts = {s: ckpt_dir / f"{args.ckpt_stem}_s{s}.pt" for s in args.seeds}
    ckpts_lbfgs = {s: ckpt_dir / f"{args.ckpt_stem}_lbfgs_s{s}.pt" for s in args.seeds}
    if Path(f"{prefix}_pooled.csv").exists() or any(p.exists() for p in [*ckpts.values(), *ckpts_lbfgs.values()]):
        sys.exit(f"Refusing to overwrite {prefix}_* or {args.ckpt_stem}_s*.pt")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import torch
    from src.data.dem_window import read_label_tile
    v3 = load_hazard_rule("physical_v3")
    cnn, dev = load_cnn(_abs(args.cnn_ckpt), args.device)
    for p in cnn.parameters():
        p.requires_grad_(False)
    hook = HeadInput(cnn)
    w0, b0 = head_params(cnn)

    with open(_abs(args.val_manifest)) as f:
        val = list(csv.DictReader(f))
    if any(r["split"] != "val" for r in val):
        sys.exit("val manifest must contain only val tiles (fix plan rule 3)")
    with open(_abs(args.train_manifest)) as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    overlap = {r["alias"] for r in train} & {r["alias"] for r in val}
    if overlap:
        sys.exit(f"train/val share locations: {sorted(overlap)}")
    try:
        train, exclusion = filter_train(train, args.exclude_locations)
    except ValueError as e:
        sys.exit(str(e))
    print(f"clean train set: dropped {exclusion['n_excluded_tiles']} tiles from "
          f"{list(exclusion['excluded_locations'])}; {exclusion['n_kept_tiles']} tiles in "
          f"{len(exclusion['kept_locations'])} locations remain", flush=True)

    # ---------------- per seed: train features, fit head (TRAIN ONLY) ----------------
    heads, fit_rows, checked, sampled = {}, [], False, {}
    heads_lbfgs, gaps, conv = {}, {}, {}
    fdev = dev if dev.type == "cuda" else "cpu"
    A, G = args.focal_alpha, args.focal_gamma

    def extract(rows, picks, rng):
        """Features + v3 truth at up to train_px_per_tile valid pixels of each picked train tile."""
        nonlocal checked
        X, Y = [], []
        for i in picks:
            r = rows[i]
            a, rr, cc = r["alias"], int(r["row"]), int(r["col"])
            slope = read_label_tile(a, "slope", rr, cc).astype(np.float64)
            rough = read_label_tile(a, "roughness", rr, cc).astype(np.float64)
            valid = np.load(r["valid_npy"]).astype(bool) & np.isfinite(slope) & np.isfinite(rough)
            haz = compute_hazard_mask(slope, rough, valid, v3).astype(bool)
            idx = sample_pixels(valid, args.train_px_per_tile, rng)
            if idx.size == 0:
                continue
            f, prob = features_at(cnn, hook, np.load(r["image_npy"]).astype(np.float32), idx, dev)
            if not checked:   # the hooked features + head must reproduce the model output
                err = float(np.max(np.abs(apply_head(f.numpy(), w0, b0) - prob.numpy())))
                if err > 1e-4:
                    sys.exit(f"hooked features do not reproduce the CNN output (max err {err:.2e})")
                checked = True
            X.append(f.half().numpy())
            Y.append(haz.ravel()[idx])
        return np.concatenate(X), np.concatenate(Y).astype(bool)

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        hold = holdout_split([r["alias"] for r in train], args.holdout_frac, rng)
        fit_pool = [r for r in train if r["alias"] not in hold]
        hold_pool = [r for r in train if r["alias"] in hold]
        pick = rng.choice(len(fit_pool), size=min(args.n_train_tiles, len(fit_pool)), replace=False)
        hpick = rng.choice(len(hold_pool), size=min(args.n_holdout_tiles, len(hold_pool)), replace=False)
        sampled[seed] = dict(sorted(Counter(fit_pool[i]["alias"] for i in pick).items()))
        if set(sampled[seed]) & (set(exclusion["excluded_locations"]) | set(hold)):
            sys.exit("excluded or held-out location in the fit sample")   # cannot happen
        Xtr, ytr = extract(fit_pool, pick, rng)
        Xho, yho = extract(hold_pool, hpick, rng)
        w, b, n_ep, hist, plateau = fit_head(
            Xtr, ytr, w0, b0, seed, args.max_epochs, args.lr, args.batch, args.weight_decay,
            A, G, device=fdev, rel_tol=args.plateau_rel_tol, window=args.plateau_window)
        heads[seed] = (w, b)
        # convergence check (TRAIN ONLY, D012): float64 L-BFGS + L2, l2 chosen on held-out train locations
        grid, fits = [], {}
        for l2 in args.l2_grid:
            wl_, bl_, info = lbfgs_head(Xtr, ytr, w0, b0, A, G, device=fdev,
                                        max_iter=args.lbfgs_max_iter, l2=l2)
            fits[l2] = (wl_, bl_)
            grid.append({**info, "train_loss": train_loss(Xtr, ytr, wl_, bl_, A, G, fdev),
                         "holdout_loss": train_loss(Xho, yho, wl_, bl_, A, G, fdev)})
        l2_star = choose_l2({g["l2"]: g["holdout_loss"] for g in grid})
        chosen = next(g for g in grid if g["l2"] == l2_star)
        wl, bl = fits[l2_star]
        heads_lbfgs[seed] = (wl, bl)
        l_stop = train_loss(Xtr, ytr, w, b, A, G, fdev)
        l_lbfgs = chosen["train_loss"]
        gaps[seed] = (l_stop - l_lbfgs) / l_stop
        conv[seed] = {"holdout_locations": hold, "n_fit_px": int(ytr.size), "n_holdout_px": int(yho.size),
                      "fit_prevalence": float(ytr.mean()), "holdout_prevalence": float(yho.mean()),
                      "train_loss_original": train_loss(Xtr, ytr, w0, b0, A, G, fdev),
                      "train_loss_stopped": l_stop, "train_loss_lbfgs": l_lbfgs, "rel_gap": gaps[seed],
                      "holdout_loss_original": train_loss(Xho, yho, w0, b0, A, G, fdev),
                      "holdout_loss_stopped": train_loss(Xho, yho, w, b, A, G, fdev),
                      "holdout_loss_lbfgs": chosen["holdout_loss"],
                      "stopped_epochs": n_ep, "plateau_reached": plateau,
                      "lbfgs_l2_chosen": l2_star, "lbfgs_converged": chosen["converged"],
                      "lbfgs_n_iter": chosen["n_iter"], "lbfgs_max_abs_grad": chosen["max_abs_grad"],
                      "lbfgs_grid": grid}
        for h in hist:
            fit_rows.append({"seed": seed, **h, "final": h["epoch"] == n_ep, "plateau_reached": plateau,
                             "n_train_px": int(ytr.size), "train_prevalence": float(ytr.mean())})
        meta = {"base_ckpt": args.cnn_ckpt, "seed": seed, "label_rule": "physical_v3",
                "trained": "decoder.head.0 only", "train_set": "clean minus held-out locations (below)",
                "excluded_locations": exclusion["excluded_locations"], "holdout_locations": hold,
                "sampled_train_tiles_per_location": sampled[seed], "convergence": conv[seed],
                "args": vars(args), "code": "uncommitted working tree"}
        torch.save({"model": headed_state_dict(cnn.state_dict(), w, b),
                    "meta": {**meta, "fit": "AdamW, epochs by train-loss plateau", "n_epochs": n_ep}},
                   ckpts[seed])
        torch.save({"model": headed_state_dict(cnn.state_dict(), wl, bl),
                    "meta": {**meta, "fit": f"full-batch float64 L-BFGS, l2 {l2_star:g} (held-out-train choice)"}},
                   ckpts_lbfgs[seed])
        c_ = conv[seed]
        print(f"seed {seed}: hold-out {hold}; {ytr.size} fit px (prev {ytr.mean():.3f}), {yho.size} held-out px | "
              f"stopped {n_ep} ep ({'plateau' if plateau else 'CAP HIT'}) train {l_stop:.5f} held-out "
              f"{c_['holdout_loss_stopped']:.5f} | L-BFGS l2 {l2_star:g} "
              f"({chosen['n_iter']} it, {'converged' if chosen['converged'] else 'NOT converged'}) train "
              f"{l_lbfgs:.5f} held-out {chosen['holdout_loss']:.5f} | rel gap {100 * gaps[seed]:.2f} % | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        del Xtr, ytr, Xho, yho

    # pre-set convergence rule + guard, applied BEFORE any val number exists
    deciding = convergence_rule(gaps, args.gap_tol)
    guard_ok, guard_why = lbfgs_guard(conv)
    print(f"convergence rule: gaps {[f'{100 * g:.2f} %' for g in gaps.values()]} -> "
          f"{'L-BFGS heads would decide' if deciding == 'lbfgs' else 'stopped heads decide'}; "
          f"guard {'passed' if guard_ok else 'FAILED: ' + '; '.join(guard_why)}", flush=True)

    # ---------------- single val pass: E012 pixels, original vs refit heads ----------------
    todo = select_tiles(val, args.max_tiles_per_location)
    refit = [f"s{s}" for s in args.seeds]
    refit_lbfgs = [f"l{s}" for s in args.seeds] if deciding == "lbfgs" else []
    names = ["original"] + refit + refit_lbfgs
    st = {k: [] for k in (*names, "y", "alias", "tile")}
    n_dropped = 0
    for t_idx in todo:
        r = val[t_idx]
        idx, haz, _ = e012_pixels(r["valid_npy"], r["risk_npy"], r["hazard_npy"], t_idx,
                                  args.px_per_tile, args.pixel_seed)
        # same pixel set as Step 1: drop sampled pixels with non-finite slope/roughness
        rr, cc = int(r["row"]), int(r["col"])
        keep = (np.isfinite(read_label_tile(r["alias"], "slope", rr, cc).ravel()[idx])
                & np.isfinite(read_label_tile(r["alias"], "roughness", rr, cc).ravel()[idx]))
        n_dropped += int((~keep).sum())
        idx, haz = idx[keep], haz[keep]
        f, prob = features_at(cnn, hook, np.load(r["image_npy"]).astype(np.float32), idx, dev)
        st["original"].append(prob.numpy().astype(np.float64))
        for s in args.seeds:
            st[f"s{s}"].append(apply_head(f.numpy(), *heads[s]))
            if refit_lbfgs:
                st[f"l{s}"].append(apply_head(f.numpy(), *heads_lbfgs[s]))
        st["y"].append(haz)
        st["alias"].append(np.full(idx.size, r["alias"], dtype=object))
        st["tile"].append(np.full(idx.size, t_idx))
    c = {k: np.concatenate(v) for k, v in st.items()}
    y = c["y"].astype(bool)
    locs = sorted(set(c["alias"]))
    loc = np.array([locs.index(a) for a in c["alias"]])
    groups = {"seed_mean": refit, **({"seed_mean_lbfgs": refit_lbfgs} if refit_lbfgs else {})}

    # pooled: location bootstrap, one W for every head (paired)
    W = boot_weights(len(locs), args.n_boot, np.random.default_rng(args.boot_seed))
    pb = {n: boot_curves(c[n], {"v3": y}, loc, len(locs), W)["v3"] for n in names}
    pooled = {n: exact_metrics(c[n], y) for n in names}
    # per location: approximate tile bootstrap, one Wt per location for every head
    per, lb = {n: {} for n in names}, {}
    for l, a in enumerate(locs):
        sel = loc == l
        tiles, tgrp = np.unique(c["tile"][sel], return_inverse=True)
        Wt = boot_weights(tiles.size, args.n_boot, np.random.default_rng([args.boot_seed, l]))
        lb[a] = {n: boot_curves(c[n][sel], {"v3": y[sel]}, tgrp, tiles.size, Wt)["v3"] for n in names}
        for n in names:
            per[n][a] = exact_metrics(c[n][sel], y[sel])

    rows_pooled, rows_loc = [], []
    for n in names + list(groups):
        grp = n in groups
        hs = groups[n] if grp else [n]
        fit = ("original" if n == "original" else
               "lbfgs" if n in refit_lbfgs or n == "seed_mean_lbfgs" else "stopped")
        row = {"head": n, "fit": fit}
        if not grp:
            row.update(pooled[n])
        for k in ("auroc", "prauc"):
            if grp:
                row[k] = float(np.mean([pooled[h][k] for h in hs]))
                row[f"{k}_std_over_seeds"] = float(np.std([pooled[h][k] for h in hs], ddof=1)) if len(hs) > 1 else float("nan")
            bt = np.mean([pb[h][k] for h in hs], axis=0)
            row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = ci(bt)
            if n != "original":
                row[f"gain_{k}"] = row[k] - pooled["original"][k]
                row[f"gain_{k}_ci_lo"], row[f"gain_{k}_ci_hi"] = ci(bt - pb["original"][k])
                d_loc = np.array([np.mean([per[h][a][k] for h in hs]) - per["original"][a][k] for a in locs])
                row[f"gain_{k}_wilcoxon_p_locations"] = wilcoxon_p(d_loc)
        row["ci_method"] = f"location bootstrap n={args.n_boot}"
        rows_pooled.append(row)
        for a in locs:
            lrow = {"head": n, "fit": row["fit"], "alias": a}
            if not grp:
                lrow.update(per[n][a])
            for k in ("auroc", "prauc"):
                if grp:
                    lrow[k] = float(np.mean([per[h][a][k] for h in hs]))
                bt = np.mean([lb[a][h][k] for h in hs], axis=0)
                lrow[f"{k}_ci_lo"], lrow[f"{k}_ci_hi"] = ci(bt)
                if n != "original":
                    lrow[f"gain_{k}"] = lrow[k] - per["original"][a][k]
                    lrow[f"gain_{k}_ci_lo"], lrow[f"gain_{k}_ci_hi"] = ci(bt - lb[a]["original"][k])
            lrow["ci_method"] = f"{LOC_CI} n={args.n_boot}"
            rows_loc.append(lrow)

    def group_verdict(g):
        mean_row = next(r for r in rows_pooled if r["head"] == g)
        return final_verdict(mean_row["gain_auroc"],
                             {r["alias"]: r["gain_auroc"] for r in rows_loc if r["head"] == g})

    verdicts = {g: group_verdict(g) for g in groups}
    decide_group = "seed_mean_lbfgs" if deciding == "lbfgs" else "seed_mean"
    final, final_reason = combine_decision(deciding, guard_ok, verdicts)
    verdict = verdicts[decide_group]
    per_seed = {h: final_verdict(pooled[h]["auroc"] - pooled["original"]["auroc"],
                                 {a: per[h][a]["auroc"] - per["original"][a]["auroc"] for a in locs})["verdict"]
                for h in groups[decide_group]}
    convergence = {"rule": f"any seed rel gap > {args.gap_tol:.0%} -> L-BFGS heads decide (pre-set, train only, D012)",
                   "guard": "L-BFGS may decide only if every seed converged AND held-out-train loss "
                            "<= stopped head's; else owner_decides_full_retrain (D012)",
                   "gaps": {str(s): g for s, g in gaps.items()},
                   "deciding_heads": deciding, "guard_ok": guard_ok, "guard_failures": guard_why,
                   "warning": ("an L-BFGS reference did not converge: its gap may be under-estimated"
                               if deciding == "stopped" and not all(c["lbfgs_converged"] for c in conv.values())
                               else ""),
                   "per_seed": {str(s): v for s, v in conv.items()}}

    step1 = None
    d1 = _abs(f"{args.step1_prefix}_decision.json")
    if d1.exists():
        step1 = json.loads(d1.read_text())
    p1 = _abs(f"{args.step1_prefix}_pooled.csv")
    step1_auroc = None
    if p1.exists():
        with open(p1) as fh:
            step1_auroc = float(next(r for r in csv.DictReader(fh) if r["truth"] == "v3")["auroc"])
        if not partial and abs(step1_auroc - pooled["original"]["auroc"]) > 1e-4:
            print(f"WARNING: original head AUROC {pooled['original']['auroc']:.6f} != Step 1 (b) "
                  f"{step1_auroc:.6f}", flush=True)

    write_csv(Path(f"{prefix}_pooled.csv"), rows_pooled)
    write_csv(Path(f"{prefix}_per_location.csv"), rows_loc)
    write_csv(Path(f"{prefix}_fit.csv"), fit_rows)
    report = {"final_decision": final, "final_reason": final_reason,
              "owner_action_preset_D012": ("FULL CNN RETRAIN (v3 labels, clean train set)"
                                           if final == "owner_decides_full_retrain" else "keep cnn_epoch_0007"),
              "governing": f"Step 2 {decide_group} AUROC gain (point estimates)",
              "step2": verdict, "step2_per_seed_verdict_sensitivity": per_seed,
              "step2_convergence_check": convergence,
              "step2_verdict_by_fit": {g: v["verdict"] for g, v in verdicts.items()},
              "step2_stopped_heads_not_deciding": verdicts["seed_mean"] if deciding == "lbfgs" else None,
              "step1_verdict_informative": step1.get("verdict") if step1 else None,
              "step1_decision": step1,
              "step2_train_set": {"excluded_locations": exclusion["excluded_locations"],
                                  "n_excluded_tiles": exclusion["n_excluded_tiles"],
                                  "n_kept_tiles": exclusion["n_kept_tiles"],
                                  "n_kept_locations": len(exclusion["kept_locations"])},
              "smoke": partial, "note": "smoke run — decision is NOT valid" if partial else ""}
    with open(f"{prefix}_decision.json", "w") as fh:
        json.dump(report, fh, indent=2)
    import platform
    with open(f"{prefix}_meta.json", "w") as fh:
        json.dump({"args": vars(args), "step1_v3_auroc": step1_auroc, "locations": locs,
                   "n_val_px": int(y.size), "n_val_tiles": len(todo), "n_val_dropped_nonfinite": n_dropped,
                   "epochs": {str(s): next(r["epoch"] for r in fit_rows if r["seed"] == s and r["final"])
                              for s in args.seeds},
                   "checkpoints": {str(s): str(p) for s, p in ckpts.items()},
                   "checkpoints_lbfgs": {str(s): str(p) for s, p in ckpts_lbfgs.items()},
                   "convergence_check": convergence,
                   "train_exclusion": exclusion,
                   "sampled_train_tiles_per_location": {str(s): v for s, v in sampled.items()},
                   "smoke": partial, "device": str(dev), "torch": torch.__version__,
                   "python": platform.python_version(), "runtime_s": round(time.time() - t0, 1),
                   "code": "uncommitted working tree",
                   "notes": ["epoch count chosen on train loss only; val evaluated once",
                             f"per-location CIs: {LOC_CI}",
                             "TV term of the training loss omitted (pixel samples)",
                             "head refit on the clean train set; the frozen CNN body (cnn_epoch_0007) was "
                             "trained WITH the excluded locations (K022) — not undone by a head refit",
                             "smoke run — decision is NOT valid" if partial else ""]}, fh, indent=2)
    for r in rows_pooled:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("REPORT:", json.dumps(report, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
