"""
train_judge.py - training of the GNN corridor judge on the TRAIN split only (D038; corridor-judge plan Task 6).

Modes (every output is written under a temporary name and renamed when complete; nothing is overwritten):

  subset  K=3 candidate subset on TRAIN (raw k1 success, not found = 0, no px fallback): base|1|k1 forced,
          then greedy forward selection on pair-pooled best-of-subset success, ties to the lower column
          index; on all train locations and leave-one-location-out (LOLO) for stability
          -> <prefix>_k3_subset.json
  cv      E* of one model (mlp | gnn): 4-fold location-grouped CV on TRAIN with seed 42, folds of
          results/tables/oof_cnn_folds.csv; per fold the Standardiser is fitted on the training folds only,
          the model is trained for MAX_EPOCHS and after every epoch the held-out top-1 success is recorded
          (pair-pooled over the fold; not found / empty ranking = failure, no px fallback)
          -> <prefix>_cv_<model>.csv (fold, epoch, top1, ...) and <prefix>_cv_<model>.json (E*, curves)
  fit     one seed (42 | 123 | 7) of one arm (tag main | nounc | k3; nounc and k3 are GNN only) on ALL
          train locations for exactly E epochs (E* of the model's CV; nounc and k3 reuse E*_gnn), Standardiser
          fitted on train only; then
            1. checkpoint  <ckpt_dir>/judge_<model>_<tag>_s<seed>.pt   (atomic_torch_save, K031)
            2. train record <prefix>_train_<model>_<tag>_s<seed>.json  (wall, epoch losses, non-finite, GPU peak)
            3. val is loaded and scored ONCE, after the last optimiser step, with the final weights
               -> <prefix>_scores_<model>_<tag>_s<seed>_val.csv  (pair_id + one logit column per variant key)
          A non-finite train loss stops the run BEFORE any val access: no checkpoint, no scores, a
          <prefix>_train_<model>_<tag>_s<seed>_FAILED_<stamp>.json record and exit code 3 (D038 seed rule;
          the launcher retrains once with the same seed).
          Any other exception inside the training loop writes the same FAILED json and exits 5. Refusals and
          data / device errors before training exit 1 (the runner counts only 3 and 5 as seed failures).
  score   restart helper: scores val from an existing fit checkpoint when the scores CSV is missing (a crash
          after training); refuses if the CSV exists. Same scoring code as fit.
  status  read-only summary per arm and seed (scored / trained / failures, finished time) and the day-4
          GNN gate line.

Val lock: subset and cv run entirely, and fit runs until its checkpoint and train record are written, inside
val_locked(); while it is held, building any non-train JudgeData (the module's JudgeData is a guarded
factory) or a loader over non-train data raises ValAccessError. A full fit also refuses a CV json that was
not a seed-42, 40-epoch CV on the same train shard files (name, size, sha256).

Fixed (D038, no search): AdamW lr 1e-3, weight decay 1e-4, batch 256 pairs (consecutive pairs of a seeded
permutation of ALL train pairs; only the informative rows of a batch are forwarded, which gives the same loss
and gradient as forwarding all 256 because listwise_loss averages over informative rows and the pair graphs
are independent), max 40 epochs, grad-norm clip 1.0, torch.manual_seed(seed), numpy default_rng(seed).

Smoke: 'smoke' in the NAME of --out_prefix. Smoke data (npz dir / outcomes prefix named *smoke*) may only
write to a smoke prefix, --max_epochs (CV) and an --epochs without a CV json are smoke-only, and a smoke run
may not use checkpoints/judge. A full run must cover all 26 OOF train locations.

Run from project root (full run detached, one GPU job at a time: powershell -File
scripts/start_judge_train_window.ps1):
    python scripts/train_judge.py --mode subset
    python scripts/train_judge.py --mode cv  --model mlp
    python scripts/train_judge.py --mode fit --model mlp --tag main --seed 42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from torch_geometric.data import Batch

from src.data.judge_dataset import DEFAULT_NPZ_DIR, DEFAULT_OUTCOMES_PREFIX, OOF_FOLDS
from src.data.judge_dataset import JudgeData as _JudgeData
from src.data.judge_dataset import Standardiser, check_schema, find_shards
from src.models.corridor_judge import GnnJudge, PooledMLPJudge, informative, listwise_loss, rank_found
from src.utils.atomic_save import atomic_torch_save

MODELS = ("mlp", "gnn")
TAGS = ("main", "nounc", "k3")
SEEDS = (42, 123, 7)
CV_SEED, N_FOLDS = 42, 4
LR, WEIGHT_DECAY, BATCH, MAX_EPOCHS, GRAD_CLIP = 1e-3, 1e-4, 256, 40, 1.0
FORCED = "base|1|k1"
K_SUBSET = 3
DEFAULT_PREFIX = "results/tables/judge"
DEFAULT_CKPT_DIR = "checkpoints/judge"
VAL_PAIRS_FULL, VAL_LOCATIONS_FULL = 38200, 7          # D038 val set (first 10 pairs of 3,820 tiles)
# Exit codes. The runner counts ONLY 3 and 5 as D038 training failures (retrain once with the same seed);
# any other non-zero exit without a checkpoint (refusal, bad data, device missing, external kill) stops it.
EXIT_NONFINITE = 3        # non-finite train loss (FAILED json written, no checkpoint, val untouched)
EXIT_TRAIN_ERROR = 5      # exception raised inside the training loop (FAILED json written, no checkpoint)

# ----------------------------------------------------------------------------- val lock (Review Focus 5)
# Every JudgeData of this module is built through the guarded factory below. While a selection or training
# phase holds val_locked() (all of subset and cv; fit until its checkpoint and train record are written),
# building any non-train set raises, so no train-side code path can read val, with or without make_loader.
_VAL_LOCKED = 0


class ValAccessError(RuntimeError):
    pass


class val_locked:
    def __enter__(self):
        global _VAL_LOCKED
        _VAL_LOCKED += 1
        return self

    def __exit__(self, *exc):
        global _VAL_LOCKED
        _VAL_LOCKED -= 1
        return False


def val_is_locked() -> bool:
    return _VAL_LOCKED > 0


def JudgeData(set_name, *args, **kwargs):
    """src.data.judge_dataset.JudgeData, refusing every non-train set while val_locked() is held."""
    if set_name != "train" and val_is_locked():
        raise ValAccessError(f"JudgeData({set_name!r}) during a train-side phase (D038: val is scored once, "
                             "after training)")
    return _JudgeData(set_name, *args, **kwargs)


class NonFiniteLoss(RuntimeError):
    def __init__(self, record: dict):
        super().__init__(f"non-finite train loss: {record.get('nonfinite')}")
        self.record = record


# --------------------------------------------------------------------------- paths and atomic output
def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def is_smoke(prefix) -> bool:
    """'smoke' in the prefix NAME only (a parent directory never makes a run a smoke)."""
    return "smoke" in Path(str(prefix)).name


def _tmp(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".tmp")


def write_text_atomic(path, text: str) -> None:
    path, tmp = Path(path), _tmp(path)
    try:
        with open(tmp, "w", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def csv_text(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def _json(obj) -> str:
    return json.dumps(obj, indent=1, allow_nan=False)


def refuse_existing(paths) -> None:
    hit = [str(p) for p in paths if Path(p).exists()]
    if hit:
        sys.exit("Refusing to overwrite: " + ", ".join(hit))


def out_paths(args) -> dict[str, Path]:
    pre = str(_abs(args.out_prefix))
    out = {"subset": Path(f"{pre}_k3_subset.json")}
    if getattr(args, "model", None):
        out["cv_csv"] = Path(f"{pre}_cv_{args.model}.csv")
        out["cv_json"] = Path(f"{pre}_cv_{args.model}.json")
    if getattr(args, "model", None) and getattr(args, "tag", None) and getattr(args, "seed", None) is not None:
        name = f"{args.model}_{args.tag}_s{args.seed}"
        out["ckpt"] = Path(args.ckpt_dir) / f"judge_{name}.pt"
        out["train_json"] = Path(f"{pre}_train_{name}.json")
        out["scores"] = Path(f"{pre}_scores_{name}_val.csv")
        out["failed"] = Path(f"{pre}_train_{name}_FAILED_{time.strftime('%Y%m%d_%H%M%S')}.json")
    return out


def env_info(device) -> dict:
    import torch_geometric
    info = {"python": platform.python_version(), "torch": torch.__version__, "pyg": torch_geometric.__version__,
            "numpy": np.__version__, "device": str(device), "host": platform.node(),
            "torch_threads": torch.get_num_threads()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


# --------------------------------------------------------------------------- pure selection functions
def cv_folds(path=OOF_FOLDS) -> dict[str, int]:
    """Train alias -> OOF fold (results/tables/oof_cnn_folds.csv)."""
    with open(_abs(path), newline="") as fh:
        out = {r["alias"]: int(r["fold"]) for r in csv.DictReader(fh)}
    if not out or set(out.values()) - set(range(N_FOLDS)):
        raise ValueError(f"{path}: folds must be 0..{N_FOLDS - 1}, got {sorted(set(out.values()))}")
    return out


def cv_split(aliases: np.ndarray, folds: dict[str, int]) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """[(fold, train_idx, heldout_idx)] for fold 0..3: held out = pairs of that fold's locations."""
    aliases = np.asarray(aliases)
    unknown = sorted(set(aliases.tolist()) - set(folds))
    if unknown:
        raise ValueError(f"locations without an OOF fold (never in CV): {unknown}")
    fold_of = np.array([folds[a] for a in aliases.tolist()], np.int64)
    return [(f, np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f)) for f in range(N_FOLDS)]


def choose_epochs(curves: np.ndarray) -> int:
    """1-based argmax over epochs of the plain mean of the fold curves; ties -> the smaller epoch."""
    c = np.asarray(curves, np.float64)
    if c.ndim != 2 or c.shape[0] == 0 or c.shape[1] == 0:
        raise ValueError(f"curves must be (n_folds >= 1, max_epochs >= 1), got {c.shape}")
    if not np.isfinite(c).all():
        raise ValueError("non-finite CV curve value")
    return int(np.argmax(c.mean(0))) + 1


def best_of(success: np.ndarray, cols: list[int]) -> float:
    """Pair-pooled best-of-subset success (mean over pairs of the max over the subset's columns)."""
    return float(np.asarray(success, np.float64)[:, cols].max(1).mean()) if len(success) else 0.0


def greedy_subset(success: np.ndarray, keys: list[str], k: int = K_SUBSET, forced: str = FORCED) -> list[str]:
    """forced key first, then greedy forward selection maximising pooled best-of-subset success;
    ties -> the lower column index."""
    s = np.asarray(success, np.float64)
    keys = list(keys)
    if s.ndim != 2 or s.shape[1] != len(keys):
        raise ValueError(f"success {s.shape} does not match {len(keys)} keys")
    if forced not in keys:
        raise ValueError(f"forced key {forced!r} not in {keys}")
    if not 1 <= k <= len(keys):
        raise ValueError(f"k={k} out of 1..{len(keys)}")
    chosen = [keys.index(forced)]
    while len(chosen) < k:
        cur = s[:, chosen].max(1) if len(s) else np.zeros(0)
        best_j, best_v = None, -np.inf
        for j in range(len(keys)):
            if j in chosen:
                continue
            v = float(np.maximum(cur, s[:, j]).mean()) if len(s) else 0.0
            if v > best_v:                                 # strict: ties keep the lower index
                best_j, best_v = j, v
        chosen.append(best_j)
    return [keys[j] for j in chosen]


def top1_success(logits: np.ndarray, found: np.ndarray, success: np.ndarray) -> np.ndarray:
    """(P,) success of each pair's top-ranked found candidate; 0 if none is found (no px fallback, D038)."""
    out = np.zeros(len(logits), np.float64)
    for i in range(len(logits)):
        r = rank_found(logits[i], found[i])
        out[i] = float(success[i, r[0]]) if r else 0.0
    return out


# --------------------------------------------------------------------------- data feeding
def precompute_pooled(d: JudgeData) -> np.ndarray:
    """(P, K, 2 Fn) float32 corridor-pooled node features (call AFTER standardisation)."""
    fn = d.node_x.shape[1]
    out = np.zeros((len(d), d.K, 2 * fn), np.float32)
    for i in range(len(d)):
        out[i] = d.pooled(i)
    return out


def make_loader(d: JudgeData, kind: str, order: np.ndarray, batch_size: int, *, train: bool,
                pooled: np.ndarray | None, device):
    """Generator of (idx, inputs, success, found) over ``order`` in chunks of batch_size pairs.

    train=True forwards only the informative pairs of each chunk (the others add nothing to listwise_loss);
    a chunk without one yields (idx, None, None, None). inputs: (cand_x, pooled) tensors for the MLP, a
    torch_geometric Batch of pair graphs for the GNN. Raises ValAccessError (at creation) for non-train data
    while val_locked() is held.
    """
    if d.set_name != "train" and val_is_locked():
        raise ValAccessError(f"loader over {d.set_name!r} data during a train-side phase")
    return _batches(d, kind, order, batch_size, train, pooled, device)


def _batches(d, kind, order, batch_size, train, pooled, device):
    inf = informative(torch.from_numpy(d.success), torch.from_numpy(d.found)).numpy() if train else None
    for s in range(0, len(order), batch_size):
        b = np.asarray(order[s:s + batch_size])
        if train:
            b = b[inf[b]]
            if len(b) == 0:
                yield b, None, None, None
                continue
        succ = torch.from_numpy(d.success[b]).to(device)
        fnd = torch.from_numpy(d.found[b]).to(device)
        if kind == "mlp":
            inp = (torch.from_numpy(d.cand_x[b]).to(device), torch.from_numpy(pooled[b]).to(device))
        else:
            inp = Batch.from_data_list([d.pair_graph(int(i)) for i in b]).to(device)
        yield b, inp, succ, fnd


def forward(model, kind: str, inp) -> torch.Tensor:
    return model(*inp) if kind == "mlp" else model(inp)


def build_model(kind: str, n_node: int, n_cand: int, K: int):
    """n_node / n_cand = node_x / cand_x columns of the (standardised) data."""
    if kind == "mlp":
        kw = {"fc": n_cand, "fn": n_node}
        return PooledMLPJudge(**kw), kw
    kw = {"fn_in": n_node + 4 + K, "fc": n_cand}                # pair_graph x = node_x | 4 pair inputs | K bits
    return GnnJudge(**kw), kw


def optim_step(model, opt) -> None:
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()


def train_model(model, kind: str, d: JudgeData, pooled, epochs: int, rng, device, after_epoch=None) -> dict:
    """Train for exactly ``epochs`` epochs. Raises NonFiniteLoss at the first non-finite batch loss."""
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n_inf = int(informative(torch.from_numpy(d.success), torch.from_numpy(d.found)).sum())
    rec = {"epoch_loss": [], "epoch_s": [], "eval_s": [], "n_steps": 0, "n_empty_batches": 0, "nonfinite": None,
           "n_pairs": len(d), "n_informative": n_inf}
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        order = rng.permutation(len(d))
        tot, nb = 0.0, 0
        for _, inp, s, f in make_loader(d, kind, order, BATCH, train=True, pooled=pooled, device=device):
            if inp is None:
                rec["n_empty_batches"] += 1
                continue
            loss = listwise_loss(forward(model, kind, inp), s, f)
            lv = float(loss.detach())
            if not math.isfinite(lv):
                rec["nonfinite"] = {"epoch": ep, "batch": nb, "loss": str(lv)}
                raise NonFiniteLoss(rec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            optim_step(model, opt)
            rec["n_steps"] += 1
            tot += lv
            nb += 1
        rec["epoch_loss"].append(tot / nb if nb else None)
        rec["epoch_s"].append(time.time() - t0)
        msg = f"epoch {ep}/{epochs} loss {rec['epoch_loss'][-1]} ({rec['epoch_s'][-1]:.1f} s)"
        if after_epoch is not None:
            t1 = time.time()
            extra = after_epoch(ep, model)
            rec["eval_s"].append(time.time() - t1)
            msg += f" {extra}"
        print(msg, flush=True)
    rec["params_finite"] = bool(all(torch.isfinite(p).all() for p in model.parameters()))
    return rec


@torch.no_grad()
def predict(model, kind: str, d: JudgeData, pooled, device) -> np.ndarray:
    """(P, K) float32 logits of every pair of d, in d's order (model in eval mode: dropout off)."""
    model.eval()
    out = np.zeros((len(d), d.K), np.float32)
    for b, inp, _, _ in make_loader(d, kind, np.arange(len(d)), BATCH, train=False, pooled=pooled, device=device):
        out[b] = forward(model, kind, inp).float().cpu().numpy()
    return out


def peak_reset(device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_mb(device):
    return torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None


# --------------------------------------------------------------------------- argument resolution
def data_kwargs(args) -> dict:
    return {"npz_dir": args.npz_dir, "outcomes_prefix": args.outcomes_prefix}


def load_train(args, smoke: bool, variants=None, drop_unc=False) -> JudgeData:
    d = JudgeData("train", variants=variants, drop_unc=drop_unc, **data_kwargs(args))
    if not smoke:
        missing = sorted(set(cv_folds()) - set(d.aliases.tolist()))
        if missing:
            sys.exit(f"full run must cover all {len(cv_folds())} train locations; missing {missing}")
    return d


def _sha256(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def train_fingerprint(args) -> list[dict]:
    """Name, size and sha256 of every TRAIN shard file (npz and outcomes CSV) the run would load."""
    out = []
    for npz, oc in find_shards("train", args.npz_dir or DEFAULT_NPZ_DIR,
                               args.outcomes_prefix or DEFAULT_OUTCOMES_PREFIX):
        for p in (Path(npz), Path(oc)):
            out.append({"name": p.name, "size": p.stat().st_size, "sha256": _sha256(p)})
    return out


def resolve_epochs(args, smoke: bool, fingerprint=None) -> int:
    """E* of the model's CV json (nounc / k3 reuse E*_gnn). --epochs must equal it in a full run; without a
    CV json --epochs is accepted only in a smoke run. In a full run the CV json must also be a seed-42,
    40-epoch CV on exactly the train shards being fitted (same names, sizes and sha256; review M5)."""
    src = args.model if args.tag == "main" else "gnn"
    cvj = Path(f"{_abs(args.out_prefix)}_cv_{src}.json")
    if cvj.exists():
        js = json.loads(cvj.read_text())
        if js.get("model") != src:
            sys.exit(f"{cvj}: model {js.get('model')!r} != {src!r}")
        if not smoke:
            if js.get("seed") != CV_SEED or js.get("max_epochs") != MAX_EPOCHS or js.get("smoke"):
                sys.exit(f"{cvj}: not a full seed-{CV_SEED} {MAX_EPOCHS}-epoch CV (seed {js.get('seed')}, "
                         f"max_epochs {js.get('max_epochs')}, smoke {js.get('smoke')})")
            fp = train_fingerprint(args) if fingerprint is None else fingerprint
            if (js.get("data") or {}).get("fingerprint") != fp:
                sys.exit(f"{cvj}: E* was chosen on different train shards than the ones being fitted "
                         "(names / sizes / sha256 differ); rerun the CV")
        e_star = int(js["E_star"])
        if args.epochs is None:
            e = e_star
        elif int(args.epochs) != e_star and not smoke:
            sys.exit(f"--epochs {args.epochs} differs from E*_{src} = {e_star} of {cvj} (D038: fits reuse E*)")
        else:
            e = int(args.epochs)
    else:
        if not smoke:
            sys.exit(f"{cvj} missing: run --mode cv --model {src} first (D038: E* by CV on train)")
        if args.epochs is None:
            sys.exit("--epochs is required when no CV json exists (smoke)")
        e = int(args.epochs)
    if not 1 <= e <= MAX_EPOCHS:
        sys.exit(f"epochs {e} out of 1..{MAX_EPOCHS}")
    return e


def resolve_variants(args):
    if args.tag != "k3":
        return None
    p = out_paths(args)["subset"]
    if not p.exists():
        sys.exit(f"{p} missing: run --mode subset first")
    sub = json.loads(p.read_text())["subset"]
    if len(sub) != K_SUBSET or sub[0] != FORCED:
        sys.exit(f"{p}: unexpected subset {sub}")
    return sub


def pick_device(name: str):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda but CUDA is not available")
    return torch.device(name)


# --------------------------------------------------------------------------- modes
def run_subset(args, smoke: bool) -> None:
    out = out_paths(args)["subset"]
    refuse_existing([out])
    t0 = time.time()
    d = load_train(args, smoke)
    keys = list(d.variant_keys)
    succ = d.success.astype(np.float64)
    subset = greedy_subset(succ, keys, K_SUBSET, FORCED)
    steps = [best_of(succ, [keys.index(k) for k in subset[:j + 1]]) for j in range(len(subset))]
    lolo = {}
    for a in sorted(set(d.aliases.tolist())):
        m = d.aliases != a
        lolo[a] = greedy_subset(succ[m], keys, K_SUBSET, FORCED)
    res = {"subset": subset, "forced": FORCED, "k": K_SUBSET,
           "pooled_success_steps": steps, "pooled_success": steps[-1],
           "per_variant_pooled_success": {k: float(succ[:, j].mean()) for j, k in enumerate(keys)},
           "ceiling_all": best_of(succ, list(range(len(keys)))),
           "lolo": lolo,
           "lolo_agree": int(sum(set(s) == set(subset) for s in lolo.values())),
           "lolo_agree_ordered": int(sum(s == subset for s in lolo.values())),
           "n_locations": len(lolo), "n_pairs": len(d),
           "basis": "TRAIN raw k1 success, not found = 0, no px fallback (D038); pair-pooled",
           "data": {"shards": d.shard_files}, "smoke": smoke, "wall_s": time.time() - t0}
    write_text_atomic(out, _json(res))
    print(f"subset {subset} pooled {steps[-1]:.4f}; LOLO agreement {res['lolo_agree']}/{len(lolo)} -> {out}")


def run_cv(args, smoke: bool, device) -> None:
    if args.seed is not None and int(args.seed) != CV_SEED:
        sys.exit(f"CV uses seed {CV_SEED} only (D038)")
    if args.max_epochs is not None and not smoke:
        sys.exit("--max_epochs is smoke-only (D038: max 40 epochs)")
    max_ep = MAX_EPOCHS if args.max_epochs is None else int(args.max_epochs)
    if not 1 <= max_ep <= MAX_EPOCHS:
        sys.exit(f"--max_epochs out of 1..{MAX_EPOCHS}")
    paths = out_paths(args)
    refuse_existing([paths["cv_csv"], paths["cv_json"]])
    t_all = time.time()
    fingerprint = train_fingerprint(args)
    D = load_train(args, smoke)
    folds = cv_folds()
    rows, curves, frecs = [], [], []
    for f, tr_idx, ho_idx in cv_split(D.aliases, folds):
        if len(tr_idx) == 0 or len(ho_idx) == 0:
            if not smoke:
                sys.exit(f"fold {f}: empty training or held-out set in a full run")
            print(f"fold {f}: skipped (empty in smoke data)")
            continue
        t0 = time.time()
        torch.manual_seed(CV_SEED)
        rng = np.random.default_rng(CV_SEED)
        tr, ho = D.subset(tr_idx), D.subset(ho_idx)
        st = Standardiser().fit(tr)                                    # training folds only
        st.apply(tr)
        st.apply(ho)
        p_tr = precompute_pooled(tr) if args.model == "mlp" else None
        p_ho = precompute_pooled(ho) if args.model == "mlp" else None
        model, _ = build_model(args.model, tr.node_x.shape[1], tr.cand_x.shape[2], tr.K)
        model.to(device)
        peak_reset(device)
        curve = []

        def after_epoch(ep, m):
            top = top1_success(predict(m, args.model, ho, p_ho, device), ho.found, ho.success)
            curve.append(float(top.mean()))
            return f"fold {f} held-out top1 {curve[-1]:.4f}"

        print(f"fold {f}: train {len(tr)} pairs / held-out {len(ho)} pairs", flush=True)
        try:
            rec = train_model(model, args.model, tr, p_tr, max_ep, rng, device, after_epoch)
        except NonFiniteLoss as e:
            fail = dict(e.record, mode="cv", model=args.model, fold=f, smoke=smoke)
            write_text_atomic(Path(f"{_abs(args.out_prefix)}_cv_{args.model}_FAILED_"
                                   f"{time.strftime('%Y%m%d_%H%M%S')}.json"), _json(fail))
            print(f"NON-FINITE train loss in CV fold {f}: {e.record['nonfinite']}", flush=True)
            sys.exit(EXIT_NONFINITE)
        curves.append(curve)
        for ep, (top, loss) in enumerate(zip(curve, rec["epoch_loss"]), 1):
            rows.append([f, ep, repr(top), len(ho), len(set(ho.aliases.tolist())),
                         "" if loss is None else repr(loss)])
        frecs.append(dict(rec, fold=f, heldout_aliases=sorted(set(ho.aliases.tolist())),
                          train_aliases=sorted(set(tr.aliases.tolist())), n_train_pairs=len(tr),
                          n_heldout_pairs=len(ho), top1=curve, wall_s=time.time() - t0, peak_gpu_mb=peak_mb(device),
                          standardiser=st.state_dict()))
        del tr, ho, p_tr, p_ho, model
    if not curves:
        sys.exit("no CV fold could be run")
    cur = np.array(curves)
    e_star = choose_epochs(cur)
    res = {"model": args.model, "seed": CV_SEED, "E_star": e_star, "max_epochs": max_ep,
           "curve_mean": [float(v) for v in cur.mean(0)], "curves": cur.tolist(),
           "folds_used": [fr["fold"] for fr in frecs], "folds": frecs,
           "rule": "1-based argmax of the plain mean of the fold curves, ties to the smaller epoch; held-out "
                   "top-1 pair-pooled per fold, not found / empty = failure, no px fallback (D038)",
           "hyper": {"lr": LR, "weight_decay": WEIGHT_DECAY, "batch": BATCH, "grad_clip": GRAD_CLIP},
           "data": {"shards": D.shard_files, "fingerprint": fingerprint}, "env": env_info(device),
           "smoke": smoke, "wall_s": time.time() - t_all}
    write_text_atomic(paths["cv_csv"], csv_text(["fold", "epoch", "top1", "n_heldout_pairs",
                                                 "n_heldout_locations", "train_loss"], rows))
    write_text_atomic(paths["cv_json"], _json(res))                  # json last = done
    print(f"E*_{args.model} = {e_star} (curve mean {res['curve_mean'][e_star - 1]:.4f}) -> {paths['cv_json']}")


def score_val(model, kind: str, st: Standardiser, meta: dict, args, scores_path: Path, device, smoke: bool) -> int:
    """Load val (same variants / drop_unc), check the schema against the training data, standardise with the
    TRAIN Standardiser, score every pair ONCE and write the scores CSV. Returns the number of val pairs.
    Never called while val_locked() is held (JudgeData would raise)."""
    val = JudgeData("val", variants=meta["variants"], drop_unc=meta["drop_unc"], **data_kwargs(args))
    n_loc = len(set(val.aliases.tolist()))
    if not smoke and (len(val) != VAL_PAIRS_FULL or n_loc != VAL_LOCATIONS_FULL):
        sys.exit(f"full run: val has {len(val)} pairs / {n_loc} locations, D038 expects "
                 f"{VAL_PAIRS_FULL} / {VAL_LOCATIONS_FULL}")
    check_schema(SimpleNamespace(variant_keys=meta["variant_keys"], cand_names=meta["cand_names"],
                                 node_names=meta["node_names"]), val)
    st.apply(val)
    pooled = precompute_pooled(val) if kind == "mlp" else None
    out = predict(model, kind, val, pooled, device)                  # the ONE val loader
    rows = [[pid] + [repr(float(v)) for v in out[i]] for i, pid in enumerate(val.pair_id.tolist())]
    write_text_atomic(scores_path, csv_text(["pair_id"] + list(val.variant_keys), rows))
    return len(val)


def run_fit(args, smoke: bool, device) -> None:
    paths = out_paths(args)
    refuse_existing([paths["ckpt"], paths["train_json"], paths["scores"]])
    with val_locked():                         # no val access until the checkpoint and train record exist
        model, st, meta, rec = _fit_train(args, smoke, device, paths)
    # ---- val: loaded and scored ONCE, after the last optimiser step (D038)
    n = score_val(model, args.model, st, meta, args, paths["scores"], device, smoke)
    print(f"done: train {rec['train_s']:.1f} s, peak GPU {rec['peak_gpu_mb']} MB, loss {rec['epoch_loss']}; "
          f"val {n} pairs -> {paths['scores']}", flush=True)


def _fit_train(args, smoke: bool, device, paths: dict):
    fingerprint = train_fingerprint(args)
    epochs = resolve_epochs(args, smoke, fingerprint)
    variants = resolve_variants(args)
    drop_unc = args.tag == "nounc"
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    d = load_train(args, smoke, variants=variants, drop_unc=drop_unc)
    st = Standardiser().fit(d)                                         # train only
    st.apply(d)
    pooled = precompute_pooled(d) if args.model == "mlp" else None
    model, kw = build_model(args.model, d.node_x.shape[1], d.cand_x.shape[2], d.K)
    model.to(device)
    peak_reset(device)
    print(f"fit {args.model}/{args.tag}/s{args.seed}: {len(d)} train pairs, {epochs} epochs, device {device}",
          flush=True)
    t_train = time.time()
    try:
        rec = train_model(model, args.model, d, pooled, epochs, rng, device)
    except NonFiniteLoss as e:
        fail = dict(e.record, mode="fit", model=args.model, tag=args.tag, seed=args.seed, epochs=epochs,
                    smoke=smoke, wall_s=time.time() - t0, peak_gpu_mb=peak_mb(device))
        write_text_atomic(paths["failed"], _json(fail))
        print(f"NON-FINITE train loss: {e.record['nonfinite']} -> {paths['failed']} (no checkpoint, val untouched)",
              flush=True)
        sys.exit(EXIT_NONFINITE)
    except ValAccessError:
        raise                                  # a code bug, not a training failure: plain non-zero exit
    except Exception as e:                     # D038: the training process failed (exit 5, retrained once)
        fail = {"mode": "fit", "model": args.model, "tag": args.tag, "seed": args.seed, "epochs": epochs,
                "smoke": smoke, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(),
                "wall_s": time.time() - t0, "nonfinite": None}
        write_text_atomic(paths["failed"], _json(fail))
        print(f"TRAINING ERROR: {fail['error']} -> {paths['failed']} (no checkpoint, val untouched)", flush=True)
        traceback.print_exc()
        sys.exit(EXIT_TRAIN_ERROR)
    rec.update(mode="fit", model=args.model, tag=args.tag, seed=args.seed, epochs=epochs, drop_unc=drop_unc,
               variant_keys=list(d.variant_keys), train_s=time.time() - t_train, wall_s=time.time() - t0,
               peak_gpu_mb=peak_mb(device), n_locations=len(set(d.aliases.tolist())),
               hyper={"lr": LR, "weight_decay": WEIGHT_DECAY, "batch": BATCH, "grad_clip": GRAD_CLIP},
               data={"shards": d.shard_files, "fingerprint": fingerprint}, env=env_info(device), smoke=smoke,
               checkpoint=str(paths["ckpt"]), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    meta = {"variants": variants, "drop_unc": drop_unc, "variant_keys": list(d.variant_keys),
            "cand_names": list(d.cand_names), "node_names": list(d.node_names)}
    ckpt = {"model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_kind": args.model, "model_kwargs": kw, "standardiser": st.state_dict(),
            "tag": args.tag, "seed": int(args.seed), "epochs": int(epochs), **meta,
            "train_record": json.loads(_json(rec))}
    paths["ckpt"].parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(ckpt, paths["ckpt"])
    write_text_atomic(paths["train_json"], _json(rec))
    return model, st, meta, rec


def run_score(args, smoke: bool, device) -> None:
    paths = out_paths(args)
    refuse_existing([paths["scores"]])
    if not paths["ckpt"].exists():
        sys.exit(f"{paths['ckpt']} missing: nothing to score")
    ck = torch.load(paths["ckpt"], map_location="cpu", weights_only=True)
    if (ck["model_kind"], ck["tag"], ck["seed"]) != (args.model, args.tag, int(args.seed)):
        sys.exit(f"{paths['ckpt']}: holds {ck['model_kind']}/{ck['tag']}/s{ck['seed']}")
    if not paths["train_json"].exists():
        write_text_atomic(paths["train_json"], _json(ck["train_record"]))
    model = PooledMLPJudge(**ck["model_kwargs"]) if ck["model_kind"] == "mlp" else GnnJudge(**ck["model_kwargs"])
    model.load_state_dict(ck["model_state"])
    model.to(device)
    st = Standardiser().load_state_dict(ck["standardiser"])
    meta = {k: ck[k] for k in ("variants", "drop_unc", "variant_keys", "cand_names", "node_names")}
    n = score_val(model, ck["model_kind"], st, meta, args, paths["scores"], device, smoke)
    print(f"scored {n} val pairs from {paths['ckpt']} -> {paths['scores']}")


ARMS = (("mlp", "main"), ("gnn", "main"), ("gnn", "nounc"), ("gnn", "k3"))


def run_status(args) -> str:
    """Per arm and seed: scored / trained-not-scored / failures / missing, with the train record's finished
    time, and the day-4 GNN gate line (review M4). Read-only; the controller applies the gate rule."""
    pre = str(_abs(args.out_prefix))
    lines = [f"judge training status {time.strftime('%Y-%m-%d %H:%M:%S')} | prefix {pre} | ckpt {args.ckpt_dir}"]
    gnn_done, gnn_last = 0, None
    for model, tag in ARMS:
        for seed in SEEDS:
            name = f"{model}_{tag}_s{seed}"
            sc = Path(f"{pre}_scores_{name}_val.csv")
            ck = Path(args.ckpt_dir) / f"judge_{name}.pt"
            tj = Path(f"{pre}_train_{name}.json")
            fl = _abs(args.log_dir) / f"judge_train_fit_{name}.failures"
            nfail = sum(1 for ln in fl.read_text().splitlines() if ln.strip()) if fl.exists() else 0
            fin = json.loads(tj.read_text()).get("finished") if tj.exists() else None
            if sc.exists():
                state = "scored"
            elif ck.exists():
                state = "trained, NOT scored"
            elif nfail >= 2:
                state = "NOT TRAINED (2 failures)"
            else:
                state = "missing"
            lines.append(f"{name:18s} {state:26s} finished {fin or '-':19s} failures {nfail}")
            if (model, tag) == ("gnn", "main") and ck.exists():
                gnn_done += 1
                gnn_last = max(gnn_last or "", fin or "")
    lines.append(f"GNN GATE: {gnn_done}/3 main seeds trained, last finished {gnn_last or '-'} "
                 "(D038: all 3 by the end of working day 4, else the MLP is primary)")
    txt = "\n".join(lines)
    print(txt)
    return txt


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=["subset", "cv", "fit", "score", "status"])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--seed", type=int, default=None, help="fit/score: 42 | 123 | 7; cv: 42 only")
    ap.add_argument("--tag", choices=list(TAGS), default="main")
    ap.add_argument("--epochs", type=int, default=None, help="fit: default E* of the CV json (must equal it)")
    ap.add_argument("--max_epochs", type=int, default=None, help="cv, smoke only (default 40)")
    ap.add_argument("--npz_dir", default=None, help=f"default {DEFAULT_NPZ_DIR}")
    ap.add_argument("--outcomes_prefix", default=None, help=f"default {DEFAULT_OUTCOMES_PREFIX}")
    ap.add_argument("--out_prefix", default=DEFAULT_PREFIX)
    ap.add_argument("--ckpt_dir", default=None, help=f"default {DEFAULT_CKPT_DIR} (smoke: <out_prefix>_ckpt)")
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = leave default)")
    ap.add_argument("--log_dir", default="results/logs", help="status: where the runner's .failures files are")
    args = ap.parse_args(argv)
    args.out_prefix = str(_abs(args.out_prefix))
    smoke = is_smoke(args.out_prefix)
    data_smoke = any(v is not None and "smoke" in Path(str(v)).name for v in (args.npz_dir, args.outcomes_prefix))
    if data_smoke and not smoke:
        sys.exit("smoke data (npz dir / outcomes prefix named *smoke*) needs 'smoke' in --out_prefix")
    real_ckpt = _abs(DEFAULT_CKPT_DIR)
    args.ckpt_dir = _abs(args.ckpt_dir) if args.ckpt_dir else (Path(f"{args.out_prefix}_ckpt") if smoke else real_ckpt)
    if smoke and args.ckpt_dir.resolve() == real_ckpt.resolve():
        sys.exit(f"a smoke run may not write to {DEFAULT_CKPT_DIR}")
    if args.mode in ("cv", "fit", "score") and args.model is None:
        sys.exit(f"--mode {args.mode} needs --model")
    if args.mode in ("fit", "score"):
        if args.seed not in SEEDS:
            sys.exit(f"--seed must be one of {SEEDS} (D038)")
        if args.tag != "main" and args.model != "gnn":
            sys.exit(f"--tag {args.tag} is a GNN ablation (D038: judge_gnn_{args.tag}); use --model gnn")
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.mode == "status":
        run_status(args)
        return
    if args.mode == "subset":
        with val_locked():                     # selection on train only
            run_subset(args, smoke)
        return
    device = pick_device(args.device)
    if args.mode == "cv":
        with val_locked():                     # E* on train only
            run_cv(args, smoke, device)
        return
    {"fit": run_fit, "score": run_score}[args.mode](args, smoke, device)


if __name__ == "__main__":
    main()
