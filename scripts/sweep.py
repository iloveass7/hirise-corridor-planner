"""sweep.py — Select CNN checkpoint by validation AUROC, then report test once.

Methodologically correct checkpoint selection workflow:
  1. Sweep all CNN epoch checkpoints on the VALIDATION split.
  2. Select the best checkpoint by validation AUROC.
  3. Evaluate the selected checkpoint ONCE on the TEST split for final reporting.

This prevents test-set snooping (selecting by test performance), which would
inflate reported metrics and is a serious methodological violation in ML research.

Previous version (before fix): selected by test AUROC directly — test-set snooping.

Design:
  - Model built ONCE and reused via load_state_dict.
  - Fresh DataLoader per checkpoint (avoids some pytorch worker persistence
    issues on Windows).
  - Pixel accumulation goes into np.memmap file, capped at MAX_PIXELS.
  - Per-batch subsampling keeps disk writes bounded.
  - Explicit gc.collect + empty_cache between checkpoints.
  - RESUME: results are appended to a CSV as each checkpoint finishes.
    On restart, checkpoints already present in the CSV are skipped, so a
    crash/shutdown mid-sweep only costs you the checkpoint being scored
    when it died, not the whole run.
"""
import sys, glob, gc, tempfile, csv, argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.label_generation import build_dataset
from src.models.risk_model import build_risk_model

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
TILES_DIR  = PROJECT_ROOT / "data" / "processed" / "tiles"
HAZARD_THRESH = 0.7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4
# Cap per checkpoint. 3M pixels is more than enough for stable AUROC (SE < 0.005).
MAX_PIXELS = 3_000_000

RESULTS_CSV = PROJECT_ROOT / "sweep_results.csv"
CSV_FIELDS = ["checkpoint", "split", "auroc", "pr_auc", "haz_mean", "safe_mean", "n_px"]

parser = argparse.ArgumentParser()
parser.add_argument("--fresh", action="store_true", help="ignore existing sweep_results.csv and start over")
args = parser.parse_args()

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Evaluation helper (memmap-backed for memory efficiency)
# ---------------------------------------------------------------------------

def evaluate_checkpoint(model, ds, tmpdir):
    """Evaluate a single checkpoint on a dataset, returning (auroc, pr_auc, haz_mean, safe_mean, n_px)."""
    n_tiles = len(ds)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=False)

    n_batches_est = max(1, (n_tiles + BATCH_SIZE - 1) // BATCH_SIZE)
    per_batch_target = max(1, MAX_PIXELS // n_batches_est)

    probs_path  = tmpdir / "probs.dat"
    labels_path = tmpdir / "labels.dat"
    probs_mm  = np.memmap(probs_path,  dtype=np.float32, mode="w+", shape=(MAX_PIXELS,))
    labels_mm = np.memmap(labels_path, dtype=np.uint8,   mode="w+", shape=(MAX_PIXELS,))
    write_head = 0

    with torch.no_grad():
        for b in loader:
            if write_head >= MAX_PIXELS:
                break
            mm_arr = (b["valid"].bool() & torch.isfinite(b["risk"])).numpy().ravel()
            pr_arr = model(b["image"].to(DEVICE, non_blocking=True))[:, 0].detach().float().cpu().numpy().ravel()
            rk_arr = b["risk"].numpy().ravel()

            valid_idx = np.nonzero(mm_arr)[0]
            if len(valid_idx) == 0:
                del pr_arr, rk_arr, mm_arr
                continue

            if len(valid_idx) > per_batch_target:
                sel = rng.choice(len(valid_idx), per_batch_target, replace=False)
                valid_idx = valid_idx[sel]

            take = min(len(valid_idx), MAX_PIXELS - write_head)
            if take <= 0:
                del pr_arr, rk_arr, mm_arr, valid_idx
                break

            probs_mm [write_head:write_head+take] = pr_arr[valid_idx[:take]]
            labels_mm[write_head:write_head+take] = (rk_arr[valid_idx[:take]] > HAZARD_THRESH).astype(np.uint8)
            write_head += take

            del pr_arr, rk_arr, mm_arr, valid_idx

    p = np.asarray(probs_mm [:write_head])
    y = np.asarray(labels_mm[:write_head]).astype(bool)

    del probs_mm, labels_mm

    if write_head == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan"), float("nan"), float("nan"), float("nan"), write_head

    auc = float(roc_auc_score(y, p))
    prc = float(average_precision_score(y, p))
    hm  = float(p[y].mean())
    sm  = float(p[~y].mean())
    return auc, prc, hm, sm, write_head


# ---------------------------------------------------------------------------
# Resume support: load already-scored checkpoints from CSV
# ---------------------------------------------------------------------------
already_done = {}
if RESULTS_CSV.exists() and not args.fresh:
    with open(RESULTS_CSV, newline="") as f:
        for row in csv.DictReader(f):
            # Only resume val-split results (old CSV may have test-split rows)
            if row.get("split", "test") == "val":
                already_done[row["checkpoint"]] = row
    if already_done:
        print(f"Resuming: {len(already_done)} checkpoint(s) already scored in {RESULTS_CSV.name}, will skip them.\n", flush=True)

# open in append mode; write header only if file is new/empty
write_header = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0 or args.fresh
csv_mode = "w" if args.fresh else "a"
csv_file = open(RESULTS_CSV, csv_mode, newline="")
csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
if write_header:
    csv_writer.writeheader()
    csv_file.flush()


# ---------------------------------------------------------------------------
# Step 1: Sweep all checkpoints on VALIDATION split
# ---------------------------------------------------------------------------

val_ds = build_dataset("val", SPLITS_DIR, TILES_DIR)
n_val = len(val_ds)
print(f"Step 1: Sweeping on VALIDATION split ({n_val} tiles, batch_size={BATCH_SIZE}, "
      f"cap {MAX_PIXELS:,} pixels/ckpt)\n", flush=True)

# Build model ONCE, load state_dicts into it
model = build_risk_model().to(DEVICE)

ckpts = sorted(glob.glob(str(PROJECT_ROOT/"checkpoints"/"cnn_epoch_*.pt")))
for extra in ["cnn_latest.pt", "cnn_best.pt"]:
    p = str(PROJECT_ROOT/"checkpoints"/extra)
    if Path(p).exists():
        ckpts.append(p)

print(f"{'checkpoint':24s} {'val_AUROC':>9s} {'val_PR-AUC':>10s} "
      f"{'haz_mean':>9s} {'safe_mean':>9s} {'n_px':>11s}", flush=True)
print("-" * 75, flush=True)

# Temp memmap dir
tmpdir = Path(tempfile.mkdtemp(prefix="sweep_"))

results = []

# Print any already-done results first so the printed table is complete
for name, row in already_done.items():
    print(f"{name:24s} {float(row['auroc']):9.4f} {float(row['pr_auc']):10.4f} "
          f"{float(row['haz_mean']):9.3f} {float(row['safe_mean']):9.3f} "
          f"{int(row['n_px']):>11,d}  (resumed)", flush=True)
    results.append((name, float(row["auroc"]), float(row["pr_auc"]),
                     float(row["haz_mean"]), float(row["safe_mean"])))

for cp in ckpts:
    cp_name = Path(cp).name
    if cp_name in already_done:
        continue  # already scored in a previous run

    ck = torch.load(cp, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    del ck

    auc, prc, hm, sm, n_px = evaluate_checkpoint(model, val_ds, tmpdir)

    print(f"{cp_name:24s} {auc:9.4f} {prc:10.4f} "
          f"{hm:9.3f} {sm:9.3f} {n_px:>11,d}", flush=True)
    results.append((cp_name, auc, prc, hm, sm))

    # write to CSV immediately so a crash after this point doesn't lose it
    csv_writer.writerow({
        "checkpoint": cp_name, "split": "val", "auroc": auc, "pr_auc": prc,
        "haz_mean": hm, "safe_mean": sm, "n_px": n_px,
    })
    csv_file.flush()

    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Step 2: Select best by val, evaluate ONCE on test
# ---------------------------------------------------------------------------

valid_results = [r for r in results if not np.isnan(r[1])]
if not valid_results:
    print("\nAll checkpoints returned NaN on validation.")
    csv_file.close()
    sys.exit(1)

best_val = max(valid_results, key=lambda r: r[1])
best_name = best_val[0]
print(f"\n✓ BEST by val AUROC: {best_name}  val_AUROC={best_val[1]:.4f}  val_PR-AUC={best_val[2]:.4f}")

print(f"\nStep 2: Evaluating {best_name} on TEST split (one-shot)...")
test_ds = build_dataset("test", SPLITS_DIR, TILES_DIR)
print(f"  Test tiles: {len(test_ds)}", flush=True)

# Load the best checkpoint
best_cp_path = str(PROJECT_ROOT / "checkpoints" / best_name)
ck = torch.load(best_cp_path, map_location=DEVICE, weights_only=False)
model.load_state_dict(ck["model"])
model.eval()
del ck

test_auc, test_prc, test_hm, test_sm, test_n = evaluate_checkpoint(model, test_ds, tmpdir)

# Record test result
csv_writer.writerow({
    "checkpoint": best_name, "split": "test", "auroc": test_auc, "pr_auc": test_prc,
    "haz_mean": test_hm, "safe_mean": test_sm, "n_px": test_n,
})
csv_file.flush()
csv_file.close()

print(f"\n{'='*60}")
print(f"  Selected checkpoint : {best_name}")
print(f"  Validation AUROC    : {best_val[1]:.4f}")
print(f"  Test AUROC          : {test_auc:.4f}")
print(f"  Test PR-AUC         : {test_prc:.4f}")
print(f"  Test haz_mean       : {test_hm:.3f}")
print(f"  Test safe_mean      : {test_sm:.3f}")
print(f"{'='*60}")
print(f"\nTo promote:  copy checkpoints/{best_name} -> checkpoints/cnn_best.pt")

# Cleanup temp files
try:
    for f in tmpdir.iterdir():
        f.unlink()
    tmpdir.rmdir()
except OSError:
    pass

print(f"\nResults saved incrementally to: {RESULTS_CSV}")
print("If interrupted, just rerun `python sweep.py` and it will resume automatically.")
print("Use `python sweep.py --fresh` to ignore saved results and start over.")