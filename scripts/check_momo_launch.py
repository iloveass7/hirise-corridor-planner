"""
check_momo_launch.py
--------------------
Pre-launch D045 / E041 check for scripts/run_momo.sh.

The launcher passes the exact argument list it will give scripts/train_cnn.py (without
--resume); this script parses it with train_cnn's own argparse parser and asserts the E041
values. Exit 0 = every check passed, 1 = at least one mismatch (all are printed), 2 = the
argument list does not parse (argparse's own exit).

    python scripts/check_momo_launch.py <the train_cnn.py arguments>

The run name is not checked beyond being present (a smoke override changes it); the
momo_weights file must exist, load with torch.load(weights_only=True) and hold a "model" key.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import torch

import train_cnn

# D045 E041 values: argparse attribute -> required value
EXPECTED = {
    "arch": "momo_vitb16",
    "init": "imagenet",
    "target": "v3",
    "manifest_train": "data/processed/tile_manifest_physical_v3_train.csv",
    "manifest_val": "data/processed/tile_manifest_physical_v3_val.csv",
    "exclude_locations": ["Volcanic_006712", "Canyon Walls_067718", "Canyon Walls_036307"],
    "seed": 42,
    "encoder_lr": 1e-4,
    "layer_decay": 0.65,
    "decoder_lr": 1e-3,
    "loss_on_logits": True,
    "aux_risk_weight": 0.0,
    "select_on": "per_location_pr_auc",
    "batch_size": 4,
    "grad_accum": 2,
    "periodic_every": 0,
    "momo_weights": "checkpoints/external/momo_vitb16_tensors.pt",
    "max_train_tiles": None,
    "max_val_tiles": None,
    "max_epochs": None,
}


def check_args(args) -> list[str]:
    """Problems found in a parsed train_cnn Namespace (empty list = D045 E041 OK)."""
    problems = []
    for key, want in EXPECTED.items():
        got = getattr(args, key)
        if isinstance(want, float):
            same = got is not None and abs(got - want) <= 1e-12 * max(1.0, abs(want))
        else:
            same = got == want
        if not same:
            problems.append(f"--{key}: got {got!r}, D045 E041 needs {want!r}")
    if not args.run_name:
        problems.append("--run_name is missing")
    if args.resume:
        problems.append("--resume is added by the launcher's loop, not part of the checked argument list")
    return problems


def check_weights(path_flag) -> list[str]:
    """momo_weights file: exists, loads with weights_only=True, has a 'model' state dict."""
    try:
        path = train_cnn.resolve_momo_weights(path_flag)
    except (FileNotFoundError, TypeError) as e:
        return [f"momo_weights: {e}"]
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:     # pickle / zip errors vary by torch version
        return [f"momo_weights {path} does not load with weights_only=True: {type(e).__name__}: {e}"]
    if not isinstance(blob, dict) or "model" not in blob:
        keys = list(blob.keys()) if isinstance(blob, dict) else type(blob).__name__
        return [f"momo_weights {path} has no 'model' key (found {keys})"]
    return []


def main(argv=None) -> int:
    args = train_cnn.parse_args(argv)
    problems = check_args(args) + check_weights(args.momo_weights)
    if problems:
        print("D045 E041 launch check FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"D045 E041 launch check OK (run {args.run_name}, {len(EXPECTED)} values + momo_weights)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
