"""sweep_gnn.py — Select GNN checkpoint by validation AUROC, then report test once.

Methodologically correct checkpoint selection workflow:
  1. Sweep all GNN epoch checkpoints on the VALIDATION split.
  2. Select the best checkpoint by validation AUROC.
  3. Evaluate the selected checkpoint ONCE on the TEST split for final reporting.

This prevents test-set snooping (selecting by test performance), which would
inflate reported metrics and is a serious methodological violation in ML research.

Previous version (before fix): selected by test AUROC directly — test-set snooping.

Run from project root:
    python scripts/sweep_gnn.py
"""
import sys, glob
from pathlib import Path
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from torch_geometric.loader import DataLoader as PyGDataLoader
from src.models.gnn_model import PhysicsAwareGNN
from sklearn.metrics import roc_auc_score, average_precision_score

GRAPHS_DIR = PROJECT_ROOT / "data" / "processed" / "graphs"
CKPT_DIR   = PROJECT_ROOT / "checkpoints"
HAZARD_THRESH = 0.7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- model config (match train_gnn defaults) ---
cfg = {}
cfg_path = PROJECT_ROOT / "configs" / "gnn.yaml"
if cfg_path.exists():
    cfg = yaml.safe_load(open(cfg_path)) or {}
mcfg = cfg.get("model", {})
physics_indices = mcfg.get("physics_features", mcfg.get("physics_indices", [2, 3]))


def load_split(split):
    d = GRAPHS_DIR / split
    graphs = []
    for pt in sorted(d.glob("*.pt")):
        try:
            g = torch.load(pt, weights_only=False)
            if hasattr(g, "x") and hasattr(g, "edge_index") and hasattr(g, "y"):
                if hasattr(g, "pixel_membership"):
                    del g.pixel_membership
                graphs.append(g)
        except Exception as e:
            print(f"  skip {pt.name}: {e}")
    return graphs


def build_model():
    return PhysicsAwareGNN(
        in_features=11, hidden_dim=32, heads=4,
        physics_lambda_init=0.1, dropout_l1=0.3, dropout_l2=0.2,
        ffn_dropout=0.1, physics_indices=physics_indices,
    ).to(DEVICE)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, tgts = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        p = model(batch.x, batch.edge_index).cpu().numpy()
        preds.append(p)
        tgts.append(batch.y.cpu().numpy())
    p = np.concatenate(preds)
    y = (np.concatenate(tgts) > HAZARD_THRESH).astype(int)
    if y.min() == y.max():
        return float("nan"), float("nan"), p[y == 1].mean() if (y == 1).any() else 0.0, p.mean()
    auc = roc_auc_score(y, p)
    prc = average_precision_score(y, p)
    return auc, prc, p[y == 1].mean(), p[y == 0].mean()


def main():
    # ------------------------------------------------------------------
    # Step 1: Sweep all checkpoints on VALIDATION split
    # ------------------------------------------------------------------
    val_graphs = load_split("val")
    if not val_graphs:
        print("No validation graphs found. Build them first.")
        return
    print(f"Step 1: Sweeping on VALIDATION split ({len(val_graphs)} graphs)\n")
    val_loader = PyGDataLoader(val_graphs, batch_size=4, shuffle=False)

    model = build_model()

    ckpts = sorted(glob.glob(str(CKPT_DIR / "gnn_epoch_*.pt")))
    for extra in ["gnn_latest.pt", "gnn_best.pt"]:
        p = str(CKPT_DIR / extra)
        if Path(p).exists():
            ckpts.append(p)

    if not ckpts:
        print("No GNN checkpoints found.")
        return

    print(f"{'checkpoint':22s} {'val_AUROC':>9s} {'val_PR-AUC':>11s} {'haz_mean':>9s} {'safe_mean':>9s}")
    print("-" * 65)
    results = []
    for cp in ckpts:
        ck = torch.load(cp, map_location=DEVICE, weights_only=False)
        state = ck["model_state_dict"] if "model_state_dict" in ck else ck
        model.load_state_dict(state)
        auc, prc, hm, sm = evaluate(model, val_loader)
        print(f"{Path(cp).name:22s} {auc:9.4f} {prc:11.4f} {hm:9.3f} {sm:9.3f}")
        results.append((Path(cp).name, cp, auc, prc, hm, sm))

    valid = [r for r in results if not np.isnan(r[2])]
    if not valid:
        print("\nAll checkpoints returned NaN on validation.")
        return

    best = max(valid, key=lambda r: r[2])
    print(f"\n✓ BEST by val AUROC: {best[0]}  val_AUROC={best[2]:.4f}")

    # ------------------------------------------------------------------
    # Step 2: Evaluate selected checkpoint ONCE on TEST split
    # ------------------------------------------------------------------
    test_graphs = load_split("test")
    if not test_graphs:
        print("\nNo test graphs found. Cannot report final test metrics.")
        return

    print(f"\nStep 2: Evaluating {best[0]} on TEST split ({len(test_graphs)} graphs, one-shot)...")
    test_loader = PyGDataLoader(test_graphs, batch_size=4, shuffle=False)

    # Load the best checkpoint (by validation)
    ck = torch.load(best[1], map_location=DEVICE, weights_only=False)
    state = ck["model_state_dict"] if "model_state_dict" in ck else ck
    model.load_state_dict(state)
    test_auc, test_prc, test_hm, test_sm = evaluate(model, test_loader)

    print(f"\n{'='*60}")
    print(f"  Selected checkpoint : {best[0]}")
    print(f"  Validation AUROC    : {best[2]:.4f}")
    print(f"  Test AUROC          : {test_auc:.4f}")
    print(f"  Test PR-AUC         : {test_prc:.4f}")
    print(f"  Test haz_mean       : {test_hm:.3f}")
    print(f"  Test safe_mean      : {test_sm:.3f}")
    print(f"{'='*60}")
    print(f"\nTo promote:  copy checkpoints/{best[0]} -> checkpoints/gnn_best.pt")


if __name__ == "__main__":
    main()