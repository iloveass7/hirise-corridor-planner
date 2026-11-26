"""
train_gnn.py
------------
Stage 6 — GNN training on precomputed PyG graph files.

Blueprint §13:
  - Target: DEM-derived risk score per node (y field in PyG Data)
  - Loss: SmoothL1 (Huber) — robust to outlier nodes at DEM boundary gaps
  - Optimizer: Adam, LR 1e-3, weight decay 5e-4
  - Max epochs: 100, early stopping patience 15 on val_MAE
  - Batch size: 32 precomputed graphs

Run from project root:
  python scripts/train_gnn.py
  python scripts/train_gnn.py --config configs/gnn.yaml --epochs 100
"""

import argparse
import copy
import csv
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import yaml
except ImportError:
    yaml = None

try:
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as PyGDataLoader
except ImportError:
    raise ImportError("torch_geometric is required. Install via: pip install torch-geometric")

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None

from src.models.gnn_model import PhysicsAwareGNN
from src.models.gnn_variants import (
    build_gnn_model, compute_edge_features, fit_feature_stats,
    soft_target_loss,
)
from src.graph.edge_scorer import EdgeAffinityMLP
from src.evaluation.oversmoothing import log_layer_variances
from src.data.hazard_rule import node_hazard_target, rule_for_graph
from src.utils.atomic_save import atomic_torch_save

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train_gnn")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "model": {
        "in_features": 11,
        "hidden_dim": 32,
        "heads": 4,
        "physics_lambda_init": 0.1,
        "dropout_l1": 0.3,
        "dropout_l2": 0.2,
        "ffn_dropout": 0.1,
        "physics_indices": [2, 3],
    },
    "training": {
        "optimizer": "Adam",
        "lr": 1e-3,
        "weight_decay": 5e-4,
        "max_epochs": 100,
        "batch_size": 32,
        "grad_clip": 1.0,
    },
    "early_stopping": {
        "patience": 15,
        "monitor": "val_MAE",
        "mode": "min",
    },
    "data": {
        "graph_dir": "data/processed/graphs",
    },
    "checkpoints": {
        "save_dir": "checkpoints",
        "best_name": "gnn_best.pt",
        "periodic_every": 10,
    },
    "logging": {
        "results_dir": "results/stage6",
        "log_csv": "results/stage6/gnn_train_log.csv",
    },
}


def load_config(config_path: str | None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config_path and yaml:
        p = Path(config_path)
        if p.exists():
            with open(p) as f:
                user_cfg = yaml.safe_load(f)
            if user_cfg:
                for section, vals in user_cfg.items():
                    if isinstance(vals, dict) and section in cfg:
                        cfg[section].update(vals)
                    else:
                        cfg[section] = vals
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_graph_split(graph_dir: Path, split: str, edge_features: bool = False,
                     max_graphs: int | None = None,
                     exclude_locations: list[str] | None = None) -> list[Data]:
    """Load all .pt graph files from a split directory.

    Before pixel_membership is dropped, stores n_pix (pixels per node; soft-target
    weights) and, if edge_features, edge_feat = compute_edge_features(data)
    (fix plan 3.4-3.5). max_graphs: evenly strided subset (smoke runs only).
    exclude_locations: location aliases (exact match on the part of the file stem
    before "_r<row>_c<col>") to drop, e.g. DTMs that fail quality checks (K022).
    """
    split_dir = graph_dir / split
    if not split_dir.exists():
        log.warning("Split directory not found: %s", split_dir)
        return []

    graphs = []
    pt_files = sorted(split_dir.glob("*.pt"))
    if exclude_locations:
        drop = set(exclude_locations)
        n0 = len(pt_files)
        pt_files = [f for f in pt_files if f.stem.rsplit("_r", 1)[0] not in drop]
        log.info("Excluded %d %s graphs from locations %s", n0 - len(pt_files), split, sorted(drop))
    if max_graphs:
        pt_files = pt_files[:: max(1, len(pt_files) // max_graphs)][:max_graphs]
    for pt_file in pt_files:
        try:
            data = torch.load(pt_file, weights_only=False)
            if hasattr(data, "x") and hasattr(data, "edge_index") and hasattr(data, "y"):
                # Strip pixel_membership to save RAM (~512KB/graph);
                # only needed by Stage 7 pixel projection (reloads from disk).
                if hasattr(data, "pixel_membership"):
                    pm = data.pixel_membership.long().view(-1)
                    data.n_pix = torch.bincount(pm, minlength=data.x.size(0)).float()
                    if edge_features:
                        data.edge_feat = compute_edge_features(data)
                    del data.pixel_membership
                graphs.append(data)
        except Exception as e:
            log.debug("Skipping %s: %s", pt_file.name, e)

    log.info("Loaded %d graphs from %s", len(graphs), split_dir)
    return graphs


# ---------------------------------------------------------------------------
# Training and validation
# ---------------------------------------------------------------------------

def dynamic_graph_warmup(batch, edge_scorer, K=5):
    """Rebuild PyG batch edge_index using the learned EdgeAffinityMLP.
    
    Computes dense pairwise affinities within each graph in the batch,
    selects top K edges per node, and returns the new edge_index.
    """
    import torch_geometric.utils as pyg_utils

    N = batch.x.size(0)
    # pos: (N, 2), features: S, R, D are at indices 2, 3, 4
    pos = batch.pos
    physics = batch.x[:, 2:5]

    # Compute dense differences
    spatial_dist = torch.cdist(pos, pos)
    slope_diff = torch.abs(physics[:, 0].unsqueeze(1) - physics[:, 0].unsqueeze(0))
    roughness_diff = torch.abs(physics[:, 1].unsqueeze(1) - physics[:, 1].unsqueeze(0))
    uncertainty_diff = torch.abs(physics[:, 2].unsqueeze(1) - physics[:, 2].unsqueeze(0))

    # Mask out edges between different graphs in the batch
    same_graph_mask = (batch.batch.unsqueeze(1) == batch.batch.unsqueeze(0))

    affinities = edge_scorer(spatial_dist, slope_diff, roughness_diff, uncertainty_diff)
    # Zero out affinities between different graphs and self-loops
    affinities = affinities * same_graph_mask.float()
    affinities.fill_diagonal_(0.0)

    # Get top K edges
    k_query = min(K, affinities.size(1) - 1)
    _, topk_indices = affinities.topk(k_query, dim=1)

    # Build new edge_index
    row = torch.arange(N, device=batch.x.device).view(-1, 1).expand(-1, k_query).flatten()
    col = topk_indices.flatten()
    
    # Undirected
    edge_index = torch.stack([row, col], dim=0)
    edge_index = pyg_utils.to_undirected(edge_index)
    
    return edge_index


def _forward(model, batch, edge_index):
    """Model call; variants built with edge_features get the per-edge features."""
    if getattr(model, "uses_edge_features", False):
        return model(batch.x, edge_index, edge_attr=batch.edge_feat)
    return model(batch.x, edge_index)


def _loss(pred, batch, binary_target, m, loss_mode):
    """bce_binary (E002-E004): BCE on the binary node truth.
    soft_bce_weighted (fix plan 3.5): BCE on the valid-pixel hazard fraction,
    weighted by the node's valid pixel count (physical_v3 graphs only)."""
    if loss_mode == "soft_bce_weighted":
        w = batch.valid_frac * batch.n_pix
        return soft_target_loss(pred[m], batch.y_haz_frac[m], w[m])
    return F.binary_cross_entropy(pred[m].clamp(1e-6, 1 - 1e-6), binary_target[m])


def train_one_epoch(model, loader, optimizer, device, grad_clip=1.0, edge_scorer=None, warmup=False,
                    rule=None, loss_mode="bce_binary"):
    """Train one epoch. Returns dict with loss and MAE.

    Binary target and node mask come from the graphs' hazard rule
    (src.data.hazard_rule.node_hazard_target): legacy_v2 graphs -> y > 0.7 on all
    nodes (as in E002–E004); physical_v3 graphs -> y_haz_frac >= 0.5, nodes
    without valid DEM pixels masked.
    """
    model.train()
    if edge_scorer:
        edge_scorer.train()
        
    total_loss = 0.0
    total_mae = 0.0
    total_nodes = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        # Phase 7: Dynamic graph building during warmup
        edge_index = batch.edge_index
        if warmup and edge_scorer is not None:
            edge_index = dynamic_graph_warmup(batch, edge_scorer)

        pred = _forward(model, batch, edge_index)  # (total_nodes,)
        binary_target, m = node_hazard_target(batch, rule)
        loss = _loss(pred, batch, binary_target, m, loss_mode)
        pred, target = pred[m], batch.y[m]
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if edge_scorer:
            torch.nn.utils.clip_grad_norm_(edge_scorer.parameters(), grad_clip)
            
        optimizer.step()

        n = target.size(0)
        total_loss += loss.item() * n
        total_mae += (pred - target).abs().sum().item()
        total_nodes += n

    total_nodes = max(total_nodes, 1)
    return {
        "loss": total_loss / total_nodes,
        "MAE": total_mae / total_nodes,
    }


@torch.no_grad()
def validate(model, loader, device, rule=None, loss_mode="bce_binary"):
    """Validate. Returns dict with loss, MAE, and AUC-ROC (truth from the graphs' hazard rule)."""
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_nodes = 0
    all_preds = []
    all_targets = []

    for batch in loader:
        batch = batch.to(device)
        pred = _forward(model, batch, batch.edge_index)
        binary_target, m = node_hazard_target(batch, rule)
        loss = _loss(pred, batch, binary_target, m, loss_mode)
        pred, target, binary_target = pred[m], batch.y[m], binary_target[m]
        n = target.size(0)
        total_loss += loss.item() * n
        total_mae += (pred - target).abs().sum().item()
        total_nodes += n

        all_preds.append(pred.cpu())
        all_targets.append(binary_target.cpu())

    total_nodes = max(total_nodes, 1)
    result = {
        "loss": total_loss / total_nodes,
        "MAE": total_mae / total_nodes,
    }
    
    # Phase 9: Log oversmoothing metrics for the last batch
    if len(loader) > 0:
        base = model.core if isinstance(getattr(model, "core", None), PhysicsAwareGNN) else model
        if isinstance(base, PhysicsAwareGNN):
            result.update(log_layer_variances(base, batch))
        else:   # variants expose their layer outputs (fix plan 3.3)
            from src.evaluation.oversmoothing import pairwise_cosine_similarity
            ea = batch.edge_feat if getattr(model, "uses_edge_features", False) else None
            for i, h in enumerate(model.layer_outputs(batch.x, batch.edge_index, ea), start=1):
                result[f"cos_sim_layer{i}"] = pairwise_cosine_similarity(h)

    # AUC-ROC for binary hazard classification
    if roc_auc_score is not None:
        preds_cat = torch.cat(all_preds).numpy()
        targets_cat = torch.cat(all_targets).numpy()
        binary_targets = targets_cat.astype(np.int32)
        if binary_targets.sum() > 0 and binary_targets.sum() < len(binary_targets):
            try:
                result["AUC"] = roc_auc_score(binary_targets, preds_cat)
            except ValueError:
                result["AUC"] = 0.0
        else:
            result["AUC"] = 0.0

    # Prediction spread monitoring (collapse detection)
    preds_all = torch.cat(all_preds)
    result["pred_std"] = float(preds_all.std().item())
    result["pred_min"] = float(preds_all.min().item())
    result["pred_max"] = float(preds_all.max().item())

    return result


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage 6 — GNN Training")
    parser.add_argument("--config", default="configs/gnn.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from checkpoints/{run_name}_latest.pt")
    parser.add_argument("--graph_dir", default=None,
                        help="Precomputed graph root (overrides data.graph_dir in config)")
    parser.add_argument("--model_type", default=None,
                        choices=["physics_gatv2", "mlp", "gatv2_anti_smooth"],
                        help="fix plan 3.1/3.3 (default: config model.type or physics_gatv2)")
    parser.add_argument("--residual_output", default=None, action=argparse.BooleanOptionalAction,
                        help="fix plan 3.2: logit(mean H_learned) + zero-initialised correction")
    parser.add_argument("--edge_features", default=None, action=argparse.BooleanOptionalAction,
                        help="fix plan 3.4 (gatv2_anti_smooth only)")
    parser.add_argument("--loss_mode", default=None, choices=["bce_binary", "soft_bce_weighted"],
                        help="fix plan 3.5 (default: training.loss_mode or bce_binary)")
    parser.add_argument("--exclude_locations", nargs="*", default=None,
                        help="Location aliases to drop from train/val (DTM quality, K022)")
    parser.add_argument("--max_graphs", type=int, default=None,
                        help="Evenly strided subset per split (smoke runs only)")
    parser.add_argument("--run_name", default=None,
                        help="Checkpoint/log prefix, e.g. gnn_noleak_s42 -> gnn_noleak_s42.pt, "
                             "gnn_noleak_s42_latest.pt, gnn_noleak_s42_epoch_XXXX.pt, "
                             "gnn_noleak_s42_train_log.csv (default: current names)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    ecfg = cfg["early_stopping"]

    # CLI overrides
    if args.epochs:
        tcfg["max_epochs"] = args.epochs
    if args.batch_size:
        tcfg["batch_size"] = args.batch_size
    if args.lr:
        tcfg["lr"] = args.lr

    if args.graph_dir:
        cfg["data"]["graph_dir"] = args.graph_dir

    # Seed
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("=" * 60)
    log.info("Stage 6 — Physics-Aware GATv2 + FFN Training")
    log.info("=" * 60)
    log.info("Device: %s", device)
    log.info("Seed: %d", args.seed)
    log.info("cudnn: deterministic=%s benchmark=%s",
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    log.info("Graph dir: %s | run_name: %s", cfg["data"]["graph_dir"], args.run_name)

    # --- Model variant flags (fix plan Phase 3; defaults = E002-E004 behaviour) ---
    for key, val in (("type", args.model_type), ("residual_output", args.residual_output),
                     ("edge_features", args.edge_features)):
        if val is not None:
            mcfg[key] = val
    loss_mode = args.loss_mode or tcfg.get("loss_mode", "bce_binary")
    tcfg["loss_mode"] = loss_mode
    log.info("Model type=%s residual_output=%s edge_features=%s | loss_mode=%s",
             mcfg.get("type", "physics_gatv2"), mcfg.get("residual_output", False),
             mcfg.get("edge_features", False), loss_mode)

    # --- Load graphs ---
    graph_dir = PROJECT_ROOT / cfg["data"]["graph_dir"]
    use_edge = bool(mcfg.get("edge_features", False))
    excl = args.exclude_locations or cfg["data"].get("exclude_locations")
    train_graphs = load_graph_split(graph_dir, "train", use_edge, args.max_graphs, excl)
    val_graphs = load_graph_split(graph_dir, "val", use_edge, args.max_graphs, excl)
    cfg["data"]["exclude_locations"] = excl or []

    if not train_graphs:
        log.error("No training graphs found in %s/train/", graph_dir)
        log.error("Run graph precomputation first (Stage 5).")
        sys.exit(1)

    # Hazard rule the node labels were made with (graph_stats; absent = legacy_v2)
    rules = {rule_for_graph(g).name for g in train_graphs + val_graphs}
    if len(rules) != 1:
        log.error("Graphs mix hazard rules %s — refusing to train", rules)
        sys.exit(1)
    hazard_rule = rule_for_graph(train_graphs[0])
    log.info("Hazard rule of node labels: %s", hazard_rule.name)
    if loss_mode == "soft_bce_weighted" and hazard_rule.name == "legacy_v2":
        log.error("soft_bce_weighted needs y_haz_frac (physical_v3 graphs)")
        sys.exit(1)

    # Log graph statistics
    node_counts = [g.x.size(0) for g in train_graphs]
    log.info("Train graphs: %d | Nodes: min=%d, max=%d, mean=%.0f",
             len(train_graphs), min(node_counts), max(node_counts),
             np.mean(node_counts))

    train_loader = PyGDataLoader(train_graphs, batch_size=tcfg["batch_size"],
                                 shuffle=True, drop_last=False)
    val_loader = PyGDataLoader(val_graphs, batch_size=tcfg["batch_size"],
                               shuffle=False) if val_graphs else None

    # --- Model ---
    # Read physics_indices from config (YAML key: physics_features)
    physics_indices = mcfg.get("physics_features", mcfg.get("physics_indices", [2, 3]))

    mcfg["physics_indices"] = physics_indices
    model = build_gnn_model(mcfg)
    if mcfg.get("type") == "gatv2_anti_smooth":
        # z-score statistics from TRAIN graphs only (stored as buffers in the checkpoint)
        model.core.set_feature_stats(*fit_feature_stats(train_graphs))
    model = model.to(device)

    # Phase 7: EdgeAffinityMLP
    edge_scorer = EdgeAffinityMLP().to(device)
    
    # Combine parameters for optimizer
    params = list(model.parameters()) + list(edge_scorer.parameters())

    if tcfg["optimizer"] == "Adam":
        optimizer = Adam(params, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model parameters: %d (%.2f K)", n_params, n_params / 1000)

    # --- Checkpointing ---
    ckpt_dir = PROJECT_ROOT / cfg["checkpoints"]["save_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results_dir = PROJECT_ROOT / cfg["logging"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    log_csv_path = PROJECT_ROOT / cfg["logging"]["log_csv"]
    if args.run_name:
        log_csv_path = log_csv_path.parent / f"{args.run_name}_train_log.csv"

    # Per-run checkpoint names (default: gnn_best.pt / gnn_latest.pt / gnn_epoch_XXXX.pt)
    prefix = args.run_name or "gnn"
    best_name = f"{args.run_name}.pt" if args.run_name else cfg["checkpoints"]["best_name"]
    log_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Training loop ---
    start_epoch = 1
    best_val_metric = float("-inf")
    patience_counter = 0
    warmup_epochs = 0   # Phase 7 warmup disabled: dense N×N OOMs on 8GB GPU
    history = []

    latest_ckpt = ckpt_dir / f"{prefix}_latest.pt"
    if args.resume and latest_ckpt.exists():
        log.info("Resuming from %s", latest_ckpt)
        ckpt = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "edge_scorer_state_dict" in ckpt:
            edge_scorer.load_state_dict(ckpt["edge_scorer_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_metric = ckpt.get("best_val_metric", float("-inf"))
        patience_counter = ckpt.get("patience_counter", 0)
        history = ckpt.get("history", [])
        log.info("Resumed from epoch %d, best_val_metric=%.4f", start_epoch - 1, best_val_metric)

    log.info("Starting training: %d epochs, batch_size=%d, lr=%.1e",
             tcfg["max_epochs"], tcfg["batch_size"], tcfg["lr"])

    for epoch in range(start_epoch, tcfg["max_epochs"] + 1):
        is_warmup = epoch <= warmup_epochs
        if epoch == warmup_epochs + 1:
            log.info("Freezing EdgeAffinityMLP and locking graph topology (Stage 2: Freeze).")
            edge_scorer.eval()

        t0 = time.time()
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device,
            grad_clip=tcfg["grad_clip"],
            edge_scorer=edge_scorer,
            warmup=is_warmup,
            rule=hazard_rule,
            loss_mode=loss_mode,
        )

        # Validate
        val_metrics = {}
        if val_loader is not None:
            val_metrics = validate(model, val_loader, device, rule=hazard_rule, loss_mode=loss_mode)

        elapsed = time.time() - t0

        # Log
        log.info(
            "Epoch %3d/%3d | Train: Loss=%.4f MAE=%.4f | Val: Loss=%.4f MAE=%.4f AUC=%.4f | "
            "pred[%.3f–%.3f] σ=%.4f | CosSim L1/L2: %.3f/%.3f",
            epoch, tcfg["max_epochs"],
            train_metrics["loss"], train_metrics["MAE"],
            val_metrics.get("loss", 0.0), val_metrics.get("MAE", 0.0), val_metrics.get("AUC", 0.0),
            val_metrics.get("pred_min", 0.0), val_metrics.get("pred_max", 0.0),
            val_metrics.get("pred_std", 0.0),
            val_metrics.get("cos_sim_layer1", 0.0), val_metrics.get("cos_sim_layer2", 0.0),
        )

        # Physics lambda monitoring (promoted to INFO for visibility)
        for name, param in model.named_parameters():
            if "physics_lambda" in name:
                log.info("  λ (%s) = %.4f", name, param.item())

        # Save history
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}}
        if val_metrics:
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)

        # Early stopping
        if val_metrics:
            # Collapse detection: good MAE but near-random AUC or collapsed predictions
            if epoch > 5:
                auc_val = val_metrics.get("AUC", None)
                pred_std_val = val_metrics.get("pred_std", None)
                if auc_val is not None and auc_val < 0.55:
                    log.warning("  ⚠ Possible mean-collapse: AUC=%.4f (near random). "
                               "Check if model predicts near-constant values.", auc_val)
                if pred_std_val is not None and pred_std_val < 0.01:
                    log.warning("  ⚠ Prediction spread collapsed: std=%.6f. "
                               "Model may be outputting near-constant risk scores.", pred_std_val)

            monitor_val = val_metrics.get(ecfg["monitor"].replace("val_", ""), 0)
            is_better = (monitor_val < best_val_metric if ecfg["mode"] == "min"
                         else monitor_val > best_val_metric)

            if is_better:
                best_val_metric = monitor_val
                patience_counter = 0
                # Save best checkpoint
                best_path = ckpt_dir / best_name
                atomic_torch_save({
                    "epoch": epoch,
                    "seed": args.seed,
                    "graph_dir": cfg["data"]["graph_dir"],
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_MAE": val_metrics.get("MAE", 0),
                    "val_AUC": val_metrics.get("AUC", 0),
                    "config": cfg,
                }, best_path)
                log.info("  ✓ Best model saved (val_MAE=%.4f)", monitor_val)
            else:
                patience_counter += 1
                if patience_counter >= ecfg["patience"]:
                    log.info("Early stopping at epoch %d (patience=%d)",
                             epoch, ecfg["patience"])
                    break

        # Periodic checkpoint
        periodic = cfg["checkpoints"].get("periodic_every", 10)
        if periodic and epoch % periodic == 0:
            periodic_path = ckpt_dir / f"{prefix}_epoch_{epoch:04d}.pt"
            atomic_torch_save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "edge_scorer_state_dict": edge_scorer.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_metric": best_val_metric,
                "patience_counter": patience_counter,
                "history": history,
            }, periodic_path)

        # Save latest checkpoint every epoch to prevent losing progress
        atomic_torch_save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "edge_scorer_state_dict": edge_scorer.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_metric": best_val_metric,
            "patience_counter": patience_counter,
            "history": history,
        }, latest_ckpt)

    # --- Save training log ---
    if history:
        fieldnames = list(history[0].keys())
        with open(log_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
        log.info("Training log saved: %s", log_csv_path)

    log.info("=" * 60)
    log.info("Training complete. Best val_MAE: %.4f", best_val_metric)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
