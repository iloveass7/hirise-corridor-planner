"""
gnn_variants.py
---------------
Ablation variants of the Stage-6 node model (fix plan 3.1–3.5), selected by
config keys in ``model:`` (configs/gnn.yaml):

  type: physics_gatv2      original PhysicsAwareGNN (default; old checkpoints)
        mlp                same 11-D features and head, NO message passing (3.1)
        gatv2_anti_smooth  z-scored inputs (train-split statistics), input
                           embedding, 2 physics-GATv2 layers with initial residual
                           (GCNII/APPNP-style mixing of the input embedding into
                           each layer), residual + LayerNorm, physics attention
                           on RAW S and R in both layers (3.3)
  residual_output: true    logit = logit(clamp(mean H_learned)) + g(x, graph),
                           g's last layer zero-initialised → starts exactly at
                           the baseline (3.2)
  edge_features: true      5 inference-time edge features (compute_edge_features)
                           fed to the attention (gatv2_anti_smooth only) (3.4)

Soft target (3.5): soft_target_loss = BCE(p, hazard fraction of the node's
valid pixels), weighted by the node's valid pixel count.

No edge or node feature uses DEM labels (y, y_haz_frac, risk tiles).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.gatv2_physics import PhysicsAwareGATv2Conv
from src.models.gnn_model import GNNFFNBlock, PhysicsAwareGNN

EDGE_FEATURE_DIM = 5          # |ΔH|, |Δ intensity mean|, |Δ intensity std|, boundary, distance
H_LEARNED_IDX = 5
_EPS = 1e-4

MODEL_KWARGS = ("in_features", "hidden_dim", "heads", "physics_lambda_init",
                "dropout_l1", "dropout_l2", "ffn_dropout")


# ---------------------------------------------------------------------------
# Inputs, losses, diagnostics
# ---------------------------------------------------------------------------

def compute_edge_features(data) -> torch.Tensor:
    """(E, 5) float32 edge features available at inference time.

    [0] |Δ mean H_learned|           (x[:, 5])
    [1] |Δ mean image intensity|     (x[:, 7])
    [2] |Δ std image intensity|      (x[:, 8])  — texture
    [3] shared boundary length       (4-neighbour pixel pairs across the two
        superpixels, from pixel_membership) / max(H, W); 0 for KNN edges
        between non-adjacent superpixels
    [4] centroid distance / tile diagonal
    """
    x, ei = data.x, data.edge_index
    s, d = ei[0], ei[1]
    pm = np.asarray(data.pixel_membership.cpu().numpy(), dtype=np.int64)
    H, W = pm.shape
    n = int(x.shape[0])
    a = np.concatenate([pm[:, :-1].ravel(), pm[:-1, :].ravel()])
    b = np.concatenate([pm[:, 1:].ravel(), pm[1:, :].ravel()])
    m = a != b
    lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
    keys, counts = np.unique(lo * n + hi, return_counts=True)
    s_np, d_np = s.cpu().numpy(), d.cpu().numpy()
    ek = np.minimum(s_np, d_np) * n + np.maximum(s_np, d_np)
    boundary = np.zeros(len(ek), dtype=np.float32)
    if len(keys):
        idx = np.clip(np.searchsorted(keys, ek), 0, len(keys) - 1)
        hit = keys[idx] == ek
        boundary[hit] = counts[idx[hit]]
    boundary /= max(H, W)
    dist = (data.pos[s] - data.pos[d]).norm(dim=-1) / float(np.hypot(H, W))
    feats = torch.stack([
        (x[s, 5] - x[d, 5]).abs(), (x[s, 7] - x[d, 7]).abs(), (x[s, 8] - x[d, 8]).abs(),
        torch.from_numpy(boundary).to(x.device), dist.to(x.dtype)], dim=-1)
    return feats.float()


def fit_feature_stats(graphs) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-feature mean / population std over all nodes of ``graphs`` (pass TRAIN graphs only)."""
    x = torch.cat([g.x for g in graphs], dim=0).double()
    return x.mean(0).float(), x.std(0, unbiased=False).clamp_min(1e-6).float()


def soft_target_loss(pred: torch.Tensor, frac: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BCE(pred, hazard fraction) weighted by valid pixel count; NaN fractions masked."""
    m = torch.isfinite(frac) & (weight > 0)
    p = pred[m].clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(p, frac[m], reduction="none")
    w = weight[m]
    return (bce * w).sum() / w.sum().clamp_min(1e-12)


# ---------------------------------------------------------------------------
# Cores (return logits)
# ---------------------------------------------------------------------------

class NodeMLP(nn.Module):
    """Per-node MLP with the GNN's widths, dropouts, FFN blocks and head (3.1)."""

    def __init__(self, in_features=11, hidden_dim=32, heads=4, dropout_l1=0.3, dropout_l2=0.2,
                 ffn_dropout=0.1, **_):
        super().__init__()
        d1 = hidden_dim * heads
        self.lin1, self.drop1 = nn.Linear(in_features, d1), nn.Dropout(dropout_l1)
        self.ffn1 = GNNFFNBlock(d1, 4 * d1, ffn_dropout)
        self.lin2, self.drop2 = nn.Linear(d1, hidden_dim), nn.Dropout(dropout_l2)
        self.ffn2 = GNNFFNBlock(hidden_dim, 4 * hidden_dim, ffn_dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def layer_outputs(self, x, edge_index=None, edge_attr=None):
        h1 = self.ffn1(self.drop1(F.elu(self.lin1(x))))
        h2 = self.ffn2(self.drop2(F.elu(self.lin2(h1))))
        return [h1, h2]

    def forward_logits(self, x, edge_index=None, edge_attr=None):
        return self.head(self.layer_outputs(x)[-1]).squeeze(-1)


class AntiSmoothGNN(nn.Module):
    """z-scored input → embedding h0 → 2 × [physics-GATv2 on (1−α)h + αh0, residual, LayerNorm] (3.3)."""

    def __init__(self, in_features=11, hidden_dim=32, heads=4, physics_lambda_init=0.1,
                 dropout_l1=0.3, dropout_l2=0.2, ffn_dropout=0.1, physics_indices=(2, 3),
                 init_residual_alpha=0.1, edge_dim=None, **_):
        super().__init__()
        D = hidden_dim * heads
        self.alpha = float(init_residual_alpha)
        self.physics_indices = list(physics_indices)
        self.register_buffer("feat_mean", torch.zeros(in_features))
        self.register_buffer("feat_std", torch.ones(in_features))
        self.embed = nn.Linear(in_features, D)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.drops = nn.ModuleList()
        for p in (dropout_l1, dropout_l2):
            self.convs.append(PhysicsAwareGATv2Conv(D, hidden_dim, heads=heads, concat=True, dropout=p,
                                                    physics_lambda_init=physics_lambda_init,
                                                    edge_dim=edge_dim))
            self.norms.append(nn.LayerNorm(D))
            self.drops.append(nn.Dropout(p))
        self.out = nn.Sequential(nn.Linear(D, hidden_dim), nn.ELU(), nn.Dropout(ffn_dropout))
        self.head = nn.Linear(hidden_dim, 1)

    def set_feature_stats(self, mean, std):
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)

    def layer_outputs(self, x, edge_index, edge_attr=None):
        phys = x[:, self.physics_indices]                      # raw S, R for the attention boost
        h0 = F.elu(self.embed((x - self.feat_mean) / self.feat_std))
        h, outs = h0, []
        for conv, norm, drop in zip(self.convs, self.norms, self.drops):
            m = conv((1 - self.alpha) * h + self.alpha * h0, edge_index,
                     edge_attr=edge_attr, physics_feats=phys)
            h = norm(h + drop(F.elu(m)))
            outs.append(h)
        return outs

    def forward_logits(self, x, edge_index, edge_attr=None):
        return self.head(self.out(self.layer_outputs(x, edge_index, edge_attr)[-1])).squeeze(-1)


class GNNVariant(nn.Module):
    """Wraps a core; optional residual output on top of the baseline H_learned logit."""

    def __init__(self, core: nn.Module, residual_output: bool = False, uses_edge_features: bool = False):
        super().__init__()
        self.core = core
        self.residual_output = residual_output
        self.uses_edge_features = uses_edge_features
        if residual_output:                    # start exactly at the baseline
            nn.init.zeros_(core.head.weight)
            nn.init.zeros_(core.head.bias)

    def _core_logits(self, x, edge_index, edge_attr):
        if isinstance(self.core, PhysicsAwareGNN):
            return self.core.forward_logits(x, edge_index)
        return self.core.forward_logits(x, edge_index, edge_attr)

    def forward_logits(self, x, edge_index, edge_attr=None):
        if self.uses_edge_features and edge_attr is None:
            raise ValueError("model uses edge features; pass edge_attr=compute_edge_features(data)")
        z = self._core_logits(x, edge_index, edge_attr if self.uses_edge_features else None)
        if self.residual_output:
            z = z + torch.logit(x[:, H_LEARNED_IDX].clamp(_EPS, 1 - _EPS))
        return z

    def forward(self, x, edge_index, edge_attr=None):
        return torch.sigmoid(self.forward_logits(x, edge_index, edge_attr))

    def layer_outputs(self, x, edge_index, edge_attr=None):
        if isinstance(self.core, PhysicsAwareGNN):
            raise NotImplementedError("original core: use src.evaluation.oversmoothing.log_layer_variances(model.core, ...)")
        return self.core.layer_outputs(x, edge_index, edge_attr if self.uses_edge_features else None)


def build_gnn_model(mcfg: dict) -> nn.Module:
    """Model from a ``model:`` config dict (checkpoint["config"]["model"] works too).

    Configs without the new keys build the original PhysicsAwareGNN, so E002–E004
    checkpoints load with strict=True.
    """
    kw = {k: mcfg[k] for k in MODEL_KWARGS if k in mcfg}
    kw["physics_indices"] = mcfg.get("physics_features", mcfg.get("physics_indices", [2, 3]))
    typ = mcfg.get("type", "physics_gatv2")
    residual = bool(mcfg.get("residual_output", False))
    edge = bool(mcfg.get("edge_features", False))
    if edge and typ != "gatv2_anti_smooth":
        raise ValueError("edge_features requires type gatv2_anti_smooth (ablation order 3.3 → 3.4)")
    if typ == "physics_gatv2":
        core = PhysicsAwareGNN(**kw)
        if not residual:
            return core
    elif typ == "mlp":
        core = NodeMLP(**kw)
    elif typ == "gatv2_anti_smooth":
        core = AntiSmoothGNN(**kw, init_residual_alpha=float(mcfg.get("init_residual_alpha", 0.1)),
                             edge_dim=EDGE_FEATURE_DIM if edge else None)
    else:
        raise ValueError(f"Unknown model.type {typ!r}")
    return GNNVariant(core, residual_output=residual, uses_edge_features=edge)


@torch.no_grad()
def predict_nodes(model: nn.Module, data, device: torch.device) -> np.ndarray:
    """Deterministic (eval-mode) node probabilities as float64 numpy; computes
    edge features from data.pixel_membership when the model uses them."""
    model.eval()
    x, ei = data.x.to(device), data.edge_index.to(device)
    if getattr(model, "uses_edge_features", False):
        ea = getattr(data, "edge_feat", None)
        ea = compute_edge_features(data) if ea is None else ea
        p = model(x, ei, edge_attr=ea.to(device))
    else:
        p = model(x, ei)
    return p.cpu().numpy().astype(np.float64)
