"""
corridor_judge.py - scorers and listwise loss of the GNN corridor judge (D038; corridor-judge plan Task 5).

Both scorers give one logit per candidate of a pair, (B, K):
  * PooledMLPJudge: shared 2-hidden-layer MLP on [cand_x | mean, max of node_x over the corridor].
  * GnnJudge: Linear -> `layers` x GATv2Conv (concat=False, add_self_loops=True; K032) with residual and
    LayerNorm on the pair graph of src.data.judge_dataset.JudgeData.pair_graph -> per-candidate mean and
    max of node embeddings over the corridor nodes, concatenated with cand_x -> the same head as the MLP
    (CandidateHead, width HEAD_HIDDEN = the MLP default).

listwise_loss is target (b) of D038: softmax over the found candidates of a pair (not-found logits masked
to -inf), target uniform over the found hazard-free candidates, rows with no success or with every found
candidate successful excluded; mean over informative rows, 0.0 if none.

rank_found is the D038 pick order: found candidates by descending score, ties to the lower index; a
not-found candidate is never ranked; [] if none is found (the caller then falls back to base|1|px).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.nn import GATv2Conv

HEAD_HIDDEN = 128


def informative(success: Tensor, found: Tensor) -> Tensor:
    """(B,) bool: at least one found success and at least one found failure."""
    f = found.bool()
    s = (success > 0) & f
    n_s, n_f = s.sum(1), f.sum(1)
    return (n_s > 0) & (n_s < n_f)


def listwise_loss(logits: Tensor, success: Tensor, found: Tensor) -> Tensor:
    """Mean listwise cross-entropy over informative rows (0.0, still differentiable, if none)."""
    keep = informative(success, found)
    if not bool(keep.any()):
        return logits.sum() * 0.0
    f = found.bool()[keep]
    lg = logits[keep].masked_fill(~f, float("-inf"))
    tgt = ((success[keep] > 0) & f).to(logits.dtype)
    tgt = tgt / tgt.sum(1, keepdim=True)
    logp = torch.log_softmax(lg, dim=1)
    per_row = -torch.where(tgt > 0, tgt * logp, torch.zeros_like(logp)).sum(1)
    return per_row.mean()


def rank_found(logits: np.ndarray, found: np.ndarray) -> list[int]:
    """Indices of the found candidates by descending score, ties to the lower index; [] if none found.
    A NaN score ranks below every finite score."""
    s = np.asarray(logits, np.float64).ravel()
    f = np.asarray(found, bool).ravel()
    if s.shape != f.shape:
        raise ValueError(f"rank_found: {s.size} scores but {f.size} found flags")
    idx = np.flatnonzero(f)
    if idx.size == 0:
        return []
    sc = np.where(np.isnan(s[idx]), -np.inf, s[idx])
    return [int(i) for i in idx[np.lexsort((idx, -sc))]]


class CandidateHead(nn.Module):
    """Shared per-candidate MLP: in -> hidden -> hidden -> 1 (ReLU, dropout)."""

    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z).squeeze(-1)


class PooledMLPJudge(nn.Module):
    def __init__(self, fc: int, fn: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.head = CandidateHead(fc + 2 * fn, hidden, dropout)

    def forward(self, cand_x: Tensor, pooled: Tensor) -> Tensor:
        """cand_x (B, K, Fc), pooled (B, K, 2 fn) -> logits (B, K)."""
        return self.head(torch.cat([cand_x, pooled], dim=-1))


class GnnJudge(nn.Module):
    def __init__(self, fn_in: int, fc: int, hidden: int = 64, heads: int = 4, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(fn_in, hidden)
        self.convs = nn.ModuleList([GATv2Conv(hidden, hidden, heads=heads, concat=False, add_self_loops=True,
                                              dropout=dropout) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dropout = dropout
        self.hidden = hidden
        self.head = CandidateHead(2 * hidden + fc, HEAD_HIDDEN, dropout)

    def forward(self, batch) -> Tensor:
        """batch: Batch of JudgeData.pair_graph objects (a single PairData is wrapped) -> logits (B, K)."""
        if not isinstance(batch, Batch):
            batch = Batch.from_data_list([batch])
        h = F.relu(self.inp(batch.x))
        for conv, norm in zip(self.convs, self.norms):
            m = F.elu(conv(h, batch.edge_index))
            h = norm(h + F.dropout(m, p=self.dropout, training=self.training))
        cand_x = batch.cand_x                                  # (B, K, Fc)
        B, K = cand_x.shape[0], cand_x.shape[1]
        ptr = batch.cand_ptr.view(B, K + 1)
        counts = (ptr[:, 1:] - ptr[:, :-1]).reshape(-1)        # nodes per (pair, candidate)
        seg = torch.repeat_interleave(torch.arange(B * K, device=h.device), counts)
        emb = h[batch.cand_nodes]
        H = h.shape[1]
        mean = torch.zeros(B * K, H, dtype=h.dtype, device=h.device).index_add_(0, seg, emb)
        mean = mean / counts.clamp(min=1).unsqueeze(1).to(h.dtype)
        mx = torch.zeros(B * K, H, dtype=h.dtype, device=h.device).scatter_reduce(
            0, seg.unsqueeze(1).expand(-1, H), emb, reduce="amax", include_self=False)   # empty -> 0
        z = torch.cat([mean, mx], dim=1).view(B, K, 2 * H)
        return self.head(torch.cat([z, cand_x], dim=-1))
