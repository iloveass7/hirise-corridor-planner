"""
graph_builder.py
----------------
Stage 5 — Step 7: Full Image → PyG Data Orchestrator.

Blueprint §12 Step 7:
  Package each tile's graph as a PyTorch Geometric Data object.

  x             : node features, shape (num_nodes, 11), float32
  edge_index    : COO adjacency, shape (2, num_edges), int64
  edge_attr     : edge weights, shape (num_edges, 1), float32
  pos           : centroid pixel coords, shape (num_nodes, 2), float32
  y             : DEM-derived risk label per node, shape (num_nodes,), float32
  tier          : tier assignment per node (0/1/2), shape (num_nodes,), int64
  pixel_membership : pixel→node map, shape (512, 512), int64

This module orchestrates:
  1. adaptive_slic_segmentation  (Step 1–3)
  2. extract_node_features       (Step 4)  — includes inline S/R/D computation
  3. build_physics_knn_edges     (Step 5)
  4. compute_edge_weights        (Step 6)
  5. Fill feature 10 (hazardous neighbour count)
  6. Package as PyG Data         (Step 7)

Exports:
    build_graph          — single tile → PyG Data
    build_graph_from_npy — load from .npy files → PyG Data (for precompute_graphs.py)

Usage:
    from src.graph.graph_builder import build_graph

    data = build_graph(image, h_learned, risk_target)
"""

import logging

import numpy as np
import torch

try:
    from torch_geometric.data import Data as PyGData
except ImportError:
    PyGData = None
    logging.getLogger(__name__).warning(
        "torch_geometric not installed. Graph building will fail. "
        "Install with: pip install torch-geometric"
    )

from src.graph.adaptive_slic import (
    adaptive_slic_segmentation,
    TIER_FLAT,
    TIER_COMPLEX,
    TIER_HAZARD,
)
from src.graph.node_features import extract_node_features, NODE_FEATURE_DIM
from src.graph.edges import (
    build_physics_knn_edges,
    compute_edge_weights,
)
from src.data.hazard_rule import HazardRule, node_label_stats

log = logging.getLogger(__name__)


def _fill_hazardous_neighbour_count(
    features: np.ndarray,
    edge_index: np.ndarray,
) -> np.ndarray:
    """Fill feature dimension 10: count of hazardous neighbours.

    Blueprint §12 Step 4, index 10:
      For each node, count how many of its graph neighbours have
      H_learned > 0.7 (i.e., feature[9] == 1.0).

    Parameters
    ----------
    features : (N, 11) float32
        Node feature matrix (feature[9] = hazardous flag already set).
    edge_index : (2, E) int64
        COO-format edges.

    Returns
    -------
    features : (N, 11) float32
        Updated with dimension 10 filled.
    """
    N = features.shape[0]
    hazard_count = np.zeros(N, dtype=np.float32)

    E = edge_index.shape[1]
    for k in range(E):
        src, dst = int(edge_index[0, k]), int(edge_index[1, k])
        if features[dst, 9] > 0.5:  # dst is hazardous
            hazard_count[src] += 1

    # Normalise by max count to keep in reasonable range for GNN
    max_count = hazard_count.max()
    if max_count > 0:
        hazard_count = hazard_count / max_count

    features[:, 10] = hazard_count
    return features


def build_graph(
    image: np.ndarray,
    h_learned: np.ndarray,
    risk_target: np.ndarray | None = None,
    K: int = 5,
    flat_threshold: float = 0.25,
    hazard_threshold: float = 0.60,
    allocation_mode: str = "continuous",
    gamma: float = 1.5,
    n_min: int = 1,
    n_max: int = 4,
    compactness: float = 10.0,
    sigma: float = 1.0,
    edge_mode: str = "static",
    edge_scorer: torch.nn.Module | None = None,
    use_target_for_slic: bool = False,
    budget_scale: float = 1.0,
    allocation: str = "adaptive",
) -> "PyGData":
    """Build a complete PyG Data object from a single tile.

    Orchestrates the full Stage 5 pipeline:
      Step 1–3: Adaptive SLIC segmentation
      Step 4:   11-dim node features (S/R/D computed inline from image)
      Step 5:   Physics-KNN edges + connectivity guarantee
      Step 6:   Edge weights
      Step 7:   PyG Data packaging

    Parameters
    ----------
    image : (H, W) float32 in [0, 1]
        Grayscale image tile.
    h_learned : (H, W) float32 in [0, 1]
        CNN risk prediction (Stage 3). This is the primary hazard map.
    risk_target : (H, W) float32 or None
        DEM risk label for GNN training target.
        If None, uses h_learned as target (inference mode).
    K : int
        KNN neighbour count (default: 5, blueprint §12).
    flat_threshold, hazard_threshold : float
        Tier thresholds (configurable for ablation §20).
    compactness, sigma : float
        SLIC parameters.
    use_target_for_slic : bool
        Default False (D017, K029): adaptive SLIC is driven by h_learned only, and
        risk_target supplies node labels only. True drives SLIC from the DEM risk
        target, which leaks the label into the partition; use only for deliberate
        oracle experiments. Recorded in graph_stats["use_target_for_slic"].
    budget_scale : float
        Node-budget multiplier (default 1.0 = unchanged).
    allocation : "adaptive" | "uniform_matched"
        "uniform_matched" builds a plain-SLIC partition sized to the adaptive
        node count at the same budget_scale (see adaptive_slic_segmentation).

    Returns
    -------
    PyGData with fields: x, edge_index, edge_attr, pos, y, tier,
                         pixel_membership, graph_stats
    """
    if PyGData is None:
        raise ImportError(
            "torch_geometric is required for graph construction. "
            "Install: pip install torch-geometric"
        )

    H, W = image.shape

    # --- Step 1–3: Adaptive SLIC ---
    # Drive tier/complexity/node-allocation from DEM risk labels when training,
    # or H_learned at inference/evaluation time.
    complexity_driver = (
        risk_target if (risk_target is not None and use_target_for_slic) else h_learned
    )
    labels, tier_map, slic_stats = adaptive_slic_segmentation(
        complexity_driver, image,
        flat_threshold=flat_threshold,
        hazard_threshold=hazard_threshold,
        allocation_mode=allocation_mode,
        gamma=gamma,
        n_min=n_min,
        n_max=n_max,
        compactness=compactness,
        sigma=sigma,
        budget_scale=budget_scale,
        allocation=allocation,
    )

    # --- Step 4: Node features (S/R/D computed inline from image) ---
    node_data = extract_node_features(
        labels=labels,
        image=image,
        h_learned=h_learned,
        risk_target=risk_target,
        tier_map=tier_map,
    )

    features    = node_data["features"]       # (N, 11)
    centroids   = node_data["centroids"]      # (N, 2) — (y, x)
    node_labels = node_data["node_labels"]    # (N,)
    tiers       = node_data["tiers"]          # (N,)
    pixel_membership = node_data["pixel_membership"]  # (H, W)

    N = features.shape[0]

    # --- Step 5: Physics-KNN edges ---
    edge_index, bridged = build_physics_knn_edges(
        features=features,
        centroids=centroids,
        labels=labels,
        K=K,
        mode=edge_mode,
        scorer=edge_scorer,
    )

    # --- Fill feature 10: hazardous neighbour count ---
    features = _fill_hazardous_neighbour_count(features, edge_index)

    # --- Step 6: Edge weights ---
    edge_weights = compute_edge_weights(
        edge_index=edge_index,
        features=features,
        centroids=centroids,
        H=H, W=W,
    )

    # --- Step 7: Package as PyG Data ---
    # Centroid as (x, y) for pos (PyG convention: pos is spatial coordinates)
    pos = centroids[:, ::-1].copy()  # convert (y, x) → (x, y)

    data = PyGData(
        x=torch.from_numpy(features).float(),                    # (N, 11)
        edge_index=torch.from_numpy(edge_index).long(),           # (2, E)
        edge_attr=torch.from_numpy(edge_weights).float().unsqueeze(-1),  # (E, 1)
        pos=torch.from_numpy(pos).float(),                       # (N, 2)
        y=torch.from_numpy(node_labels).float(),                  # (N,)
        tier=torch.from_numpy(tiers).long(),                      # (N,)
        pixel_membership=torch.from_numpy(pixel_membership).short(),  # (H, W) — int16, labels ≤ ~1500
    )

    # Attach stats as metadata (not a tensor, but stored for logging)
    data.graph_stats = {
        **slic_stats,
        "num_nodes": N,
        "num_edges": edge_index.shape[1],
        "bridged": bridged,
        "feature_dim": NODE_FEATURE_DIM,
        "use_target_for_slic": bool(use_target_for_slic and risk_target is not None),
    }

    log.debug(
        "Graph built: N=%d, E=%d, bridged=%s, tiers=%s",
        N, edge_index.shape[1], bridged, slic_stats["tier_counts"],
    )

    return data


def build_graph_from_npy(
    image_path: str,
    risk_path: str | None = None,
    h_learned_path: str | None = None,
    cnn_model=None,
    device: str = "cpu",
    K: int = 5,
    flat_threshold: float = 0.25,
    hazard_threshold: float = 0.60,
    allocation_mode: str = "continuous",
    gamma: float = 1.5,
    n_min: int = 1,
    n_max: int = 4,
    edge_mode: str = "static",
    edge_scorer: torch.nn.Module | None = None,
) -> "PyGData":
    """Build graph from .npy tile files using CNN inference.

    This is the entry point used by scripts/precompute_graphs.py.
    If h_learned is not available as a .npy file, it is computed
    on-the-fly from the image using the provided cnn_model.

    Parameters
    ----------
    image_path : str
        Path to image .npy file (H, W) float32.
    risk_path : str or None
        Path to DEM risk label .npy file (GNN training target).
    h_learned_path : str or None
        Path to pre-computed CNN risk map. If None, computed via model.
    cnn_model : RiskEstimator or None
        Required if h_learned is not pre-computed.
    device : str
        Torch device for model inference.
    K : int
        KNN neighbour count.
    flat_threshold, hazard_threshold : float
        Tier thresholds.

    Returns
    -------
    PyGData
    """
    import torch as th

    # Load image
    image = np.load(image_path).astype(np.float32)

    # Load or compute risk target
    risk_target = None
    if risk_path is not None:
        risk_target = np.load(risk_path).astype(np.float32)

    # --- CNN risk map ---
    if h_learned_path is not None:
        h_learned = np.load(h_learned_path).astype(np.float32)
    elif cnn_model is not None:
        x = th.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
        with th.no_grad():
            h_learned_t = cnn_model(x)
        h_learned = h_learned_t[0, 0].cpu().numpy()
    else:
        raise ValueError(
            "Either pre-computed h_learned .npy path or cnn_model must be provided."
        )

    return build_graph(
        image=image,
        h_learned=h_learned,
        risk_target=risk_target,
        K=K,
        flat_threshold=flat_threshold,
        hazard_threshold=hazard_threshold,
        allocation_mode=allocation_mode,
        gamma=gamma,
        n_min=n_min,
        n_max=n_max,
        edge_mode=edge_mode,
        edge_scorer=edge_scorer,
    )


class GraphBuilder:
    """Wrapper class for build_graph to match pipeline.py instantiation."""
    def __init__(self, k_neighbours: int = 5, flat_thresh: float = 0.25, hazard_thresh: float = 0.60):
        self.k_neighbours = k_neighbours
        self.flat_thresh = flat_thresh
        self.hazard_thresh = hazard_thresh

    def build_graph(
        self,
        image: np.ndarray,
        h_learned: np.ndarray,
        risk_target: np.ndarray | None = None,
        **kwargs
    ) -> "PyGData":
        return build_graph(
            image=image,
            h_learned=h_learned,
            risk_target=risk_target,
            K=self.k_neighbours,
            flat_threshold=self.flat_thresh,
            hazard_threshold=self.hazard_thresh,
            **kwargs,
        )


def attach_node_labels(
    data: "PyGData",
    risk: np.ndarray,
    hazard: np.ndarray,
    valid: np.ndarray,
    rule: HazardRule,
) -> "PyGData":
    """Set node labels from VALID pixels only (fix plan 0.5).

    y          : mean risk over the node's valid pixels (NaN if none)
    y_haz_frac : fraction of the node's valid pixels that are hazardous (NaN if none)
    valid_frac : valid pixels / node pixels
    graph_stats records the rule name and label_mode so consumers
    (src.data.hazard_rule.rule_for_graph) know how to read y.
    """
    pm = data.pixel_membership.numpy()
    n = int(data.x.shape[0])
    st = node_label_stats(pm, risk, hazard, valid, n)
    data.y = torch.from_numpy(st["y"]).float()
    data.y_haz_frac = torch.from_numpy(st["y_haz_frac"]).float()
    data.valid_frac = torch.from_numpy(st["valid_frac"]).float()
    stats = dict(getattr(data, "graph_stats", None) or {})
    stats.update(hazard_rule=rule.name, label_mode="valid_only",
                 n_nodes_no_valid=int((st["n_valid"] == 0).sum()))
    data.graph_stats = stats
    return data


def validate_graph(data: "PyGData") -> dict[str, bool]:
    """Validate a built graph against blueprint specifications.

    Checks:
      1. Feature dimensions = 11
      2. All features in expected ranges
      3. Graph is connected (single component)
      4. Node count in expected range (1–1000)
      5. Labels in [0, 1]
      6. Edge weights are positive

    Returns
    -------
    dict of check_name → passed (bool)
    """
    checks = {}

    # 1. Feature dimension
    checks["feature_dim_11"] = (data.x.shape[1] == NODE_FEATURE_DIM)

    # 2. Feature value ranges
    checks["features_finite"] = bool(torch.isfinite(data.x).all())
    checks["features_bounded"] = bool(
        (data.x[:, :9] >= -0.1).all() and (data.x[:, :9] <= 1.1).all()
    )

    # 3. Connectivity (single component)
    edge_np = data.edge_index.numpy()
    N = data.x.shape[0]
    from src.graph.edges import _find_connected_components
    components = _find_connected_components(N, edge_np)
    checks["single_component"] = (len(components) == 1)

    # 4. Node count range
    checks["node_count_valid"] = (1 <= N <= 2000)  # continuous mode: mean ~1200, max ~1500+

    # 5. Labels in [0, 1] (NaN = node with no valid DEM pixel, label_mode valid_only)
    y_fin = data.y[torch.isfinite(data.y)]
    checks["labels_bounded"] = bool(
        (y_fin >= -0.01).all() and (y_fin <= 1.01).all()
    )

    # 6. Edge weights positive
    if data.edge_attr is not None and data.edge_attr.numel() > 0:
        checks["edge_weights_positive"] = bool((data.edge_attr >= 0).all())
    else:
        checks["edge_weights_positive"] = True

    # 7. Pixel membership covers all pixels
    if hasattr(data, "pixel_membership"):
        pm = data.pixel_membership
        checks["pixel_membership_complete"] = bool(
            (pm >= 0).all() and (pm < N).all()
        )

    # 8. Tier values valid
    if hasattr(data, "tier"):
        checks["tiers_valid"] = bool(
            ((data.tier == 0) | (data.tier == 1) | (data.tier == 2)).all()
        )

    return checks
