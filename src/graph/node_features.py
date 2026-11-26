"""
node_features.py
----------------
Stage 5 — Step 4: 11-Dimensional Node Feature Extraction.

Blueprint §12 Step 4 (updated — physics engine removed):
  Every superpixel node carries an 11-dimensional feature vector.
  S, R, D texture features are computed inline from the image
  (Sobel gradient, local std, Laplacian of Gaussian).

  | Idx | Feature                          | Source        |
  |-----|----------------------------------|---------------|
  |  0  | Centroid x (normalised 0–1)      | SLIC          |
  |  1  | Centroid y (normalised 0–1)      | SLIC          |
  |  2  | Mean slope S                     | Sobel (image) |
  |  3  | Mean roughness R                 | Local std     |
  |  4  | Mean discontinuity D             | LoG (image)   |
  |  5  | Mean H_learned (CNN risk)        | Stage 3 CNN   |
  |  6  | Node area (normalised 0–1)       | SLIC          |
  |  7  | Mean pixel intensity             | Image         |
  |  8  | Std pixel intensity              | Image         |
  |  9  | Hazardous flag (H_learned > 0.7) | Stage 3 CNN   |
  | 10  | Hazardous neighbour count        | Graph edges   |

  Dimension 10 is computed AFTER edge construction (in graph_builder.py)
  because it requires the adjacency structure.

Exports:
    extract_node_features  — compute 11-dim features for all superpixels
    compute_texture_maps   — compute S, R, D from image (inline, no physics engine)
    NODE_FEATURE_DIM       — constant = 11
"""

import logging

import numpy as np
from scipy.ndimage import uniform_filter, gaussian_laplace

from src.data.hazard_rule import load_graph_flag_threshold

log = logging.getLogger(__name__)

NODE_FEATURE_DIM: int = 11

# Feature 9 flag: threshold on the CNN OUTPUT H_learned (not the DEM hazard
# definition). Frozen input contract: configs/base.yaml
# hazard.graph_hazard_flag_threshold (0.7, blueprint), separate from the
# Phase 6.2 decision threshold.
HAZARD_THRESHOLD: float = load_graph_flag_threshold()


# ---------------------------------------------------------------------------
# Inline texture feature computation (replaces src/physics/)
# ---------------------------------------------------------------------------

def compute_texture_maps(image: np.ndarray) -> dict[str, np.ndarray]:
    """Compute S, R, D texture maps from a grayscale image.

    These are the same operations that were in slope.py, roughness.py,
    and discontinuity.py, but computed inline without a separate module.

    Parameters
    ----------
    image : (H, W) float32 in [0, 1]
        Grayscale image tile.

    Returns
    -------
    dict with keys 'slope', 'roughness', 'disc', each (H, W) float32 in [0, 1].
    """
    eps = 1e-8

    # --- Slope: Sobel gradient magnitude, normalised to [0, 1] ---
    # Equivalent to old SlopeProxy
    gy = np.zeros_like(image)
    gx = np.zeros_like(image)
    # Sobel-like central differences
    gy[1:-1, :] = (image[2:, :] - image[:-2, :]) / 2.0
    gx[:, 1:-1] = (image[:, 2:] - image[:, :-2]) / 2.0
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    g_max = grad_mag.max()
    slope = grad_mag / (g_max + eps) if g_max > eps else grad_mag
    slope = np.clip(slope, 0.0, 1.0).astype(np.float32)

    # --- Roughness: local standard deviation in 7×7 window, normalised ---
    # Equivalent to old RoughnessProxy
    window_size = 7
    local_mean = uniform_filter(image.astype(np.float64), size=window_size)
    local_sq_mean = uniform_filter((image.astype(np.float64)) ** 2, size=window_size)
    local_var = np.maximum(local_sq_mean - local_mean ** 2, 0.0)
    local_std = np.sqrt(local_var)
    r_max = local_std.max()
    roughness = local_std / (r_max + eps) if r_max > eps else local_std
    roughness = np.clip(roughness, 0.0, 1.0).astype(np.float32)

    # --- Discontinuity: Laplacian of Gaussian (sigma=2.0), normalised ---
    # Equivalent to old DiscontinuityProxy
    sigma = 2.0
    log_response = gaussian_laplace(image.astype(np.float64), sigma=sigma)
    abs_log = np.abs(log_response)
    d_max = abs_log.max()
    disc = abs_log / (d_max + eps) if d_max > eps else abs_log
    disc = np.clip(disc, 0.0, 1.0).astype(np.float32)

    return {"slope": slope, "roughness": roughness, "disc": disc}


# ---------------------------------------------------------------------------
# Node feature extraction
# ---------------------------------------------------------------------------

def extract_node_features(
    labels: np.ndarray,
    image: np.ndarray,
    h_learned: np.ndarray,
    risk_target: np.ndarray | None = None,
    tier_map: np.ndarray | None = None,
) -> dict:
    """Extract 11-dimensional feature vector for each superpixel node.

    Parameters
    ----------
    labels : (H, W) int32
        Superpixel label map from adaptive SLIC (contiguous from 0).
    image : (H, W) float32 in [0, 1]
        Original grayscale image.
    h_learned : (H, W) float32 in [0, 1]
        CNN risk prediction (Stage 3). This is now the primary risk map.
    risk_target : (H, W) float32 in [0, 1] or None
        DEM-derived risk label for GNN training target.
        If None, uses h_learned as fallback (inference mode).
    tier_map : (grid_h, grid_w) int32 or None
        Tier map from adaptive SLIC. Used to assign tier per node.

    Returns
    -------
    dict with keys:
        features   : (N, 11) float32 — node feature matrix
                     (dimension 10 is initialised to 0; filled by graph_builder
                      after edge construction)
        centroids  : (N, 2)  float32 — centroid (y, x) in pixel coords
        areas      : (N,)    int32   — pixel count per superpixel
        node_labels: (N,)    float32 — DEM risk per node (GNN target)
        tiers      : (N,)    int32   — tier assignment per node (0/1/2)
        pixel_membership : (H, W) int32 — labels map (same as input)
    """
    H, W = labels.shape
    unique_ids = np.unique(labels)
    N = len(unique_ids)

    # Compute texture maps from image (inline, replaces Stage 2)
    texture = compute_texture_maps(image)
    slope = texture["slope"]
    roughness = texture["roughness"]
    disc = texture["disc"]

    # Pre-allocate arrays
    features = np.zeros((N, NODE_FEATURE_DIM), dtype=np.float32)
    centroids = np.zeros((N, 2), dtype=np.float32)
    areas = np.zeros(N, dtype=np.int32)
    node_labels_arr = np.zeros(N, dtype=np.float32)
    tiers = np.zeros(N, dtype=np.int32)

    # Block size for tier lookup
    block_size = 32

    # Compute areas via fast vectorized bincount
    areas = np.bincount(labels.ravel(), minlength=N)[:N].astype(np.int32)
    max_area = max(int(areas.max()) if N > 0 else 1, 1)

    for i, sp_id in enumerate(unique_ids):
        mask = (labels == sp_id)
        ys, xs = np.where(mask)

        # --- Centroid (normalised 0–1) ---
        cy = ys.mean()
        cx = xs.mean()
        centroids[i] = [cy, cx]

        # Feature 0, 1: normalised centroid
        features[i, 0] = cx / max(W - 1, 1)
        features[i, 1] = cy / max(H - 1, 1)

        # Feature 2: mean slope S (inline-computed from image)
        features[i, 2] = slope[mask].mean()

        # Feature 3: mean roughness R (inline-computed from image)
        features[i, 3] = roughness[mask].mean()

        # Feature 4: mean discontinuity D (inline-computed from image)
        features[i, 4] = disc[mask].mean()

        # Feature 5: mean H_learned (CNN risk prediction)
        features[i, 5] = h_learned[mask].mean()

        # Feature 6: node area (normalised 0–1)
        features[i, 6] = areas[i] / max_area

        # Feature 7: mean pixel intensity (albedo proxy)
        features[i, 7] = image[mask].mean()

        # Feature 8: std pixel intensity (texture variance)
        features[i, 8] = image[mask].std() if areas[i] > 1 else 0.0

        # Feature 9: hazardous flag (based on CNN risk > threshold)
        features[i, 9] = 1.0 if features[i, 5] > HAZARD_THRESHOLD else 0.0

        # Feature 10: hazardous neighbour count (placeholder — filled by graph_builder)
        features[i, 10] = 0.0

        # --- Node label (GNN training target) ---
        if risk_target is not None:
            node_labels_arr[i] = risk_target[mask].mean()
        else:
            node_labels_arr[i] = h_learned[mask].mean()

        # --- Tier assignment ---
        if tier_map is not None:
            # Use centroid to look up which block → which tier
            block_y = min(int(cy) // block_size, tier_map.shape[0] - 1)
            block_x = min(int(cx) // block_size, tier_map.shape[1] - 1)
            tiers[i] = tier_map[block_y, block_x]
        else:
            # Fallback: assign based on mean H_learned
            hl_val = features[i, 5]
            if hl_val < 0.25:
                tiers[i] = 0
            elif hl_val > 0.60:
                tiers[i] = 2
            else:
                tiers[i] = 1

    log.debug(
        "Node features: N=%d, area range=[%d, %d], "
        "mean_features=[%.3f, %.3f, ...], hazardous_nodes=%d",
        N, areas.min(), areas.max(),
        features[:, 0].mean(), features[:, 1].mean(),
        int(features[:, 9].sum()),
    )

    return {
        "features":         features,            # (N, 11) float32
        "centroids":        centroids,           # (N, 2)  float32 — (y, x)
        "areas":            areas,               # (N,)    int32
        "node_labels":      node_labels_arr,     # (N,)    float32 — GNN target
        "tiers":            tiers,               # (N,)    int32
        "pixel_membership": labels,              # (H, W)  int32
    }
