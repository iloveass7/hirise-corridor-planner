# PA-GNN: Physics-Aware Graph Neural Terrain Intelligence System
## Complete Thesis Reference Document

> **Purpose:** This document is a self-contained, exhaustive reference for the PA-GNN thesis. Any reader (human or AI) should be able to fully understand the problem, architecture, implementation, design rationale, and evaluation from this file alone.
>
> **Target Venue:** IEEE Robotics and Automation Letters (RA-L)
> **Framework:** PyTorch 2.0+ / PyTorch Geometric 2.7 / Python 3.10+
> **Date:** September 2026

---

## Table of Contents

1. [Problem Statement and Motivation](#1-problem-statement-and-motivation)
2. [Core Thesis and Novel Contributions](#2-core-thesis-and-novel-contributions)
3. [System Architecture Overview (7-Stage Pipeline)](#3-system-architecture-overview)
4. [Stage 0: MAE Self-Supervised Pretraining](#4-stage-0-mae-self-supervised-pretraining)
5. [Stage 1: Data Preparation and Validation](#5-stage-1-data-preparation-and-validation)
6. [Stage 3: CNN Risk Estimator](#6-stage-3-cnn-risk-estimator)
7. [Stage 5: Adaptive Superpixel Graph Construction](#7-stage-5-adaptive-superpixel-graph-construction)
8. [Stage 6: Physics-Aware GATv2 and FFN](#8-stage-6-physics-aware-gatv2-and-ffn)
9. [Stage 7: MC Dropout Uncertainty Estimation](#9-stage-7-mc-dropout-uncertainty-estimation)
10. [Stage 8: Physics-Aware Path Planning](#10-stage-8-physics-aware-path-planning)
11. [Loss Functions and Training Procedures](#11-loss-functions-and-training-procedures)
12. [Evaluation Framework and Metrics](#12-evaluation-framework-and-metrics)
13. [Experiment-Contribution Alignment](#13-experiment-contribution-alignment)
14. [Key Design Decisions and Rationale](#14-key-design-decisions-and-rationale)
15. [Codebase Structure and File Map](#15-codebase-structure-and-file-map)
16. [Configuration System](#16-configuration-system)
17. [Technology Stack and References](#17-technology-stack-and-references)

---

## 1. Problem Statement and Motivation

### 1.1 The Core Problem

Autonomous planetary rover navigation (Mars Exploration Rovers, Perseverance, future Mars Sample Return) requires terrain traversability assessment from **orbital imagery alone** -- HiRISE (25 cm/px) and CTX (~6 m/px). Unlike Earth-based autonomous driving:

- **No LiDAR** point clouds exist at operational scale
- **No dense stereo** is available from orbit
- **No real-time human correction** is possible (4-24 minute communication delay)
- A **single misclassified hazard** can immobilize or destroy a multi-billion-dollar asset

### 1.2 Specific Challenges Addressed

| Challenge | Description | Impact on Navigation |
|---|---|---|
| **Label Scarcity** | No pixel-level hazard annotations exist for Mars. Only coarse DEM-derived risk labels (1 m/px) are available | Prevents standard supervised segmentation |
| **Domain Gap** | ImageNet-pretrained backbones have never seen Martian geology -- albedo, texture, and shadow statistics are fundamentally different | Poor CNN feature representations |
| **Multi-Scale Hazards** | Hazards span 3+ orders of magnitude: cm-scale rocks, m-scale fractures, 100 m-scale crater rims -- all on a single 512x512 tile | Fixed-resolution grids either miss fine hazards or waste computation |
| **Representation Collapse** | Standard GNNs with >2 layers suffer over-smoothing, collapsing all node representations | Cannot distinguish safe vs. hazardous terrain |
| **Confidence Blindness** | Deterministic models produce point estimates with no OOD indication | Rover cannot distinguish "safe with high confidence" from "safe because model has never seen this terrain" |
| **Computational Constraints** | Mars rover compute: <100 ms per tile on rad-hardened processors | Rules out ensembles, large ViTs, dense CRF post-processing |

### 1.3 Limitations of Prior Work

| Prior Approach | Limitation PA-GNN Addresses |
|---|---|
| Grid-based cost maps (JPL AutoNav) | Fixed resolution; cannot adapt density to terrain complexity |
| Pure CNN segmentation (U-Net, FCN) | No topological reasoning; cannot enforce spatial continuity |
| Classical GNNs (GCN, GAT) | No physics awareness -- treat all edges equally regardless of terrain similarity |
| Deterministic planners (Dijkstra, vanilla A*) | No uncertainty quantification; cannot penalize OOD regions |

### 1.4 Why Graph Neural Networks?

Graphs provide a natural representation for terrain traversability:
- **Irregular topology**: Nodes (superpixels) vary in size and density based on local terrain complexity -- impossible with fixed-resolution grids
- **Explicit spatial reasoning**: Message-passing propagates terrain context across neighbours, enabling reasoning about *corridors* and *barriers*, not just individual pixels
- **Physics integration**: Edge attention weights can directly encode terrain similarity (slope, roughness), making the representation physically meaningful

### 1.5 Engineering Motivation

Next-generation Mars rovers require:
1. **Learned perception** beyond handcrafted slope/roughness rules
2. **Adaptive spatial resolution** concentrating computation where terrain is complex
3. **Uncertainty-driven planning** routing conservatively in novel terrain while remaining aggressive in well-understood regions
4. **Real-time inference** compatible with onboard compute budgets

---

## 2. Core Thesis and Novel Contributions

PA-GNN introduces **four core contributions** forming a complete end-to-end pipeline from orbital imagery to uncertainty-aware traversable paths:

### Contribution C1: Self-Supervised Domain Adaptation via MAE Pretraining (Stage 0)

**What:** A Masked Autoencoder (MAE) with MobileNetV3-Large backbone pretrained on unlabelled MurrayLab CTX orbital tiles using 75% random patch masking.

**Why Novel:** Bridges the ImageNet to Mars domain gap *without any Martian labels*. The MAE learns robust texture representations (albedo patterns, crater morphology, dune ripple periodicity) through self-supervised reconstruction. These representations initialize the CNN risk estimator, improving convergence and hazard recall compared to ImageNet-only or random initialization.

### Contribution C2: Weakly-Supervised CNN Risk Estimation (Stage 3)

**What:** A DeepLabV3+ with MAE-pretrained MobileNetV3-Large encoder predicting pixel-level hazard maps H_learned in [0,1] at 512x512 resolution from single-channel orbital imagery using only coarse DEM-derived weak labels.

**Why Novel:** Eliminates need for expensive pixel-level human annotations. The model learns fine-grained hazard maps from noisy, resolution-mismatched DEM labels -- weakly-supervised transfer learning specific to planetary science.

### Contribution C3: Continuous Adaptive Graph + Physics-Aware GATv2 Attention (Stages 5-6)

**What:** Two-stage graph construction and reasoning:

1. **C3a -- Continuous Power-Law Superpixel Allocation**: N_b = N_min + (N_max - N_min) * H^gamma (gamma=1.5). Replaces rigid 3-tier heuristic with smooth node density.
2. **C3b -- Physics-Aware GATv2 Convolution**: Injects terrain texture similarity directly into the attention scoring function *before* softmax:

```
e_ij = LeakyReLU(a^T [W h_i || W h_j]) + lambda * exp(-|S_i - S_j| - |R_i - R_j|)
```

Where lambda is a *learnable* scalar initialized to 0.1, S = slope, R = roughness.

**Why Novel:**
- **C3a**: First system to tie superpixel density to a continuous, physically-motivated function of local terrain complexity
- **C3b**: First GATv2 variant to embed an L1 terrain physics constraint into the attention mechanism

### Contribution C4: Calibrated Epistemic Uncertainty with Auto-Fallback (Stage 7)

**What:** Monte Carlo Dropout uncertainty estimation with Temperature Scaling calibration and time-budget-aware auto-fallback for real-time deployment.

**Why Novel:**
- MC Dropout used *correctly*: Dropout layers in training mode, BatchNorm in eval mode
- **Auto-fallback timing**: If MC passes exceed 100 ms, system stops early (minimum 3 passes)
- **Temperature Scaling** (Guo et al., 2017) for post-hoc probability calibration
- Uncertainty directly feeds into path planner: edge costs multiplied by (1 + 2.0 * U_i) for nodes with U_i > 0.3

---

## 3. System Architecture Overview

PA-GNN operates as a 7-stage pipeline processing raw orbital imagery into traversable trajectories. Stages 2 and 4 were **permanently removed** after rigorous empirical evaluation proved that standalone heuristic physics features from 2D orbital images have no discriminative power (AUROC approximately 0.48, effectively random). See the design decisions section for full details.

### High-Level Pipeline Flow

```
Unlabelled CTX Tiles --> Stage 0 (MAE Pretrain) --> Encoder Weights
                                                         |
                                                         v
HiRISE + DEM --> Stage 1 (Data Prep) --> 512x512 Tiles --> Stage 3 (CNN Risk) --> H_learned [0,1]
                                                                                      |
                                                    Stage 5 (Adaptive Graph) <-- Image + H_learned
                                                          |
                                                          v
                                                    PyG Data {x, edge_index, edge_attr, pos, y}
                                                          |
                                                          v
                                                    Stage 6 (Physics GATv2+FFN) --> p_hat_i per node
                                                          |
                                                          v
                                                    Stage 7 (MC Dropout) --> risk_mean, risk_var
                                                          |
                                                          v
                                                    Stage 8 (A*/D* Planning) --> Trajectory
```

### Pipeline Inputs and Outputs

| I/O | Description | Shape / Format |
|---|---|---|
| **Input** | Grayscale orbital image tile | (1, 1, 512, 512) float32 [0,1] |
| **Output: H_learned** | Pixel-level CNN risk map | (512, 512) float32 [0,1] |
| **Output: U(x,y)** | Epistemic uncertainty map | (512, 512) float32 [0,1] |
| **Output: Trajectory** | Ordered waypoints with risk, uncertainty, tier, signal | List of waypoint dicts |
| **Output: Timings** | Per-stage latency breakdown | Dict of stage to seconds |

---

## 4. Stage 0: MAE Self-Supervised Pretraining

### Purpose
Bridge the ImageNet to Mars domain gap without any labelled Martian data. Learns robust terrain texture representations from unlabelled CTX orbital imagery.

### Architecture

```
Input:  (B, 1, 512, 512) grayscale CTX tile

Step 1: Patchify --> (B, 1024, 256) -- 16x16 patches, 1024 per tile
Step 2: Patch Embedding --> Conv2d(1, 64, k=16, s=16) + LayerNorm --> (B, 1024, 64)
Step 3: Add Positional Embedding --> (B, 1024, 64) + learnable PE
Step 4: Random Mask 75% --> replace 768 patches with learnable mask token
Step 5: Project masked patches back to image --> Conv2d(64-->1) --> upsample to 256x256
Step 6: Run through MobileNetV3-Large backbone (hooks capture stride-4 and stride-32)
Step 7: Decoder: 4-layer MLP (64-->256-->256-->256-->256) reconstructs masked patches
Step 8: Loss = MSE on masked patches only, with per-patch normalization
```

### Key Implementation Details

| Parameter | Value |
|---|---|
| Backbone | MobileNetV3-Large (ImageNet-initialized, first conv adapted 3ch to 1ch via weight averaging) |
| Patch size | 16x16 --> 1024 patches per 512x512 tile |
| Mask ratio | 75% (768 patches masked per forward pass) |
| Patch embedding dim | 64 |
| Decoder | 4-layer MLP: Linear-->GELU-->LayerNorm at each layer |
| Reconstruction target | P^2 x C = 16x16x1 = 256 values per patch |
| Loss | MSE on masked patches only; per-patch normalization (zero mean, unit variance) |
| Optimizer | AdamW, lr=1.5e-4, weight_decay=0.05 |
| Schedule | Cosine annealing |
| Batch size | 64 |
| Epochs | 200 |
| Training data | 17,298 CTX tiles (512x512 PNG, 2 subdirectories) |

### How MAE Weights Transfer to Stage 3

After pretraining, only the MobileNetV3 backbone (self.backbone.features) weights are kept. The patch embedding stem, mask token, and decoder are discarded. The backbone state dict keys are prefixed with "backbone.features." -- during loading, this prefix is stripped so weights map to the CNN's self.features Sequential.

### Code Files
- **Model**: src/models/mae.py -- MaskedAutoencoder (assembles encoder + decoder)
- **Encoder**: src/models/encoder.py -- MAEEncoder (MobileNetV3 + patch embed + mask token)
- **Decoder**: src/models/decoder.py -- MAEDecoder (4-layer MLP) + mae_loss() + patchify()/unpatchify()
- **Training script**: scripts/train_mae.py
- **Config**: configs/mae.yaml

---

## 5. Stage 1: Data Preparation and Validation

### Data Sources

| Source | Resolution | Purpose |
|---|---|---|
| **HiRISE Optical** | 25 cm/px | Primary visual input for CNN |
| **DEM Elevation** | 1 m/px | Ground-truth risk labels (slope > 15 degrees, roughness > 0.6x max) |
| **MOLA MEGDR** | ~463 m/px | Baseline validation for DEM accuracy |
| **CTX Orbital** | ~6 m/px | MAE pretraining data (unlabelled) |

### Processing Pipeline

1. Co-register HiRISE imagery and DEM elevation data
2. Tile into 512x512 patches with associated risk labels
3. Generate validity masks (NoData pixel exclusion)
4. Validate DEM against MOLA MEGDR baselines
5. Create train/val/test splits (per-terrain stratified)

### Dataset Statistics

- **50 DEM tiles** covering diverse Mars terrains (crater floors, dune fields, canyon walls, etc.)
- Tiles split into ~19,000+ training, ~3,000+ validation, ~3,000+ test patches
- Hazard prevalence: ~10-25% of pixels (class-imbalanced)
- Seeds for evaluation: [42, 123, 7]

### Hazard Label Generation

From DEM elevation data:
- **Slope** > 15 degrees --> hazardous
- **Roughness** > 0.6 x tile maximum --> hazardous
- Combined into continuous risk score in [0, 1]
- Pixels with risk > 0.7 --> binary hazardous label

### Code Files
- src/data/dem_loader.py -- DEM loading + hazard label derivation
- src/data/hirise_loader.py -- HiRISE optical tile loading
- src/data/dem_processing.py -- DEM-to-risk conversion
- src/data/tiling.py -- 512x512 tile extraction
- src/data/splits.py -- stratified train/val/test split generation
- src/data/label_generation.py -- hazard label computation
- src/data/normalize.py -- normalization utilities
- src/data/augmentations.py -- training augmentations
- scripts/download_dems.py, scripts/process_dems.py, scripts/tile_dataset.py
- scripts/mola_validation.py -- MOLA MEGDR validation

---

## 6. Stage 3: CNN Risk Estimator

### Purpose
Predict pixel-level hazard maps H_learned in [0,1] at 512x512 resolution from single-channel orbital imagery using weakly-supervised training with coarse DEM-derived labels.

### Architecture: DeepLabV3+ with MAE-Pretrained MobileNetV3-Large

```
Input: (B, 1, 512, 512) grayscale

ENCODER (MobileNetV3-Large, ~11.7M params):
  features[0]:    stride-2,  out=16,  256x256
  features[1]:    stride-2,  out=16,  256x256
  features[2]:    stride-4,  out=24,  128x128   <-- SKIP CONNECTION
  ...             (InvertedResidual blocks)
  features[-1]:   stride-32, out=960, 16x16     <-- ASPP INPUT

  First conv adapted 3ch-->1ch via: new_weight = old_weight.mean(dim=1, keepdim=True)
  Features captured via forward hooks (no backbone surgery needed)

DECODER (DeepLabV3+):
  ASPP (Atrous Spatial Pyramid Pooling):
    |- 1x1 Conv(960-->256)
    |- Atrous Conv(960-->256, rate=6)
    |- Atrous Conv(960-->256, rate=12)
    |- Atrous Conv(960-->256, rate=18)
    |- Global AvgPool --> Conv(960-->256)
    --> Concat (5x256 = 1280) --> Conv(1280-->256) --> Dropout(0.5)

  Skip connection: Conv(24-->48, 1x1) + BN + ReLU

  Fusion:
    4x Bilinear upsample ASPP --> (B, 256, 128, 128)
    Concat with skip --> (B, 304, 128, 128)
    3x3 Conv(304-->256) + BN + ReLU
    3x3 Conv(256-->256) + BN + ReLU
    4x Bilinear upsample --> (B, 256, 512, 512)

  Head: 1x1 Conv(256-->1) + Sigmoid --> (B, 1, 512, 512)
```

### Training Configuration

| Parameter | Value | Rationale |
|---|---|---|
| Optimizer | AdamW | Better generalization than Adam |
| Learning rate | Differential: encoder 1e-5, decoder 1e-3 | Preserve MAE features while training decoder |
| Schedule | 5-epoch linear warmup --> cosine annealing to 1e-6 | Gentle warmup prevents destroying MAE initialization |
| Batch size | 8 | Memory constraint on RTX 3060 Ti |
| Epochs | 60 | Larger train set needs full schedule |
| Grad clip | 1.0 | Stability |
| AMP | Enabled | Speed + memory savings |
| Early stopping | Patience 15, monitor val_pr_auc (max) | PR-AUC is correct for imbalanced data |
| Weight init priority | MAE checkpoint --> ImageNet --> Random | MAE is thesis requirement |

### Loss Function: Focal + Total Variation

```
L = L_Focal(alpha=0.75, gamma=2.0) + 0.01 * L_TV
```

**Why Focal Loss?** The prior compound loss (BCE + Dice + TV) was diagnosed: the Dice term was **inert** (near-zero gradient). Focal loss handles class imbalance principally through alpha (~3x weighting on positives at 20% prevalence) and focuses on hard examples through gamma. Reference: Lin et al., ICCV 2017.

**Focal Loss formula:**
```
p_t = p if y=1 else (1-p)
alpha_t = alpha if y=1 else (1-alpha)
L_focal = -alpha_t * (1 - p_t)^gamma * log(p_t)
```

**Total Variation** provides spatial smoothness prior:
```
L_TV = mean(|pred[:,:,1:,:] - pred[:,:,:-1,:]|) + mean(|pred[:,:,:,1:] - pred[:,:,:,:-1]|)
```

### Observed Results (sweep over 51 epochs)

- Best AUROC: **0.8141** (epoch 20)
- Best PR-AUC: **0.4110** (epoch 14)
- Best checkpoint (cnn_best.pt): AUROC 0.8016, PR-AUC 0.3707
- Hazard pixel mean prediction: ~0.47-0.53
- Safe pixel mean prediction: ~0.27-0.34

### Important Implementation Note

**Gradient checkpointing is NOT used** for the encoder backbone. checkpoint_sequential re-runs the forward pass during backward, which causes hooks to fire multiple times and overwrite each other, producing stale/mismatched decoder inputs and broken gradients.

### Code Files
- **Model**: src/models/risk_model.py -- RiskEstimator, ASPP, DeepLabV3PlusDecoder, build_risk_model()
- **Encoder adaptation**: src/models/encoder.py -- adapt_first_conv()
- **Loss**: src/training/losses.py -- RiskLossFocal, focal_loss(), total_variation_loss()
- **Training script**: scripts/train_cnn.py
- **Config**: configs/cnn.yaml

---

## 7. Stage 5: Adaptive Superpixel Graph Construction

### Purpose
Convert the CNN risk map H_learned and the original image into a topological graph suitable for GNN processing. The graph must have **adaptive resolution** -- more nodes in complex/hazardous terrain, fewer in flat terrain.

### Pipeline (6 Sequential Steps)

#### Step 1: Terrain Complexity Map

```
512x512 tile --> 16x16 grid of 32x32 blocks
complexity_b = mean(H_learned) per block  --> (16, 16) float32 in [0, 1]
```

Uses H_learned (CNN risk prediction) as the complexity driver during inference. During training, can optionally use DEM risk labels.

#### Step 2: Power-Law Node Budget (Core Scientific Contribution C3a)

```
N_b = N_min + (N_max - N_min) * H^gamma
```

| Parameter | Value | Effect |
|---|---|---|
| gamma | 1.5 | Concave curve: more nodes concentrated in high-complexity |
| N_min | 1 | Minimum nodes per block (flat terrain) |
| N_max | 4 | Maximum nodes per block (extreme hazard) |

**Expected total nodes across the 256 blocks:**
- Flat terrain: ~120-200 nodes
- Average terrain: ~300-350 nodes
- Hazardous terrain: ~450-700+ nodes

Tier labels are assigned post-hoc for evaluation stratification only (NOT for budget allocation):
- Flat: complexity < 0.25
- Complex: 0.25 <= complexity <= 0.60
- Hazard: complexity > 0.60

**Ablation alternative** (discrete mode): Original 3-tier heuristic -- Flat: 5, Complex: 15, Hazard: 30-50 nodes per block.

#### Step 3: Adaptive SLIC Segmentation

```
Pass 1 (coarse): SLIC(n_segments = max(80, floor(budget * 0.4)), compactness=10, sigma=1.0)
                 enforce_connectivity=True (in compiled C)

Pass 2 (refine): For each hazard-tier superpixel > 200 pixels:
                 Re-SLIC within bounding box (compactness * 1.5, sigma * 0.5)
                 Merge refined sub-labels into global label map

Post-process:    _ensure_connectivity() via SciPy binary_dilation (vectorized, no Python pixel loops)
                 Relabel to contiguous 0..N-1
```

**Performance note:** The original pixel-loop connectivity guarantee consumed 5-7 seconds per tile. The vectorized SciPy implementation reduced this by 40-80x.

#### Step 4: 11-Dimensional Node Features

For each superpixel node, compute:

| Index | Feature | Source | Range |
|---|---|---|---|
| 0 | Centroid x (normalized) | SLIC | [0, 1] |
| 1 | Centroid y (normalized) | SLIC | [0, 1] |
| 2 | Mean slope S | Sobel gradient magnitude (central differences), normalized | [0, 1] |
| 3 | Mean roughness R | Local std dev (7x7 uniform filter window), normalized | [0, 1] |
| 4 | Mean discontinuity D | abs(LoG) (Laplacian of Gaussian, sigma=2.0), normalized | [0, 1] |
| 5 | Mean H_learned | CNN risk prediction from Stage 3 | [0, 1] |
| 6 | Node area (normalized) | Pixel count / max pixel count | [0, 1] |
| 7 | Mean pixel intensity | Original image albedo proxy | [0, 1] |
| 8 | Std pixel intensity | Texture variance within superpixel | [0, 1] |
| 9 | Hazardous flag | 1.0 if H_learned > 0.7, else 0.0 | {0, 1} |
| 10 | Hazardous neighbour count | Count of graph neighbours with flag=1, normalized by max | [0, 1] |

**Important:** Feature 10 is computed AFTER edge construction (requires adjacency structure). Features 2-4 (S, R, D) are computed inline from the image -- they are NOT from a separate "physics engine" module. The physics engine was permanently removed because standalone optical texture proxies have no discriminative power for hazard detection (AUROC approximately 0.48).

#### Step 5: Texture-KNN Edge Construction

```
Texture vector: [S, R, D] per node (features[:, 2:5])

Spatial distance:  Euclidean between centroids / tile_diagonal
Texture distance:  Euclidean between [S, R, D] / max_pairwise_texture_distance

Combined:  0.5 * spatial + 0.5 * texture

KDTree --> K=5 nearest neighbours per node (plus RAG connectivity guarantee)
Edges: bidirectional (undirected)

Connectivity guarantee:
  BFS component check --> if >1 component:
  --> Build RAG edges (pixel boundary adjacency, 4-connectivity)
  --> Add bridge edges between disconnected components
  --> Fallback: nearest centroid bridging if RAG fails
  --> Log bridging frequency; if >20% of tiles need bridging, increase K to 7
```

#### Step 6: Edge Weights

```
w(i,j) = 0.6 * avg(H_learned_i, H_learned_j)
       + 0.25 * normalized_centroid_distance(i,j)
       + 0.15 * |S_i - S_j|
```

### Output: PyG Data Object

| Field | Shape | Type | Description |
|---|---|---|---|
| x | (N, 11) | float32 | Node features |
| edge_index | (2, E) | int64 | COO adjacency |
| edge_attr | (E, 1) | float32 | Edge weights |
| pos | (N, 2) | float32 | Centroid pixel coords (x, y) |
| y | (N,) | float32 | DEM-derived risk label per node |
| tier | (N,) | int64 | Tier assignment (0/1/2) |
| pixel_membership | (512, 512) | int16 | Pixel to node mapping |

### Code Files
- src/graph/adaptive_slic.py -- adaptive_slic_segmentation(), compute_terrain_complexity(), continuous_node_budget(), assign_tier_budget()
- src/graph/node_features.py -- extract_node_features(), compute_texture_maps() (inline S/R/D)
- src/graph/edges.py -- build_physics_knn_edges(), compute_edge_weights(), build_rag_edges()
- src/graph/graph_builder.py -- build_graph(), GraphBuilder class, validate_graph()
- scripts/precompute_graphs.py

---

## 8. Stage 6: Physics-Aware GATv2 and FFN

### Purpose
Refine node safety states through texture-constrained message passing. The GNN takes the graph from Stage 5 and produces per-node risk scores p_hat_i in [0, 1].

### Architecture

```
Input: PyG Data {x: (N, 11), edge_index: (2, E)}
Output: p_hat_i in [0, 1] per node (risk score)

LAYER 1:
  PhysicsAwareGATv2Conv(in=11, out=32, heads=4, concat=True)  --> (N, 128)
    Attention: e_ij = LeakyReLU(a^T [Wh_i || Wh_j]) + lambda * exp(-|S_i-S_j| - |R_i-R_j|)
    lambda = learnable scalar (init 0.1)
    Softmax normalization across neighbours
  --> ELU --> Dropout(0.3)
  GNNFFNBlock(dim=128, hidden=512):
    BatchNorm1d(128) --> Linear(128-->512) --> GELU --> Dropout(0.1) --> Linear(512-->128) + residual

LAYER 2:
  PhysicsAwareGATv2Conv(in=128, out=32, heads=4, concat=False) --> (N, 32)
    Output mean-pooled across heads
  --> ELU --> Dropout(0.2)
  GNNFFNBlock(dim=32, hidden=128):
    BatchNorm1d(32) --> Linear(32-->128) --> GELU --> Dropout(0.1) --> Linear(128-->32) + residual

OUTPUT HEAD:
  Linear(32-->1) --> Sigmoid --> p_hat_i in [0, 1]
```

### Physics-Aware GATv2 Attention (Contribution C3b)

The key novelty is the **physics similarity boost** added to the standard GATv2 attention logit **before softmax**:

```python
# Standard GATv2: apply LeakyReLU BEFORE the dot product (key difference from GAT)
x_cat = LeakyReLU(concat(W @ h_i, W @ h_j))   # (E, H, 2C)
alpha = dot(x_cat, att_vector)                   # (E, H)

# Physics boost:
physics_dist = |S_i - S_j| + |R_i - R_j|        # L1 norm on slope + roughness
physics_boost = lambda_param * exp(-physics_dist) # in (0, lambda], 1.0 when identical

alpha = alpha + physics_boost                     # Added BEFORE softmax

alpha = softmax(alpha, across_neighbours)         # Normalized attention coefficients
alpha = dropout(alpha, p=dropout_rate)
message = h_j * alpha                             # Attended message
```

The exp(-physics_distance) term is 1.0 when nodes are physically identical and approaches 0 as physics features diverge. Adding before softmax preserves correct normalization.

**Physics feature indices:** S at index 2, R at index 3 in the node feature vector.

### FFN Diversity Module (Anti-Oversmoothing)

Based on Han et al., NeurIPS 2022. Prevents representation collapse by applying a per-node transformation NOT constrained to be an average of neighbour values:

```
FFN(x) = Linear_2(Dropout(GELU(Linear_1(BatchNorm(x))))) + x  [residual]
```

The BatchNorm1d (not LayerNorm) is used as specified for the GNN context.

### Training Configuration

| Parameter | Value |
|---|---|
| Loss | SmoothL1 (Huber) -- robust to outliers |
| Target | DEM-derived risk (NOT H_learned) |
| Optimizer | Adam, lr=1e-3, weight_decay=5e-4 |
| Epochs | 100 |
| Batch size | 4 precomputed graphs per batch |
| Grad clip | 1.0 |
| Early stopping | Patience 150, monitor val_AUC (max) |
| Checkpoint | Every 5 epochs |

### Code Files
- src/models/gatv2_physics.py -- PhysicsAwareGATv2Conv (MessagePassing subclass)
- src/models/gnn_model.py -- PhysicsAwareGNN, GNNFFNBlock
- scripts/train_gnn.py
- configs/gnn.yaml

---

## 9. Stage 7: MC Dropout Uncertainty Estimation

### Purpose
Quantify epistemic uncertainty expressing where the model lacks confidence. High uncertainty triggers conservative routing in the path planner.

### Method (Gal and Ghahramani, ICML 2016)

```
MC Dropout Mode (Context Manager):
  1. Set entire model to eval mode (for BatchNorm running statistics)
  2. Re-enable ONLY Dropout layers to training mode (for stochastic masks)
  3. This ensures uncertainty comes from dropout stochasticity, NOT batch statistics

For pass k = 1..N (default N=5):
  p_hat^(k) = GNN(x, edge_index)  [different dropout masks each pass]

  If calibrator exists (Temperature Scaling):
    logit = log(p_hat / (1-p_hat))       [invert sigmoid]
    p_hat^(k) = sigmoid(logit / T)       [apply temperature]

Auto-fallback: if elapsed > 100ms after pass >= 3, stop early

risk_mean = mean(p_hat^(1..K))           [final risk prediction]
risk_var  = var(p_hat^(1..K))            [epistemic uncertainty]

Pixel projection: U(x,y) = risk_var[pixel_membership[x,y]]
```

### Temperature Scaling (Calibration)

```
T = learnable scalar (init 1.5)
p_calibrated = sigmoid(logit / T)
Fit via LBFGS on validation BCE loss (max_iter=50)
```

Calibration metrics: ECE (Expected Calibration Error), MCE (Maximum Calibration Error), Brier Score, Reliability Diagrams.

### Code Files
- src/uncertainty/mc_dropout.py -- MCDropoutEstimator, mc_dropout_mode() context manager
- src/uncertainty/calibration.py -- TemperatureScaling, expected_calibration_error(), brier_score(), plot_reliability_diagram()

---

## 10. Stage 8: Physics-Aware Path Planning

### Purpose
Produce traversable trajectories on the GNN graph with uncertainty-penalized costs. Uses soft cost scaling only -- **no hard node deactivation**.

### A* Path Planner

#### Edge Cost Function
```
risk_ij = 0.5 * (p_hat_i + p_hat_j)
dist_ij = euclidean(pos_i, pos_j) / tile_diagonal
slope_diff = |S_i - S_j|

C(i,j) = exp(3 * risk_ij) * [0.6 * risk_ij + 0.25 * dist_ij + 0.15 * slope_diff]
```

The exponential scaling exp(3 * risk) makes hazardous edges dramatically more expensive, providing a strong avoidance signal.

#### Uncertainty Penalty
```
If U_i > 0.3:
  C(i,j) *= (1 + 2.0 * U_i)
```
This multiplicatively inflates costs through uncertain regions, routing conservatively when the model lacks confidence.

#### Weighted A* Heuristic (Bounded Suboptimal)
```
h(n) = w * euclidean(n, goal) * (1 + 0.4 * p_hat_n + 0.1 * S_n)

w = 1.5 (heuristic weight -- trades optimality for speed)
```

The physics-aware heuristic incorporates node risk and slope to guide search toward safer, flatter corridors.

#### Start/Goal Selection
- **"corners" strategy**: top-left to bottom-right (nearest nodes)
- **"random" strategy**: random pair of distinct nodes

### Output: Trajectory

```python
@dataclass
class Waypoint:
    node_id: int
    x: float            # pixel x coordinate
    y: float            # pixel y coordinate
    risk: float         # GNN risk prediction
    uncertainty: float  # MC dropout variance
    tier: int           # 0=flat, 1=complex, 2=hazard
    dominant_signal: str # "physics" or "cnn"
    alpha: float        # fusion weight (legacy)

@dataclass
class Trajectory:
    waypoints: list[Waypoint]
    total_cost: float
    path_length: float
    straight_line_dist: float
    path_length_ratio: float      # PLR = path_length / straight_line_dist
    hazard_crossing_rate: float   # HCR = fraction of waypoints with risk > 0.7
    success: bool
```

### D* Lite (Also Implemented)

D* Lite is implemented as an alternative/comparison planner for dynamic replanning scenarios. Located in src/planning/dstar.py.

### Code Files
- src/planning/astar.py -- PhysicsAwareAStar, build_networkx_graph(), Waypoint, Trajectory, select_start_goal()
- src/planning/dstar.py -- D* Lite planner
- src/planning/heuristics.py -- physics_aware_heuristic(), euclidean_heuristic()

---

## 11. Loss Functions and Training Procedures

### Stage 0 (MAE): Reconstruction Loss
```
L = MSE(predicted_patches, target_patches)   [masked patches only]
With per-patch normalization: target = (target - mean) / sqrt(var + 1e-6)
```

### Stage 3 (CNN): Focal + TV Loss
```
L = L_Focal(alpha=0.75, gamma=2.0) + 0.01 * L_TV

L_Focal = -alpha_t * (1 - p_t)^gamma * log(p_t)
L_TV = mean(|dpred/dh|) + mean(|dpred/dw|)

Target binarization: hazard label = (risk_target > 0.7)
Validity mask applied to exclude NoData pixels
```

**Legacy alternative** (kept for ablation): RiskLoss = L_BCE_weighted(hazard_weight=5) + 0.5 * L_Dice + 0.1 * L_TV

### Stage 6 (GNN): SmoothL1 (Huber) Loss
```
L = SmoothL1(p_hat_i, y_i)    [regression against DEM risk labels]
```

The GNN targets DEM-derived risk, NOT H_learned. This ensures the GNN learns to refine predictions toward ground truth rather than just parroting the CNN.

---

## 12. Evaluation Framework and Metrics

### Path Planning Metrics

| Metric | Formula | Target | Description |
|---|---|---|---|
| **HCR** (Hazard Crossing Rate) | fraction of waypoints with risk > 0.7 | < 5% | Primary safety metric |
| **PLR** (Path Length Ratio) | path_length / straight_line_dist | < 1.35 | Efficiency metric (1.0 = straight line) |
| **Path Found Rate** | fraction of tiles with successful path | > 95% | Robustness |
| **Tier-Stratified HCR** | HCR broken down by flat/complex/hazard zones | -- | Per-terrain safety |

### Segmentation Metrics (CNN Stage 3)

| Metric | Target | Description |
|---|---|---|
| **Hazard Recall** | >= 0.90 | Fraction of true hazards correctly detected (safety-critical) |
| **Hazard Precision** | Maximize | Fraction of predicted hazards that are truly hazardous |
| **Hazard F1** | Maximize | Harmonic mean of recall and precision |
| **Safe Recall** | Maximize | Fraction of safe terrain correctly classified |
| **mIoU** | Maximize | Mean Intersection over Union (hazard + safe classes) |
| **PR-AUC** | Maximize | Precision-Recall AUC (correct metric for imbalanced data) |
| **AUROC** | Maximize | Area Under ROC Curve |

### GNN Metrics (Stage 6)

| Metric | Target | Description |
|---|---|---|
| **AUC-ROC** | Maximize | Binary classification quality |
| **MAE** | < 0.15 | Mean Absolute Error (regression quality) |
| **GNN Delta** | Positive | HCR_no-GNN minus HCR_proposed (improvement from GNN) |

### Uncertainty Metrics (Stage 7)

| Metric | Target | Description |
|---|---|---|
| **ECE** | < 0.05 | Expected Calibration Error (10-bin) |
| **MCE** | Minimize | Maximum Calibration Error |
| **Brier Score** | Minimize | Mean squared error of probabilities |
| **Reliability Diagram** | Diagonal alignment | Predicted confidence vs. true hazard fraction |

### Over-Smoothing Metrics (Stage 6 Diagnostics)

| Metric | Description |
|---|---|
| **Dirichlet Energy** | Measures smoothness of node representations across edges. Should NOT approach zero. |
| **Pairwise Cosine Similarity** | Mean cosine similarity between connected nodes. Should NOT approach 1.0. |
| **Feature Variance Retention** | Per-layer feature variance. Should remain non-trivial through depth. |

### Failure Analysis (Automated Edge Case Detection)

| Failure Mode | Detection Method |
|---|---|
| **Crater-Shadow Confusion** | High CNN risk in shadow regions with low DEM risk |
| **Alpha Collapse** | All fusion weights converge to 0 or 1 (legacy) |
| **Graph Disconnection** | BFS component count > 1 after edge construction |
| **Uncertainty Saturation** | risk_var > 0.25 for >50% of nodes |
| **Dune Misclassification** | Repetitive low-contrast texture patterns missed |

### Statistical Validation Protocol

- **Seeds:** 3 independent runs per experiment (42, 123, 7)
- **Reporting:** Mean +/- std across seeds
- **Significance:** Paired t-test + Wilcoxon signed-rank test (non-parametric)
- **Confidence:** 95% Bootstrap CIs (10,000 resamples)

### Code Files
- src/evaluation/metrics.py -- All evaluation metrics
- src/evaluation/oversmoothing.py -- Dirichlet Energy, Pairwise Cosine Similarity
- src/evaluation/failure_analysis.py -- Automated failure mode detection
- src/evaluation/statistics.py -- Paired t-test, Wilcoxon, Bootstrap CIs
- src/evaluation/evaluate_dem.py, evaluate_hirise.py -- Per-dataset evaluation
- src/evaluation/demo_ctx.py -- CTX demo evaluation
- scripts/evaluate_all.py -- Full evaluation suite runner
- scripts/run_ablations.py -- Ablation study orchestrator

---

## 13. Experiment-Contribution Alignment

Each experiment explicitly validates a specific contribution:

| Experiment | Validates | Key Metrics | Protocol |
|---|---|---|---|
| **E1: MAE Pretraining Ablation** | C1 | Hazard Recall, mIoU, convergence speed | MAE vs. ImageNet vs. Random init. 3 seeds x 3 conditions. |
| **E2: CNN Risk Quality** | C2 | Hazard Recall >= 0.90, Precision, F1, mIoU | Tier-stratified breakdown (flat/complex/hazard) |
| **E3: Continuous vs. Discrete Allocation** | C3a | Node count distribution, HCR, compute time | Power-law (gamma=1.5) vs. 3-tier (5/15/30-50 nodes) |
| **E4: Physics Attention Ablation** | C3b | GNN AUC-ROC, MAE, over-smoothing | PhysicsGATv2 vs. standard GATv2 vs. GCN. Wilcoxon p<0.05. |
| **E5: FFN Anti-Oversmoothing** | C3b | Dirichlet Energy, Cosine Similarity, Variance | GATv2+FFN vs. GATv2 only. Layer-wise variance analysis. |
| **E6: Uncertainty Calibration** | C4 | ECE (<0.05), Brier Score, Reliability Diagram | With/without Temperature Scaling |
| **E7: MC Dropout Robustness** | C4 | Variance stability, auto-fallback frequency | n_passes in {3, 5, 10, 20}. Latency vs. stability tradeoff. |
| **E8: End-to-End Path Planning** | C1-C4 | HCR (<5%), PLR (<1.35), Path Found Rate | Full pipeline: image --> CNN --> graph --> GNN --> MC --> A*. 3 seeds. |
| **E9: Ablation Matrix** | All | delta_HCR per ablation | Remove each contribution individually. Paired t-tests, 95% Bootstrap CIs. |
| **E10: Failure Mode Analysis** | All | Failure counts by category | Automated detection across all test tiles. |

---

## 14. Key Design Decisions and Rationale

### Decision 1: Removal of Stages 2 (Physics Engine) and 4 (Fusion)

**What was removed:** A standalone physics feature engine (src/physics/) computing S, R, D from images and combining them into H_physics, plus an adaptive fusion module (src/models/fusion.py) producing H_final = alpha * H_learned + (1-alpha) * H_physics.

**Why removed (backed by rigorous empirical evidence):**

1. **Standalone physics AUROC was 0.4819** -- effectively random (below chance). The monocular photometric limit means 2D image gradients cannot serve as proxy for physical slope: pixels record surface albedo and solar incidence angle, not height.
2. **Hazard-vs-safe pixel separation was +0.0010** -- mathematically bounds AUROC to the chance line.
3. **The "98.7% recall" in the redesigned version was an artifact**: inverting slope/roughness signs caused >65% of all pixels to be labeled hazardous; precision collapsed to 16.65% and mIoU degraded by 21.6%.
4. **Fusion gating network assigned 96-98% weight to CNN** -- the physics branch was ignored by the learned fusion.

**Impact on architecture:**
- Node features reduced from 14 to 11 dimensions (removed H_physics, H_final, alpha)
- S, R, D still computed inline from images purely for GNN attention (NOT for standalone hazard prediction)
- Eliminated kornia dependency
- Simplified pipeline from 9 stages to 7

### Decision 2: Continuous Power-Law vs. Discrete Tier Budget

**Chosen:** Continuous power-law N_b = N_min + (N_max - N_min) * H^gamma with gamma=1.5.

**Why:** Provides smooth, physically-motivated density variation. Discrete tiers create artificial boundaries between flat/complex/hazard zones where node density changes abruptly.

### Decision 3: Node Budget Calibration (n_min=1, n_max=4)

**Problem:** Original budget (n_min=8, n_max=64) produced 2,048-5,600 nodes per tile, defeating the thesis goal of state space compression.

**Fix:** Recalibrated to n_min=1, n_max=4, producing 120-650 nodes -- within blueprint specification.

### Decision 4: Focal Loss over BCE + Dice + TV

**Diagnosis:** The Dice term in the legacy loss was inert (gradient near zero). Focal loss handles class imbalance principally through alpha and emphasizes hard examples through gamma -- more principled than ad-hoc BCE weighting.

### Decision 5: SmoothL1 for GNN, Focal for CNN

- **CNN --> Focal**: Binary classification of hazard vs. safe pixels (imbalanced)
- **GNN --> SmoothL1**: Regression of continuous risk scores (robust to outliers in DEM labels)

### Decision 6: GNN Targets DEM Risk, NOT H_learned

If the GNN trained against H_learned (its own upstream output), it would just learn an identity mapping. Training against DEM-derived ground truth ensures the GNN learns to *refine* predictions beyond what the CNN alone produces.

### Decision 7: 2-Layer GNN with FFN

More layers lead to more over-smoothing risk. 2 layers with FFN diversity blocks (Han et al., NeurIPS 2022) provide sufficient expressive power while maintaining per-node feature diversity.

---

## 15. Codebase Structure and File Map

```
PA-GNN/
|-- configs/
|   |-- base.yaml          # Global: paths, device, seeds, image size, hazard thresholds
|   |-- cnn.yaml           # Stage 3: CNN training configuration
|   |-- gnn.yaml           # Stage 5+6: Graph construction + GNN training
|   |-- mae.yaml           # Stage 0: MAE pretraining configuration
|   |-- datasets/          # Per-dataset configuration
|
|-- data/
|   |-- raw/               # Raw Mars terrain data (HiRISE, DEM, CTX, MOLA)
|   |-- processed/
|   |   |-- tiles/         # 512x512 image + risk .npy tiles
|   |   |-- graphs/        # Precomputed PyG graph .pt files
|   |   |-- ctx_pretrain/  # Processed CTX tiles for MAE
|   |-- splits/            # Train/val/test split definitions
|
|-- src/
|   |-- __init__.py
|   |-- pipeline.py        # Full inference pipeline (PAGNNPipeline, PipelineConfig, PipelineResult)
|   |-- visualization.py   # Result visualization utilities
|   |-- utils.py           # Common utilities
|   |
|   |-- data/              # Data loading, processing, augmentation
|   |   |-- augmentations.py    # Training augmentations
|   |   |-- ctx_loader.py       # CTX tile loader (for MAE)
|   |   |-- dem_loader.py       # DEM loading + hazard derivation
|   |   |-- dem_processing.py   # DEM-to-risk conversion
|   |   |-- graph_dataset.py    # PyG dataset wrapper for precomputed graphs
|   |   |-- hirise_loader.py    # HiRISE optical loader
|   |   |-- label_generation.py # Hazard label computation
|   |   |-- label_remap.py      # Label remapping utilities
|   |   |-- normalize.py        # Normalization utilities
|   |   |-- splits.py           # Stratified train/val/test splits
|   |   |-- tiling.py           # 512x512 tile extraction
|   |
|   |-- models/            # Neural network architectures
|   |   |-- mae.py              # MaskedAutoencoder (Stage 0)
|   |   |-- encoder.py          # MAEEncoder (MobileNetV3 + patch embed)
|   |   |-- decoder.py          # MAEDecoder (4-layer MLP) + mae_loss + patchify
|   |   |-- risk_model.py       # RiskEstimator (DeepLabV3+ -- Stage 3)
|   |   |-- gatv2_physics.py    # PhysicsAwareGATv2Conv (Stage 6)
|   |   |-- gnn_model.py        # PhysicsAwareGNN + GNNFFNBlock (Stage 6)
|   |   |-- ffn_module.py       # Shared FFN utilities
|   |
|   |-- graph/             # Graph construction (Stage 5)
|   |   |-- adaptive_slic.py    # Terrain-adaptive SLIC segmentation
|   |   |-- node_features.py    # 11-dim feature extraction + inline S/R/D
|   |   |-- edges.py            # Texture-KNN edges + connectivity guarantee
|   |   |-- edge_scorer.py      # Learned edge affinity MLP (optional)
|   |   |-- graph_builder.py    # Full graph orchestrator + validation
|   |
|   |-- planning/          # Path planning (Stage 8)
|   |   |-- astar.py            # Physics-aware A* with uncertainty penalty
|   |   |-- dstar.py            # D* Lite planner
|   |   |-- heuristics.py       # Physics-aware + Euclidean heuristics
|   |
|   |-- training/          # Training infrastructure
|   |   |-- losses.py           # Focal, BCE, Dice, TV losses + metrics
|   |   |-- trainer.py          # Generic training loop
|   |
|   |-- uncertainty/       # Uncertainty estimation (Stage 7)
|   |   |-- mc_dropout.py       # MCDropoutEstimator + mc_dropout_mode()
|   |   |-- calibration.py      # TemperatureScaling + ECE/MCE/Brier
|   |
|   |-- evaluation/        # IEEE RA-L evaluation suite
|   |   |-- metrics.py          # All evaluation metrics (HCR, PLR, recall, etc.)
|   |   |-- oversmoothing.py    # Dirichlet Energy, Cosine Similarity
|   |   |-- failure_analysis.py # Automated failure mode detection
|   |   |-- statistics.py       # Paired t-test, Wilcoxon, Bootstrap CIs
|   |   |-- evaluate_dem.py     # DEM-based evaluation
|   |   |-- evaluate_hirise.py  # HiRISE-based evaluation
|   |   |-- demo_ctx.py         # CTX demo evaluation
|   |
|   |-- utils/             # Utilities
|       |-- __init__.py
|       |-- profiler.py         # CUDATimer for latency measurement
|
|-- scripts/               # Executable runners
|   |-- train_mae.py            # Stage 0 training
|   |-- train_cnn.py            # Stage 3 training
|   |-- precompute_graphs.py    # Stage 5 batch graph construction
|   |-- train_gnn.py            # Stage 6 training
|   |-- run_inference.py        # Full pipeline inference + profiling
|   |-- evaluate_all.py         # Complete evaluation suite
|   |-- run_ablations.py        # Ablation study orchestrator
|   |-- sweep.py / sweep_gnn.py # Hyperparameter sweeps
|   |-- download_dems.py        # Data download
|   |-- process_dems.py         # DEM processing
|   |-- tile_dataset.py         # Tile generation
|   |-- validate_dataset.py     # Dataset validation
|   |-- mola_validation.py      # MOLA baseline validation
|   |-- visualize_graphs.py     # Graph visualization
|   |-- gnn_visualize.py        # GNN-specific visualization
|
|-- checkpoints/           # Model checkpoints (cnn_best.pt, gnn_best.pt, mae_best.pt, etc.)
|-- results/               # Evaluation outputs (figures, tables, logs, diagnostics)
|
|-- README.md              # Project overview
|-- docs/archive/PA_GNN_Supervisor_Report.md  # Detailed supervisor report (XYZ format)
|-- docs/archive/STAGE2_EVALUATION_REPORT.md  # Physics engine removal justification
|-- docs/archive/CHANGES.md             # Changelog and optimization notes
|-- docs/archive/implementation_plan.md # Future PA-BMSSP planner implementation plan
```

---

## 16. Configuration System

All hyperparameters are centralized in YAML files under configs/:

### base.yaml: Global Configuration
- Project root, name
- Seeds: 42 (primary), [42, 123, 7] (evaluation)
- Device: auto (CUDA if available)
- Image size: 512
- Data paths (raw, processed, splits)
- Checkpoint paths
- Results directories
- Hazard threshold: 0.7, slope limit: 15 degrees, roughness fraction: 0.6

### mae.yaml: Stage 0
- Patch size: 16, mask ratio: 0.75
- AdamW lr=1.5e-4, weight_decay=0.05, cosine schedule
- Batch size: 64, 200 epochs
- CTX data directory

### cnn.yaml: Stage 3
- MAE checkpoint path
- AdamW lr=1e-4 (differential: encoder 1e-5, decoder 1e-3)
- Cosine schedule with 5-epoch warmup
- Batch size: 8, 60 epochs
- Focal loss: alpha=0.75, gamma=2.0, tv_coeff=0.01
- Early stopping: patience 15, monitor val_pr_auc

### gnn.yaml: Stages 5+6
- **Graph**: allocation_mode=continuous, gamma=1.5, n_min=1, n_max=4, K=5
- **Model**: Layer1(11-->32x4=128), Layer2(128-->32, mean), FFN expansion=4
- **Physics**: lambda_init=0.1, features=[2, 3] (S, R)
- **Training**: SmoothL1, Adam lr=1e-3, 100 epochs, batch=4
- **Uncertainty**: mc_passes=5, threshold=0.3
- **Planning**: risk_weight=0.6, dist_weight=0.25, slope_weight=0.15, exp_scale=3.0

---

## 17. Technology Stack and References

### Technology Stack

| Layer | Technology | Role |
|---|---|---|
| Self-Supervised Pretraining | MAE (He et al., CVPR 2022) | Domain adaptation: ImageNet to Mars |
| CNN Backbone | MobileNetV3-Large (Howard et al., ICCV 2019) | Lightweight encoder (~11.7M params) |
| Segmentation Decoder | DeepLabV3+ (Chen et al., ECCV 2018) | Multi-scale hazard segmentation via ASPP |
| Superpixel Segmentation | scikit-image SLIC | Terrain-adaptive node allocation |
| Texture Features | Sobel, Local Std, LoG (inline computation) | Slope (S), Roughness (R), Discontinuity (D) |
| Graph Library | PyTorch Geometric 2.7 | GNN data structures + message passing |
| GNN Architecture | GATv2 (Brody et al., ICLR 2022) | Dynamic attention with physics injection |
| Anti-Oversmoothing | GNNFFNBlock (Han et al., NeurIPS 2022) | Per-node diversity via residual FFN |
| Uncertainty | MC Dropout (Gal and Ghahramani, ICML 2016) | Epistemic uncertainty from dropout stochasticity |
| Calibration | Temperature Scaling (Guo et al., ICML 2017) | Post-hoc probability calibration |
| Path Planning | A* / D* Lite | Uncertainty-penalized traversable paths |
| Spatial Indexing | SciPy cKDTree | Efficient KNN edge construction |
| Connectivity | RAG (Region Adjacency Graph) | Graph connectivity guarantee |
| Statistical Tests | SciPy stats, Bootstrap | Paired t-test, Wilcoxon, 95% CIs |
| Loss Function | Focal Loss (Lin et al., ICCV 2017) | Class-imbalanced hazard detection |

### Key Academic References

| Reference | Relevance |
|---|---|
| He et al., "Masked Autoencoders Are Scalable Vision Learners," CVPR 2022 | MAE pretraining (Stage 0) |
| Brody et al., "How Attentive are Graph Attention Networks?" ICLR 2022 | GATv2 dynamic attention (Stage 6) |
| Chen et al., "Encoder-Decoder with Atrous Separable Convolution," ECCV 2018 | DeepLabV3+ decoder (Stage 3) |
| Han et al., "MLPInit: Embarrassingly Simple GNN Training Acceleration," NeurIPS 2022 | FFN diversity block (Stage 6) |
| Gal and Ghahramani, "Dropout as a Bayesian Approximation," ICML 2016 | MC Dropout uncertainty (Stage 7) |
| Guo et al., "On Calibration of Modern Neural Networks," ICML 2017 | Temperature Scaling (Stage 7) |
| Howard et al., "Searching for MobileNetV3," ICCV 2019 | Backbone architecture |
| Lin et al., "Focal Loss for Dense Object Detection," ICCV 2017 | Focal loss (Stage 3) |

---

> **This document captures the complete thesis: problem, motivation, architecture, implementation details, mathematical formulations, training procedures, evaluation protocols, design rationale, code structure, and references. It is drawn directly from the implemented codebase and empirical results.**
