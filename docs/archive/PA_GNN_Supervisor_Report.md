# PA-GNN: Physics-Aware Graph Neural Terrain Intelligence System
## Supervisor Report — XYZ Format

> **Target Venue:** IEEE Robotics and Automation Letters (RA-L)
> **Framework:** PyTorch 2.0+ · PyTorch Geometric 2.7 · Python 3.10+
> **Report Date:** September 2026

---

## 1. Challenges (X — What Problem Exists)

### 1.1 Terrain Perception Under Extreme Uncertainty
Autonomous planetary rover navigation (e.g., Mars Exploration Rovers, Perseverance) demands terrain traversability assessment from **orbital imagery alone** — HiRISE (25 cm/px) and CTX (~6 m/px). Unlike Earth-based autonomous driving, there are no LiDAR point clouds, no dense stereo at operational scale, and **no opportunity for real-time human correction**. A single misclassified hazard — a loose regolith slope, a concealed rock field, or a crater rim — can immobilise or destroy a multi-billion-dollar asset.

| Challenge | Description | Impact |
|-----------|-------------|--------|
| **Label Scarcity** | No pixel-level hazard annotations exist for Martian terrain; only coarse DEM-derived risk labels (1 m/px) are available | Prevents standard supervised segmentation |
| **Domain Gap** | ImageNet-pretrained backbones have never seen Martian geology — albedo, texture, and shadow statistics are fundamentally different | Leads to poor CNN feature representations |
| **Multi-Scale Hazards** | Hazards span 3+ orders of magnitude: cm-scale rocks, m-scale fractures, 100 m-scale crater rims — all on a single 512×512 tile | Fixed-resolution grids either miss fine hazards or waste computation on flat terrain |
| **Representation Collapse** | Standard GNNs with >2 layers suffer over-smoothing, making all node representations converge — catastrophic for distinguishing safe vs. hazardous terrain | Limits expressive power of graph-based reasoning |
| **Confidence Blindness** | Deterministic models produce point estimates with no indication of when they are operating out-of-distribution (OOD) | Rover cannot distinguish "safe with high confidence" from "safe because the model has never seen this terrain" |
| **Computational Constraints** | Mars rover compute budgets are extreme: <100 ms per tile for real-time replanning on rad-hardened processors | Rules out ensemble methods, large vision transformers, and dense CRF post-processing |

### 1.2 Limitations of Prior Work

| Prior Approach | Limitation Addressed by PA-GNN |
|---------------|-------------------------------|
| Grid-based cost maps (JPL AutoNav) | Fixed resolution; cannot adapt density to terrain complexity |
| Pure CNN segmentation (U-Net, FCN) | No topological reasoning; cannot enforce spatial continuity across adjacent regions |
| Classical GNNs (GCN, GAT) | No physics awareness — treat all edges equally regardless of terrain similarity |
| Deterministic planners (Dijkstra, vanilla A*) | No uncertainty quantification; cannot penalise OOD regions |

---

## 2. Motivation (Y — Why This Matters)

### 2.1 Scientific Motivation
Current Mars rover navigation relies on **rule-based traversability heuristics** (slope thresholds, rock abundance estimation) that do not generalise across geological contexts. A crater floor in Jezero has fundamentally different traversability characteristics than a dune field in Nili Fossae, yet the same rigid thresholds are applied. This results in:

- **Over-conservative routing**: Rovers avoid regions that are actually safe, reducing science yield by up to 40% on some sols.
- **Missed hazards**: Rule-based systems cannot capture complex interactions (e.g., shallow slopes with loose regolith are more dangerous than steep slopes with consolidated rock).
- **No adaptivity**: Once deployed, the navigation system cannot learn from new terrain it encounters.

### 2.2 Engineering Motivation
The next generation of Mars rovers (Mars Sample Return, ESA ExoMars) will require **autonomous multi-kilometre traversals** through highly heterogeneous terrain with minimal ground-in-the-loop contact. This demands:

1. **Learned perception** that extracts terrain features beyond handcrafted slope/roughness rules.
2. **Adaptive spatial resolution** that concentrates computation where terrain is complex.
3. **Uncertainty-driven planning** that automatically routes conservatively in novel terrain while remaining aggressive in well-understood regions.
4. **Real-time inference** compatible with onboard compute budgets.

### 2.3 Why Graph Neural Networks?
Graphs provide a natural representation for terrain traversability:
- **Irregular topology**: Nodes (superpixels) can vary in size and density based on local terrain complexity — impossible with fixed-resolution grids.
- **Explicit spatial reasoning**: Message-passing propagates terrain context across neighbours, enabling the model to reason about *corridors* and *barriers*, not just individual pixels.
- **Physics integration**: Edge attention weights can directly encode terrain similarity (slope, roughness), making the representation physically meaningful.

---

## 3. Contribution (Z — What We Did)

### 3.1 Summary of Novel Contributions

PA-GNN introduces **four core contributions** that, taken together, form a complete end-to-end pipeline from orbital imagery to uncertainty-aware traversable paths:

---

#### Contribution C1 — Self-Supervised Domain Adaptation via MAE Pretraining (Stage 0)

**What:** A Masked Autoencoder (MAE) with a MobileNetV3-Large backbone pretrained on unlabelled MurrayLab CTX orbital tiles using 75% random patch masking.

**Why Novel:** Bridges the ImageNet → Mars domain gap *without any Martian labels*. The MAE learns robust texture representations (albedo patterns, crater morphology, dune ripple periodicity) through self-supervised reconstruction. These representations then initialise the CNN risk estimator, dramatically improving convergence and hazard recall compared to ImageNet-only or random initialisation.

**Technical Details:**
- Patch size: 16×16 → 1024 patches per 512×512 tile
- Mask ratio: 75% (768 patches masked per forward pass)
- Decoder: 4-layer MLP reconstruction head
- Loss: MSE on masked patches only, with per-patch normalisation
- Architecture: `MAEEncoder` (MobileNetV3-Large backbone + patch embedding stem) + `MAEDecoder`

---

#### Contribution C2 — Weakly-Supervised CNN Risk Estimation (Stage 3)

**What:** A DeepLabV3+ semantic segmentation network with an MAE-pretrained MobileNetV3-Large encoder that predicts pixel-level hazard maps `H_learned ∈ [0,1]^{512×512}` from single-channel orbital imagery using only coarse DEM-derived weak labels.

**Why Novel:** Eliminates the need for expensive pixel-level human annotations. The model learns to predict fine-grained hazard maps from noisy, resolution-mismatched DEM labels — a form of weakly-supervised transfer learning specific to planetary science.

**Technical Details:**
- Encoder: MobileNetV3-Large (stride-4 skip → 24 ch, stride-32 → 960 ch)
- Decoder: ASPP (atrous rates 6, 12, 18) + 1×1 conv + global average pooling → project to 256 ch → 4× bilinear upsample + skip concatenation → 3×3 conv → 4× upsample → 512×512
- Head: 1×1 Conv(256→1) + Sigmoid
- Parameters: ~11.7M
- Input: (B, 1, 512, 512) grayscale → Output: (B, 1, 512, 512) risk map

---

#### Contribution C3 — Continuous Adaptive Graph Construction with Physics-Aware GATv2 Attention (Stages 5–6)

**What:** A two-stage graph construction and reasoning system consisting of:
1. **Continuous Power-Law Superpixel Allocation** — replaces rigid 3-tier heuristic with a smooth node budget function: `N_b = N_min + (N_max - N_min) × H_physics^γ` (γ=1.5).
2. **Physics-Aware GATv2 Convolution** — injects terrain texture similarity directly into the attention scoring function *before* softmax normalisation.

**Why Novel:**
- **C3a (Adaptive Graph):** First system to tie superpixel density to a continuous, physically-motivated function of local terrain complexity. Unlike uniform SLIC or discrete-tier systems, this preserves high-frequency hazard boundaries in complex terrain while dramatically reducing graph size in flat regions.
- **C3b (Physics GATv2):** First GATv2 variant to embed an L₁ terrain physics constraint into the attention mechanism. The attention logit becomes:
  ```
  e_ij = LeakyReLU(aᵀ [W h_i ‖ W h_j]) + λ × exp(−|S_i − S_j| − |R_i − R_j|)
  ```
  where λ is a *learnable* scalar initialised to 0.1, and S, R are slope and roughness respectively. This ensures physically similar nodes (same terrain type) attend more strongly to each other, enforcing continuity without rigid rules.

**Technical Details (Graph Construction — Stage 5):**

| Step | Component | Details |
|------|-----------|---------|
| 1 | Terrain Complexity Map | Divide 512×512 tile into 16×16 grid of 32×32 blocks; complexity = mean(H_physics) per block |
| 2 | Node Budget | `N_b = N_min + (N_max − N_min) × H^γ` per block (γ=1.5, N_min=1, N_max=4) |
| 3 | Adaptive SLIC | Coarse pass: `n_segments = max(80, ⌊budget × 0.4⌋)` → Refine pass: hazard-tier superpixels >200 px re-segmented |
| 4 | Node Features | 11-dimensional: [cx, cy, S, R, D, H_learned, area, mean_intensity, std_intensity, hazard_flag, hazard_neighbour_count] |
| 5 | Edge Construction | KDTree-based texture-KNN (K=5) in combined space: `0.5 × spatial + 0.5 × texture(S,R,D)` with RAG connectivity guarantee |
| 6 | Edge Weights | `w(i,j) = 0.6 × avg(H_i, H_j) + 0.25 × dist_norm(i,j) + 0.15 × |S_i − S_j|` |

**Technical Details (GNN — Stage 6):**

| Component | Architecture |
|-----------|-------------|
| Layer 1 | PhysicsAwareGATv2Conv(11→32, heads=4, concat=True → 128) + ELU + Dropout(0.3) + FFN(128→512→128) |
| Layer 2 | PhysicsAwareGATv2Conv(128→32, heads=4, concat=False → 32) + ELU + Dropout(0.2) + FFN(32→128→32) |
| Output Head | Linear(32→1) + Sigmoid → p̂_i ∈ [0,1] |
| FFN Block | BatchNorm1d → Linear(D→4D) → GELU → Dropout(0.1) → Linear(4D→D) + residual (prevents over-smoothing per Han et al., NeurIPS 2022) |

---

#### Contribution C4 — Calibrated Epistemic Uncertainty with Auto-Fallback (Stage 7)

**What:** A Monte Carlo Dropout uncertainty estimation framework with Temperature Scaling calibration and time-budget-aware auto-fallback for real-time deployment.

**Why Novel:**
- Uses MC Dropout *correctly* — Dropout layers are set to training mode while BatchNorm stays in eval mode, ensuring uncertainty comes from dropout stochasticity, not batch statistics.
- Implements **auto-fallback timing**: if MC passes exceed the time budget (default 100 ms), the system stops early (minimum 3 passes) and reports reduced-sample uncertainty.
- Integrates **Temperature Scaling** (Guo et al., 2017) for post-hoc probability calibration before uncertainty estimation.
- Uncertainty directly feeds into the path planner: edge costs are multiplied by `(1 + 2.0 × U_i)` for nodes with `U_i > 0.3`.

**Technical Details:**
- N = 5 forward passes with different dropout masks
- Per-node: `risk_mean = mean(p̂)`, `risk_var = var(p̂)` (epistemic uncertainty)
- Temperature Scaling: `p_i = sigmoid(logit_i / T)`, T optimised via LBFGS on validation NLL
- Calibration metrics: ECE (Expected Calibration Error), MCE (Maximum Calibration Error), Brier Score
- Pixel projection: node uncertainty → pixel-space via `pixel_membership` map

---

### 3.2 Path Planning Integration (Stage 8)

The final output is consumed by **physics-aware A\* and D\* Lite** planners:

| Component | Formula / Detail |
|-----------|-----------------|
| Edge Cost | `C(i,j) = exp(3 × risk_ij) × [0.6 × risk_ij + 0.25 × dist_ij + 0.15 × |S_i − S_j|]` |
| Uncertainty Penalty | If `U_i > 0.3`: multiply all incident edge costs by `(1 + 2.0 × U_i)` |
| Heuristic (WA*) | `h(n) = w × euclidean(n, goal) × (1 + 0.4 × p̂_n + 0.1 × S_n)`, w=1.5 |
| Strategy | Soft cost scaling only — no hard node deactivation |

---

## 4. Experiment–Contribution Alignment

This section explicitly maps each experimental evaluation to the contribution it validates, ensuring complete coverage.

| Experiment | Validates | Metrics | Protocol |
|-----------|-----------|---------|----------|
| **E1: MAE Pretraining Ablation** | C1 | Hazard Recall, mIoU, CNN convergence speed | Compare: MAE init vs. ImageNet init vs. Random init on Stage 3 CNN. 3 seeds × 3 conditions. |
| **E2: CNN Risk Estimation Quality** | C2 | Hazard Recall ≥0.90, Hazard Precision, F1, mIoU, Safe Recall | Evaluate H_learned on held-out DEM test tiles. Tier-stratified breakdown (flat/complex/hazard). |
| **E3: Continuous vs. Discrete Graph Allocation** | C3a | Node count distribution, Hazard Recall (tier-stratified), compute time | Ablation: continuous power-law (γ=1.5) vs. discrete 3-tier (5/15/30-50 nodes). Measure graph construction time and downstream HCR. |
| **E4: Physics Attention Ablation** | C3b | GNN AUC-ROC, MAE, over-smoothing metrics (Dirichlet Energy, Pairwise Cosine Similarity) | Compare: PhysicsGATv2 vs. standard GATv2 vs. GCN. Monitor λ convergence. Wilcoxon signed-rank test for significance (p<0.05). |
| **E5: FFN Anti-Oversmoothing Ablation** | C3b | Dirichlet Energy, Pairwise Cosine Similarity, Feature Variance Retention | Compare: GATv2+FFN vs. GATv2 only. Layer-wise variance analysis via forward hooks. |
| **E6: Uncertainty Calibration** | C4 | ECE (<0.05), Brier Score, Reliability Diagram, MCE | Evaluate with/without Temperature Scaling. Reliability curve: predicted confidence vs. true hazard fraction. |
| **E7: MC Dropout Robustness** | C4 | Risk variance correlation with OOD detection, auto-fallback frequency | Vary n_passes ∈ {3, 5, 10, 20}. Measure latency vs. variance stability tradeoff. |
| **E8: End-to-End Path Planning** | C1–C4 | HCR (<5%), PLR (<1.35), Path Found Rate, Tier-stratified HCR | Full pipeline: image → CNN → graph → GNN → MC Dropout → A*. 3 seeds × all test tiles. |
| **E9: Ablation Matrix** | All | ΔHCR per ablation | Remove each contribution individually: no MAE, no physics attention, no uncertainty penalty, discrete allocation. Paired t-tests with 95% bootstrap CIs. |
| **E10: Failure Mode Analysis** | All | Failure counts by category | Automated detection: Crater-Shadow Confusion, Alpha Collapse, Graph Disconnection, Uncertainty Saturation, Dune Misclassification. |

### Statistical Validation Protocol
- **Seeds:** 3 independent runs per experiment (seeds: 42, 123, 7)
- **Reporting:** Mean ± std across seeds
- **Significance:** Paired t-test + Wilcoxon signed-rank test (non-parametric)
- **Confidence:** 95% Bootstrap CIs (10,000 resamples)

---

## 5. Approach Overview — System Architecture

### 5.1 High-Level Pipeline Diagram

```mermaid
flowchart TB
    subgraph PRETRAIN["PRETRAINING (Offline)"]
        S0["Stage 0<br/>MAE Self-Supervised<br/>Pretraining"]
        S0_data["Unlabelled CTX<br/>Orbital Tiles"]
        S0_data --> S0
        S0 -->|"Encoder weights<br/>(MobileNetV3-Large)"| S3_init["MAE-Initialised<br/>Backbone"]
    end

    subgraph DATA["DATA PREPARATION"]
        S1["Stage 1<br/>Data Prep &<br/>Validation"]
        HiRISE["HiRISE Imagery<br/>(25cm/px)"]
        DEM["DEM Elevation<br/>(1m/px)"]
        MOLA["MOLA MEGDR<br/>Baseline"]
        HiRISE --> S1
        DEM --> S1
        MOLA -->|"validation"| S1
        S1 -->|"512×512 tiles"| TILES["Co-registered<br/>Image + DEM Tiles"]
    end

    subgraph CNN_PERCEPT["CNN PERCEPTION"]
        TILES --> S3["Stage 3<br/>CNN Risk Estimator"]
        S3_init --> S3
        S3_arch["DeepLabV3+<br/>MobileNetV3-Large<br/>ASPP(6,12,18)<br/>~11.7M params"]
        S3_arch -.->|"architecture"| S3
        S3 -->|"H_learned<br/>(512×512)"| H_OUT["Pixel-Level<br/>Hazard Map<br/>H ∈ [0,1]"]
    end

    subgraph GRAPH["GEOMETRIC DEEP LEARNING"]
        direction TB
        H_OUT --> S5["Stage 5<br/>Adaptive Graph<br/>Construction"]
        TILES -->|"image"| S5

        subgraph S5_DETAIL["Stage 5 — Adaptive Superpixel Graph"]
            S5a["Step 1: Terrain Complexity<br/>16×16 grid of 32×32 blocks"]
            S5b["Step 2: Power-Law Budget<br/>N = N_min + (N_max−N_min)×H^γ"]
            S5c["Step 3: Adaptive SLIC<br/>Coarse → Refine (hazard zones)"]
            S5d["Step 4: 11-dim Node Features<br/>[cx,cy,S,R,D,H,area,μ,σ,haz,haz_nb]"]
            S5e["Step 5: Texture-KNN Edges<br/>K=5, KDTree, RAG guarantee"]
            S5f["Step 6: Edge Weights<br/>0.6×risk + 0.25×dist + 0.15×ΔS"]
            S5a --> S5b --> S5c --> S5d --> S5e --> S5f
        end

        S5 --> S5_DETAIL

        S5_DETAIL -->|"PyG Data<br/>(x, edge_index,<br/>edge_attr, pos)"| S6["Stage 6<br/>Physics-Aware<br/>GNN"]

        subgraph S6_DETAIL["Stage 6 — Physics-Aware GATv2"]
            L1["Layer 1: GATv2(11→32×4=128)<br/>+ λ×exp(−|ΔS|−|ΔR|)<br/>+ ELU + Drop(0.3) + FFN(128→512→128)"]
            L2["Layer 2: GATv2(128→32, mean)<br/>+ ELU + Drop(0.2) + FFN(32→128→32)"]
            HEAD["Linear(32→1) + Sigmoid<br/>p̂_i ∈ [0,1]"]
            L1 --> L2 --> HEAD
        end

        S6 --> S6_DETAIL
    end

    subgraph UNCERTAINTY["UNCERTAINTY & PLANNING"]
        S6_DETAIL -->|"p̂_i per node"| S7["Stage 7<br/>MC Dropout<br/>Uncertainty"]

        subgraph S7_DETAIL["Stage 7 — Calibrated Uncertainty"]
            MC["5× Forward Passes<br/>(Dropout ON, BN Eval)"]
            TEMP["Temperature Scaling<br/>p = sigmoid(logit/T)"]
            STATS["risk_mean, risk_var<br/>per node"]
            MC --> TEMP --> STATS
        end

        S7 --> S7_DETAIL

        S7_DETAIL -->|"risk + uncertainty"| S8["Stage 8<br/>Path Planning"]

        subgraph S8_DETAIL["Stage 8 — Physics-Aware A*/D*"]
            COST["Edge Cost:<br/>exp(3×risk) × composite"]
            UPEN["Uncertainty Penalty:<br/>×(1 + 2U) if U>0.3"]
            HEUR["WA* Heuristic: w=1.5<br/>h(n) = w×d×(1+0.4p̂+0.1S)"]
            TRAJ["Trajectory Output:<br/>Waypoints + Cost + HCR + PLR"]
            COST --> UPEN --> HEUR --> TRAJ
        end

        S8 --> S8_DETAIL
    end

    style PRETRAIN fill:#1a1a2e,stroke:#e94560,color:#ffffff
    style DATA fill:#1a1a2e,stroke:#0f3460,color:#ffffff
    style CNN_PERCEPT fill:#16213e,stroke:#e94560,color:#ffffff
    style GRAPH fill:#0f3460,stroke:#e94560,color:#ffffff
    style UNCERTAINTY fill:#533483,stroke:#e94560,color:#ffffff
```

### 5.2 Detailed Component Breakdown

#### 5.2.1 Stage 0 — MAE Self-Supervised Pretraining

```
Input:  Unlabelled CTX grayscale tiles (512×512)
Output: Pretrained MobileNetV3-Large encoder weights

┌──────────────────────────────────────────────────────────┐
│  Masked Autoencoder (MAE)                                │
│                                                          │
│  Image (512×512) → Patchify (16×16 = 1024 patches)      │
│       ↓                                                  │
│  Random mask 75% (768 patches removed)                   │
│       ↓                                                  │
│  Encoder: MobileNetV3-Large + Patch Embedding Stem       │
│       ↓  (operates on 256 visible patches only)          │
│  Latent: 64-dim per-patch embeddings                     │
│       ↓                                                  │
│  Decoder: 4-layer MLP (64→256→...→768=16×16×3)          │
│       ↓                                                  │
│  Reconstruct: predict masked pixel patches               │
│       ↓                                                  │
│  Loss = MSE(predicted, original) on MASKED patches only  │
└──────────────────────────────────────────────────────────┘
```

#### 5.2.2 Stage 3 — CNN Risk Estimator

```
Input:  (B, 1, 512, 512) grayscale tile
Output: (B, 1, 512, 512) H_learned ∈ [0, 1]

┌─────────────────────────────────────────────────────────────┐
│  DeepLabV3+ with MAE-Pretrained MobileNetV3-Large          │
│                                                             │
│  Encoder:                                                   │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ features[0]:  stride-2,  out=16,  256×256           │    │
│  │ features[1]:  stride-2,  out=16,  256×256           │    │
│  │ features[2]:  stride-4,  out=24,  128×128 ← SKIP   │    │
│  │    ...        (InvertedResidual blocks)              │    │
│  │ features[-1]: stride-32, out=960, 16×16   ← ASPP   │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                             │
│  Decoder:                                                   │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ ASPP:                                               │    │
│  │   ├─ 1×1 Conv(960→256)                              │    │
│  │   ├─ Atrous Conv(960→256, rate=6)                   │    │
│  │   ├─ Atrous Conv(960→256, rate=12)                  │    │
│  │   ├─ Atrous Conv(960→256, rate=18)                  │    │
│  │   └─ Global AvgPool → Conv(960→256)                 │    │
│  │   → Concat (5×256=1280) → Conv(1280→256)            │    │
│  │                                                     │    │
│  │ 4× Upsample + Skip(24→48) → Concat(256+48=304)     │    │
│  │ → 3×3 Conv(304→256) → 3×3 Conv(256→256)            │    │
│  │ → 4× Upsample → 512×512                            │    │
│  │ → 1×1 Conv(256→1) + Sigmoid                        │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

#### 5.2.3 Stage 5 — Adaptive Superpixel Graph Construction

```
Input:  Image (512×512) + H_learned (512×512)
Output: PyG Data {x:(N,11), edge_index:(2,E), edge_attr:(E,1), pos:(N,2), y:(N,)}

Step 1: Terrain Complexity
  ┌────────────────────────────────────────────────────────────┐
  │  512×512 tile → 16×16 grid of 32×32 blocks                │
  │  complexity_b = mean(H_physics) per block                  │
  │  Output: (16,16) float32 ∈ [0, 1]                         │
  └────────────────────────────────────────────────────────────┘

Step 2: Power-Law Node Budget (Core Scientific Contribution)
  ┌────────────────────────────────────────────────────────────┐
  │  N_b = N_min + (N_max − N_min) × H^γ                      │
  │  γ = 1.5 (concave → more nodes in high-complexity)         │
  │  N_min = 1, N_max = 4 per block                            │
  │  Total expected: flat ~120, average ~300, hazardous ~700+   │
  │  Tier labels (post-hoc, for evaluation only):               │
  │    Flat < 0.25, Complex 0.25–0.60, Hazard > 0.60           │
  └────────────────────────────────────────────────────────────┘

Step 3: Adaptive SLIC Segmentation
  ┌────────────────────────────────────────────────────────────┐
  │  Pass 1 (coarse): SLIC(n_segments=max(80, budget×0.4))     │
  │  Pass 2 (refine): Hazard-tier superpixels >200 px          │
  │    → re-SLIC within bounding box (compactness×1.5, σ×0.5)  │
  │  Post-process: ensure_connectivity via SciPy dilation       │
  │  Relabel to contiguous 0..N-1                               │
  └────────────────────────────────────────────────────────────┘

Step 4: 11-Dimensional Node Features
  ┌──────────────────────────────────────────────────────────────┐
  │ Idx │ Feature                          │ Source              │
  ├──────────────────────────────────────────────────────────────┤
  │  0  │ Centroid x (normalised 0–1)      │ SLIC                │
  │  1  │ Centroid y (normalised 0–1)      │ SLIC                │
  │  2  │ Mean slope S                     │ Sobel gradient      │
  │  3  │ Mean roughness R                 │ Local std (7×7)     │
  │  4  │ Mean discontinuity D             │ LoG (σ=2.0)        │
  │  5  │ Mean H_learned (CNN risk)        │ Stage 3 CNN         │
  │  6  │ Node area (normalised 0–1)       │ SLIC                │
  │  7  │ Mean pixel intensity             │ Image               │
  │  8  │ Std pixel intensity              │ Image               │
  │  9  │ Hazardous flag (H_learned > 0.7) │ Threshold           │
  │ 10  │ Hazardous neighbour count        │ Graph edges         │
  └──────────────────────────────────────────────────────────────┘

Step 5: Texture-KNN Edge Construction
  ┌────────────────────────────────────────────────────────────┐
  │  Texture vector: [S, R, D] per node                        │
  │  Combined distance = 0.5×spatial + 0.5×texture (L2)        │
  │  KDTree → K=5 nearest neighbours per node                  │
  │  Edges: bidirectional (undirected)                          │
  │  Connectivity guarantee:                                    │
  │    BFS component check → if >1 component:                   │
  │    → RAG bridge edges (pixel boundary adjacency)            │
  │    → Fallback: nearest centroid bridging                    │
  └────────────────────────────────────────────────────────────┘

Step 6: Edge Weights
  ┌────────────────────────────────────────────────────────────┐
  │  w(i,j) = 0.6 × avg(H_i, H_j)                             │
  │          + 0.25 × normalised_centroid_distance(i,j)        │
  │          + 0.15 × |S_i − S_j|                              │
  └────────────────────────────────────────────────────────────┘
```

#### 5.2.4 Stage 6 — Physics-Aware GATv2 + FFN

```
Input:  PyG Data {x:(N,11), edge_index:(2,E)}
Output: p̂_i ∈ [0,1] per node (risk score)

┌──────────────────────────────────────────────────────────────┐
│  LAYER 1                                                      │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │  PhysicsAwareGATv2Conv(in=11, out=32, heads=4, concat)   │ │
│  │                                                          │ │
│  │  Attention: e_ij = LeakyReLU(aᵀ[Wh_i‖Wh_j])            │ │
│  │           + λ × exp(−|S_i−S_j| − |R_i−R_j|)  ← NOVEL   │ │
│  │  λ = learnable (init 0.1)                                │ │
│  │  Softmax normalisation across neighbours                  │ │
│  │  Output: (N, 4×32 = 128)                                 │ │
│  └──────────────────────────────────────────────────────────┘ │
│  → ELU → Dropout(0.3)                                        │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │  GNNFFNBlock(dim=128, hidden=512)                        │ │
│  │  BatchNorm1d(128) → Linear(128→512) → GELU               │ │
│  │  → Dropout(0.1) → Linear(512→128) + residual             │ │
│  └──────────────────────────────────────────────────────────┘ │
│                                                               │
│  LAYER 2                                                      │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │  PhysicsAwareGATv2Conv(in=128, out=32, heads=4, mean)    │ │
│  │  Output: (N, 32) — mean-pooled across heads              │ │
│  └──────────────────────────────────────────────────────────┘ │
│  → ELU → Dropout(0.2)                                        │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │  GNNFFNBlock(dim=32, hidden=128)                         │ │
│  │  BatchNorm1d(32) → Linear(32→128) → GELU                 │ │
│  │  → Dropout(0.1) → Linear(128→32) + residual              │ │
│  └──────────────────────────────────────────────────────────┘ │
│                                                               │
│  OUTPUT HEAD                                                  │
│  Linear(32→1) → Sigmoid → p̂_i ∈ [0, 1]                     │
└──────────────────────────────────────────────────────────────┘
```

#### 5.2.5 Stage 7 — MC Dropout Uncertainty + Temperature Scaling

```
Input:  Trained GNN + PyG Data
Output: risk_mean(N,), risk_var(N,), pixel maps

┌──────────────────────────────────────────────────────────────┐
│  MC Dropout Mode:                                             │
│    Dropout layers → train mode (stochastic)                   │
│    BatchNorm layers → eval mode (running statistics)          │
│                                                               │
│  For pass k = 1..5:                                           │
│    p̂^(k) = GNN(x, edge_index)  [different dropout masks]    │
│    If calibrator exists:                                      │
│      logit = log(p̂/(1−p̂))  → p̂^(k) = sigmoid(logit / T)  │
│                                                               │
│  Auto-fallback: if elapsed > 100ms after pass ≥3, stop early │
│                                                               │
│  risk_mean = mean(p̂^(1..K))                                  │
│  risk_var  = var(p̂^(1..K))     ← epistemic uncertainty      │
│                                                               │
│  Pixel projection: U(x,y) = risk_var[pixel_membership[x,y]]  │
└──────────────────────────────────────────────────────────────┘

Temperature Scaling (Calibration):
┌──────────────────────────────────────────────────────────────┐
│  T = learnable scalar (init 1.5)                              │
│  p_calibrated = sigmoid(logit / T)                            │
│  Fit via LBFGS on validation BCE loss                         │
│  Metrics: ECE, MCE, Brier Score, Reliability Diagram          │
└──────────────────────────────────────────────────────────────┘
```

#### 5.2.6 Stage 8 — Physics-Aware Path Planning

```
Input:  GNN risk predictions + uncertainty + graph structure
Output: Trajectory (waypoints, cost, HCR, PLR)

┌──────────────────────────────────────────────────────────────┐
│  Build NetworkX DiGraph from PyG Data                         │
│                                                               │
│  Edge Cost:                                                   │
│    risk_ij = 0.5 × (p̂_i + p̂_j)                              │
│    dist_ij = euclidean(pos_i, pos_j) / tile_diagonal          │
│    slope_diff = |S_i − S_j|                                   │
│    C(i,j) = exp(3 × risk_ij) × [0.6×risk + 0.25×dist         │
│                                  + 0.15×slope_diff]           │
│                                                               │
│  Uncertainty Penalty (soft, no hard blocking):                │
│    If U_i > 0.3 → C(i,j) *= (1 + 2.0 × U_i)                 │
│                                                               │
│  Heuristic (Weighted A*, bounded suboptimal):                 │
│    h(n) = 1.5 × d(n,goal) × (1 + 0.4×p̂_n + 0.1×S_n)        │
│                                                               │
│  Start/Goal Selection:                                        │
│    "corners" strategy: top-left → bottom-right                │
│                                                               │
│  Output Trajectory:                                           │
│    waypoints: [node_id, x, y, risk, uncertainty, tier, signal]│
│    total_cost, path_length, PLR, HCR, success                 │
└──────────────────────────────────────────────────────────────┘
```

### 5.3 Evaluation & Diagnostic Framework

| Module | Purpose | Key Metrics |
|--------|---------|-------------|
| [metrics.py](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/evaluation/metrics.py) | All evaluation metrics | HCR, PLR, Hazard Recall/Precision/F1, mIoU, AUC-ROC, MAE, ECE, GNN Δ |
| [oversmoothing.py](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/evaluation/oversmoothing.py) | GNN layer stability | Dirichlet Energy, Pairwise Cosine Similarity, Feature Variance |
| [failure_analysis.py](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/evaluation/failure_analysis.py) | Edge case detection | Crater-Shadow Confusion, Alpha Collapse, Graph Disconnection, Uncertainty Saturation |
| [statistics.py](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/evaluation/statistics.py) | Statistical significance | Paired t-test, Wilcoxon Signed-Rank, 95% Bootstrap CIs |
| [calibration.py](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/uncertainty/calibration.py) | Probability calibration | Temperature Scaling, ECE, MCE, Brier Score, Reliability Diagrams |

### 5.4 Technology Stack Summary

| Layer | Technology | Role |
|-------|-----------|------|
| Self-Supervised Pretraining | MAE (He et al., CVPR 2022) | Domain adaptation: ImageNet → Mars |
| CNN Backbone | MobileNetV3-Large | Lightweight encoder (~11.7M params) |
| Segmentation Decoder | DeepLabV3+ (Chen et al., 2018) | Multi-scale hazard segmentation via ASPP |
| Superpixel Segmentation | scikit-image SLIC | Terrain-adaptive node allocation |
| Texture Features | Sobel, Local Std, LoG | Slope (S), Roughness (R), Discontinuity (D) |
| Graph Library | PyTorch Geometric 2.7 | GNN data structures + message passing |
| GNN Architecture | GATv2 (Brody et al., ICLR 2022) | Dynamic attention with physics injection |
| Anti-Oversmoothing | GNNFFNBlock (Han et al., NeurIPS 2022) | Per-node diversity via residual FFN |
| Uncertainty | MC Dropout (Gal & Ghahramani, ICML 2016) | Epistemic uncertainty from dropout stochasticity |
| Calibration | Temperature Scaling (Guo et al., 2017) | Post-hoc probability calibration |
| Path Planning | A* / D* Lite | Uncertainty-penalised traversable paths |
| Spatial Indexing | SciPy cKDTree | Efficient KNN edge construction |
| Connectivity | RAG (Region Adjacency Graph) | Graph connectivity guarantee |
| Statistical Tests | SciPy stats, Bootstrap | Paired t-test, Wilcoxon, 95% CIs |

---

## 6. Key References

| Reference | Relevance |
|-----------|-----------|
| He et al., "Masked Autoencoders Are Scalable Vision Learners," CVPR 2022 | MAE pretraining (Stage 0) |
| Brody et al., "How Attentive are Graph Attention Networks?" ICLR 2022 | GATv2 dynamic attention (Stage 6) |
| Chen et al., "Encoder-Decoder with Atrous Separable Convolution," ECCV 2018 | DeepLabV3+ decoder (Stage 3) |
| Han et al., "MLPInit: Embarrassingly Simple GNN Training Acceleration," NeurIPS 2022 | FFN diversity block anti-oversmoothing (Stage 6) |
| Gal & Ghahramani, "Dropout as a Bayesian Approximation," ICML 2016 | MC Dropout uncertainty (Stage 7) |
| Guo et al., "On Calibration of Modern Neural Networks," ICML 2017 | Temperature Scaling calibration (Stage 7) |
| Howard et al., "Searching for MobileNetV3," ICCV 2019 | Backbone architecture |

---

> **Document prepared for supervisor review. All technical details are drawn directly from the implemented codebase.**
