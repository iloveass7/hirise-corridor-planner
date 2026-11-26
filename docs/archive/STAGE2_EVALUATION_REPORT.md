# Technical Evaluation Report: Stage 2 Physics Feature Engine

**Document:** Stage 2 & Stage 4 Comparative Analysis (Old Baseline vs. New `_f` Redesign)  
**Format:** XYZ Framework (Context/Setup [X], Real Numerical Findings [Y], Root-Cause/Decision [Z])  
**Target Repository:** PA-GNN (Planetary Path Planning)  
**Date:** September 2026  

---

## Executive Summary: Google X-Y-Z Impact Statements

1. **Evaluated standalone heuristic optical physics hazard discrimination [X]**, establishing an aggregate **AUROC of 0.4819 (old) and 0.4766 (`_f`)** with a hazard-vs-safe pixel mean separation of only **+0.0010** across 200 validation tiles (240,970 valid pixels per tile) **[Y]**, by conducting training-free validation against DEM-derived topographic ground truth in `verify_physics_f.py` **[Z]**.
2. **Deconstructed the apparent Stage 2 `_f` hazard recall surge [X]**, proving that the **0.9868 standalone physics recall** was an artifact of inverting slope and roughness signs (`sign_s = -1`, `sign_r = -1`) and dropping the decision threshold from **0.50 to 0.30**, which caused validation mIoU to collapse by **21.6% (0.3314 to 0.2599)** and precision to degrade to **0.1665** **[Y]**, by logging full 20-epoch training dynamics across 2,998,716 test pixels **[Z]**.
3. **Quantified the spatial fusion contribution over standalone CNN [X]**, demonstrating that fusion yielded only a **+0.0026** recall improvement in baseline (0.6925 to 0.6951) and **+0.0028** in `_f` at identical 0.5 threshold (0.6925 to 0.6979), while the gating network assigned **96.1% to 98.3% of its spatial trust ($\alpha_{\text{mean}}$) solely to the CNN** **[Y]**, by optimizing a 1,617-parameter `AdaptiveFusion` network across 20 epochs **[Z]**.

---

## Section X: System Scope, Architecture & Experimental Setup

### 1. Architectural Comparison: Old Baseline vs. New `_f` Redesign

| Dimension | Old Stage 2 Baseline (`PhysicsFeatureEngine`) | New Stage 2 `_f` Redesign (`PhysicsFeatureEngineF`) |
| :--- | :--- | :--- |
| **Primary Goal** | Direct heuristic hazard extraction from 2D optical images | Noise-reduced optical hazard extraction via edge-preserving smoothing |
| **Input** | Grayscale monocular tile ($512 \times 512 = 262,144$ px) | Grayscale monocular tile ($512 \times 512 = 262,144$ px) |
| **Preprocessing** | Min-max normalization $[0, 1]$ | Min-max clamping + **Kornia Bilateral Filter** ($\text{kernel}=5\times 5$, $\sigma_{\text{color}}=0.1$, $\sigma_{\text{space}}=1.5$) |
| **Slope Proxy ($S$)** | Normalized Sobel gradient magnitude | Sobel gradient magnitude on bilateral-smoothed image |
| **Roughness Proxy ($R$)** | Local standard deviation ($5 \times 5$ window) | Local standard deviation on bilateral-smoothed image |
| **Discontinuity Proxy ($D$)** | Normalized Laplacian of Gaussian (LoG) | Laplacian of Gaussian on bilateral-smoothed image |
| **Proxy Formulation** | $H_{\text{physics}} = 0.40 \cdot S + 0.30 \cdot R + 0.30 \cdot D$ | $H_{\text{physics\_f}} = 0.54(1 - S) + 0.35(1 - R) + 0.11 \cdot D$ |
| **Sign Direction** | Canonical: $+S, +R, +D$ | Inverted: `sign_s = -1`, `sign_r = -1`, `sign_d = +1` |
| **Weight Derivation** | Domain heuristic ($w_1=0.4, w_2=0.3, w_3=0.3$) | Logistic regression refit on validation labels ($w_1=0.54, w_2=0.35, w_3=0.11$) |
| **Trainable Parameters** | **0** (strictly deterministic) | **0** in inference; empirical regression used for weights |
| **Dependencies** | NumPy, SciPy | NumPy, SciPy, PyTorch, **Kornia 0.8.3**, **Kornia-RS 0.1.14** |

### 2. Stage 4 Fusion Architecture & Integration

* **Fusion Network (`AdaptiveFusion`):** Multi-layer perceptron / spatial conv module taking concatenated optical image, CNN learned risk ($H_{\text{learned}}$), and physics risk ($H_{\text{physics}}$).
* **Trainable Parameters:** **1,617** total (1,617 trainable).
* **Mathematical Fusion Formulation:**
  $$H_{\text{final}} = \alpha \odot H_{\text{learned}} + (1 - \alpha) \odot H_{\text{physics}}$$
  where $\alpha \in [0, 1]^{H \times W}$ is the spatial confidence map.
* **Stage 3 CNN Anchor:** Frozen DeepLabV3+ with ResNet-50 backbone trained for 51 epochs:
  - Test AUROC: **0.8016**
  - Test PR-AUC: **0.3707**
  - Frozen Validation Hazard Recall: **0.6925** (constant across all epochs)

---

## Section Y: Empirical Benchmarks & Quantitative Real Numbers

### 1. Standalone Physics Discrimination vs. DEM Ground Truth

Evaluated against DEM-derived ground-truth binary hazard labels (`_hazard.npy`, 1 = hazardous, 0 = safe) and continuous risk labels (`_risk.npy > 0.7`):

| Evaluation Metric | Old Stage 2 Baseline | New Stage 2 `_f` Redesign | Absolute Delta ($\Delta$) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Full Sweep AUROC (200 tiles)** | **0.4819** | **0.4766** | **-0.0053** | Sub-chance (noise) |
| **Diagnostic AUROC (50 tiles vs `_hazard.npy`)** | **0.4912** | ~0.485 | -0.006 | Chance level |
| **Diagnostic AUROC (50 tiles vs `_risk.npy > 0.7`)** | **0.5043** | ~0.498 | -0.006 | Chance level |
| **Mean $H_{\text{physics}}$ on True Hazard Pixels ($y=1$)** | **0.1252** | — | — | Undifferentiated |
| **Mean $H_{\text{physics}}$ on Safe Pixels ($y=0$)** | **0.1242** | — | — | Undifferentiated |
| **Pixel Separation Delta ($\Delta \mu$)** | **+0.0010** | — | — | Indistinguishable from noise |
| **Hazard / Safe Label Agreement** | 84.3% | 84.3% | 0.0% | Verified consistent |
| **Valid Pixel Masking (`_valid.npy`)** | 240,970 / 262,144 | 240,970 / 262,144 | 0 | 21,174 invalid px masked |
| **Standalone Recall (@ threshold = 0.50)** | **0.1265** (12.65%) | **0.0967** (9.67%) | **-0.0298** | Bilateral filter removes texture |
| **Standalone Recall (@ threshold = 0.30 + sign flip)**| N/A | **0.9868** (98.68%) | N/A | Artificial distribution shift |

#### Diagnostic Per-Tile AUROC Distribution (50 Mars Tiles)
- **Anti-correlated / Sub-chance ($< 0.50$):** 15 tiles (30.0%)
- **Noise band ($0.50 \le \text{AUROC} \le 0.60$):** 30 tiles (60.0%)
- **Weak positive signal ($> 0.60$):** 5 tiles (10.0%)
- *Empirical Note:* This dispersion perfectly matches the binomial distribution of a random variable with true mean $\mu \approx 0.50$.

#### Real Terrain Feature Ranges (`Canyon Walls_059382_r00000_c03840_image.npy`)
- **Slope ($S$):** Old $[0.0000, 1.0000]$ vs. New `_f` $[0.0000, 1.0000]$
- **Roughness ($R$):** Old $[0.0003, 1.0000]$ vs. New `_f` $[0.0003, 1.0000]$
- **Discontinuity ($D$):** Old $[0.0000, 1.0000]$ vs. New `_f` $[0.0000, 1.0000]$
- **Combined $H_{\text{physics}}$:** Old $[0.0001, 0.7730]$ vs. New `_f` $[0.0001, 0.7813]$

---

### 2. Stage 4 Fusion Training Dynamics (Full 20-Epoch Head-to-Head)

Data extracted from `data/processed/fusion_train_log.csv` (Old baseline, threshold = 0.50) and `data/processed/fusion_f_train_log.csv` (New `_f`, threshold = 0.30):

#### A. Key Epochs Summary Table

| Epoch | Pipeline Run | Val Loss | Val Hazard Recall | Val Hazard Precision | Val Hazard F1 | Val Safe Recall | Val mIoU | $\alpha_{\text{mean}}$ | $\sigma_{\alpha}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Old Baseline** | 1.4141 | 0.6921 | 0.1850 | 0.2544 | 0.5021 | 0.3314 | 0.9684 | 0.0298 |
| **1** | **New `_f` Redesign**| 1.3493 | 0.8059 | 0.1664 | 0.2399 | 0.3624 | 0.2594 | 0.7573 | 0.1645 |
| **2** | **Old Baseline** | 1.4138 | 0.6924 | 0.1848 | 0.2542 | 0.5007 | 0.3307 | 0.9674 | 0.0342 |
| **2** | **New `_f` Redesign**| 1.3469 | **0.8064** | 0.1665 | 0.2402 | 0.3632 | 0.2599 | 0.7521 | 0.1769 |
| **6** | **Old Baseline** | 1.4131 | 0.6924 | 0.1847 | 0.2541 | 0.4999 | 0.3302 | 0.9704 | 0.0395 |
| **6** | **New `_f` Redesign**| 1.3510 | 0.7758 | 0.1711 | 0.2445 | 0.4041 | **0.2811** | 0.7753 | 0.1903 |
| **10** | **Old Baseline** | 1.4126 | 0.6947 | 0.1844 | 0.2539 | 0.4986 | 0.3295 | 0.9640 | 0.0666 |
| **10** | **New `_f` Redesign**| 1.3477 | 0.7910 | 0.1689 | 0.2425 | 0.3853 | 0.2714 | 0.7468 | 0.1989 |
| **12** | **Old Baseline** | 1.4125 | **0.6951** | 0.1843 | 0.2539 | 0.4983 | 0.3294 | 0.9611 | 0.0752 |
| **12** | **New `_f` Redesign**| 1.3482 | 0.7855 | 0.1696 | 0.2432 | 0.3922 | 0.2749 | 0.7562 | 0.1972 |
| **14** | **Old Baseline** | 1.4125 | 0.6951 | 0.1843 | 0.2539 | 0.4983 | 0.3294 | 0.9626 | 0.0749 |
| **14** | **New `_f` Redesign**| 1.3479 | 0.7886 | 0.1692 | 0.2428 | 0.3881 | 0.2728 | 0.7459 | 0.2015 |
| **20** | **Old Baseline** | 1.4125 | 0.6944 | 0.1844 | 0.2540 | 0.4986 | 0.3296 | 0.9657 | 0.0699 |
| **20** | **New `_f` Redesign**| 1.3484 | 0.7831 | 0.1700 | 0.2435 | 0.3952 | 0.2765 | 0.7593 | 0.1969 |

#### B. Same-Threshold (0.50) Normalized Comparison

When both architectures are evaluated at the exact same standard decision threshold (`pred_threshold = 0.50`):

| Evaluation Metric | Old Baseline (Threshold = 0.5) | New `_f` Redesign (Threshold = 0.5) | True Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **CNN Hazard Recall ($H_{\text{learned}}$)** | 0.6925 | 0.6925 | 0.0000 |
| **Standalone Physics Recall ($H_{\text{physics}}$)** | **0.1265** | **0.0967** | **-0.0298** |
| **Final Fused Recall ($H_{\text{final}}$)** | **0.6951** (Ep 12) | **0.6979** (Ep 18) | **+0.0028** (+0.28%) |
| **Validation mIoU** | **0.3294** | ~0.3180 | **-0.0114** |
| **Network Weight on CNN ($\alpha_{\text{mean}}$)** | **96.11%** | **98.30%** | +2.19% |

---

## Section Z: Root-Cause Diagnosis, Reviewer Assessment & Final Decision

### 1. Fundamental Root-Cause: The Monocular Photometric Limit
* **The Physics Failure:** The hypothesis that 2D image gradients can serve as a proxy for physical slope fails because monocular pixels record surface albedo and solar incidence angle, not height.
* **Empirical Evidence:** In `results/diagnostics/auroc_diagnostic.png`, high $H_{\text{physics}}$ values trigger intensely on flat terrain with contrasting albedo boundaries (e.g., dark basaltic sand against light dust), but miss gradual steep crater rims.
* **Separation Deficit:** The difference between hazardous and safe pixels is exactly **0.0010** (0.1252 vs. 0.1242). This mathematically bounds the AUROC to the chance line ($\approx 0.50$).

### 2. The Illusion of the 0.9868 Recall in `_f`
* By applying `sign_s: -1` and `sign_r: -1`, the proxy became $H = 0.54(1 - S) + 0.35(1 - R) + 0.11 \cdot D$.
* On natural Mars surfaces, $S$ and $R$ are predominantly small ($< 0.15$), meaning $(1 - S) \approx 0.9$ and $(1 - R) \approx 0.9$.
* As a result, $H_{\text{physics\_f}} > 0.65$ across the entire image. When evaluated with `pred_threshold: 0.30`, **98.7% of all pixels were labeled hazardous**.
* A trivial classifier that marks all terrain as hazardous achieves near 1.0 recall, but causes catastrophic failure in safe terrain classification (safe recall collapsed to **36.3%**) and degraded mIoU by **21.6%**.

### 3. Reviewer Defense Vulnerabilities
1. **Methodological Gaming:** Reviewers would immediately scrutinize a standalone recall of 98.7% paired with an AUROC of 0.4766 and precision of 0.1665, identifying it as an unviable, trivial classifier.
2. **Data-Fitting / Snooping:** Using logistic regression on validation labels to invert the physical signs of slope and roughness invalidates the claim of a "physics-based first-principles" branch.
3. **Marginal Utility:** The baseline gating network assigns $\alpha \approx 0.96 - 0.98$ to the CNN. Reviewers will rightly ask: *"Why maintain a complex secondary physics pipeline and 1,617 fusion parameters for an un-defensible +0.28% recall gain within noise?"*

---

## Architectural Decision: Pipeline Refactoring

Based on the quantitative findings in this report, the following structural refactoring has been executed:

1. **Permanently Dropped Stages 2 & 4:**
   - Deleted `src/physics/` and `src/models/fusion.py`, `fusion_f.py`.
   - Deleted 8 training, sweep, and diagnostic scripts.
   - Removed the external `kornia` dependency.
2. **Streamlined to 7-Stage Pipeline:**
   - Stage 3 CNN risk prediction ($H_{\text{learned}}$) connects directly to Stage 5 Graph Construction.
   - Node feature vectors simplified from **14 to 11 dimensions** (eliminating $H_{\text{physics}}$, $H_{\text{final}}$, and $\alpha$).
   - Raw optical texture indicators ($S, R, D$) are computed inline via standard Sobel, local std, and LoG filters exclusively for GNN spatial attention, without masquerading as a standalone hazard predictor.
