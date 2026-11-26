# CNN hazard map: what the literature did, how it compares, and what we could adapt

2026-10-30. Report only: **no code, config, data or checkpoint was changed.** CNN stage only; the GNN,
planner and uncertainty chapters are left out except where a CNN number feeds them.

**Type.** Targeted narrative review by one reviewer (Claude), not a PRISMA systematic review. 13 papers
were opened or checked (§6); 4 were excluded because their network input is a DEM or LIDAR scan, not an
image. It extends `docs/published_comparison.md` (2026-10-25) and the B2 block of
`docs/research/lit_review_2026-10-30/review.md`. "Not found" means not found in this search.

All our numbers are **val split (7 locations)**, from the registry (E019, E023, E028, E031). Test untouched.

---

## 0. The answer in five lines

1. **No published work does our exact task** (one HiRISE image → hazard map, labels thresholded from a
   DTM, location hold-out). The closest, Driver et al. 2023 (Bennu), reaches **mIoU 52.05**. Ours is
   **59.6 pooled / 52.2 location mean**. On this task the field is not ahead of us. Nobody has a method
   that solves "image → DTM-derived slope hazard" well.
2. The systems that look much better (SPOC 94.9 % accuracy, NOAH-H > 70 % mIoU) predict **human-labelled
   terrain texture**, which is visible in the image. JPL's own pipeline takes **slope from a stereo DEM**,
   not from the image. Their numbers are not a bar we can be held to.
3. What they consistently do that we don't: **full-resolution HiRISE input (≈ 0.25 m)**, a normal
   fine-tuning recipe, and labels that are learnable from the image. We downsample to 1–2 m and train
   the encoder at 1e-5 (`cnn_red_flags.md` H3).
4. Our own E031 data says CNN AUROC gains barely move paths: the 5-CNN ensemble adds **+0.044 AUROC but
   +0.002 hazard-free success** (0.458 → 0.460). Paths fail on **missed** hazards, not on ranking. So a
   CNN change helps the pipeline only if it raises hazard recall where paths go.
5. **Realistic gain from the best adaptable ideas: about +0.00 to +0.04 per-location AUROC and +0.00 to
   +0.03 hazard-free success** (my estimate, not measured). Under the existing D013 rule, a worse CNN is
   never adopted, so trying costs time only, not results.

---

## 1. Where our CNN stands (the baseline to beat)

| Measure (val) | Value | Source |
|---|---|---|
| Mean per-location AUROC (D013 deciding metric) | **0.722** (range 0.557 Polar – 0.886) | E019 |
| Pooled AUROC / PR-AUC (prevalence 0.154) | 0.833 / 0.573 | E019 |
| mIoU at p ≥ 0.5, pooled / location mean | 59.6 / 52.2 | E028 |
| Hazard recall at 0.5, rare-hazard sites (Dunes, Polar, Valleys, Volcanic) | **3–16 %** | E028 |
| Train vs val, mean per-location AUROC | 0.854 vs 0.722 (gap 0.132) | E023 |
| 5-CNN ensemble, mean per-location AUROC | 0.766 | E031 |
| Hazard-free path success: true map / pipeline CNN / ensemble | **0.764** / 0.458 / 0.460 | E031 (equal-weight location mean) |

Model: DeepLabV3+ / MobileNetV3-Large, 11.7 M params, 1-channel 512² tiles at the **DTM grid (1 or 2 m)**,
ImageNet weights in practice (the MAE stage never trained the encoder, `cnn_red_flags.md` C1),
encoder LR 1e-5, focal + TV loss on sigmoid outputs, epoch picked on pooled val PR-AUC.

**Noise floor.** The four OOF CNNs range 0.699–0.767 in AUROC (E031) and E019's val PR-AUC wanders
0.507–0.573 across epochs. One-seed differences under about **±0.03 AUROC** cannot be told apart from noise.

---

## 2. The relevant literature, compared

### 2a. Image → hazard / terrain map (included)

| Work | Task and labels | Input | Architecture | Training data | Their result | Comparable to us? |
|---|---|---|---|---|---|---|
| **Driver, Tomita, Ho, Tsiotras 2023** (AAS 23-294, arXiv 2301.13254) | safe/unsafe from **DTM slope 30° + roughness 3.5 cm** (5 cm DTM, 35 cm lander footprint), **site hold-out** | single monocular image, Bennu | **BICNet**: Bayesian ICNet (multi-scale cascade), MC dropout p 0.5, T = 8 | 770 images, 4 sites | mIoU **52.05** (no uncertainty); **65.76** when uncertain pixels are screened as unsafe, but safe-sensitivity drops 67.21 → **20.09** | **Closest.** Same label idea, same hold-out. Different body and scale |
| **SPOC / Mars 2020 traversability**, Ono, Rothrock et al. (JPL; venue not verified) | 11 terrain classes, **sparse expert labels** ("1 to 10" examples per class) | HiRISE at full res (~0.3 m) | FCN with **ImageNet VGG16** init, fully fine-tuned; no loss on unlabelled pixels | NE Syrtis | **94.9 %** per-pixel accuracy on labelled pixels | **No.** Visible texture classes. Slope comes from a **stereo DEM** and rocks from **shadow detection**, both separate tools |
| **NOAH-H**, Woods et al. i-SAIRAS 2020; Barrett et al. *Icarus* 371 (2022) | 14 texture/bedform classes (5 merged), expert labels | HiRISE **25 cm**, 512² framelets (128 m) | DeepLab family (atrous / ASPP); exact backbone not stated | 1,507 framelets, **236 MP labelled**, 93 val framelets (split not described as site-disjoint) | mIoU **> 70 %** (14 classes), **> 90 %** (5 merged) | **No.** Same reasons as SPOC. Authors stress "landscape-level" reliability over pixel accuracy |

### 2b. Image → height / DTM (predict the geometry, then derive slope)

| Work | Input → output | Result | Usable here? |
|---|---|---|---|
| **MADNet 2.0**, Tao, Muller, Xiong, Conway, *Remote Sens.* 13:4220 (2021) | HiRISE 25 cm → DTM at 25 cm; GAN U-Net plus **3D co-alignment to a reference DTM** | "pixel-scale" DTMs vs PDS DTMs over Oxia Planum (full-text numbers not retrieved, HTTP 403) | Needs a reference DTM at inference: that is new data, or leakage on our sites |
| **Bauer et al. 2026**, arXiv 2609.02448 | Depth Anything V2 fine-tuned (LoRA r 8, ~8 M of 335 M params) on lunar 2 m SPG DEMs, 84,853 tiles | per-tile affine-aligned RMSE **14.13 m zero-shot → 5.76 m fine-tuned** | Even fine-tuned, metre-level relative error on 2 m pixels. Slope would be poor at our 20° limit |
| **MCTED**, Osadnik et al. 2025, arXiv 2509.08027 | CTX 6 m → DEM, 80,898 patches | a ~500 k-param U-Net beats zero-shot DAv2 about 2× (RMSE 61.90 vs 123.34) | Authors: neither is accurate enough for many DEM uses |
| Mars3DNet (Chen, Wu, Liu, *Remote Sens.* 13:839, 2021); MarsFM (arXiv 2609.21095) | single image → DEM | Mars3DNet full text not retrieved (403); MarsFM reports no physical-unit error | Not evidence for a gain |

### 2c. Pretrained encoders for Mars (could replace ImageNet init)

**MOMO**, Purohit et al. 2026 (arXiv 2604.02719; MIT license; HiRISE, CTX, THEMIS and merged ViT-S/B/L
checkpoints). Mars segmentation mIoU, Table 1 / Table 3:

| Init | Boulder (HiRISE) | ConeQuest | Crater binary | Crater multi | MMLS |
|---|---|---|---|---|---|
| ImageNet | 0.16 | 0.70 | **0.55** | 0.11 | **0.57** |
| MOMO (merged) | **0.20** | **0.71** | 0.54 | **0.12** | **0.57** |
| HiRISE-only MAE | 0.12 | 0.66 | 0.49 | 0.06 | 0.52 |

So domain pretraining beats ImageNet by **−0.01 to +0.04 mIoU**, and **HiRISE-only MAE is below ImageNet on
all five tasks**. Fang et al. 2026 (*JGR: ML & Computation*, CTX ViT-MAE) reports gains over baselines in
the abstract; numbers not read.

### 2d. Excluded (input is not an image)

- Claudet, Tomita, Ho, *IEEE Access* 10 (2022): benchmark of SegNet, FCN, ICNet, U-Net, TransUNet, ENet and
  DeepLabV3 on **HiRISE DTMs** (1 m, 100² upsampled to 128²), 1,000 DEMs. Input is the DEM, so the task
  is far easier than ours.
- Moghe & Zanetti (*J. Astronaut. Sci.*, UT Austin): U-Net on **LIDAR DEMs** of the Moon.
- Tomita, Skinner, Ho, *J. Spacecr. Rockets* 59(6) (2022): Bayesian segmentation on **simulated noisy
  DEMs** from a HiRISE DTM.

---

## 3. What they did better than us

Ordered by how much each plausibly matters for **our** numbers.

1. **They use the native image resolution.** SPOC, NOAH-H, MADNet 2.0 and MOMO-HiRISE all work at
   ≈ 0.25–0.3 m. We warp the ortho onto the DTM grid: 2–8× downsampling per side, so **75–98 % of the
   image pixels are discarded**, possibly with aliasing (L8). Shading, crater rims, slip faces and
   scarp edges are finer in the image than in the label.
2. **They pick a task the image can answer.** Texture classes are visible; DTM slope is only partly
   visible (shading, shadows). Driver et al., the one paper with geometric labels, sits at mIoU ~52,
   like us. This is a limit of the task, not something they solved.
3. **They fine-tune normally.** SPOC fine-tunes the whole VGG16; the lunar DAv2 work uses LR 1e-4 on the
   encoder adapters and 5e-5 on the decoder. Ours trains the encoder at 1e-5 (≈ 1e-6 during warm-up),
   believing it was MAE-pretrained. It is plain ImageNet (C1, H3).
4. **They keep labels and model selection clean.** No NoData ring (M1), losses on logits (M2), stable
   intensity scaling (M4). We pick the epoch on pooled PR-AUC, where 94 % of hazard pixels come from 3
   sites, one of them misregistered (H1).
5. **Uncertainty screening (Driver et al.).** It raises mIoU a lot (52 → 66) by calling 80 % of safe
   ground unsafe. We already tested the planner-side equivalent: uncertainty-aware costs gave ≈ 0 (E027).

**What we do as well or better:** dense labels on about 1 GP of unique pixels (16,345 tiles at 50 %
overlap, roughly 4× NOAH-H's 236 MP), strict location hold-out, OOF training maps, and a path-level test
none of them run.

---

## 4. Adaptable findings, scored

**Scores.** Each item gets two scores out of 10, both my judgement from the evidence above, not measured.
- **CNN:** confidence that the change beats E019 on mean per-location val AUROC by more than the
  ~0.03 noise floor.
- **Pipeline:** confidence that it raises hazard-free success by at least +0.01.

**Expected gains** are rough ranges, anchored on E031: the AUROC 0.691 → 0.722 step came with
+0.026 success, the 0.722 → 0.766 step with +0.002.

**"Hurts results?"** is answered against the D013 rule: the new CNN replaces E019 only if mean
per-location AUROC is higher, so the pipeline CNN can only stay the same or improve.

| # | Finding → adaptation | Evidence | Expected gain (estimate) | Cost | Hurts results? | **CNN /10** | **Pipeline /10** |
|---|---|---|---|---|---|---|---|
| **F1** | **Normal fine-tuning recipe:** encoder LR ~1e-4 (or 1e-4 / 1e-3 split), loss on logits (`BCEWithLogits` / `sigmoid_focal_loss`), per-location 1–99 % percentile scaling plus a fixed normalisation | SPOC and DAv2 recipes; H3, M2, M4 in `cnn_red_flags.md`; train/val gap 0.132 shows the decoder fits, the encoder barely moves | AUROC +0.00 to +0.03; success +0.00 to +0.01 | 1 run ≈ 4.6 h (E019 timing), same data | No (D013 guards) | **6** | **3** |
| **F2** | **Native-resolution input:** re-tile the existing orthos at **0.5 m** (one grid for all sites, 1024² input for the same 512 m tile) and keep the output on the 1 m label grid (stride-2 stem or pooled logits) | every working HiRISE system uses ≈ 0.25 m; our failures are missed hazards (E031 miss_small / erode families, 78 % of failures cross pixels scored < 0.5) | AUROC +0.00 to +0.04; success +0.00 to +0.03 (the most path-relevant item: it targets misses) | ~4× compute → **~15–18 h** per run on the RTX 3060 Ti; batch 4 + accumulation likely; new image tiles under a new `data/processed/` folder (no new data source) | No (D013 guards). Risk: DTM labels are smoother than the image, so the model may fit texture the label lacks | **5** | **4** |
| **F3** | **Auxiliary continuous target:** second head regressing the existing v3 `risk_npy` (continuous slope/20 and roughness/2 ratio) next to the binary mask | monocular height works partly (MADNet, DAv2 lunar); binary labels discard how close a pixel is to the 20° limit | AUROC +0.00 to +0.02; success +0.00 to +0.01 | same run as F1 (one head, one loss weight) | No (D013 guards) | **5** | **3** |
| **F4** | **Flip test-time augmentation** (average of identity, h-flip, v-flip, both). Flips are already in training | ensembles: our own ensemble +0.044 AUROC (E031); Lakshminarayanan et al. 2017 | AUROC +0.005 to +0.015; success ≈ 0 (the ensemble gave +0.002) | inference only, ~4× CNN time; graphs need rebuilding to use it | No | **6** | **1** |
| **F5** | **Checkpoint selection on mean per-location PR-AUC** (computed every 5 epochs already) instead of pooled PR-AUC | H1, H2: the pooled peak is a noise maximum dominated by 3 sites | may raise rare-site recall; may also **lower** the val number by removing the winner's-curse peak | free, inside F1/F2 runs | **Can lower the displayed val number** while being more honest about test | **4** | **3** |
| **F6** | **Illumination canonicalisation:** rotate each tile so the sun comes from one direction, or feed sun azimuth and incidence | Driver et al.: shadowed / low-visibility pixels are the worst; shading-to-slope physics (MarsFM shading loss); Polar AUROC 0.557 under low sun | uncertain; could help Polar | needs sun angles from the HiRISE PDS labels. Check whether they are on disk, otherwise this is new data (owner's call) | No (D013 guards) | **4** | **2** |
| **F7** | **Mars foundation encoder (MOMO HiRISE or merged ViT-B)** with a dense decoder | MOMO vs ImageNet: −0.01 to +0.04 mIoU on Mars tasks | AUROC −0.02 to +0.03 | full model rewrite (ViT plus UPerNet-style decoder), 8 GB GPU limits batch; external weights | No (D013 guards); high effort | **3** | **2** |
| **F8** | **Bigger or high-resolution-preserving CNN** (HRNet, U-Net with ResNet-50 / EfficientNet) | no evidence for image → geometric hazard; Claudet's benchmark is on DEM input; our 0.132 train/val gap says site shift, not capacity, is the limit | AUROC ±0.02 | new model code plus a run | No (D013 guards) | **3** | **2** |
| **F9** | **Driver-style uncertainty screening** (mark high-entropy pixels unsafe) | mIoU 52 → 66, safe-sensitivity 67 → 20 | raises mIoU mechanically; path success ≈ 0 (E027 already measured) | cheap | inflates a metric without a real gain; reviewers will notice | 7 for mIoU, **1** for AUROC | **1** |
| **F10** | **Fix the MAE stage (C1/C2) and pretrain on CTX** | MOMO Table 3: HiRISE-only MAE is below ImageNet on 5/5 tasks; CTX-only on 3/5 | ≈ 0 | 8–12 GPU h plus a fix | No, but wasted time | **2** | **1** |
| **F11** | **Predict a DTM, then threshold slope** (MADNet / DAv2 route) | best fine-tuned result: 5.76 m RMSE on 2 m lunar pixels; MADNet needs a reference DTM | negative to uncertain in one month | large (new model, new training) | likely worse than the current CNN | **2** | **2** |

**Not for results now:** label fixes (NoData ring M1, detrended roughness M3). They are correct
engineering, but they change the truth itself. Every downstream number would move, rare-site AUROC may
drop (4.9 % of Polar hazards are ring pixels), and no comparison with E019 would be like-for-like.

---

## 5. What I would do, if anything (owner's decision; D015 currently says no CNN rework)

- **One retrain that bundles F1 + F3 + F5** at the current resolution, about 4.6 h. Pre-register it as a
  new D-entry that reuses the **existing D013 acceptance rule** (higher mean per-location AUROC than
  E019; tie < 0.002 keeps E019), so no new bar is added. Seed 42, as E019.
- **Only if that run is accepted and time remains:** the F2 run at 0.5 m (~15–18 h). Its training budget
  is the same, and it is judged by the same rule against the better of E019 and the F1 run.
- **F4 (TTA)** can be added to whichever CNN wins. It costs no training, but by E031 it will not move paths.
- **Limit the candidates to these two, declared in advance.** Picking the best of many runs on the same
  7 val locations adds optimism (L12) that only the single test run would reveal.
- **If a CNN is accepted:** rebuild the graphs and repeat E026/E031 for the new map before the final test
  protocol (D040/E033). That is about 4 h for graphs plus the path runs.

**What to expect, plainly:** a better CNN by +0.02–0.04 AUROC is plausible. A large jump in path success
is not. E031 shows success follows *missed* hazards, and the maps the field can produce from a single
image still miss most small ones. The literature offers no method that closes the 0.458 → 0.764 gap from
the image alone.

---

## 6. Sources

**Search log.** WebSearch (standard and extended), 12 queries, 2026-10-30. Metadata checked via the
Crossref, OpenAlex and arXiv APIs. Full text opened where stated. A Semantic Scholar query hit its rate
limit (429).

| Source | Checked |
|---|---|
| Driver, Tomita, Ho, Tsiotras. Deep Monocular Hazard Detection for Safe Small Body Landing. AAS/AIAA SFM 2023. https://arxiv.org/abs/2301.13254 | HTML full text: architecture, labels, Tables 1–2 |
| Ono, Rothrock et al. Data-Driven Surface Traversability Analysis for Mars 2020 Landing Site Selection (JPL). https://www-robotics.jpl.nasa.gov/media/documents/Data-driven%20surface%20traversability%20analysis%20for%20Mars%202020%20landing%20site%20selection.pdf | PDF pp. 2–5: VGG16 FCN, 94.9 %, sparse labels, DEM slope, shadow rocks. Venue not stated in the PDF |
| Rothrock et al. SPOC: Deep Learning-based Terrain Classification for Mars Rover Missions. AIAA SPACE 2016. doi:10.2514/6.2016-5539 | reference list of the NOAH-H paper only |
| Woods, Karachalios, Petrocelli, Barrett, Balme, Joudrier. NOAH-H. i-SAIRAS 2020, paper 5080. https://www.hou.usra.edu/meetings/isairas2020fullpapers/pdf/5080.pdf | full PDF (8 pp.) |
| Barrett et al. NOAH-H … ExoMars Rover candidate landing sites. *Icarus* 371, 114701 (2022). doi:10.1016/j.icarus.2021.114701 | Crossref and OpenAlex abstract |
| Tao, Muller, Xiong, Conway. MADNet 2.0. *Remote Sens.* 13(21):4220 (2021). doi:10.3390/rs13214220 | Crossref and abstract; full text blocked (403 / size) |
| Tao et al. Jezero HiRISE MADNet DTM mosaic. *Earth Space Sci.* (2023). doi:10.1029/2023EA003045 | abstract only (accuracy figures in a search snippet are not used) |
| Chen, Wu, Liu. Mars3DNet. *Remote Sens.* 13(5):839 (2021). doi:10.3390/rs13050839 | Crossref only |
| Bauer et al. Adapting a Foundation Model for Lunar Surface Height Estimation. arXiv 2609.02448 (2026) | HTML: results, recipe |
| Osadnik, Gómez, Bohacek, Bahia. MCTED. arXiv 2509.08027 (2025) | HTML: Table 2 |
| Juston. MarsFM. arXiv 2609.21095 (2026) | abstract page |
| Purohit et al. MOMO. arXiv 2604.02719 (2026); https://github.com/kerner-lab/MOMO | HTML Tables 1–3; repo README (MIT, checkpoints) |
| Purohit et al. Mars-Bench. NeurIPS 2025 D&B, arXiv 2510.24010 | arXiv metadata |
| Fang et al. A Domain-Specific Vision Foundation Model for Mars. *JGR: ML & Computation* (2026). doi:10.1029/2025JH000827 | OpenAlex abstract |
| Claudet, Tomita, Ho. Benchmark Analysis of Semantic Segmentation Algorithms for Safe Planetary Landing Site Selection. *IEEE Access* 10:41766–41775 (2022). doi:10.1109/ACCESS.2022.3167763 | full text, §§ I–V.A (input = HiRISE DTM) |
| Tomita, Skinner, Ho. Bayesian Deep Learning for Segmentation for Autonomous Safe Planetary Landing. *J. Spacecr. Rockets* 59(6) (2022). doi:10.2514/1.A35104 | Crossref and search abstract |
| Moghe, Zanetti. A Deep Learning Approach to Hazard Detection for Autonomous Lunar Landing. *J. Astronaut. Sci.* doi:10.1007/s40295-020-00239-8 | accepted manuscript, pp. 1–3 |
| Lin et al. Focal Loss (arXiv 1708.02002); Chen et al. DeepLabV3+ (1802.02611); Wang et al. HRNet (1908.07919); Lakshminarayanan et al. Deep Ensembles (1612.01474) | arXiv metadata |

**Method support.** This review followed the literature-review skill from Kassis, T., Agarwal, V., He,
Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for
Research Agents.* arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065

**Limits of this review.**
- One reviewer, no second screener.
- No Scopus or IEEE search.
- Some full texts were blocked (MADNet 2.0, Mars3DNet).
- NOAH-H's exact backbone and split, and SPOC's venue, are unconfirmed.
- Every score and expected gain in §4 is a judgement. None is a measurement.
