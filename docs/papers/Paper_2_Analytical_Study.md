# Paper 2: the analytical study

**Working title:** *Where Does Route Safety Fail? A Controlled Study of Learned Hazard Maps, Graph Networks, Uncertainty and Planner Design for Mars Rover Routes*

**Scope:** everything we tried, positive and negative, from the first physics features to the final test: labels, CNNs, pretraining, foundation model, ensembles, native resolution, superpixel graphs, GNNs, uncertainty, edge costs, corridors, risk-averse costs, a learned judge, hazard buffers, map corruption, caution zones.
**Evidence cutoff:** 2026-11-25, experiments E001–E055, decisions D001–D051, issues K001–K036.
**Replaces:** `Paper_2_Hazard_Map_Evaluation.md`. What changed and why is in Appendix A. The final pipeline on its own is Paper 1.

| Tag | Meaning |
|---|---|
| `E…`, `D…`, `K…` | Entry in `docs/experiment_registry.md`, `decision_log.md`, `known_issues.md` |
| `[TEST]` / `[VAL]` / `[OOF]` | 14 test sites / 7 development sites / 26 training sites mapped by CNNs that did not see them |
| `[H]` | Historical, before the registry existed (May–September 2026). Older labels and splits, cannot be re-run from the current tree. Never mix with registry numbers |
| `[PH]` | Post-hoc, computed 2026-11-25 by `docs/papers/paper_analysis_readonly.py` |
| `[D]` | Derived by arithmetic from tagged numbers |

Intervals are 95 % percentile bootstraps over **sites** (2,000 resamples, seed 0) unless stated. With 7 sites the smallest two-sided Wilcoxon p is 0.0156 (K019).

---

## 0. The paper on one page

**Question.** A rover route is planned on a hazard map predicted from an orbital image. When the route crosses a real hazard, which part of the system is to blame, and which of the fixes people reach for actually help?

**Answer.** The map. Once the planner refines its coarse route at pixel level, 99.6 % of the gap to a true-map oracle is on the map side. Graph networks, uncertainty, cautious costs, learned route selection and hazard buffers recovered at most 2 percentage points of a 32–39 point gap, and some made routes worse. Pretraining, a Mars foundation model and ensembles did not improve the map beyond run-to-run noise. Which hazards the map misses matters more than how well it ranks pixels.

### 0.1 Findings in Google XYZ form (*accomplished X, as measured by Y, by doing Z*)

| # | Accomplished **X** | as measured by **Y** | by doing **Z** |
|---|---|---|---|
| F1 | Attributed route failures to the map and not the planner | Oracle − full-map search 0.386 and full-map − corridor 0.0016 on 194,820 test routes (E033) | Scoring every planner against an oracle that searches the DEM-truth map |
| F2 | Showed that attribution depends on the planner | Planner share 97 % with centroid polylines (E015), 0.4 % with pixel refinement (E033) | Repeating the decomposition after adding a corridor and pixel search |
| F3 | Found no gain from graph message passing | Node AUROC 0.918–0.920 for five GNN variants, 0.920 for an MLP, 0.921 for the CNN mean with no model; 18 runs (E017, E018) | Ablating residual output, anti-oversmoothing, edge features and soft targets over 3 seeds |
| F4 | Bounded what better edge costs could give | 23.1 % of the gap [14.8, 38.1] with **true** crossing costs, below the 25 % gate (E024) | Testing the ceiling on the true map before training any edge model |
| F5 | Found that better-calibrated uncertainty does not give safer routes | ECE 0.233 → 0.029 (E010), yet uncertainty costs change success by −0.06 to +0.001 (E015, E027, E044, E033) | Seed ensembles, a 5-CNN ensemble and MC dropout in additive and multiplicative costs |
| F6 | Measured the value of caution | +0.018 [0.009, 0.027] at best (E027) and +0.013 on test (E033) | Leave-one-site-out tuning of risk scaling against a pre-set 0.05 bar |
| F7 | Showed that choosing among routes has large headroom that a judge cannot reach | Truth-chosen ceiling +0.139 [0.075, 0.197]; GNN judge +0.008 [0.000, 0.015] at 13× the time (E029, E032) | Ranking 11 location-blind candidates per query with an MLP and a GATv2 judge |
| F8 | Showed that a buffer cannot reach hazards the map misses | +0.0003 for the train-chosen buffer; −0.026 for a margin covering ≥ 50 % of hazards at 7/7 sites, which marks 68 % of the tile (E034) | Split-conformal site-level calibration of a dilation margin |
| F9 | Showed that AUROC does not determine route safety | At equal AUROC 0.90, success 0.46 to 0.73 by error type (E031) | Planning on 18 controlled corruptions of the true map and 7 real CNN maps |
| F10 | Found no map gain from pretraining, a foundation model or fusion | Per-site AUROC 0.781 (ImageNet), 0.756 (MAE), 0.736 (MOMO ViT-B), fusions 0.769–0.782 (E035–E043) | Training each under one recipe with rules fixed first |
| F11 | Found that a standard fine-tuning recipe helps most | +0.059 [0.015, 0.120] per-site AUROC, 7/7 sites (E035) | Encoder LR ×10, loss on logits, auxiliary risk head, per-site model selection |
| F12 | Found a small, unconfirmed gain from 2× input resolution | Val success +0.021 [0.012, 0.027], 7/7 sites (E050); exploratory test +0.006 [−0.004, 0.019] (E053) | Training the same CNN on 1024-px inputs |
| F13 | Exposed how pooled AUROC misleads | A constant per site, with no image, scores pooled AUROC 0.769 (E012, K018) | Adding a location-prevalence baseline |
| F14 | Quantified part of the label noise floor | 3.5 % of test pixels lie within 10 % below the limit, equal to 27 % of the hazard pixels (E047); a 5 px shift of the true map lowers its own AUROC to 0.851 (E031) | Near-threshold counting and shift corruption |
| F15 | Found that image-only physics proxies carry no signal | AUROC 0.48; hazard mean 0.1252 against safe mean 0.1242 `[H]` | Training-free Sobel, roughness and LoG proxies against DEM truth |
| F16 | Found that our first self-supervised stage had trained nothing | 174 of 174 backbone tensors without gradient (K035) | Auditing a stage whose loss curve looked healthy |

### 0.2 One-sentence claim

Across 50 Mars sites, pixel-level refinement removes almost all planning loss, so route safety on predicted orbital maps is limited by which hazards the map misses, and none of the planner-side or graph-side remedies we tested recovers more than about 2 of the 32–39 points that separate predicted-map routes from a true-map oracle.

---

## 1. Abstract (draft)

> Orbital hazard maps are predicted from images and then used to plan rover routes, but maps are scored on pixels and planners are scored on maps assumed correct. We ask where route failures come from and which remedies help. On 50 Mars HiRISE sites with hazards derived from stereo elevation models, we plan routes on predicted maps, score them on measured hazards, and compare with an oracle that plans on the true map. With centroid-based graph planning, 97 % of the excess cost is due to the planner. After one-ring corridor refinement at pixel level, 99.6 % of the safety gap is due to the map (0.386 of 0.387 on 194,820 test routes). We then test the usual remedies under decision rules fixed in advance. Physics-aware graph attention with five variants does not beat the CNN mean or an MLP. True crossing costs on a superpixel graph recover only 23 % of the gap. Calibrated uncertainty, cautious costs, a learned corridor judge and conformal hazard buffers raise success by at most 2 points, and some lower it. Controlled map corruptions show that success depends on error type: at AUROC 0.90 it ranges from 0.46 to 0.73, and removing hazard blobs below 16 pixels from the true map is enough to lower it from 0.76 to 0.47. Self-supervised pretraining, a Mars foundation model and ensembles stay within run-to-run noise of a small ImageNet-initialised CNN. Labels near the slope limit and few-pixel misregistration set part of the floor. The results argue for route-level evaluation of hazard maps and for perception that targets small missed hazards.

**Keywords:** planetary rovers, hazard mapping, planner-centric evaluation, graph neural networks, negative results, uncertainty, HiRISE.

---

## 2. Motivation

**The original idea.** This project set out to build a physics-aware graph neural network for rover navigation: superpixels as nodes, terrain similarity in the attention, uncertainty in the planner. Each part is reasonable and each appears in the literature. The motivation for this paper is what happened when every part was held to a control it could fail.

**Three gaps made the controls necessary.**

1. **Pixel scores are the wrong endpoint.** The rover does not drive a pixel map. A map can rank pixels well and still miss the one ridge every route must cross.
2. **System papers report the whole and rarely the parts.** When a pipeline with a CNN, a graph, a GNN, uncertainty and a planner works, the reader cannot tell which component earned it. When it fails, neither can the authors.
3. **Negative results on these components are scarce.** Message passing, MC dropout and uncertainty penalties are often adopted because they sound right for safety.

**What we want from the paper.** Not a better number. A measured account of where safety is lost on predicted orbital maps, so that the next project spends its effort there.

**The operational setting** is that of Paper 1: strategic routes over hundreds of metres, planned on orbital imagery, with onboard sensing for sub-metre hazards. Stereo elevation models cover little of Mars ("less than 1 or 2 percent" [P1]), so a map from one image is sometimes all there is. Do not motivate the work by slow onboard driving: Perseverance's autonomous speed is limited by its wheel motors, not by computing [P2].

---

## 3. Research questions

| RQ | Question | Section | Answer |
|---|---|---|---|
| RQ1 | How well does a CNN predict DEM-derived hazards at unseen sites, and how should that be measured? | §6, §7 | Per-site AUROC 0.712 on test; pooled AUROC is inflated |
| RQ2 | Can a graph network improve the map or the route? | §8 | Not in any variant tested |
| RQ3 | Is the loss in the map or in the planning abstraction? | §9 | Abstraction without refinement, map with it |
| RQ4 | Do planner-side remedies (edge costs, caution, uncertainty, learned selection, buffers) recover the loss? | §10 | ≤ 0.02 of 0.32–0.39 |
| RQ5 | Which map errors cost routes? | §11 | Missed small hazards and shifts; not AUROC as such |
| RQ6 | Do pretraining, foundation models, ensembles or resolution improve the map? | §7 | Recipe yes, the rest within noise; resolution open |
| RQ7 | What do labels, registration and metrics themselves limit? | §5, §12 | A measurable floor |

**Contributions.**

1. A planner-level evaluation of learned orbital hazard maps on DEM truth, with the oracle gap split into map and abstraction parts, and the demonstration that the split depends on the planner.
2. A controlled negative result for physics-aware GATv2 refinement, with leakage controls, an MLP control and a no-model baseline.
3. Upper bounds measured **before** building: true-map edge costs, oracle-path corridors, truth-chosen route selection.
4. A map-corruption study linking error type to route safety at matched AUROC.
5. Data-quality findings that change conclusions: site-prevalence inflation, misregistration, failed DTMs, near-threshold mass.
6. A decision log (D001–D051, of which D048 exists only as a draft) with most rules fixed before the run, including the bars we failed.

---

## 4. Related work, comparison and gaps

### 4.1 Hazard and terrain maps from images

| Work | Input → target | Split | Their result | Ours | Comparable? |
|---|---|---|---|---|---|
| **Driver et al. 2023** [P3] | image → DTM slope and roughness hazard, asteroid Bennu | held-out site | mIoU 52.1 (65.8 with uncertainty screening, safe sensitivity 20 %) | test mIoU 56.2 pooled, 49.0 site mean | **Closest.** Same range; other body and scale, and about 60 % hazard prevalence (derived) against our 13.5 % |
| SPOC / Ono et al. [P4, P5] | HiRISE → terrain classes | not site hold-out | 94.9 % accuracy | – | No: visible classes; slope from stereo |
| NOAH-H [P6] | HiRISE 25 cm → 14 classes | not described as site-disjoint | mIoU > 70 % (> 90 % merged) | – | No |
| Ghilardi & Furfaro 2023 [P7] | simulated lunar images → slope and roughness | random | IoU about 80 % at best | – | No: synthetic, shared terrain |
| Claudet et al. 2022 [P8]; Tomita et al. 2022 [P9]; Moghe & Zanetti 2020 [P10] | DEM or lidar → hazard | – | – | – | No: geometry is the input |
| MADNet 2.0 [P11]; Bauer et al. 2026 [P12]; MCTED [P13] | image → height | – | 5.76 m RMSE after fine-tuning on 2 m lunar pixels [P12] | – | Predicting height first is far from 20° slope accuracy |
| MOMO 2026 [P14] | Mars foundation model | benchmarks | −0.01 to +0.04 mIoU over ImageNet | MOMO on our task 0.736 vs 0.781 AUROC | Same model, our task |

### 4.2 Graph learning

| Finding in the literature | Source | Our result |
|---|---|---|
| Simple models plus label propagation often match GNNs | Correct & Smooth [P15] | MLP ties every GNN (E018) |
| Many GNNs lose to MLPs when neighbours differ in label | Zhu et al. 2020 [P16] | Hazard borders are such places |
| Linearised GCNs match deep ones | SGC [P17] | Layer-2 cosine similarity ≥ 0.999 (E002–E004) |
| GATv2 attention; initial residuals against oversmoothing | [P18]; GCNII [P19] | Used; anti-oversmoothing reaches level, not gain |

### 4.3 Planning on predicted or uncertain maps

| Work | Relation |
|---|---|
| Philion et al. 2020 [P20] | Planner-centric evaluation in driving; the principle we use |
| URA\* 2023 [P21] | CNN traversability from aerial images, uncertainty-aware planning on Earth; the closest pattern. Read in full before claiming any gap |
| SPACER 2025 [P22] | Costmaps scored by planning regret on aerial maps |
| Xie et al. 2025 [P23] | Names path planning on predicted risk as the direct test for Mars costmaps, then scores fixed routes instead |
| SuReNav [P24], NNPP [P25], HOPHY [P26], HPA\* [P27] | Abstraction and corridors on known maps |
| Lamarre & Kelly [P28], Endo et al. [P29] | Uncertain traversability in planetary planning |
| COPPOL [P30], Perceive With Confidence [P31] | Conformal hazard coverage for navigation; closest to our buffer study |
| MarsPlanBench [P32], Muñoz et al. [P33] | Planner benchmarks and metrics on true Mars maps |

### 4.4 The gaps

1. **No study found** plans on a *learned orbital* hazard map of Mars, scores routes on DEM truth, and separates map error from abstraction loss. URA\* and SPACER are the nearest on Earth, so the claim must stay this narrow.
2. **Uncertainty-aware planning** is usually shown to help on simulated or self-generated uncertainty. We found few reports of a neutral result with a ceiling measured beside it.
3. **GNN-on-superpixel pipelines** rarely report the no-message-passing and no-model controls together.
4. **AUROC is used as a proxy for usefulness** without a link to routes.

**Wording.** These searches were targeted, one reviewer, not systematic, without Scopus or IEEE Xplore. Write "we did not find", not "first".

---

## 5. Data, labels and what is wrong with them

### 5.1 Sources and splits

50 HiRISE stereo DTMs with orthoimages [P34, P35], seven terrain groups, split by site.

| Split | Sites | Tiles | Note |
|---|---|---|---|
| Train | 29 → **26 used** | 19,075 → **16,345** | minus `Volcanic_006712` (1,582), `Canyon Walls_067718` (771), `Canyon Walls_036307` (377) |
| Validation | 7 | 3,820 | one per terrain group; includes the misregistered `Canyon Walls_059382` |
| Test | 14 | 9,741 | two per terrain group; two misregistered |

The figure "27 initial DEM products" in the first draft is wrong: it is 50 (29 + 7 + 14).

Images are warped to the DTM grid (GDAL, bilinear, with CRS repair where the browse image and DTM disagree) and cut into 512 × 512 tiles, stride 256, at most 10 % NoData. 35 DTMs are about 1 m per pixel and 15 about 2 m (K003). Tiles overlap by 50 %, so tiles are not independent.

### 5.2 Hazard rule

$$
h^*=\mathbf 1[\theta\ge20^\circ\lor\rho\ge2.0\text{ m}],\quad \theta=\arctan\lVert\nabla z\rVert\ \text{(central differences)},\quad \rho=\mathrm{std}_{7\times7}(z),\quad r^*=\mathrm{clip}\big(\max(\tfrac{\theta}{20},\tfrac{\rho}{2}),0,1\big)
$$

NoData is excluded. This is a proxy, not traversability.

**How we got here (K001, D001–D007).** The project first had **four disagreeing rules**: labels clipped from 30° and 3.0 m with truth at 0.7 (about 21° or 2.1 m), an evaluation mask at 15° or 1.0 m, and two unread configurations. The old mask flagged 1.5 to 3 times more pixels than the training truth. One rule now feeds every stage. Validation prevalence moved by as much as 47.7 % → 33.0 % (Canyon Walls). NoData had also been filled with 0.05 and averaged into node labels (K002).

**Sensitivity** (E014). Across slope limits of 15, 20, 25 and 30° the GNN-versus-baseline conclusion does not change. Roughness changes almost nothing. It is not detrended, so a smooth 20° plane already scores about 0.73 m (K021).

### 5.3 Registration and DTM failures

| Problem | Evidence | Handling |
|---|---|---|
| `Canyon Walls_059382` (val) shifted −13 to −19 px in columns | 12 of 12 tiles; applying the shift raises correlation 0.31 → 0.52 (E011, K016) | kept, every result with and without it |
| `Canyon Walls_074900` (about 10 px), `Valleys_029246` (about 16 px) on test | all 14 sites checked; 12 within 3 px (K034) | kept, sensitivity row (D042) |
| Three train DTMs with no real topography | hillshade shows stereo noise or flat facets (K022, D010, D011) | excluded from training |
| Interpolation facets, salt-and-pepper slope | label audit of 50 validation tiles: 35 right, 10 unclear, 5 wrong (K017, K023) | disclosed; labels unchanged |

The audit: the owner reviewed 5 tiles and 3 locations, the rest was AI-assisted. Say it this way.

### 5.4 Label noise floor

Pixels just **below** the limit ($0.9\le r^*<1$, slope 18–20° or roughness 1.8–2.0 m) are 2.55 % of valid validation pixels and 3.53 % of valid test pixels (E047). That equals 17 % and **27 %** of the hazard pixels, and 46–77 % at five rare-hazard test sites (Gullies_025322 0.77, Polar_049106 0.62, Volcanic 0.50–0.51, Dunes_023106 0.46). A 10 % error in slope or roughness can therefore relabel a large share of the hazard class. Test is more borderline than validation, which is one reason for the validation-to-test drop. The hazard side cannot be measured because $r^*$ is capped at 1, and per-pixel DTM error was not measured.

### 5.5 Leakage controls

- Site-disjoint splits; the manifest reader refuses rows from another split.
- Superpixels are placed from the CNN map and image only. A default that used the DEM was found and removed (K029, D017). Checks refuse leaky graphs.
- Earlier checkpoints selected on test were found and dropped (E001).
- **Train features were in-sample.** The CNN scores 0.854 per-site AUROC on its training sites and 0.722 on validation (E023). Out-of-fold maps bring train to 0.683 (E025), so training-side planner studies use fold CNNs that did not see the site.

---

## 6. How to score a hazard map

### 6.1 Pooled AUROC is inflated (F13, K018)

| Scorer, 7.8 M validation pixels | Pooled AUROC | Pooled PR-AUC |
|---|---|---|
| Site hazard share, no image | **0.769** | 0.292 |
| Texture logistic regression | 0.656 | 0.285 |
| July CNN | 0.837 | 0.582 |

(E012.) A scorer that knows only the site beats image texture and comes within 0.07 of the CNN. **Primary metric: unweighted mean of per-site AUROC.** Report PR-AUC with prevalence. Report pooled scores second.

### 6.2 Accuracy is worse than useless here

At p ≥ 0.5 on test (E033): accuracy 0.845 against 0.865 for "everything safe". mIoU 0.562 pooled, 0.490 site mean. Hazard precision 0.432, recall 0.466 (0.330 site mean). Four validation sites had 3–16 % hazard recall (E028, earlier CNN).

### 6.3 Route score

Definitions as in Paper 1: hazard-free success, tolerance at 5 and 10 m, hazard length, relative regret, gap split. 20 pairs per tile, both ends safe, ≥ 200 px apart. The first evaluation used one pair per tile and scored centroids only (K010), which could not separate planners.

### 6.4 Statistics

Site bootstrap; paired differences on the same resample; Wilcoxon over sites with its floor; pooled and site-mean values both given. Seven validation sites were used for nearly every choice. No multiple-comparison correction was applied across the study. Read isolated p values near 0.05 as weak.

---

## 7. Perception: what we tried and what moved (RQ1, RQ6)

### 7.1 Stage 0 of the story: physics without learning `[H]`

The first design predicted hazard from image physics: $H=0.40S+0.30R+0.30D$ with Sobel gradient, local deviation and Laplacian of Gaussian.

| Test | Result |
|---|---|
| AUROC vs DEM hazard, 200 tiles | **0.482** (redesigned version 0.477) |
| Mean on hazard vs safe pixels | 0.1252 vs 0.1242 |
| A "recall of 0.987" | artefact: inverted signs and threshold 0.30, which marks almost everything; mIoU fell 0.331 → 0.260 |
| Adaptive fusion with the CNN (1,617 parameters) | recall 0.6925 → 0.6951; the gate gave the CNN 96–98 % of the weight |

**Reading.** Single-image gradients record albedo and illumination, not height. The stages were removed. *Source:* `docs/archive/STAGE2_EVALUATION_REPORT.md`. One line there calls the backbone ResNet-50, which contradicts the code (MobileNetV3-Large). Do not repeat it.

### 7.2 CNN architecture and recipe

DeepLabV3+ / MobileNetV3-Large, 11,722,225 parameters, 1×512×512 in and out [P36, P37]. Focal loss ($\alpha$ 0.75, $\gamma$ 2) [P38] plus 0.01 total variation. Flips, ±15° rotation, ±20 % brightness and contrast, noise.

| CNN | Change | Per-site AUROC [VAL] | Pooled AUROC / PR-AUC | Status |
|---|---|---|---|---|
| July | legacy labels, all sites | 0.691 | 0.837 / 0.582 | superseded |
| Head refit (3 seeds) | last layer on v3 labels | – | pooled −0.007 ± 0.006 | not used (E016) |
| **E019** | v3 labels, clean sites, encoder LR 1e-5 | 0.722 | 0.833 / 0.573 | accepted by rule D013 |
| OOF folds 0–3 | E019 on ¾ of the sites | 0.699 / 0.767 / 0.719 / 0.762 | – | training features |
| 5-CNN mean | E019 + folds | 0.766 | – | E031 |
| **A (final)** | recipe v2, ImageNet | **0.781** | 0.853 / 0.598 | pipeline CNN (D043) |
| B | recipe v2, MAE v2 encoder | 0.756 | 0.808 / 0.545 | ablation (E039) |
| MOMO ViT-B/16 + UNetFormer | Mars foundation model, fine-tuned | 0.736 | 0.800 / 0.533 | E041, E043 |
| A + MOMO, mean / logit / max | fixed fusions | 0.774 / 0.772 / 0.776 | 0.846 / 0.591 (mean fusion) | not eligible |
| A + B, mean / logit / max | control | 0.780 / 0.782 / 0.769 | 0.845 / 0.595 (logit fusion) | control |
| Native 1024, epoch 38 (registered) | 2× input | 0.803 | 0.821 / 0.585 | E048, E049 |
| Native 1024, epoch 8 (exploratory) | chosen on pooled PR-AUC | 0.822 | 0.884 / 0.650 | E053 |

**Noise.** Four fold models with one recipe span 0.699–0.767. Single-seed differences under about ±0.03 cannot be told from noise.

**E019 (XYZ).** *Raised per-site AUROC by 0.031 [−0.043, 0.112], by retraining on one hazard rule and clean sites.* The gain is almost all Polar (0.325 → 0.557); without Polar it is −0.0025. Gullies fell 0.791 → 0.647 (K027). It was accepted because the rule was fixed first, and this caveat must be printed with it.

**A, recipe v2 (XYZ).** *Raised per-site AUROC 0.722 → 0.781 (+0.059 [0.015, 0.120], 7/7 sites, p 0.0156), by four changes: encoder LR 1e-5 → 1e-4, focal loss on logits, auxiliary regression of $r^*$ (weight 0.1, set by a gradient-balance rule on training batches), and selection on per-site PR-AUC.* The changes were not separated.

$$
\mathcal L=\mathcal L_{\text{focal}}(\text{logit},h^*)+0.01\,\mathrm{TV}(q)+0.1\,\mathrm{BCE}(\text{logit}_{aux},r^*)
$$

**Test map scores of A** (E052): per-site AUROC 0.712 [0.653, 0.766], from 0.540 to 0.892; pooled 0.808; PR-AUC 0.269 against 0.121 random. Validation 0.781 [0.713, 0.848]. Without misregistered sites: 0.732 test, 0.808 validation.

| Test site | AUROC | PR-AUC | Hazard share | | Test site | AUROC | PR-AUC | Hazard share |
|---|---|---|---|---|---|---|---|---|
| Canyon Walls_074396 | 0.691 | 0.625 | 0.408 | | Gullies_025322 | 0.703 | 0.244 | 0.084 |
| Canyon Walls_074900* | 0.540 | 0.160 | 0.129 | | Polar_023009 | 0.556 | 0.074 | 0.063 |
| Craters_010245 | 0.777 | 0.304 | 0.126 | | Polar_049106 | 0.544 | 0.015 | 0.011 |
| Craters_089104 | 0.807 | 0.426 | 0.124 | | Valleys_002814 | 0.862 | 0.445 | 0.093 |
| Dunes_020135 | 0.892 | 0.266 | 0.029 | | Valleys_029246* | 0.651 | 0.324 | 0.175 |
| Dunes_023106 | 0.738 | 0.077 | 0.030 | | Volcanic_060706 | 0.747 | 0.091 | 0.032 |
| Gullies_005943 | 0.684 | 0.578 | 0.382 | | Volcanic_064700 | 0.782 | 0.140 | 0.013 |

### 7.3 Self-supervised pretraining

**MAE v1 trained nothing (F16, K035).** 200 epochs on 17,298 CTX tiles, with a healthy loss curve 0.688 → 0.351. The backbone output was discarded, so 174 of 174 backbone tensors had no gradient and the checkpoint equals ImageNet weights bit for bit. Each masked patch was also rebuilt from its own embedding: replacing every **other** patch with noise changed the prediction by 0.000. The loss matches per-patch PCA (0.337). Every early result described as MAE-pretrained was ImageNet-initialised. No measured number changes. The method claim is withdrawn.

**MAE v2 (XYZ).** *Trained the encoder for real, with reconstruction loss 0.891 → 0.782 and encoder drift 0.0007 → 0.044 over 200 epochs (E037), by dense masking of 32-px patches (60 %) with skip-connected decoding.* Downstream it scored 0.756 against 0.781 for ImageNet (E039). One seed each, inside the noise band: **no gain**, not proven harm. MAE [P39]; convolutional masked modelling [P40].

### 7.4 Foundation model and fusion (E041, E043, D045)

MOMO ViT-B/16 [P14] with a UNetFormer decoder [P45], fine-tuned 15.6 h. Alone 0.736 (−0.046 [−0.117, 0.016]). Three fixed fusions with A were all below A. The control that fuses A with B is higher for the mean and logit rules (0.780 and 0.782 against 0.774 and 0.772) and lower for the maximum (0.769 against 0.776), so "MOMO adds something a second CNN does not" is **not** supported. Disagreement $|p_A-p_{MOMO}|$ predicts A's errors with AUROC 0.599, against 0.776 for A's own confidence. Possible leak: MOMO's pretraining may include our sites, which cannot be checked.

### 7.5 Native resolution (E048–E050, E053)

*Raised validation hazard-free success 0.397 → 0.418 pooled and by 0.021 [0.012, 0.027] in the site mean (7/7 sites, p 0.0156), by feeding 1024-px inputs at twice the DTM resolution, at 2–3× the CNN time.* Per-site AUROC rose 0.022 [−0.0006, 0.057] while pooled AUROC fell 0.032.

On test only the **epoch 8** checkpoint was run, on 13 sites, outside the registered selection. Success 0.381 against 0.375 on the same sites (+0.0057 [−0.0036, 0.0193], 6/13, p 0.735). It is the one perception direction with a consistent positive sign, and it is not confirmed. A stayed the final CNN (D049).

**Disclose:** the D048 draft was not entered in the decision log before training; E053 has no decision entry; epoch 8 is the maximum of 53 epochs on pooled PR-AUC; `Gullies_005943` was excluded because its image is only 1 m.

### 7.6 Is there a plateau?

| Evidence | Strength |
|---|---|
| Three initialisations, two architectures, two fusion partners land in 0.736–0.782 | strong at this resolution |
| Models that disagree by pixel still do not improve each other | moderate |
| Near-threshold label mass and shift sensitivity (§5.4, §11) | strong, measured |
| Train per-site AUROC 0.854 vs validation 0.722 | moderate: site shift, not capacity |
| Native resolution moved per-site AUROC to 0.803–0.822 | against a hard ceiling |

**Claim:** with one HiRISE image on the 1–2 m grid and these labels, we saw no gain from architecture, pretraining or fusion beyond noise. **Do not claim an upper bound.**

---

## 8. Graph networks: the negative result (RQ2)

### 8.1 Graph and model

Superpixel nodes with 11 features: centroid (2), image Sobel S, image roughness R, LoG D, mean CNN hazard, area, intensity mean and std, hazard flag, hazardous-neighbour count. Edges: 5 nearest neighbours in $0.5\,d_{\text{space}}+0.5\,d_{\text{texture}}$, plus bridges. **S and R are image texture, not DEM slope.**

Physics-aware GATv2 [P18], two layers, 4 heads, residual feed-forward block:

$$
e_{ij}=a^\top\mathrm{LeakyReLU}\big([Wx_i\,\Vert\,Wx_j]\big)+\lambda\,e^{-|S_i-S_j|-|R_i-R_j|},\qquad \alpha_{ij}=\mathrm{softmax}_j(e_{ij}),\qquad \hat p_i=\sigma(\cdot)
$$

Node truth: at least half of the valid pixels are hazards. Training: BCE, Adam 1e-3, 100 epochs, seeds 42, 123, 7.

### 8.2 Result (E017, E018, `[VAL]`, 735,447 nodes, July CNN)

| Model | Node AUROC, mean ± std | Δ vs CNN mean | PR-AUC | Route success | Hazard metres |
|---|---|---|---|---|---|
| **CNN superpixel mean (no model)** | **0.9208** | – | **0.8367** | 0.2995 | **63.0** |
| MLP, no message passing | 0.9197 ± 0.0006 | −0.0011 | 0.8356 | 0.3027 | 66.0 |
| Physics GATv2 (reference) | 0.9187 ± 0.0006 | −0.0021 (p 0.031) | 0.8335 | 0.3030 | 65.0 |
| + residual output | 0.9189 ± 0.0003 | −0.0019 | 0.8346 | 0.3028 | 64.7 |
| + anti-oversmoothing | 0.9200 ± 0.0016 | −0.0008 | 0.8319 | 0.3011 | 66.5 |
| + edge features | 0.9194 ± 0.0003 | −0.0014 | 0.8304 | 0.3017 | 66.8 |
| + soft target | 0.9181 ± 0.0006 | −0.0027 | 0.8298 | 0.3039 | 64.6 |

*Accomplished: a controlled null. Measured: no variant beats the no-model baseline, the MLP ties the best GNN, success rises by 0.002–0.004 with 1.6–3.7 m **more** hazard length. By: 18 runs under one protocol.*

- Earlier test evaluation (E005, legacy labels): GNN 0.8354 ± 0.0010 vs 0.8438. GNN MAE 0.266 vs 0.173, partly because it was trained with BCE and scored on continuous risk (K006).
- **Oversmoothing:** layer-2 cosine similarity ≥ 0.999; anti-oversmoothing lowers layer 1 to 0.89–0.94 and recovers "level" only. Many models select epochs ≤ 8.
- **Physics weight:** the learned $\lambda$ stayed near zero in layer 1 (−0.026 to −0.047, E002–E004).
- **Leak removed:** with out-of-fold maps the reference GNN reached 0.9106 against 0.9099 (one seed; the other 8 runs were stopped, D025).
- **New CNN:** the node baseline moved 0.9208 → 0.9099 because the map changed, not the partition (2 × 2 test, E022).

### 8.3 Implementation caveats that weaken the null (print them)

| Issue | Effect |
|---|---|
| Physics attention is physical in layer 1 only; layer 2 indexes hidden units (K012) | the proposed mechanism was half-implemented in the reference |
| No self-loops in the reference GNN (K032) | a node's own CNN score reaches it only through attention |
| KNN edges join non-touching superpixels: 61 % of stored edges, 69 % of path steps (E024) | the graph jumps over terrain |
| MC dropout never sampled attention dropout (K011) | understated variance |
| Config names a loss the code does not read (K013) | documentation |

The anti-oversmoothing variant fixes the first two and still only ties the MLP. The honest claim is "**this family of node-level GNNs adds nothing to CNN features on these graphs**".

### 8.4 Why

The CNN mean inside a superpixel is already a local smoother, and the other features come from the same image. Message passing can re-smooth, but it has no new information. The literature predicts this (§4.2).

---

## 9. Map or planner? (RQ3)

### 9.1 A planner bug first (E007, E008, K007)

*Restored optimality from 4/50 to 50/50 graphs, by putting the A\* heuristic in the units of the edge cost.* The legacy heuristic overestimated by a median of 166× and made A\* a greedy search that mostly ignored the map. Success +0.010, about 10 % fewer hazard pixels. All earlier path comparisons were affected.

$$
h(n)=c_{\min}\frac{\lVert n-g\rVert}{L},\qquad c_{\min}=\min_{(i,j)}\frac{C(i,j)}{\lVert i-j\rVert/L}
$$

### 9.2 The planner looked like the bottleneck (E015, `[VAL]`)

| Planner | Success | Hazard metres | Median relative regret |
|---|---|---|---|
| Pixel oracle, true map | 0.715 | 15.8 | 0 |
| Superpixel centroids, **true** map | 0.318 | 56.7 | 1.70 |
| Superpixel centroids, CNN map | 0.300 | 63.0 | 1.84 |
| Superpixel centroids, GNN map | 0.303 | 64.4 | 1.78–1.80 |

Planner share of regret 0.972 [0.904, 0.998]. The natural reading was "fix the graph", and we spent the next phase there.

### 9.3 Ceiling for better edges (E024, D021–D023, true map)

| Planner | Success | Gap recovered |
|---|---|---|
| (i) KNN edges, node means | 0.320 | 0 |
| (ii) touching edges, node means | 0.347 | 6.8 % |
| (iii) touching edges, **true** crossing cost | 0.411 | **23.1 % [14.8, 38.1]** |
| (v) portal geometry | 0.411 | 23.0 % |
| any of these + corridor pixel search | 0.701–0.707 | **96–98 %** |

The gate asked for 25 %. Edge models were **not trained**. Topology gives +0.027, costs +0.064, geometry 0, refinement +0.296. The polyline through centroids is the limit, and no edge cost removes it. (Theta\* was started and stopped for compute; not a result.)

### 9.4 Refinement moves the loss to the map (E026, `[VAL]+[OOF]`, 33 sites, predicted map)

| Planner | Success |
|---|---|
| Superpixel polyline only | 0.307 |
| 0- / 1- / 2-ring corridor | 0.350 / 0.356 / 0.357 |
| Full-tile pixel search | 0.358 |
| Oracle-path corridor, predicted costs inside | 0.376 |
| Uniform grid, 1 ring | 0.357 |
| Oracle | 0.712 |

The 1-ring corridor loses 0.0013 [0.0007, 0.0019] against full search. Even an oracle-placed corridor adds only 0.018 [0.013, 0.024], so a **learned corridor was not trained**. Of failed full-map routes, 77.8 % cross hazards predicted below 0.5, and about 22 % cross hazards the map flags, which is a cost-model effect.

### 9.5 Final test (E033)

| | Success [CI] | Site mean |
|---|---|---|
| Straight | 0.274 [0.134, 0.398] | 0.244 |
| Corridor | 0.329 [0.174, 0.460] | 0.296 |
| Full map | 0.331 [0.175, 0.461] | 0.298 |
| Oracle | 0.716 [0.548, 0.866] | 0.748 |

Map side +0.3857 [0.2785, 0.5184] `[PH]`, abstraction +0.0016 [0.0005, 0.0030] `[PH]`. 85.5 % of failed full-map routes cross hazards predicted below 0.5 `[PH]`. Planning closes 12.5 % of the straight-to-oracle gap and breaks 15.9 % of easy pairs.

**Lesson (F2).** The same data supports "97 % planner" and "99.6 % map" (a share of regret and a share of the success gap). Both are true of the planner they were measured with. **An attribution is a statement about a pipeline, not about a problem.** Print the two side by side.

### 9.6 Efficiency (E030, E033, E054, E055)

3.3× against compiled Dijkstra on test; 1.66× [1.48, 1.94] in expansions against A\* on validation with an earlier CNN (pre-set bar 2.0×, not met, D035). On the final system and the test split, with one compiled C engine, the A\* ratio is 1.58× [1.50, 1.68] in expansions and 1.58× [1.50, 1.69] in time (E055; validation 1.57× and 1.53×, E054). Break-even is 29 routes per tile against compiled full-map A\*, 8 against compiled Dijkstra and 5 in the skimage engine.

**Lesson.** Two findings that a Dijkstra-only comparison hid. First, compiled full-map A\* (10.0 ms) is faster than the corridor search we shipped (12.0 ms), so the search implementation (3.7× on the same full map, engine and heuristic together) matters more than the corridor (1.6×). Second, the corridor only pays back its preprocessing after about 29 routes per tile. An efficiency claim has to be made against the strongest engine, and with the per-tile cost included. Details in Paper 1.

### 9.7 Adaptive against uniform (E026, E045)

Equal at matched size: between −0.0012 and +0.0002 over a 6× node range. The shipped ×0.5 partition is not refined on 73.1 % of test tiles `[PH]`.

---

## 10. Planner-side remedies (RQ4)

Reference: success about 0.387–0.389 at `base` on the 38,200-pair validation subset, oracle 0.715.

| Remedy | Pre-set bar | Best result | Verdict |
|---|---|---|---|
| Multiplicative uncertainty penalty, coarse graph (E015) | – | −0.0003 to −0.0008; hazard length +0.1 to +0.5 m | no help |
| Risk scaling ×1.5–6 (E027) | +0.05 | 0.399 (+0.010) | below bar |
| 5-CNN ensemble mean (E027) | +0.05 | **0.407 (+0.018 [0.009, 0.027])**, 6/7 | below bar, interval > 0 |
| Ensemble UCB, $\kappa$ 0.5–8 | +0.02 over the mean family | −0.018 [−0.030, −0.006] | hurts at large $\kappa$ |
| MC-dropout UCB | reported | ≈ UCB | none |
| Best of 21 candidates, chosen **with truth** (E029) | ≥ +0.03 | **0.527 (+0.139 [0.075, 0.197])** | ceiling only |
| GNN judge (E032) | ≥ +0.02 | 0.395 (+0.008 [0.000, 0.015]) | below bar |
| MLP judge | reported | 0.398 (+0.010) | ≥ GNN |
| Fixed ×4 chosen on train | reported | 0.399 (+0.011 [0.001, 0.021]) | matches the judge with no model |
| Buffer, train-chosen (E034) | descriptive | +0.0003 [−0.0004, 0.0011] | none |
| Buffer, calibrated to 50 % coverage (E034) | descriptive | −0.026 [−0.052, −0.008] | harms |
| `safe` ×4 on **test** (E033) | descriptive | +0.013 [0.004, 0.023], routes 12.5 % longer | small gain |
| `unc` on **test** (E033) | descriptive | −0.0004 [−0.0017, 0.0007] | none |
| Uncertainty-gated refinement | evaluated on paper | a perfect trigger gives 0.708 vs 0.707 on the true map, with 30–39 % less time | not built |

### 10.1 Uncertainty is better calibrated and still not useful (E010, E018)

| Source | ECE raw / temperature (leave-one-site-out) | AUROC for wrong nodes | AUSE |
|---|---|---|---|
| CNN mean | 0.233 / 0.158 | – | – |
| 3-seed GNN ensemble | **0.029 / 0.020** | **0.803** | **0.0273** |
| MC dropout, 10 passes | 0.040 / 0.020 | 0.785 | 0.0320 |

The original penalty (variance > 0.3) never fired on any of 1.83 M test nodes, because the maximum variance was 0.024 (E005). With anti-oversmoothing, per-site mean uncertainty correlates with per-site AUROC at −0.89 (p 0.007, n 7): high where the map is weak. A site-level signal exists. A route-level one was not found. MC dropout [P41], ensembles [P42], temperature scaling [P43].

$$
r_{UCB}=\mathrm{clip}(\mu+\kappa\sigma,0,1),\qquad C'=C\,(1+k\,\bar u)
$$

At matched $m=1$ the UCB term changes success by −0.0009 at $\kappa=0.5$. Not tested: UCB with $m>1$, chance constraints, multiplicative pixel terms. The claim covers these sources and forms only.

### 10.2 Why the judge could not reach the ceiling

The ceiling (+0.139, or +0.108 for the 11 trainable candidates) comes from picking with truth among routes that differ where the map is wrong. The judge sees only the image and CNN-derived features, the same information that produced those routes. It costs 762 ms against 59 ms per pair.

### 10.3 Why a buffer cannot work here

A margin of $r$ px around pixels with $p\ge t$ covers hazards **near detections**. At $t=0.5$ even 16 px covers a median of 40 % of hazard pixels per site. To cover half at every site it must mark 68 % of the tile, which erases the contrast a planner needs. Conformal prediction [P44] guarantees pixel coverage, not route safety. Coverage 0.7 and 0.9 was unreachable on train.

### 10.4 Caution zones for operators (E051, E052)

Flag route pixels with $q\ge t$, widened by 5 px. On test, $t=0.25$ catches 0.686 of crossings while flagging 52 % of the route, against 0.638 for random zones of the same size (+0.048 [0.025, 0.073], 14/14 sites). At $t=0.20$: 0.799 vs 0.767. Consistent and small. **Report it as weak guidance.** Per-site AUROC of $q$ on route pixels is 0.693 and ECE 0.185.

---

## 11. Which map errors cost routes? (RQ5, E031)

18 corruptions of the **true** map and 7 CNN maps, one planner, 38,200 pairs. Values are site means.

| Map | Success | AUROC | | Map | Success | AUROC |
|---|---|---|---|---|---|---|
| True | 0.764 | 1.000 | | Shift 5 px | 0.483 | 0.851 |
| Noise 0.1 / 0.2 / 0.4 | 0.736 / 0.701 / 0.631 | 0.982 / 0.956 / 0.859 | | Shift 10 / 15 px | 0.438 / 0.416 | 0.822 / 0.806 |
| Blur 2 / 4 / 8 px | 0.647 / 0.589 / 0.526 | 0.975 / 0.955 / 0.936 | | Erode 2 / 4 px | 0.449 / 0.448 | 0.758 / 0.733 |
| Remove blobs < 16 / 64 / 256 px | **0.465 / 0.452 / 0.449** | 0.914 / 0.869 / 0.841 | | Dilate 2 / 4 px | **0.759 / 0.709** | 0.932 / 0.881 |
| Remove 25 / 50 % of **large** hazards | 0.750 / 0.738 | 0.969 / 0.921 | | CNN July / E019 / ensemble | 0.432 / 0.458 / 0.460 | 0.691 / 0.722 / 0.766 |

1. **Error type matters at equal AUROC.** Interpolated at 0.90: dilate 0.727, noise 0.661, erode 0.634, shift 0.576, missed small 0.461. Pre-set difference 0.05, observed 0.27.
2. **Missing small blobs is the most damaging thing at high AUROC.** Deleting components under 16 px costs 0.30 in success at AUROC 0.914. Deleting half of the large hazards costs 0.026.
3. **Over-warning is cheap.** Dilation by 2 px keeps 0.759 of 0.764.
4. **A 5 px shift costs 0.28.** Several sites are registered to only about 3 px.
5. **Map gains buy little.** Real maps from 0.691 to 0.766 AUROC moved success 0.432 → 0.460.
6. **AUROC near the route is not a better predictor.** Spearman 0.465 vs 0.446, difference +0.019 [−0.013, 0.061].

**An observation that links to the metric** `[D]`. The map without blobs under 16 px has a median relative regret of only 0.091 (the CNN maps sit at 0.89–1.00) and 20.6 m of hazard, yet success 0.465. Its routes are nearly optimal in cost and fail the **strict** test by touching tiny hazards. So strict success rewards finding very small blobs, some of which are label speckle (K023). Tolerance (§12.1) is the matching analysis.

Limits: seven sites, pooled-site correlation confounds difficulty, levels within a family are correlated, several values at 0.90 are interpolated across gaps. Descriptive, not causal.

---

## 12. Cross-cutting results

### 12.1 Strictness of the score `[TEST]` (E052)

| Hazard allowed | Straight | Corridor | Oracle | Oracle − corridor |
|---|---|---|---|---|
| 0 m | 0.274 | 0.329 | 0.716 | 0.387 [0.283, 0.523] |
| ≤ 5 m | 0.450 | 0.518 | 0.780 | 0.262 [0.198, 0.335] |
| ≤ 10 m | 0.547 | 0.601 | 0.817 | 0.216 [0.139, 0.305] |

The ordering is stable and the gap falls by 44 % from 0 to 10 m `[D]`. The main conclusion survives. Its size depends on the score.

### 12.2 Does pixel quality predict route outcome?

| Change in map | Δ per-site AUROC | Δ success [VAL] |
|---|---|---|
| July → E019 | +0.031 | +0.026 (E031) |
| E019 → 5-CNN ensemble | +0.044 | +0.002 (E031) |
| A → native epoch 38 | +0.022 | +0.021 (E050) |

The relation is positive and loose. Native input gained as much in routes as a much larger AUROC step, perhaps because it sees smaller hazards. That is a hypothesis.

### 12.3 Success and site difficulty

Success at `base` ranges from 0.000 (Canyon Walls_074396, 41 % hazard, oracle 0.107) to 0.705 (Craters_010245). Two Polar sites have AUROC near 0.55 and oracles above 0.91: hazards are rare, so the route score depends on finding a few. Canyon Walls_074396 is nearly unsolvable even with truth.

### 12.4 Bugs that changed conclusions

| Bug | Effect on a conclusion |
|---|---|
| A\* heuristic units (K007) | planners looked alike |
| Four hazard rules (K001) | training and evaluation on different truths |
| Uncertainty threshold never reached (E005) | "uncertainty-aware" had zero effect |
| One pair per tile, centroid scoring (K010) | could not resolve planners |
| MAE without gradient (K035) | a contribution that did not exist |
| Pooled AUROC (K018) | inflated map quality |
| In-sample CNN features (E023) | optimistic graph training |
| Probability used as risk in the decomposition (K020) | mixed scale with map quality; fixed before reporting |

---

## 13. Complete experiment index

| ID | What | XYZ in one line |
|---|---|---|
| `[H]` S2, S4 | Physics proxies, fusion | Tested image-only hazard cues; AUROC 0.48; by training-free validation. Dropped |
| `[H]` S0 | MAE v1 | Pretext loss fell 49 %; nothing trained. Withdrawn |
| E001 | Leak-free graphs | 32,373 graphs built from CNN map and image only |
| E002–E004 | GNN, 3 seeds | Val AUC 0.923; best epoch 1–40; collapsed layer 2 |
| E005 | First test look | GNN 0.8354 vs CNN 0.8438; uncertainty never fired |
| E006 | One hazard rule | Relabelled validation; rebuild identical 20/20 |
| E007, E008 | Heuristic | Optimal 4/50 → 50/50; success +0.010 |
| E009 | Node evaluation, v3 | GNN 0.9177 < CNN 0.9208 at 7/7 sites |
| E010 | Uncertainty | Ensemble ECE 0.029 vs 0.233 |
| E011 | Label audit, alignment | Found a 13–19 px shift at one site; 35/50 tiles right |
| E012 | Pixel baselines | Site share alone 0.769 pooled |
| E013 | Threshold rule | Recall-0.90 rule; pooled recall hides 0.2–0.6 site recall |
| E014 | Hazard-limit sensitivity | Conclusion stable over 15–30° |
| E015 | Oracle path test | Planner share 97 % with centroids |
| E016 | Label-mismatch, head refit | Pooled −0.007; site rule triggered a full retrain |
| E017, E018 | GNN ablation, 18 runs | No variant beats the CNN mean |
| E019 | CNN retrain | 0.691 → 0.722, Polar-driven |
| E020–E022 | New graphs; map vs partition | Node PR-AUC drop is a map effect |
| E023 | Train–val gap | 0.854 vs 0.722 |
| E024 | Edge-cost ceiling | 23.1 % of gap; not trained |
| E025 | OOF CNNs | Train gap removed: 0.683 |
| E026 | Corridor on predicted map | −0.0013 vs full; grid equal |
| E027 | Risk-averse costs | Best +0.018 |
| E028 | Bennu side-by-side | mIoU 59.6; accuracy below all-safe |
| E029 | Best-of-21 ceiling | +0.139 |
| E030 | A\* baseline | 1.66×; bar 2.0× missed |
| E031 | Map corruption | Error type matters at 0.90 |
| E032 | Corridor judge | +0.008; bar +0.02 missed |
| E033 | **Final test** | 0.329 / 0.331 / 0.716 |
| E034 | Hazard buffer | 0 or negative |
| E035 | CNN recipe v2 (A) | 0.722 → 0.781 |
| E037, E039 | MAE v2 | 0.756 vs 0.781 |
| E041, E043 | MOMO, fusions | 0.736; fusions ≤ A + 0.0003 |
| E044–E046 | Settings, budget, timing | `safe` +0.013; size and adaptivity flat |
| E047 | Near-threshold labels | 27 % of hazard mass below the limit |
| E048–E050 | Native 1024 | Val success +0.021 |
| E051, E052 | Zones, tolerance | Zones +0.03 to +0.05 over random |
| E053 | Native epoch 8, test | +0.006 [−0.004, 0.019], exploratory |
| E054, E055 | Compiled A\* on the final system (val, test) | 1.58× [1.50, 1.68]; break-even 29 routes |

Not run or not finished: E036 (0.5 m run in the recipe plan), E038 (MAE probe), E040 (MOMO probe), E042 (MOMO folds), Theta\*, 8 of the 9 OOF GNN runs.

---

## 14. Discussion

**What an author of this pipeline should take away.**

1. *Measure the ceiling before building.* Three cheap checks (true edge costs, oracle corridor, truth-chosen route) decided what not to train. Only one of them, best-of-21, encouraged a build, and that build failed for the reason the ceiling could not show: the judge had no new information.
2. *Use the no-model baseline and the MLP.* They cost minutes, and they were the strongest competitors to the GNN.
3. *Read the claim back to the pipeline.* "The planner is 97 % of the regret" was true for centroid polylines and misleading for anything with refinement.
4. *Missed hazards decide routes.* Training for ranking rewards the wrong part of the map.
5. *Small hazards are where label noise is worst.* The target that would move routes most is also the least certain.

**Alternative explanations we cannot exclude.** The GNN null could reflect weak labels or the KNN graph. The uncertainty null could reflect weak spread (MC std 0.008–0.035). The plateau could be our recipe. The map-side share could shrink under hard constraints or another cost. Strict success may overweight speckle.

**What should be tried next (not done here).** Recall of small hazards as a training target; native resolution with a registered test; instance-level hazard scoring; larger tiles; route-aware losses; more sites.

---

## 15. Limitations and threats to validity

**Labels.** DEM proxies; no rocks; no slip; 20° is for cohesive ground; mixed 1 m and 2 m grids; roughness not detrended; facets and speckle; alignment to a few pixels. The audit was largely AI-assisted.
**Data.** 50 products, 26 training sites, overlapping tiles, one planet, pairs nested in tiles and sites.
**Test exposure.** Test was used five times: E005 (10-11), E033 (11-08), E053 (11-22), E052 (11-25), E055 (11-25, search counts and times on fixed routes). Geometry and label checks (K034, E047) also read test data without any model. It is not a pristine test. Settings for E033, E052 and E055 were fixed before each run.
**Validation reuse.** Seven sites chose the recipe, CNN, budget, settings, thresholds and most verdicts. Validation numbers are optimistic. The test drop in per-site AUROC (0.781 → 0.712) is the visible part.
**Seeds.** One seed for every CNN; three for GNNs; judges 3 seeds. Several resumed runs are not bit-identical.
**Protocol exceptions.** D048 not logged before training; E053 has a registry row but no decision entry; gate G0b written after W0; D016 stopped after one run; the E053 checkpoint (epoch 8) is not the registered choice. Rules were pre-set for the rest.
**Different settings across rows.** E015–E018 use the July CNN, E024–E034 the E019 CNN, E044 onward CNN A. The pair sets are 76,400, 38,200 (first 10 per tile) or 194,820. Compare **within** a row's section only.
**Uncertainty scope.** Findings cover these sources and forms.
**Environment.** One desktop (RTX 3060 Ti, Ryzen 5 5600X). RAM showed 38 single-bit flips in a copy test on 2026-11-01, followed by a clean 12-minute test before E041. The frozen protocol D040 required the same before E033; confirm the log of that test before stating it.
**Hardware and deployment.** No flight processor, energy, closed-loop or vehicle test.
**Reproducibility.** Commit `6ccd0d7` plus uncommitted changes; some graph directories and checkpoints were deleted (D024; ×2 to ×4 graphs). Historical `[H]` results cannot be re-run.

---

## 16. Conclusion (draft)

> We set out to build a graph network that makes rover routes safer and found, by testing each part, that it does not. On predicted orbital hazard maps of Mars, a coarse graph route followed by pixel refinement loses almost nothing against full-map search. The gap to a true-map oracle, 0.39 in hazard-free success on 194,820 held-out routes, is therefore a property of the map. Message passing, uncertainty, cautious costs, a learned judge and buffered maps recovered at most 2 points. Maps of equal AUROC gave routes whose success differed by up to 0.27, because missing small hazards costs far more than over-warning. Pretraining, a Mars foundation model and ensembles did not improve a small ImageNet-initialised CNN beyond noise, while input resolution is the one open lead. Route-level evaluation against measured truth, with the no-model and no-message-passing controls beside it, was the instrument that found this.

---

## 17. Figures and tables

| Item | Source |
|---|---|
| Pipeline and where each study plugs in | to draw |
| Gap decomposition with two planners (E015 vs E033) | `fig03_gap_decomposition`, to extend |
| GNN ablation table | `results/tables/phase3_val_ablation_table.csv` |
| Reliability and sparsification | `results/figures/phase4_val_*.png` |
| Map corruption: success against AUROC | `results/figures/map_quality_b_success_vs_auroc.png` |
| Success vs length per cost family | `results/figures/riskaverse_p1_success_vs_length.png` |
| Remedies forest plot (effect and interval, §10) | to draw from the tables named there |
| Per-site AUROC and hazard recall | `results/figures/paper_test/figures/fig14_map_per_site` |
| Settings, zones, tolerance | `fig04_settings_tradeoff`; `fp_caution_test_summary.csv` |
| Route panels | `results/figures/paper_panels_val/` |
| Near-threshold labels | `results/tables/label_near_threshold_valtest.csv` |
| Misregistration examples | `results/diagnostics/test_alignment_suspects/` |

---

## 18. References

Metadata checked 2026-11-25 against Crossref or arXiv unless marked.

| # | Reference | Status |
|---|---|---|
| P1 | University of Arizona News, *Digital terrain models zero in on Martian surface* | page read |
| P2 | Rankin et al. *Perseverance Rapid Traverse Campaign*, IEEE Aerospace 2023 | pp. 1–2 read; DOI to add |
| P3 | Driver, Tomita, Ho, Tsiotras. arXiv 2301.13254 (2023) | read |
| P4 | Ono, Rothrock et al. IEEE Aerospace 2016, doi:10.1109/aero.2016.7500597 | PDF read; resolves the open venue in D007 |
| P5 | Rothrock et al. *SPOC*, AIAA SPACE 2016, doi:10.2514/6.2016-5539 | metadata |
| P6 | Woods et al., i-SAIRAS 2020 (read); Barrett et al. Icarus 371:114701 (2022), doi:10.1016/j.icarus.2021.114701 (abstract) | mixed |
| P7 | Ghilardi, Furfaro. Sensors 23(18):7844 (2023), doi:10.3390/s23187844 | read |
| P8 | Claudet, Tomita, Ho. IEEE Access 10:41766–41775 (2022), doi:10.1109/ACCESS.2022.3167763 | read |
| P9 | Tomita, Skinner, Ho. J. Spacecr. Rockets 59(6):1800–1808 (2022), doi:10.2514/1.A35104 | abstract |
| P10 | Moghe, Zanetti. J. Astronaut. Sci. 67(4):1811–1830 (2020), doi:10.1007/s40295-020-00239-8 | part read |
| P11 | Tao, Muller, Xiong, Conway. Remote Sensing 13(21):4220 (2021), doi:10.3390/rs13214220 | abstract |
| P12 | Bauer et al. arXiv 2609.02448 (2026) | read |
| P13 | Osadnik et al. arXiv 2509.08027 (2025) | read |
| P14 | Purohit et al. *MOMO*, arXiv 2604.02719, CVPR 2026; *Mars-Bench*, arXiv 2510.24010, NeurIPS 2025 | read / metadata |
| P15 | Huang et al. arXiv 2010.13993 (2020) | project notes |
| P16 | Zhu et al. arXiv 2006.11468, NeurIPS 2020 | project notes |
| P17 | Wu et al. *SGC*, arXiv 1902.07153, ICML 2019 | metadata |
| P18 | Brody, Alon, Yahav. arXiv 2105.14491, ICLR 2022 | metadata |
| P19 | Chen et al. *GCNII*, arXiv 2007.02133 (2020) | metadata |
| P20 | Philion, Kar, Fidler. CVPR 2020, doi:10.1109/cvpr42600.2020.01407 | metadata; read before citing |
| P21 | Moore et al. *URA\**, arXiv 2309.08814 (2023) | abstract; **read in full** |
| P22 | Mao et al. *SPACER*, arXiv 2511.11529 (2025) | abstract |
| P23 | Xie et al. arXiv 2509.11082 (2025) | relevant section read |
| P24 | Koh et al. *SuReNav*, ICRA 2026, doi:10.1109/icra57385.2026.11697269 | read |
| P25 | Ji et al. *NNPP*, Robot. Auton. Syst. 193:105084 (2025), doi:10.1016/j.robot.2025.105084 | arXiv read |
| P26 | Meshram et al. *HOPHY*, arXiv 2609.20694 (2026) | read |
| P27 | Botea, Müller, Schaeffer. *HPA\**, J. Game Development 1 (2004) | **not in Crossref; verify** |
| P28 | Lamarre, Kelly. Autonomous Robots 50(2) (2026), doi:10.1007/s10514-025-10240-5 | abstract |
| P29 | Endo, Taniai, Ishigami. Sci. Rep. 16:9499 (2026), doi:10.1038/s41598-026-40109-1 | project notes |
| P30 | Bethell et al. *COPPOL*, arXiv 2510.18485 (2025) | read |
| P31 | Mei et al. *Perceive With Confidence*, IJRR 45(6):938–967, doi:10.1177/02783649251378151 | abstract |
| P32 | Chancán et al. arXiv 2512.21438 (2025) | read |
| P33 | Muñoz, Bellutta, R-Moreno. Sci. Rep. 13:22256 (2023), doi:10.1038/s41598-023-49144-8 | read |
| P34 | McEwen et al. JGR 112 (2007), doi:10.1029/2005JE002605 | metadata |
| P35 | Kirk et al. JGR 113 (2008), doi:10.1029/2007JE003000 | metadata; read before citing precision |
| P36 | Chen et al. *DeepLabV3+*, ECCV 2018, doi:10.1007/978-3-030-01234-2_49 | metadata |
| P37 | Howard et al. *MobileNetV3*, ICCV 2019, doi:10.1109/ICCV.2019.00140 | metadata |
| P38 | Lin et al. *Focal loss*, ICCV 2017, doi:10.1109/ICCV.2017.324 | metadata |
| P39 | He et al. *MAE*, CVPR 2022, doi:10.1109/cvpr52688.2022.01553 | metadata |
| P40 | Tian et al. *SparK*, arXiv 2301.03580 (2023) | metadata |
| P41 | Gal, Ghahramani. arXiv 1506.02142 (2015) | metadata |
| P42 | Lakshminarayanan, Pritzel, Blundell. arXiv 1612.01474 (2016) | metadata |
| P43 | Guo et al. arXiv 1706.04599, ICML 2017 | metadata |
| P44 | Angelopoulos, Bates. arXiv 2107.07511 (2021) | metadata |
| P45 | Wang et al. *UNetFormer*, ISPRS J. 190:196–214 (2022), doi:10.1016/j.isprsjprs.2022.06.008 (MOMO decoder) | metadata |

**Never cite** the figures from the earlier generated "Jiang / Silvestrini / Furlan / SPOC-DL" table. They were not found, or contradict their sources.

---

## 19. Before submission

- [ ] Read P20, P21, P22 and P5 in full; they bound the novelty claim.
- [ ] Systematic search (Scopus, IEEE Xplore) before any "to our knowledge".
- [ ] Log E053's decision and the D048 gap explicitly, as late entries with today's date.
- [ ] Commit and tag the tree, with the `[PH]` script.
- [ ] Decide the length: RA-L will not hold this. Main text §7.6, 8, 9, 10, 11 with the rest as supplement, or a journal such as *Planetary and Space Science*.
- [ ] Fix the old documents that still claim MAE pretraining and a GNN contribution (K035; `docs/drafts/mae_v1_disclosure.md`).
- [ ] Optional: a registered epoch-38 native test, which would settle F12.

---

## Appendix A. What was wrong or missing in the first draft

| Draft statement | Problem | Now |
|---|---|---|
| "Do not include MAE, GNN, fusion, MC dropout" | You want this paper to hold everything. They are the substance, presented as analysis and not as parts of the final system | §7–10 |
| 27 DEM products | It is 50: 29 train, 7 validation, 14 test | §5.1 |
| "16,345 OOF training tiles from 26 locations" | 16,345 is the clean training set. The OOF folds are 4 splits of it | §5.1, §5.5 |
| The three tile counts may overlap | They are disjoint by site: train 16,345 (after exclusion), val 3,820, test 9,741 | §5.1 |
| Test exposure only E005 | Five uses: E005, E033, E053, E052, E055 | §15 |
| "E033 with cutoff 2026-11-08" | E033 is the route test. The final map scores, tolerance and zones are E052 (2026-11-25, D049) | §7.2, §12.1 |
| UCB κ = 1.0 with ten passes as "the" uncertainty | One of several: ensembles, κ up to 8, MC, coarse penalties | §10 |
| Cost scales base 1.0 / dist 0.5 / safe 4.0 unexplained | They multiply the risk exponent | Paper 1 §5.3 |
| Exclusion reasons unknown | Failed DTMs (K022, D010, D011); registration (K016, K034) | §5.3 |
| Reliability as the main theme | The records support a stronger, narrower one: where route safety is lost | title and §0 |
| No physics, fusion, MAE or judge | Absent | §7.1, 7.3, 10 |
| Related work generic | 2026 and Earth analogues (URA\*, SPACER, HOPHY) bound the claim | §4 |
