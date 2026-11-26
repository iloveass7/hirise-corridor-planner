# PA-GNN / Orbital Hazard Mapping and Rover Route Planning

## Master paper and thesis writing file

> **Purpose.** This file consolidates the repository's current methods, experiment history, results, interpretation, disclosures, and writing structure into a single starting point for a thesis or shorter publication. It is a research writing scaffold, not a submission-ready manuscript. It intentionally records both the final pipeline evidence and the negative/exploratory experiments so that future drafts can be scoped without losing the research trail.
>
> **Evidence cutoff represented here:** repository records through the final test run E033 (2026-11-08) and the subsequent descriptive label-near-threshold analysis E047. The user's stated remaining item is the 1024×1024 run. Treat that run and any results that depend on it as pending until its artifacts are available. The frozen final test described below is completed; it is not the pending 1024×1024 run.
>
> **Authority rule.** Prefer the detailed experiment registry and run artifacts over older overview documents. `PA_GNN_COMPLETE_THESIS_REFERENCE.md`, `docs/START_HERE.md`, the README, and some early thesis drafts describe earlier system framings or planned work. In particular, do not present the final system as a GNN: the released/evaluated final pipeline uses a CNN, adaptive superpixels, a coarse graph/corridor, and pixel search. The GNN work is an important negative result in the development record, not a component of the final evaluated pipeline.

---

## 1. Working title and paper identity

### Suggested title

**Where Does Route Safety Fail? Evaluating Orbital Hazard Maps and Coarse-to-Fine Rover Planning on Mars HiRISE Imagery**

Alternative title for a methods-focused venue: **A Lightweight Coarse-to-Fine Pipeline for Long-Range Mars Rover Route Planning from Orbital Hazard Maps**.

### One-sentence thesis

On this Mars HiRISE benchmark, a lightweight adaptive-superpixel corridor followed by pixel-level search reproduces full-map pixel-search safety at substantially lower repeated-query search effort, while a large oracle-to-predicted-map gap shows that hazard-map quality—not the graph abstraction—is the dominant remaining limitation.

### Recommended framing

The strongest supported story is an **evaluation and systems result**: assess route safety against DEM-derived truth; separate map error from planning-abstraction error using a pixel-search comparator and an oracle map; then measure adaptive graph/corridor behavior, matched uniform partitions, risk settings, and runtime. Do not claim that a GNN improves routes, that adaptive superpixels outperform matched uniform grids, or that the system has been validated on rover hardware.

### Abstract draft (edit after final 1024×1024 work)

Long-range planetary rover routes must avoid hazards that are difficult to infer from orbital imagery, while onboard computation and communications constrain the available planning loop. We evaluate a coarse-to-fine pipeline that maps Mars HiRISE imagery to a CNN hazard-probability field, partitions each tile into adaptive superpixels, plans a coarse route, and refines the route with pixel-level search inside a one-ring corridor. We evaluate 194,820 start–goal pairs across 14 held-out test locations, score every route against a DEM-derived hazard map, and compare the pipeline with full-map pixel search, matched uniform-grid corridors, straight-line routes, and an oracle planner using the true hazard map. On test, the baseline corridor achieves hazard-free success of 0.329 (95% location-bootstrap CI 0.174–0.460), statistically indistinguishable in magnitude from full-map pixel search (0.331; CI 0.175–0.461) and a matched uniform-grid corridor (0.329). The true-map oracle reaches 0.716 (CI 0.548–0.866), leaving a 0.386 success gap between oracle and full-map search; the abstraction difference is only 0.0016. The corridor occupies a median 24.6% of the tile. Timing on a desktop RTX 3060 Ti / Ryzen 5 5600X shows 11.6 ms for corridor search versus 38.6 ms for full-tile compiled pixel search after graph construction, while full end-to-end cost depends on how many routes reuse a tile. These results support the corridor as a route-query reduction strategy on this benchmark, while identifying hazard-map accuracy, DEM-label quality, location generalization, and rover-class runtime as major open constraints. The 1024×1024 experiment, when complete, should be added as a separately identified scale evaluation and must not be conflated with the completed test results summarized here.

**Abstract cautions:** check whether the intended venue wants pair-pooled or equal-location means; report both where space permits. The test includes early test-set exposure during development (E005), so disclose it. Keep the test set's role and the final one-shot protocol precise. Do not call pair-level bootstrap samples independent; the CIs resample locations.

### Keywords

Mars; planetary mobility; rover navigation; HiRISE; terrain traversability; hazard mapping; route planning; coarse-to-fine search; superpixels; risk-aware planning; evaluation methodology.

---

## 2. Research questions and hypotheses

Use these as the manuscript's questions, while distinguishing questions tested on validation from the frozen test evaluation.

1. **RQ1 — Map versus planner:** How much route-safety loss comes from the predicted hazard map, and how much comes from replacing full-map pixel search with a coarse graph and restricted corridor?
2. **RQ2 — Corridor adequacy:** Does a one-ring corridor around a coarse superpixel route preserve the safety of full-map pixel search?
3. **RQ3 — Partition design:** At matched node counts, does adaptive superpixel allocation improve route safety over a uniform partition, and does changing the graph budget matter?
4. **RQ4 — Cost shaping:** Do conservative risk scaling or uncertainty penalties improve hazard-free route success?
5. **RQ5 — Efficiency:** What are the per-tile construction and per-route search costs, and when does corridor planning amortize its preprocessing cost?
6. **RQ6 — Perception limits:** How well does the selected CNN identify DEM-derived hazards by location, and how sensitive is the route outcome to map errors and label quality?

Pre-registration and decision records are central to the study. Cite the corresponding D/E records for each claim; do not retrofit success criteria after seeing test numbers.

---

## 3. Contributions: supported, qualified, and excluded

### Supported contribution candidates

1. **A route-level evaluation protocol for orbital hazard maps.** Score complete routes against a DEM-derived truth map and decompose the observed gap using (a) pixel search on the predicted map and (b) a pixel-search oracle on the true map. This is the clearest contribution, subject to a completed literature review before any “first” or “to our knowledge” wording.
2. **An empirical coarse-to-fine corridor result.** On the held-out test split, a one-ring corridor over an adaptive superpixel partition has 0.329 hazard-free success versus 0.331 for full-map pixel search on the same predicted map; both are far below the true-map oracle at 0.716. This is evidence that the corridor does not materially add loss in this tested configuration, not evidence that the map is adequate.
3. **A matched partition and graph-budget assessment.** On validation, adaptive and uniform-matched allocation yield nearly identical route success; across adaptive budgets ×0.5 to ×4, success changes by at most about 0.003. The result constrains claims for adaptive segmentation: it has not demonstrated a safety advantage over a matched uniform partition in these experiments.
4. **A measured desktop timing profile and amortization analysis.** Separate CNN, partition/graph, coarse route, corridor search, and full-tile search. State hardware and clarify that this is not rover-class timing or energy evidence.
5. **Negative findings with useful boundaries.** Node GNN refinement, uncertainty terms, the corridor judge, and hazard buffering did not materially close the route-safety gap under the tested data, models, and planner. Report as scoped negative results, not universal impossibility claims.

### Claims not supported by current evidence

- “A GNN makes rover routes safer.” The node GNN did not beat the CNN-only map, and the final pipeline does not use a GNN.
- “Adaptive superpixels outperform grids.” The matched uniform-grid results are effectively tied.
- “Uncertainty-aware planning improves safety.” Tested additive UCB variants did not improve meaningfully; the final test UCB arm is also tied with baseline.
- “The planner is validated for onboard Mars use.” Timing is from a desktop workstation; no flight processor, power, thermal, radiation, or energy validation exists.
- “Generalizes to all planetary bodies.” The demonstrated dataset and labels are Mars-specific.
- “The learned map is safe.” Oracle success is substantially higher than predicted-map success; the map remains the main bottleneck.
- “First method to …” until a current, venue-appropriate systematic literature review and citation verification establish that wording.

---

## 4. Problem formulation and motivation

### 4.1 Operational problem

The study addresses long-range route planning over orbital terrain imagery for a Mars rover. The input is an image tile and a start–goal pair. The system predicts a hazard field and proposes a route; the route is evaluated against a higher-resolution DEM-derived hazard map. The intended operational motivation in project notes is to support global route guidance from orbital data, complementing short-range onboard sensing. The experiments are an offline benchmark, not a deployed autonomous rover system.

### 4.2 Why the task is difficult

- Orbital imagery is indirect evidence of traversability; hazards can be visually subtle or absent from the image signal.
- DEM-derived labels are imperfect, have finite spatial resolution, and can contain registration or terrain-model artifacts.
- Hazards and routes are spatially structured: pixel classification metrics alone do not say whether a route intersects a hazard.
- The probability field can be under-confident or systematically miss hazards; a planner cannot route around hazards the map fails to mark reliably.
- Large raster search can be expensive when many start–goal queries reuse the same map.
- A compressed graph can introduce abstraction loss, which must be measured independently of perception loss.

### 4.3 Scope and operational assumptions

- Mars HiRISE imagery and DEM-derived labels; label rule `physical_v3`.
- Hazard is defined by slope ≥20° OR roughness ≥2.0 m (7-pixel roughness window, as recorded in threshold documentation). NoData is excluded from pixel truth/validity.
- The label describes large-scale DEM-resolvable hazards. It does not provide complete truth for sub-pixel rocks and other hazards below the DEM's effective resolution.
- Rover-scale interpretation must be written carefully: these are map and route-planning experiments, not vehicle trials.
- Start/goal pair generation, validity, minimum distance, and hard-pair definitions are set by scripts and experiment records; cite the protocol rather than leaving them implicit.

---

## 5. Data, labels, and splits

### 5.1 Data inventory

The repository includes HiRISE image tiles, DEM/risk products, manifests, precomputed graph data, and site-disjoint train/validation/test splits. The principal final-test manifest has 9,741 test tiles from 14 held-out locations. `data/splits/train.txt`, `val.txt`, and `test.txt` define split membership; inspect and report exact counts of sites, source images, tiles, pixels, image resolution, ground sample distance, and overlap policy from the manifests before publication.

Validation experiments commonly use 3,820 tiles from 7 locations; the OOF training protocol uses 16,345 tiles from 26 locations (after exclusions) for the final pipeline's train-side map experiments. Older experiments have different data versions/splits and must not be mixed into the final evaluation table without labeling them historical.

### 5.2 Label generation

The current physical rule is `physical_v3`: hazard where slope is at least 20° OR roughness is at least 2.0 m. Risk is continuous and clipped to [0,1], based on normalized slope/roughness exceedance; source implementation is `src/data/dem_processing.py`, configuration and threshold sources are in `docs/thresholds_table.md`. NoData handling was corrected so invalid DEM pixels are excluded rather than treated as safe truth. Label validation and rebuild identity checks are documented in E006 and related artifacts.

**Methods detail to fill from code/data before submission:** exact slope operator and boundary behavior; DEM vertical/horizontal units; roughness statistic/window and detrending (the notes state it is not detrended); resampling/co-registration method; image-to-DEM alignment; risk-to-binary conversion; tile dimensions/stride; valid-pixel mask; pixel ground resolution and any mixed 1 m / 2 m DEM sources.

### 5.3 Known label/data-quality limitations (must disclose)

- Three training locations with broken DTMs were excluded from clean CNN training: `Volcanic_006712`, `Canyon Walls_067718`, and `Canyon Walls_036307` (D010/D011).
- `Canyon Walls_059382` in validation is misregistered by roughly 15 pixels (K016). Show results with and without it where materially relevant; do not silently remove it.
- DTM facets/noise can create slope speckle near the 20° boundary; roughness was not detrended; DEM inputs include mixed resolutions in the historical record.
- The DEM cannot label all small hazards. Labels omit features below effective DTM resolution, including small rocks/craters.
- E047 finds that the valid-pixel risk band 0.9–1.0 (just below the hazard threshold) represents 2.55% of validation pixels and 3.53% of test pixels; test hazards are 13.25% pooled. A modest DEM/slope/roughness error near threshold can affect a sizable share of hazard decisions, especially at rare-hazard sites. This is descriptive and does not directly measure per-pixel DEM error.
- Label audit: owner-reviewed 5 tiles + 3 locations; remaining sampled audit assessments were AI-assisted. State exactly this; do not imply full expert annotation.

### 5.4 Splits and leakage controls

Locations are disjoint across train/validation/test in the final setup. Train maps for planner development use out-of-fold CNN predictions: each training location is mapped by a CNN fold that did not train on that location. Graph construction uses image/CNN-derived allocation; DEM is for supervision/evaluation, not for choosing graph partition. The evaluation includes graph leakage checks and graph integrity checks. Nonetheless, the test split was viewed during earlier development (E005); the final one-shot protocol and frozen settings reduce further adaptive use but cannot erase prior exposure. Disclose this plainly.

---

## 6. Final evaluated method

### 6.1 Pipeline overview

`HiRISE tile → CNN hazard probabilities → adaptive SLIC superpixel partition → touching-region/coarse graph → coarse route → one-ring corridor → pixel-level shortest-path refinement`

The final CNN is **Candidate A**, checkpoint `checkpoints/cnn_recipe2_s42_best.pt`, a DeepLabV3+-style segmentation model with MobileNetV3 backbone and ImageNet initialization. Do not rename an existing architecture or present it as a newly invented CNN. The final graph budget is adaptive allocation ×0.5 for the test run. The final pipeline contains no trained GNN; graph nodes and adjacency support coarse planning and corridor selection.

### 6.2 CNN hazard map

For a valid pixel (p), the CNN outputs hazard probability (q(p)\in[0,1]). The final map was trained on v3 labels and the clean train locations, seed 42. Recipe v2 used loss on logits, auxiliary risk head weight 0.1, encoder learning rate (10^{-4}), per-location PR-AUC validation selection, and early stopping. The best checkpoint was epoch 23 (run stopped at epoch 38 after patience 15); the run was interrupted at epoch 12 and resumed, so RNG/data order after resume was not bit-identical to uninterrupted training. The selected checkpoint hash begins `f1c732b2` and ends `3228b42` (full hash in E033 metadata).

Validation comparison to the prior clean CNN (E019): per-location AUROC mean 0.7813 vs 0.7221, Δ +0.0592, location-bootstrap CI [+0.0146,+0.1199], 7/7 locations higher, Wilcoxon p=0.0156 (the minimum attainable with seven sites). Gain was concentrated at Polar and Gullies; Polar changed 0.557→0.791. One seed only. Final CNN selection was made using validation and several candidate/ensemble experiments; this selection history and MAE/MOMO comparisons belong in disclosure or supplement.

### 6.3 Adaptive superpixel graph and budget

Adaptive SLIC produces a variable node count from terrain/learned-map cues. At final test budget ×0.5, graph checks passed with 9,741/9,741 test graphs, zero failed, 108 bridged; node count mean 110.9, median 100, p90 136, maximum 385. On validation at budget ×1, the mean was 179.8 nodes/tile (median 144). These are different budget settings, not a discrepancy.

For matching comparisons, a uniform allocation is sized to the adaptive node count (within ±10% per tile; median ratio 1.000). E045 varies adaptive budget ×0.5/1/2/3/4: mean nodes 115.6/179.8/365.6/537.0/711.4 on val, with route success 0.397/0.397/0.396/0.395/0.394. Uniform matched success is 0.397/0.397/0.396/0.393/0.394. This does not establish a safety benefit from adaptivity.

### 6.4 Coarse planning and corridor refinement

The coarse route is planned on the graph associated with the predicted cost map. The route's superpixel support is expanded by one graph ring (`k=1`) to form a corridor. Pixel search then runs inside the corridor using the same predicted cost map. For the full-map comparator, pixel search runs over the complete tile. The oracle comparator uses the true DEM hazard/risk map; it is an attainable reference for the specified planner/objective, not a deployable method.

The final evaluation reports `sp_k1`, full-map `px`, matched uniform `grid_k1`, true-map `oracle`, and a straight-line start–goal segment. All paths are scored against the true hazard map. `found_rate=1.0` for every key and cost setting on test.

### 6.5 Cost settings

- **base:** default risk-cost transform, scale 1.0.
- **dist:** lower risk penalty scale 0.5.
- **safe:** higher risk penalty scale 4.0.
- **unc:** Monte Carlo dropout UCB setting, κ=1.0, 10 passes, seed 0. On the test pipeline this combines an MC mean map and uncertainty term; its contrast with base is not a pure uncertainty-only contrast.

Settings were selected/tuned on validation under the registered protocol (D047). Do not describe them as test-selected. The safe setting improves test route success by about 1.3 percentage points, with longer paths, but it was selected on validation and test evidence is one held-out realization across 14 sites.

---

## 7. Training and implementation protocol

### 7.1 CNN candidate selection history

The final CNN was selected after a sequence of controlled comparisons:

- Early CNNs and label audits revealed pooled AUROC inflation from location prevalence, alignment issues, and label defects (E011–E019; K016–K023).
- The v3 clean retrain (E019) improved mean per-location AUROC from 0.691 to 0.722 relative to the then-current model, but gains were site-dependent and single-seed.
- Recipe v2 Candidate A (E035) improved mean per-location val AUROC to 0.7813; one seed, selected on validation. MAE-v2 initialization (E037/E039) did not show a reliable advantage over ImageNet initialization (one seed per arm; within observed run noise); candidate A was retained.
- MOMO ViT-B/16 plus UNetFormer and CNN/MOMO fusion (E041/E043) did not beat A on mean per-location AUROC; decision was to keep A. These are exploratory selection experiments, not final-system components.
- All such selection on the same seven validation sites means uncertainty in the selected checkpoint's generalization is larger than a simple final confidence interval communicates.

### 7.2 Reproducibility information recorded

Most experiment runs record seed, code/config context, data split, checkpoint, timing, environment, checks, output paths, and decision. The primary GPU workstation used an RTX 3060 Ti (8 GB), Ryzen 5 5600X, Python 3.12.13, PyTorch 2.5.1+cu121, CUDA 12.1, PyG 2.7.0, and the `research` conda environment. The final test timing record identifies CPU/GPU and repeats; report software versions from the actual final-test metadata, not only from earlier experiments.

**Before publication, capture:** exact repository revision (the test was run on commit `6ccd0d7` plus an uncommitted working tree), hashes for code/config/manifest/splits/checkpoint, deterministic flags, library versions, hardware/driver, image tile dimensions, per-stage timing definition, and all command-line arguments. The recorded final test was performed before a commit; cite the run metadata and preserve the working-tree caveat.

---

## 8. Evaluation design and statistics

### 8.1 Route-pair protocol

Final test uses `results/pairs/pairs_test.csv`: 194,820 pairs, 20 per tile, 9,741 tiles, 14 locations; 72.6% were labeled hard by the pair-generation rule. Pair seed 0, minimum start–goal distance 200 pixels; endpoints are required valid and non-hazardous as described in the pair-generation script. The same pair IDs are used across planner arms to enable paired comparisons.

### 8.2 Primary metric

**Hazard-free success** is 1 when a found route touches no true DEM hazard pixel under the evaluation rasterization/scoring rule, else 0. Report found rate separately. Because every method found all pairs on final test, success is not conflated with planner failure to return a route.

Secondary route metrics include path length, relative length/cost regret against the oracle, hazard pixels/length crossed, and per-site success. For CNN map quality, report per-location AUROC as primary discrimination metric and mIoU/precision/recall at stated threshold as thresholded summaries. Pooled pixel AUROC is vulnerable to site-prevalence mixing and must not stand alone.

### 8.3 Uncertainty and tests

- 95% intervals in final path readouts use 2,000 location-bootstrap resamples, seed 0. Preserve location as the resampling unit; pairs and tiles within site are not independent.
- Paired deltas use paired location/bootstrap comparisons. Wilcoxon signed-rank tests are reported across locations; with 7 locations the minimum two-sided p-value is 0.0156, and with 14 locations it is smaller but still site-count limited.
- Report both pair-pooled success and equal-weight location mean. They answer different questions because sites have different pair counts. E033 pair-pooled baseline corridor is 0.329; equal-location mean is 0.296.
- State whether an interval is location-bootstrap, tile bootstrap, or other. Some historical per-location CNN intervals use tile bootstrap and are approximate.
- Settings and thresholds were chosen on validation. The test is not used to select a winner or a new threshold.

### 8.4 Test integrity and deviation

The final test was run once under frozen D040/D047 protocol with a SHA-256 checkpoint preflight, graph checks, pair checks, shard outputs, timing, map metrics, and readout. One uncertainty shard crashed from RAM exhaustion before writing output and was rerun alone from the start with unchanged command/code; no partial output was retained. This is a run-execution deviation to disclose. Separately, earlier project development included a one-shot test evaluation (E005), so describe final test as a frozen final evaluation after prior exposure, not as a never-before-seen test set.

---

## 9. Main results

### 9.1 Final frozen test results (E033)

| Method / cost setting | Hazard-free success, pair-pooled [95% location-bootstrap CI] | Equal-location mean | Interpretation |
|---|---:|---:|---|
| Straight start–goal segment | 0.274 [0.134, 0.398] | 0.244 | Simple geometric baseline |
| Full-map pixel search, base | 0.331 [0.175, 0.461] | 0.298 | Best pixel-level search on predicted map under base cost |
| Adaptive superpixel + 1-ring corridor, base | 0.329 [0.174, 0.460] | 0.296 | Final baseline pipeline |
| Uniform matched grid + 1-ring corridor, base | 0.329 [0.175, 0.460] | ~0.296 | Near-identical to adaptive corridor |
| True-map oracle | 0.716 [0.548, 0.866] | 0.748 | Reference using true hazard map |
| Corridor, dist scale 0.5 | 0.324 [0.171, 0.455] | — | Lower than base; Δ −0.0056 [−0.0091, −0.0023], p=0.011 |
| Corridor, safe scale 4.0 | 0.342 [0.181, 0.478] | ~0.308 | Δ +0.0128 [+0.0036, +0.0228], p=0.049; longer paths |
| Corridor, uncertainty UCB | 0.329 [0.174, 0.460] | ~0.296 | Δ −0.0004 [−0.0017, +0.0007], p=0.347 |

Pair-pooled decomposition (base):

- Oracle minus full-map pixel search: **0.716 − 0.331 = 0.385** (registry rounds the map-side gap as +0.386 using the underlying values). This is the dominant observed gap and is associated with the predicted map under this oracle comparison.
- Full-map pixel search minus corridor: **0.331 − 0.329 = 0.0016**. The corridor adds very little observed safety loss at this tested budget/setting.
- Corridor minus straight line: approximately **+0.055**.

Do not call the entire oracle-to-pixel gap a causal “map error” without qualification: oracle and predicted risk fields drive different costs, and this comparison operationally isolates the map input under the selected planner, but all other map/planning interactions and oracle optimality assumptions remain. Use “oracle-to-predicted-map gap” or “gap attributable to the map side under this evaluation” and explain the construction.

### 9.2 Test location variation

Base success varies sharply across the 14 sites. Per-site straight / corridor / pixel / oracle success from E033:

| Site | Straight | Corridor base | Pixel base | Oracle |
|---|---:|---:|---:|---:|
| Canyon Walls_074396 | 0.000 | 0.000 | 0.000 | 0.107 |
| Canyon Walls_074900* | 0.185 | 0.196 | 0.195 | 0.568 |
| Craters_010245 | 0.699 | 0.705 | 0.706 | 0.805 |
| Craters_089104 | 0.041 | 0.094 | 0.094 | 0.778 |
| Dunes_020135 | 0.544 | 0.648 | 0.651 | 0.941 |
| Dunes_023106 | 0.135 | 0.250 | 0.255 | 0.967 |
| Gullies_005943 | 0.022 | 0.026 | 0.026 | 0.264 |
| Gullies_025322 | 0.525 | 0.548 | 0.547 | 0.768 |
| Polar_023009 | 0.049 | 0.073 | 0.071 | 0.911 |
| Polar_049106 | 0.247 | 0.315 | 0.323 | 1.000 |
| Valleys_002814 | 0.472 | 0.574 | 0.577 | 0.804 |
| Valleys_029246* | 0.130 | 0.137 | 0.138 | 0.606 |
| Volcanic_060706 | 0.098 | 0.192 | 0.193 | 0.991 |
| Volcanic_064700 | 0.271 | 0.392 | 0.396 | 0.970 |

`*` E033 D042 sensitivity locations excluded in the registered sensitivity row. The two sites are not the validation registration issue; identify their exact reason from D042 before describing exclusion. Without them: corridor 0.356 [0.191, 0.499], pixel 0.358, oracle 0.737, safe corridor 0.372 (Δ +0.0159 [+0.0059,+0.0260]).

### 9.3 Final test map metrics

At CNN probability threshold 0.5, positive class “safe” per the D030 convention:

- All valid test pixels pooled: accuracy 0.845, mIoU 0.562, safe precision 0.916, safe sensitivity 0.905, hazard precision 0.432, hazard recall 0.466, hazard prevalence 0.135.
- Mean over 14 locations: mIoU 0.490 and hazard recall 0.330.
- Without the two D042 sites (pooled from per-location counts): mIoU 0.576 and hazard recall 0.527.
- An all-safe map has accuracy 0.865 on the pooled test pixels. Thus raw accuracy is misleading and lower than this trivial baseline; prioritize mIoU, hazard metrics, and per-site values.
- Mean per-location AUROC is 0.712; the range is 0.540 at Canyon Walls_074900 to 0.892 at Dunes_020135.

The thresholded map misses many hazards at some sites. Do not imply that high safe-class accuracy means strong hazard detection.

### 9.4 Validation results informing the final settings

- E044, 76,400 pairs / 7 sites: baseline corridor 0.397 [0.205,0.657]; safe scale 4.0 0.410 (Δ +0.0133 [+0.0059,+0.0219], 7/7 sites, p=0.016), with median path 422 m versus 372 m and median relative regret 1.011 versus 0.878. Dist scale 0.5 reduced success to 0.390. MC UCB was 0.398, Δ +0.0009 with CI spanning zero.
- In validation the full pixel comparator was 0.398 and true-map oracle 0.716. Straight line was 0.326. Without the misregistered Canyon Walls_059382 site, baseline corridor 0.480; safe 0.496 (Δ +0.0161).
- E045: adaptive budgets ×0.5 to ×4 changed validation route success only 0.397→0.394. Matched uniform allocations were nearly tied at every budget; largest absolute matched difference was around 0.0012.
- E046 timing on validation: at adaptive ×1, CNN 14.5 ms GPU, graph build 230 ms, coarse graph 27 ms, coarse route 0.12 ms, corridor search 11.3 ms, full-tile compiled pixel search 40.9 ms; pipeline 283 ms. At ×0.5, pipeline 244 ms. MC uncertainty adds ~139 ms. These are desktop timings, not flight-system claims.

### 9.5 Timing and amortization on final-test machine

Final test base timing medians (E033, RTX 3060 Ti + Ryzen 5 5600X):

| Stage | Median |
|---|---:|
| CNN inference (GPU) | 13.7 ms/tile |
| CNN inference (1 CPU thread) | 723 ms/tile |
| SLIC partition only | 84.6 ms/tile |
| Full graph build with node features | 190.8 ms/tile |
| Coarse graph build | 21.1 ms/tile |
| Coarse graph route | 0.10 ms/route |
| One-ring corridor mask + pixel search | 11.6 ms/route |
| Full-tile compiled pixel search | 38.6 ms/route |
| Full-map pipeline, CNN + pixel search | ~52 ms/tile/query |
| Proposed full-graph pipeline | ~237 ms for first route / tile under recorded accounting |
| Proposed lean pipeline | ~131 ms under recorded accounting |
| Corridor area | 24.6% median of tile |

The compiled search ratio is 38.6/11.6 = **3.32×** per route after the graph exists. Because pipeline construction costs about 0.21 s beyond the map inference, the notes estimate that the new pipeline is cheaper overall after roughly 4 route queries per tile (lean) or 8 (full graph), depending on graph accounting. Treat break-even as derived from these component medians, not a directly measured workload-level service result. A pure-Python A* timing of 195 ms is a different engine and must not be compared as if it were the same implementation. No rover processor or energy measurements were made.

---

## 10. Important supporting and negative experiments

Use this section for a thesis chapter, methods supplement, or paper discussion. A focused journal article may move most details into appendices.

### 10.1 Planner heuristic correction and oracle test (E007–E009 / E015)

An early A* heuristic used incompatible units: median overestimate was about 165.7× and legacy A* was optimal on 4/50 graphs. The admissible heuristic had no overestimation and found optimal paths on 50/50 diagnostic graphs. This is an implementation correction, not a scientific contribution. In the v3 oracle analysis, hazard-free success was approximately 0.715 for the true-map oracle, 0.318 for a superpixel planner on the true map, and ~0.300 for the CNN baseline in the earlier setup. Later corridor experiments refined this comparison and showed that full-map pixel search on the predicted map and corridor refinement are nearly tied. Keep the versions and pair protocols distinct; do not merge the earlier and final values.

### 10.2 Node-level GNN: negative result (E009, E017–E025)

The node GNN was evaluated against the mean CNN-derived node risk and MLP/no-message-passing controls. Across original and retrained CNNs, message passing did not establish a robust improvement in discrimination or route safety. An MLP without message passing often tied the GNN. Anti-oversmoothing variants helped reach baseline level but did not yield a reliable route gain. Some results were sensitive to the CNN input and OOF setup. The practical implication is that this is not a GNN paper unless the thesis explicitly studies the negative result; the final pipeline omits learned GNN refinement.

Relevant methodological findings: pooled AUROC can be inflated by location composition; per-location AUROC is preferred. Train-vs-validation shift led to location-blind OOF predictions for planning development. The test split was nevertheless inspected early (E005), which must be disclosed.

### 10.3 Uncertainty calibration and risk-averse planning (E010, E027, E044, E033)

Historical validation: seed ensembles calibrated better than MC dropout on node prediction (E010; ensemble ECE 0.029 raw vs MC 0.040, old CNN baseline 0.233). Yet uncertainty penalties did not improve paths. On E027, cautious scaling/ensemble mean reached ~0.407 versus baseline ~0.389, a modest effect well below the pre-set 0.05 bar; additive uncertainty at matched penalty scale was approximately neutral and increasing κ could reduce success. The test UCB arm was 0.329, essentially baseline. State that the tested uncertainty source/formulation did not show useful path-safety gains; do not generalize to all uncertainty methods.

### 10.4 Map-quality error-type study (E031)

On validation, controlled map corruptions demonstrate that route outcome depends on error type, not only global AUROC. At similar AUROC around 0.90, success differed materially across corruption families; small missed hazards and shifts could be more damaging than some other errors. Corridor AUROC was not demonstrably a better predictor of success than global AUROC (Δ Spearman +0.019, CI [−0.013,+0.061]). This is descriptive, uses correlated corruption levels and seven locations, and makes no causal claim.

### 10.5 Corridor judge (E032)

A learned GNN judge ranked candidate corridors. Main 3-seed GNN judge reached 0.3949 versus baseline 0.3873 on validation, Δ +0.0076 [ +0.0004,+0.0150 ]; Wilcoxon p=0.219 over seven sites. It failed its pre-set practical-gain rule and was slower (~762 ms/pair including candidate generation versus ~59 ms baseline; GNN forward alone was 4.9 ms GPU). Not part of the final pipeline.

### 10.6 Hazard buffering (E034)

A small buffer selected on train (`t=0.5,r=2 px`) changed validation success by +0.0003 with an interval spanning zero. A train-selected coverage rule that covered at least half of true hazard pixels on all seven validation sites marked 68% of valid pixels and reduced success by 0.026. Pixel coverage is not path safety; conformal assumptions and the small number of sites limit interpretation. This is a scoped negative planner-side result.

### 10.7 CNN architecture and pretraining candidates (E035–E043)

Recipe v2 A was selected as the final CNN after comparison with MAE-v2 initialized and MOMO-based alternatives. MAE v2 pretraining reduced reconstruction loss but did not show downstream improvement over ImageNet initialization in one-seed comparison; the difference is within observed run-to-run variation and must not be called proof that MAE hurts. MOMO alone and A+MOMO fusions were lower than A on mean per-location validation AUROC; final decision retained A. Since all selection used the same validation locations, treat this as model selection, not independent confirmation.

### 10.8 Threshold/Bennu comparison (E028, E033 map metrics)

At p≥0.5, the CNN's hazard recall was low at several low-prevalence locations. An all-safe classifier can beat its accuracy, demonstrating why accuracy is unsuitable as the headline. Cross-study comparison with Bennu must account for different hazard prevalence, label semantics, and datasets; report only compatible metrics and cite the source carefully.

---

## 11. Discussion scaffold

### 11.1 Main interpretation

The final test decomposition puts the dominant observed limitation on the map side: pixel search on the predicted map remains about 0.385 below the true-map oracle, whereas corridor search is only about 0.0016 below full-map pixel search. The superpixel graph/corridor therefore appears adequate for preserving the predicted map's route outcome at the tested node budget. This does not show that the CNN map is generally poor or that all map-side error is irreducible; it shows that this model, data, labels, planner, and sites leave a large oracle gap.

### 11.2 Why pixel segmentation scores are not enough

The map-quality experiments show route safety depends on the spatial structure and location of errors. A similar global AUROC can yield different route outcomes under different corruption types. Rare-hazard sites also expose weak hazard recall hidden by pooled accuracy. Future perception work should optimize and validate route-relevant hazard recovery, while avoiding selection on test routes.

### 11.3 Why adaptivity did not win here

At matched node count, uniform grids were effectively tied with adaptive partitions. This may mean that the tested corridor planner is insensitive to partition details, or that the map/cost dominates the partition representation. The experiment does not demonstrate that adaptivity is useless under other tile sizes, terrains, budgets, or compute constraints.

### 11.4 Safety versus route length

The safe cost setting improves success modestly on validation and test but produces longer paths (test median about 412 m vs base 366 m; length ratio rises to ~0.967). Report both safety and route cost. “Safer” alone can hide a substantial distance/schedule tradeoff.

### 11.5 Efficiency interpretation

Per-route corridor search is faster than full-tile compiled search after preprocessing, but graph construction is a one-time cost and dominates a single route. The system's efficiency advantage therefore depends on multiple route queries on a shared tile. Earlier Dijkstra comparisons overstated the corridor advantage; E030 A* comparison finds 1.76× time reduction against full-map A* and no pre-registered efficiency claim under the required threshold. Use the final compiled-engine timings and avoid broad “real-time” wording.

### 11.6 Negative results as a result

The failed GNN/uncertainty/judge/buffer variants narrow the plausible bottleneck: planner-side refinements tested here recovered little of the oracle gap, while map corruption and hazard misses were strongly associated with route failures. These are useful constraints, but all negative claims must name the exact methods and operating conditions.

---

## 12. Limitations and validity threats

1. **Only Mars HiRISE sites.** No cross-body or in-situ validation.
2. **DEM-derived proxy truth.** Physical-v3 labels inherit DEM resolution, noise, facets, roughness choices, registration errors, and threshold uncertainty.
3. **Site count and heterogeneity.** Fourteen test locations and seven validation locations; site-level bootstrap intervals are broad and cannot establish robustness over all Martian terrain.
4. **Test exposure.** The test set was viewed during early development (E005). Frozen final evaluation is valuable, but this is not a pristine untouched test set.
5. **Single final CNN seed.** Candidate A uses seed 42; training resume was not bit-exact. No final multi-seed estimate.
6. **Validation reuse and model selection.** Many model, cost, and graph settings were compared on the same seven validation locations. The final test is used for confirmation, but estimates can still reflect prior iterative selection.
7. **Pair construction.** Results depend on start–goal sampling (20 pairs/tile, distance threshold, hard-pair proportion). Pairs are nested within tiles and sites.
8. **Metric interpretation.** Pair-pooled and equal-site means differ substantially. Accuracy is dominated by safe prevalence. Report location-stratified metrics.
9. **Oracle comparator.** True-map planning is not operational and may represent an upper reference only for the chosen cost/planner formulation. Avoid implying it is a universal theoretical bound.
10. **Hardware transfer.** Desktop timing does not establish flight compute feasibility, energy use, thermal behavior, fault tolerance, or latency under radiation-hardened hardware.
11. **Resolution / pending scale experiment.** The 1024×1024 run is not complete in the current evidence cutoff. No claim about that input size should be made until its exact protocol, resource use, and result artifacts are written up. Separate scaling from the existing tile-size results.
12. **Reproducibility/code state.** Final test was run against commit `6ccd0d7` plus an uncommitted working tree. Preserve the run's code/config/checkpoint hashes; the commit alone is not a full archival identifier.
13. **Pipeline naming.** “PA-GNN” is the project name; the final system has no learned GNN. Explain the historical name to prevent a misleading contribution claim.
14. **No rover interaction.** No localization error, wheel slip, steering constraints, slope-dependent vehicle dynamics, onboard perception, or closed-loop execution is modeled in these route metrics.

---

## 13. Thesis structure (long-form)

### Chapter 1 — Introduction

Operational context; long-range route planning from orbital imagery; safety and compute motivation; exact research questions; scope; contributions; thesis map. Avoid presenting offline results as deployed rover capability.

### Chapter 2 — Background and related work

Planetary traversability mapping; Mars orbital image/DEM products; CNN terrain classification; weak/sparse supervision; superpixel and graph planning; shortest-path planning; uncertainty and calibration; route-level evaluation; rover constraints. Use `docs/research/` (incl. `docs/research/GNN rover planning improvements/`) as leads, then verify each citation against primary sources. Do not copy unverified literature claims.

### Chapter 3 — Data and label construction

Image/DEM sources and resolutions; site lists and split design; co-registration; DTM quality screening; slope/roughness computation; physical-v3 labels; tiling and masks; audit protocol; exclusions; leakage controls; data ethics/reproducibility.

### Chapter 4 — Method

CNN probability map; graph/superpixel construction; coarse planner; corridor definition; pixel search; cost transforms; oracle and baselines; notation, algorithms, complexity, implementation details.

### Chapter 5 — Experimental design

Train/validation/test roles; OOF train-map generation; pair sampling; route scoring; primary/secondary metrics; bootstrap and tests; preregistration/decision gates; timing methodology; final one-shot run; early test exposure disclosure.

### Chapter 6 — Final evaluation

CNN map metrics; baseline test table; map-vs-abstraction gap; per-site variation; corridor versus pixel and grid; budget sweep; safe/dist/unc settings; runtime and break-even; qualitative success/failure panels.

### Chapter 7 — Development studies and negative results

Node-GNN ablation; uncertainty calibration/planning; map corruption; corridor judge; hazard buffer; CNN candidate/pretraining comparisons; threshold and label audits. This chapter can be appendix material for a short paper.

### Chapter 8 — Discussion and limitations

Map bottleneck; route-sensitive map quality; adaptivity result; safety-distance trade-off; practical runtime; validity threats; implications for future datasets and mission design.

### Chapter 9 — Conclusion and future work

Summarize what was established; explicitly state what remains unknown; future larger-tile experiment (1024×1024), independent sites, labels/DEM quality, route-aware perception, rover-class profiling, and in-situ validation.

### Appendices

A. Exact configs and commands. B. Site-by-site metrics. C. Full E001–E047 registry and decision log. D. Additional CNN/GNN/uncertainty results. E. Test protocol and checksums. F. Label audit examples. G. Software/hardware and timing scripts. H. Additional qualitative route panels.

---

## 14. Short-paper variants

### Robotics / planning paper

Lead with the oracle-vs-predicted-map decomposition and corridor-vs-pixel result. Include just enough CNN detail to reproduce the cost map; emphasize paired route outcomes and search-cost accounting. Move model selection history and GNN negative studies to supplement.

### Remote sensing / planetary science paper

Lead with orbital hazard mapping, label/data caveats, per-site map metrics, and route-level consequences. Include alignment/DTM sensitivity and map-corruption results. Avoid claiming the planner is a rover deployment.

### Thesis / negative-results methods paper

Include the full model-development arc: label correction, pooled-metric failure, GNN null result, uncertainty null result, graph/corridor evaluation, buffering/judge null results, and final test. Make pre-registration and decision gates visible; distinguish hypotheses from confirmed mechanisms.

---

## 15. Figures and tables to produce

### Main figures

1. **System schematic:** image → CNN map → adaptive partition/coarse route → one-ring corridor → refined pixel route; show true-map scoring separately.
2. **Representative sites:** imagery, DEM hazard truth, CNN probability map, corridor, route, and failure overlay. Include both success and failure cases; use existing validation/test panels only according to their role and do not use test examples to tune claims.
3. **Map-to-route decomposition:** success for straight, pixel predicted-map, corridor predicted-map, and true-map oracle, with site-level paired points and location-bootstrap intervals.
4. **Per-location test results:** corridor/pixel/oracle site values, optionally paired changes.
5. **Budget sweep:** node count versus route success, adaptive and uniform matched.
6. **Runtime breakdown:** one-time preprocessing and per-query planner stages; mark compiled engine versus Python A* distinctly.
7. **Map quality:** per-site CNN metrics and/or map corruption success against AUROC, with caveats from E031.

### Main tables

1. Dataset counts, locations, splits, image/DEM resolution, exclusions.
2. Final test route metrics (success + CI, length, regret, found rate).
3. Map-versus-abstraction gap and sensitivity without D042 sites.
4. Runtime stage breakdown and amortization assumptions.
5. Per-site CNN metrics, with hazard prevalence and the all-safe accuracy baseline.

### Supplementary tables

Full E001–E047 experiment index; all per-location results; CNN candidate comparison; node GNN variants/seeds; uncertainty metrics; map corruption family; judge and buffering experiments; all thresholds and D-values. Link to CSV outputs instead of manually transcribing hundreds of rows.

---

## 16. Draft equations and definitions (verify against implementation)

Let (I\) denote the orbital tile, (q_\theta(p\mid I)\) the CNN hazard probability for pixel (p\), (M\) the valid-pixel mask, and (H^*(p)\) the binary DEM-derived truth. A planner (\Pi\) maps a cost field and a start/goal pair ((s,g)\) to a route (\tau\).

Hazard-free route success:

\[
S(\tau,H^*) = \mathbf{1}\{\tau\text{ found and }\forall p\in\operatorname{rasterize}(\tau),\ H^*(p)=0\}.
\]

For the same predicted map/cost, compare full-map pixel planning and corridor planning:

\[
S_{\mathrm{px}}=\mathbb{E}_{(s,g)}[S(\Pi_{\mathrm{px}}(q_\theta;s,g),H^*)],\quad
S_{\mathrm{corr}}=\mathbb{E}_{(s,g)}[S(\Pi_{\mathrm{corr}}(q_\theta;s,g),H^*)].
\]

The operational abstraction difference is (S_{\mathrm{px}}-S_{\mathrm{corr}}\). The oracle-to-map gap is (S_{\mathrm{oracle}}-S_{\mathrm{px}}\); describe this as an empirical decomposition under the specified planner and cost functions, not a universal causal decomposition.

Adaptive partition (\mathcal{G}=f(I,q_\theta;B)\) has budget (B\). Uniform matched partition (\mathcal{G}_{u}\) is constructed to approximately match node count. Corridor (C_k\) is the union of the coarse path's superpixels and its (k\)-ring neighborhood; final test uses (k=1\). Pixel refinement searches only pixels in (C_1\).

**Before use:** verify exact cost formula, scaling, path rasterization, diagonal movement, NoData treatment, and oracle cost definition from `src/planning/` and `src/evaluation/`. This scaffold deliberately avoids inventing equations where implementation details need to be quoted exactly.

---

## 17. Reproducibility and artifact map

### Primary records

- `docs/experiment_registry.md` — experiment-level run details E001 onward; E033 is final frozen test, E044–E046 final validation settings/timing, E047 near-threshold labels.
- `docs/decision_log.md` — preregistered questions, decisions, settings, and deviations D001 onward.
- `docs/known_issues.md` — data/model/evaluation issues K001 onward.
- `docs/thresholds_table.md` — threshold definitions and sensitivities.
- `docs/START_HERE.md` — historical handoff; contains superseded status/plans and must not be treated as current truth without checking later registry entries.
- `docs/reports/results_summary_2026-11-08.pdf` — final test summary generated from test outputs.
- `docs/reports/report_corridor_p0.md`, `docs/reports/report_astar_p0c.md`, `docs/reports/report_corridor_judge.md`, `docs/reports/report_riskaverse_p1.md`, `docs/reports/report_map_quality_b.md`, `docs/reports/report_hazard_buffer.md` — detailed methods/results for studies described above.
- `docs/drafts/thesis_text_drafts.md`, `PA_GNN_COMPLETE_THESIS_REFERENCE.md` — prior prose/reference drafts; reconcile against final records.

### Key code paths

- Data/labels: `src/data/`, `scripts/relabel.py`, `scripts/validate_dataset.py`, `scripts/audit_labels.py`.
- CNN: `src/models/`, `scripts/train_cnn.py`, `configs/cnn.yaml`, `scripts/eval_cnn_compare.py`.
- Graph: `src/graph/`, `scripts/precompute_graphs.py`, `scripts/check_graphs.py`.
- Planner: `src/planning/corridor.py`, `src/planning/grid_astar.py`, `src/planning/astar_effort.py`, `scripts/corridor_p0.py`.
- Metrics/readout: `src/evaluation/`, `scripts/pipeline_readout.py`, `scripts/bennu_threshold_metrics.py`, `scripts/make_results_pdf.py`.
- Final protocol: `scripts/run_final_test.sh`, `scripts/start_final_test_window.ps1`, `scripts/run_final_pipeline_val.sh`.

### Key final artifacts

- Test pairs: `results/pairs/pairs_test.csv`.
- Test route shards and readout: `results/tables/fp_test_ad_s0p5_*`, `results/tables/fp_readout_test_settings_*`.
- Test timing: `results/tables/fp_timing_test_ad_s0p5_*`.
- Test map metrics: `results/tables/fp_test_bennu_*`.
- Validation settings: `results/tables/fp_val_*`, `results/tables/fp_readout_val_*`.
- Validation budget comparisons: `results/tables/fp_readout_val_sweep_*`, `results/tables/fp_readout_val_match_*`.
- Datasets/manifests/splits: `data/splits/`, `data/processed/tile_manifest_physical_v3_*.csv`.
- CNN checkpoint: `checkpoints/cnn_recipe2_s42_best.pt` (hash in E033 metadata).

Keep generated outputs and checkpoints immutable when assembling the paper. Derive all published tables from source CSVs with a versioned script where possible; include run ID and command/config hash in each derived artifact.

---

## 18. 1024×1024 run: reserved section (pending)

The repository's current final-test numbers above are for the completed E033 protocol. The 1024×1024 run is a separate pending experiment per the user. Once it is complete, add a new experiment ID and record:

- Exact question: scalability, route-quality invariance, or both.
- Whether pixels represent the same physical ground area, whether the tile is cropped/resampled, and how start–goal distances scale.
- Model/checkpoint and graph budget; whether node count is fixed, proportional to area, or otherwise controlled.
- Pair-generation protocol, sample count, site split, random seed, and relation to existing pairs.
- Peak GPU/CPU RAM, graph build time, CNN latency, search time, end-to-end latency, and any OOM/restart.
- Route success against the same truth definition, confidence intervals at the correct independent unit, and matched-resolution comparisons.
- Any change in overlap, border effects, NoData, SLIC compactness, graph edges, or number of routes per tile.
- Whether the run uses test or validation data. Do not silently add new tuning on test.

Until those fields and artifacts exist, describe 1024×1024 as not yet completed and exclude it from the quantitative conclusions.

---

## 19. Pre-submission checklist

- [ ] Confirm exact tile size, pixel resolution, physical tile footprint, and final CNN input pipeline.
- [ ] Reconcile all data counts and site names against manifests and pair CSVs.
- [ ] Verify every implementation-sensitive formula and algorithm from code.
- [ ] Rebuild final tables from raw CSVs and check pair-pooled/equal-site values are labeled correctly.
- [ ] Add 1024×1024 experiment only after the run is complete and documented.
- [ ] Verify cited literature metadata and claims using primary sources.
- [ ] State test exposure, one CNN seed, validation reuse, D042 sensitivity, broken DTM exclusions, label audit method, Canyon Walls validation alignment issue, and resume caveat.
- [ ] Distinguish the final CNN/corridor system from historical GNN experiments and explain the project name.
- [ ] Avoid “safe”, “real-time”, “onboard-ready”, or “state of the art” without a defined operational meaning and supporting evidence.
- [ ] Include hardware and note that no rover-class or power/energy measurement was made.
- [ ] Confirm figures use the correct split and never imply test figures influenced method selection.
- [ ] Make code, configuration, checkpoints, pair files, split manifests, and derived table-generation scripts traceable to hashes/revision.
- [ ] Have a domain expert review DEM labels, slope/roughness thresholds, hazard interpretation, and planetary operations framing.

---

## 20. Repository history and wording caveats

The name “Physics-Aware Graph Neural Navigation” and the README's early seven-stage description reflect an earlier project design. Development explored MAE pretraining, weakly supervised CNN hazard mapping, graph construction, physics-aware GATv2 node refinement, uncertainty, and graph planning. Evaluation later showed the node-level GNN did not improve robustly over the CNN baseline, the adaptive partition did not beat a matched uniform grid, and planner-side uncertainty/buffering/judging did not close the route-safety gap. The final evaluated paper story is consequently about orbital hazard maps, route-level evaluation, and a lightweight coarse-to-fine corridor planner—not a successful physics-aware GNN contribution.

Treat every number in this document as a transcription of project records that should be regenerated from the linked artifact before submission. If a narrative and CSV disagree, preserve the raw artifact, resolve the discrepancy, and update this file with the correction and provenance.
