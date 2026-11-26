# Published results vs. PA-GNN results, and current contributions

2026-10-25. Planning document, no new experiments run. Every published number below was re-read from the
paper's own page or PDF on 2026-10-25 (links in §4). Our numbers come from `docs/experiment_registry.md`
(E-numbers) and are on the **val split (7 locations)** unless stated; test split untouched.
This is a targeted check of ~12 papers, not a systematic review (CLAUDE.md: no novelty claim without one).

**Read this first.** No paper found uses our task with our data and our metric: a hazard map predicted
from a single HiRISE image, hazard labels thresholded from a DTM (slope ≥ 20° or roughness ≥ 2.0 m),
location hold-out, and paths scored against a pixel oracle on the DTM truth. So almost no published number
is a number we can "beat" directly. The "Comparable?" column says how far each one is from ours. The real
bars we have to clear are mostly our own baselines (§2).

---

## 1. Published results next to ours

### 1a. Hazard / terrain maps from orbital (or descent) images

| Paper | Task and data | Metric | Their best | Our closest result | Comparable? |
|---|---|---|---|---|---|
| Ono, Rothrock, Almeida, Ansar, Otero, Huertas, Heverly (JPL; PDF says © 2015 Caltech, venue not verified) — SPOC in the Mars 2020 traversability tools | 11 terrain classes, HiRISE ~0.3 m/px, sparse manual labels | per-pixel classification accuracy on the labelled pixels | **94.9 %** | not measured as accuracy; mean per-location AUROC **0.722** (range 0.557–0.886), pooled 0.833 (E019/D014, E023) | **No.** Terrain class vs geometric hazard; sparse expert pixels vs location hold-out |
| Woods, Karachalios, Petrocelli, Barrett, Balme, Joudrier — NOAH-H, i-SAIRAS 2020 | 14 terrain classes (5 combined), HiRISE 25 cm/px, expert labels | mean IoU | **> 70 %** granular, **> 90 %** combined classes | IoU not computed | **No.** Same reasons as SPOC |
| Driver, Tomita, Ho, Tsiotras — Deep Monocular Hazard Detection for Safe Small Body Landing, AAS/AIAA Space Flight Mechanics 2023 (arXiv 2301.13254) | **Closest setup found:** single image → hazard map, labels from DTM slope + roughness, **trained on 3 sites, tested on a 4th** (Bennu, OSIRIS-REx; DTM 5 cm GSD) | precision / sensitivity / accuracy / mIoU (%), Table 1, slope & roughness, **safe = positive class** | without uncertainty: **60.66 / 67.21 / 69.53 / 52.05**; with uncertainty thresholding: 76.98 / 20.09 / 82.29 / **65.76** | same metrics, same convention, threshold 0.5 fixed in advance (D030, E028): pooled **92.25 / 88.86 / 84.25 / 59.58**; mean over 7 locations 92.06 / 89.36 / 86.68 / 52.23 (see §1a.2) | **Partly.** Same label idea and site hold-out; different body, sensor, resolution, and very different hazard prevalence (§1a.2) |
| Tomita, Skinner, Ho — Bayesian Deep Learning for Segmentation for Autonomous Safe Planetary Landing, J. Spacecraft and Rockets 59(6), 2022 | landing-hazard segmentation with uncertainty, simulated data from a Mars HiRISE DTM | — | abstract gives no numbers; full paper not read | uncertainty: seed-ensemble ECE 0.029 (E010, July CNN) | **Not checked.** Read the full paper before using it |

### 1a.2 Bennu side by side (E028, rule D030)

Pipeline CNN `cnn_v3clean_s42_best.pt`, val, every valid pixel, hazard iff p ≥ 0.5, safe = positive
class as in Driver et al. Sec. 4.1. All values in %.

| | Precision (safe) | Sensitivity (safe) | Accuracy | mIoU | Balanced accuracy | Hazard prevalence |
|---|---|---|---|---|---|---|
| Driver et al. 2023, Table 1, slope & roughness, no uncertainty | 60.66 | 67.21 | 69.53 | 52.05 | ≈ 69 (derived) | ≈ 60 (derived) |
| Driver et al. 2023, with uncertainty screening | 76.98 | 20.09 | 82.29 | 65.76 | — | — |
| **Ours, pooled** | **92.25** | **88.86** | **84.25** | **59.58** | 73.87 | 15.35 |
| Ours, mean over 7 locations | 92.06 | 89.36 | 86.68 | 52.23 | 60.26 | 12.41 |
| Ours, pooled without Canyon Walls_059382 (K016) | 94.73 | 93.08 | 89.32 | 64.29 | — | 11.71 |
| Trivial "everything safe" map on our val, pooled | 84.65 | 100 | **84.65** | 42.33 | 50 | 15.35 |

Per location (mIoU / hazard recall at 0.5): Canyon Walls 41.3 / 55.3, Craters 66.7 / 78.5, Dunes 48.6 / 3.4,
Gullies 50.1 / 43.9, Polar 50.4 / 5.6, Valleys 53.8 / 16.4, Volcanic 54.8 / 15.1.

**How to read this (do not write "we beat Bennu"):**
- Precision, sensitivity and accuracy with *safe* as the positive class are driven by how much of the map
  is safe. Our val is 85 % safe; the Bennu numbers imply about 40 % safe (our derivation from their
  Table 1, assuming pooled counts; it reproduces their mIoU to within 0.6 points). So our higher
  precision and accuracy mostly reflect easier class balance, not a better model.
- The trivial all-safe map scores **84.65 % accuracy** on our val, so our CNN's 84.25 % accuracy is
  **below** that baseline. mIoU (+17 points over all-safe) and balanced accuracy are the fairer numbers.
- On mIoU we are 59.6 pooled / 52.2 location-mean vs their 52.1 without uncertainty and 65.8 with it.
  That is "in the same range", not better.
- At 0.5 our CNN almost never flags hazards at the rare-hazard locations (Dunes, Polar, Valleys,
  Volcanic: 3–16 % hazard recall). It is uncalibrated (ECE 0.189), and 0.5 was fixed in advance, so this
  is reported as is. A threshold chosen on val would look better and would be in-sample.
- Their "with uncertainty" row screens out uncertain pixels as unsafe using an entropy threshold fit on
  their training data; we did not reproduce it.

### 1b. Planning from orbital maps

| Paper | Task and data | Metric | Their best | Our closest result | Comparable? |
|---|---|---|---|---|---|
| Zhang, Xia, Shen — DB-CNN, arXiv 1811.10437 (venue not verified) | learned planner straight from **128 × 128 HiRISE patches**, 10,000 images | success rate = "percentage of safe paths"; accuracy = optimal direction predicted | **SR 92.3 %** (test), accuracy 96.5 % (VIN: 83.8 % / 93.0 %) | hazard-free success on the CNN map **0.388** (val pixel search, E026); oracle on the true map 0.715 | **No.** Their "safe" is defined on their own map labels on small patches; ours is DTM truth on 512 × 512 tiles, one true-hazard pixel fails the path |
| Chancán, Banerjee, Nikolakopoulos — MarsPlanBench, arXiv 2512.21438 (Dec 2025) | classical and sampling planners on **truth** occupancy maps from 1,193 HiRISE DTMs, ~200 × 400 cells at ~10 m/px, 306 maps | success rate, path length, planning time | Dijkstra / A* / Theta* **SR 100 %**, A* 6.5 s; RRT 68 % | oracle (pixel search on the true map) **0.712** hazard-free success (all 33 locations; val 0.716), median 56 ms (E026) | **No.** Their success = reaching the goal on a map where a free path exists; ours = no true-hazard pixel crossed, random pairs, soft costs. Their maps are 10 m/px, ours 1 m/px |
| Ji, Liu, Xie, Ma, Xie, Cao — NNPP, arXiv 2308.04792v2 (2024) | CNN predicts the optimal-path region, used to **mask the A\* search**; lunar DEM 20 m (CE2TMap2015), 1,000 val maps | search time, path cost, success vs plain A\* | 256²: **4.7× faster** (2.6930 → 0.5755), cost **+2.9 %**, SR 100 → 99 %; 512²: **5.3×** (12.0298 → 2.2878), cost +2.9 %, SR 100 → 99.4 % | graph corridor (1-ring): **3.7× vs Dijkstra**, success −0.13 points vs full pixel search, 19 % of the tile searched (E026). Against A\*: **not timed** (~1.6× in expansions, 40-pair estimate) | **Closest idea to our corridor result.** This is the bar for any speed-up claim, and it is measured **against A\***, which we have not done yet |
| Koh, Jung, Lee, Park — SuReNav, arXiv 2602.06807v2 (May 2026; venue not stated on arXiv, earlier notes say ICRA 2026, unconfirmed) | **SLIC superpixel graph + GNN node costs**, trained through differentiable graph A\*; urban OpenStreetMap tiles, Spot robot | Fréchet distance to human paths, relaxation IoU; success | Fréchet **0.334** (D\* Lite 0.429), relaxation IoU **0.416**; all methods 100 % SR except ViPlanner 51 % | superpixel-graph planner on the **true** map 0.320 hazard-free success vs oracle 0.715 (E024); GNN on nodes adds nothing (E018, E025) | **No** (different metric, domain). It is the closest **system**, so the thesis must discuss it |

### 1c. Safety guarantees from uncertain maps (relevant to idea A only)

| Paper | Task and data | Metric | Their best | Our closest result | Comparable? |
|---|---|---|---|---|---|
| Bethell, Gerasimou, Calinescu, Imrie — COPPOL, arXiv 2510.18485 (Oct 2025) | conformal hazard segmentation feeding safe RL; DeepMoon craters, YTU-WaterNet | hazard pixel coverage (%), Table 1 | MC-CP **69.29 ± 16.16** (DeepMoon; baseline 10.42), **99.69 ± 1.14** (YTU; baseline 94.78); hazard violations "up to ≈ 50 %" fewer | not run | Only if idea A is done |
| Mei, Dixit, Booker, Zhou, Storey-Matsutani, Ren, Shorinwa, Majumdar — Perceive With Confidence, arXiv 2403.08185 | conformal inflation of detected obstacles, guarantee for any safe planner; sim + quadruped | safety rate, misdetection | sim: **100 % safety**, misdetection −70 %; hardware: safety +40 % over baselines | not run | Only if idea A is done |

---

## 2. The bars we actually had to clear (our own baselines)

These are the comparisons a reviewer will check first, because the published numbers above are not like-for-like.

| Claim | Bar to clear (set before the run) | Our result | Cleared? | Entry |
|---|---|---|---|---|
| CNN map is better than knowing which location you are in | location-prevalence alone gives pooled AUROC 0.769, so per-location AUROC is primary | per-location mean 0.722; Polar 0.557 is near chance (0.5) | **Partly**: works at Craters / Volcanic / Valleys (0.80–0.89), weak at Polar, Canyon Walls (misregistered), Gullies, Dunes | K018, E019 |
| Node GNN improves on the CNN | beat "CNN score alone" on the same graphs | 0.9106 vs 0.9099 (OOF, 1 seed); earlier 0.9187 vs 0.9208 (3 seeds); MLP ties GNN | **No** | E017, E018, E025 |
| Better edge costs fix the graph (Way 2) | recover ≥ 25 % of the graph-to-oracle gap on the true map (G0) | 23.1 % [14.8, 38.1] | **No** | E024, D022 |
| Graph corridor keeps pixel-search quality | within −0.01 of full pixel search | −0.0013 | **Yes** | E026, D027 |
| Graph corridor is faster | ≥ 3× vs the full pixel search | 3.7× vs Dijkstra; vs A\* unmeasured (~1.6× estimate) | **Unconfirmed** | E026 |
| A learned corridor is worth training | oracle-path corridor proxy ≥ +0.03 | +0.018 | **No** | E026 |
| Adaptive superpixels beat a plain grid | grid worse at the same area | equivalent (−0.0005) | **No** | E026 |
| Cautious / uncertainty-aware planning makes paths safer | ≥ +0.05 hazard-free success | +0.018 (caution); uncertainty term ≈ 0 or negative | **No** | E027, D029 |

---

## 3. Current contributions table

Status: **supported** = measured and holds; **negative** = measured and failed its pre-set bar (still
reportable); **not claimable** = cannot be stated as a contribution; **not run**.

| # | Contribution (as it could be written now) | Status | Key evidence | Novelty position (from this check) |
|---|---|---|---|---|
| 1 | Evaluation against a pixel-level oracle on DTM truth, with error split into abstraction loss vs map loss | **supported** | true map: graph 0.320 vs oracle 0.715 (E024); CNN map: pixel search 0.358 vs oracle 0.712, 78 % of failures cross hazards the CNN scored < 0.5 (E026) | Strongest part of the thesis. Planner-centric evaluation exists in driving (Philion et al., CVPR 2020, cited in the salvage memo, not re-read here); no orbital Mars equivalent found |
| 2 | CNN hazard map from a single HiRISE image, labels from DTM slope / roughness, location hold-out | **supported, weak** | per-location AUROC 0.722 (0.557–0.886), single seed, Polar-driven gain, Gullies drop (E019, K027); at threshold 0.5 mIoU 59.6 pooled, accuracy below the all-safe baseline, hazard recall 3–16 % at rare-hazard locations (E028) | No Mars paper found with this setup; the Bennu paper (Driver et al. 2023) does the same idea on an asteroid. State as "applied to Mars HiRISE", not "first" |
| 3 | Physics-aware GATv2 node GNN refines the CNN map | **negative** | ties CNN-alone and MLP with old CNN, new CNN, leaky and leak-free training (E017, E018, E025). Physics attention is physical only in layer 1 (K012) | Clean negative result with leak control; reportable as such |
| 4 | GNN edge costs on touching superpixels (Way 2) | **negative** (not trained, gate failed) | even true edge costs recover only 23 % of the gap (E024) | Was the planned novelty; now a measured ceiling |
| 5 | Adaptive SLIC superpixels (budget follows hazard) | **not claimable** | a uniform grid is equivalent (E026) | — |
| 6 | Graph corridor + pixel refinement | **supported for quality, speed unconfirmed** | −0.13 pts vs full search at 19 % area; 3.7× vs Dijkstra only (E026) | Not novel: coarse-to-fine search; NNPP masks A\* for 4.7–5.3×; SuReNav refines on a grid. Supporting result, not a contribution, unless timed against A\* |
| 7 | Uncertainty: seed ensemble calibration; uncertainty-aware planning | **calibration supported (old CNN); planning negative** | ECE 0.029 vs 0.233 (E010); UCB gives no gain (E027); per-site σ vs error r = −0.89, 7 sites, descriptive (K015) | Negative planning result is scoped to these uncertainty sources and this cost form |
| 8 | Admissible A\* heuristic fix | **supported** (engineering) | heuristic overestimated ~166×; optimal on 4/50 → 50/50 graphs (K007, E007) | Bug fix, not a contribution; mention in methods |
| 9 | Data-quality findings: pooled AUROC inflated by location mix, misregistration, broken DTMs | **supported** | K016, K018, D010/D011 | Useful methods lesson for the field; not a headline |
| 10 | MAE pretraining on CTX helps the CNN | **not claimable** | no ablation (MAE vs ImageNet / scratch) in the registry | Would need one CNN run per arm |
| 11 | Conformal path-safety layer (salvage idea A) | **not run** | — | COPPOL and Perceive With Confidence are close; gap = site-level calibration + path-level risk on orbital maps |
| 12 | What pixel errors cost paths (salvage idea B) | **not run** | — | No orbital equivalent found |

**What this table says.** Items 1, 2 and 9 are the solid core. Items 3, 4, 5 and 7 (planning) are honest
negative results with pre-set rules, which is unusual and worth writing up as such. Nothing in the
method column currently beats a published number, because no published number uses our task. The paper
story that holds today is "where does path error come from when rovers plan on orbital hazard maps",
not "a GNN that plans better".

---

## 4. Sources (all opened 2026-10-25)

- Ono et al., Data-Driven Surface Traversability Analysis for Mars 2020 Landing Site Selection. https://www-robotics.jpl.nasa.gov/media/documents/Data-driven%20surface%20traversability%20analysis%20for%20Mars%202020%20landing%20site%20selection.pdf (94.9 % quote checked in the PDF text; venue not stated in the PDF)
- Woods et al., NOAH-H, i-SAIRAS 2020, paper 5080. https://www.hou.usra.edu/meetings/isairas2020fullpapers/pdf/5080.pdf ("over 70% and over 90%" checked in the PDF text)
- Driver, Tomita, Ho, Tsiotras, Deep Monocular Hazard Detection for Safe Small Body Landing, AAS 23-294. https://arxiv.org/abs/2301.13254 (Table 1 from the HTML version)
- Tomita, Skinner, Ho, J. Spacecraft and Rockets 59(6), 2022. https://ntrs.nasa.gov/citations/20250001916 (abstract only)
- Zhang, Xia, Shen, DB-CNN. https://ar5iv.labs.arxiv.org/html/1811.10437
- Chancán, Banerjee, Nikolakopoulos, MarsPlanBench. https://arxiv.org/html/2512.21438 (Table 2)
- Ji et al., NNPP. https://arxiv.org/html/2308.04792v2 (Table 2; speed-up and cost ratios computed here from the table)
- Koh, Jung, Lee, Park, SuReNav. https://arxiv.org/html/2602.06807 (Table I; the text's "44 % higher" relaxation IoU does not match the table's 0.416 / 0.271 ≈ 53 %)
- Bethell, Gerasimou, Calinescu, Imrie, COPPOL. https://arxiv.org/html/2510.18485 (Table 1; target α not stated)
- Mei et al., Perceive With Confidence. https://arxiv.org/abs/2403.08185 (abstract figures)

Not re-checked here (cited in the salvage memo or older notes): Philion et al. CVPR 2020, Lamarre & Kelly,
Endo et al., Neural A\*, Trailblazer, MADNet. Read before citing.
