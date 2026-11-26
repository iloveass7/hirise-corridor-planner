# CNN hazard map: our models vs published work, and how close we are to what the data allows

2026-11-08. Analysis only; one read-only label measurement was added (E047). No model was trained or re-run.
Our numbers come from the registry (E012, E019, E023, E031, E033, E035, E039, E041, E043, E047). Published numbers
were re-read from their source, either in the 2026-10-25/30 reviews (`docs/published_comparison.md`,
`docs/research/cnn_hazard_literature_review_2026-10-30.md`) or in this search (§3). Where a source could not be
opened, no number from it is used.

---

## 0. Short answer

1. **Three model families, two pretraining domains and five ensembles all land in the same band.** Mean
   per-site val AUROC runs from 0.736 to 0.782. The pipeline CNN (A) is at the top with 0.781, a Mars foundation
   model (MOMO ViT-B/16) is at 0.736, and no ensemble beats A by more than 0.0003. Run-to-run noise alone spans
   0.699–0.767.
2. **The labels carry a noise floor.** On test, 3.5 % of valid pixels lie within 10 % below the hazard limit,
   which equals 27 % of the hazard pixels (46–77 % at rare-hazard sites). Two further limits sit in the labels
   themselves:
   - The DTM has 1–2 m posts with "tens of centimeters" vertical precision.
   - Image and DTM are aligned only to a few pixels. Shifting the *true* map by 5 px already lowers its own
     AUROC to 0.851.
3. **The closest published study with the same kind of labels sits in the same range.** Driver et al. 2023
   (Bennu) reach mIoU 52.1; ours on test is 56.2 pooled and 49.0 as the mean over sites. Studies with much
   higher numbers use easier settings: visible terrain classes, simulated images, random splits or DEM input.
4. **Better maps barely move routes.** Across our own maps, +0.075 AUROC gave +0.028 route success (E031). Routes
   fail on small hazards the image does not show.
5. **Defensible claim:** for one 1–2 m/px HiRISE image with DTM-threshold labels and 26 training sites, we found
   no evidence that a different architecture, pretraining or ensemble improves the map beyond run-to-run noise.
   The labels and the input set a floor that explains the plateau. We **cannot** claim a proven upper bound:
   native-resolution input (0.25–0.5 m) is the one credible untested route.

---

## 1. Our map models, side by side

Val split (7 sites, 3,820 tiles); every row uses the same E012 pixels (2,048 valid px per tile, 7,823,360 px).
The deciding metric is mean per-site AUROC (pooled AUROC is inflated by the site mix, K018).

| Model | Type / initialisation | Mean per-site AUROC (val) | Source |
|---|---|---|---|
| Site hazard share only (no image) | constant per site | pooled 0.769 (per-site mean not defined) | E012 |
| Texture logistic regression | hand-crafted features | pooled 0.656 | E012 |
| July CNN | DeepLabV3+ / MobileNetV3, old recipe | 0.691 | E031 |
| E019 retrain | same architecture, clean labels | 0.722 | E019 |
| 4 out-of-fold CNNs (same recipe, location-blind) | same architecture | **0.699 – 0.767** (seed and fold noise) | E031 |
| 5-CNN mean ensemble | E019 + 4 folds | 0.766 | E031 |
| **A — pipeline CNN** | recipe v2, ImageNet init, 11.7 M params | **0.781** | E035 |
| B | recipe v2, in-domain MAE v2 pretraining (200 epochs on our train tiles) | 0.756 | E039 |
| MOMO ViT-B/16 + UNetFormer | Mars foundation model (HiRISE + CTX + THEMIS), fine-tuned | 0.736 | E041 / E043 |
| A + MOMO ensembles (mean / logit / max) | | 0.774 / 0.772 / 0.776 | E043 |
| A + B ensembles (mean / logit / max) | | 0.780 / 0.782 / 0.769 | E043 |

**Test (E033, run once, A only):** mean per-site AUROC 0.712 (0.540–0.892), pooled mIoU 0.562, hazard recall
0.466. Other models were not run on test, by the frozen protocol.

**What this table shows:**
- **Pretraining did not help.** In-domain MAE pretraining (B) and a published Mars foundation model (MOMO) both
  landed below ImageNet initialisation (A). MOMO's own paper finds the same: domain pretraining changes Mars
  segmentation mIoU by −0.01 to +0.04 over ImageNet, and HiRISE-only MAE is below ImageNet on all five of its
  tasks.
- **A larger model did not help.** A ViT-B encoder (about 86 M parameters) scored below the 11.7 M-parameter CNN.
- **Ensembling did not help.** Ensembles of A with very different models (d(A, MOMO) = 0.599 in the
  disagreement test) still score at A's level. The models make the **same** errors, which points at the
  input/label pair rather than at the model.
- **Differences are within noise.** The whole spread between models (0.05) is the size of single-recipe
  run-to-run noise (0.07).

---

## 2. Published results next to ours

| Work | Input → labels | Split | Their result | Ours | Comparable? |
|---|---|---|---|---|---|
| **Driver, Tomita, Ho, Tsiotras 2023** (AAS 23-294) | single image → **DTM slope + roughness** thresholds (Bennu, 5 cm DTM) | **held-out site** | mIoU **52.05**; 65.76 with uncertainty screening (safe sensitivity drops to 20.09) | test mIoU **56.2** pooled / 49.0 site mean | **Closest. Same range, not better.** |
| **Ghilardi & Furfaro 2023**, *Sensors* 23:7844 | **simulated** Blender renders of a lunar DTM → slope < 8° and roughness rule | **random 60/20/20** (no held-out terrain) | ViT better than U-Net; IoU peaks around 80 % at 5–9 km altitude (figures only, no table) | – | **No.** Synthetic images, shared terrain between train and test. Shows how much easier the random-split setting is |
| SPOC (Ono, Rothrock et al., JPL) | HiRISE 0.3 m → 11 **terrain classes**, sparse expert labels | not site hold-out | accuracy 94.9 % | – | No: visible texture classes; JPL takes slope from a **stereo DEM** |
| NOAH-H (Woods et al. 2020; Barrett et al. 2022) | HiRISE 25 cm → 14 terrain classes | not described as site-disjoint | mIoU > 70 % (> 90 % merged) | – | No: same reason |
| MOMO (Purohit et al. 2026) | Mars foundation model, 5 Mars segmentation tasks | benchmark splits | domain pretraining vs ImageNet: −0.01 to +0.04 mIoU | MOMO on our task: 0.736 vs A 0.781 AUROC | Same model tested on our task (E041) |
| Claudet, Tomita, Ho 2022 (*IEEE Access*); Tomita et al. 2022 (*JSR*) | **HiRISE DTM** (or simulated noisy DEM) → hazard | – | benchmarks of 7 segmentation networks | – | No: the input already contains the geometry |
| Bauer et al. 2026 (arXiv 2609.02448) | lunar image → height (Depth Anything V2, LoRA) | – | RMSE 14.13 m zero-shot → **5.76 m** fine-tuned, on 2 m pixels | – | Shows how far "predict the DTM, then the slope" still is from 20°-slope accuracy |

**Reading.** The only study with geometric DTM-threshold labels and a held-out site reaches the same mIoU band
as ours. Every much higher number comes from an easier setting (visible classes, synthetic images, random splits)
or from DEM input. **No published method solves "one image → DTM-threshold hazard" well, so the field gives no bar
we fall short of.**

### 2b. One table in the report format (added 2026-11-08)

n/r = not reported by the source. Ours on val use the same E012 pixels (7 sites). "AUROC" for us is the mean over
sites, with pooled AUROC in brackets (pooled is inflated by the site mix, K018). Recall at 10 % FPR is
threshold-free; recall and IoU at τ = 0.5 exist only where the threshold metrics were run (E028 val, E033 test).

| Model / paper | Input | Target / supervision | Backbone | AUROC | Hazard recall | Hazard IoU / PR-AUC / mIoU |
|---|---|---|---|---|---|---|
| Driver et al. 2023 | single image, Bennu (real) | DTM slope ≥ 30° or roughness ≥ 3.5 cm; **held-out site** | BICNet (Bayesian ICNet) | n/r | n/r (safe-class sensitivity 67.2 %) | mIoU 52.1 (65.8 with uncertainty screening) |
| Ghilardi & Furfaro 2023 | **simulated** renders of a lunar DTM | slope ≥ 8° or roughness rule; **random split** | ViT-B + DPT decoder; U-Net | n/r | n/r ("very similar" for both) | IoU ≈ 80 % at best altitude (figure only) |
| SPOC (Ono, Rothrock et al., JPL) | HiRISE 0.3 m | 11 terrain classes, sparse expert labels | FCN, VGG16 (ImageNet) | n/r | n/r | pixel accuracy 94.9 % |
| NOAH-H (Woods et al. 2020) | HiRISE 25 cm | 14 terrain classes, expert labels | DeepLab family | n/r | n/r | mIoU > 70 % (> 90 % merged) |
| July CNN (ours, val) | HiRISE at DTM grid (1–2 m), 512² | DTM slope ≥ 20° or roughness ≥ 2.0 m; held-out sites | DeepLabV3+ / MobileNetV3-L | 0.691 (0.837) | 0.573 at 10 % FPR | PR-AUC 0.582 |
| E019 retrain (ours, val) | same | same | same | 0.722 (0.833) | 0.567 at 10 % FPR; **0.589 at τ 0.5** | PR-AUC 0.573; **hazard IoU 0.365**, mIoU 0.596 |
| **A, pipeline CNN (ours, val)** | same | same | DeepLabV3+ / MobileNetV3-L, ImageNet, 11.7 M | **0.781 (0.853)** | 0.580 at 10 % FPR | PR-AUC 0.598 |
| B, in-domain MAE (ours, val) | same | same | same, MAE v2 encoder | 0.756 (0.807) | 0.510 at 10 % FPR | PR-AUC 0.545 |
| MOMO (ours, val) | same | same | ViT-B/16 Mars foundation model + UNetFormer | 0.736 (0.800) | 0.495 at 10 % FPR | PR-AUC 0.533 |
| A + MOMO, max (ours, val) | same | same | ensemble | 0.776 (0.846) | 0.567 at 10 % FPR | PR-AUC 0.587 |
| A + B, logit (ours, val) | same | same | ensemble | 0.782 (0.845) | 0.571 at 10 % FPR | PR-AUC 0.595 |
| **A, pipeline CNN (ours, TEST, E033)** | same | same | same as A | **0.712** | **0.466 at τ 0.5** | **hazard IoU 0.289**, mIoU 0.562 |

Hazard IoU = TU / (TU + FS + FU) from the pooled pixel counts (bennu_threshold_val = E019, fp_test_bennu = A).

**Not used: an earlier generated report (owner's screenshot, 2026-11-08).** Its rows "Jiang et al." (dilated CNN,
slope > 15°), "Silvestrini et al." (ResNet-UNet, slope > 12°) and "Furlan & Chiodini" (DeepLabV3+) were not found
with those numbers in this search. Its "NASA JPL SPOC-DL" row (recall ~68 %, IoU 0.42 on geometric hazards)
contradicts the SPOC source, which reports 94.9 % accuracy on terrain classes. Its "Your CNN" row (ResNet-50
backbone, slope > 15°, AUROC 0.8016) matches neither our architecture (MobileNetV3), our rule (20°) nor any
registry entry. None of these numbers may go into the thesis.

---

## 3. Thesis search (2026-11-08)

Searched: university repositories and general web (WebSearch, extended). Found:

| Thesis | What it is | Usable number? |
|---|---|---|
| L. Ghilardi, Politecnico di Milano (politesi, `Tesi_LucaGhilardi.pdf`) | image-based lunar hazard detection | **No.** Full text blocked (HTTP 403). The related journal paper (Ghilardi & Furfaro 2023) is in §2 |
| Georgia Tech record "Semantic Segmentation for Safe Planetary Landing Site Selection" | landing-site segmentation (the IEEE Access benchmark line, DTM input) | **No.** Record blocked (403) |
| R. Brito, Western University 2023, "Automatic Classification and Segmentation of Patterned Martian Ground Using Deep Learning Techniques" | HiRISE polygon (patterned ground) classification and U-Net segmentation | **No.** The abstract has no numbers; different task |
| T.S. Spee, TU Delft 2025, "Deep Learning Obstacle Detection on a Planetary Rover" | rock segmentation from **rover** cameras | **No.** Repository unreachable; a search snippet says IoU 77 %, not verified and not orbital |

**Result:** no thesis was found that uses our task (orbital image → DTM-threshold hazard, site hold-out, route
scoring) with numbers that could be checked. This supports, but does not prove, the "not found" statement. A
systematic search (Scopus, IEEE, ProQuest Dissertations) is still needed before writing "to our knowledge".

---

## 4. Why the map is unlikely to get much better with this data (the argument)

We **cannot prove** an upper bound. The argument rests on five independent pieces of evidence, each with its
strength stated.

### E1. Convergence across very different models (strong)
Three architectures and initialisations (CNN ImageNet, CNN in-domain MAE, ViT-B Mars foundation model) and five
ensembles all fall between 0.736 and 0.782 mean per-site val AUROC (§1). The spread is inside run-to-run noise
(0.699–0.767 for one recipe). Models that disagree a lot pixel by pixel still do not improve each other when
averaged. **If the information were in the input and recoverable, at least one of these routes should have
moved the number.**

### E2. The labels have a noise floor (strong, measured: E047, K016, K017, K023, K034)
- **Threshold sensitivity.** Labels are a hard cut on slope ≥ 20° or roughness ≥ 2.0 m. The slope comes from a
  central difference between neighbouring DTM posts (`src/data/dem_processing.py`). On test, **3.5 % of valid
  pixels lie within 10 % below the limit** (slope 18–20° or roughness 1.8–2.0 m). That is **27 % of the hazard
  pixel count**, and 46–77 % at the rare-hazard sites (Gullies_025322, Polar_049106, Volcanic, Dunes_023106). The
  hazard side cannot be measured because the stored risk is capped at 1, but it is likely similar. A 10 % error
  in slope or roughness (about 2° at the limit) therefore relabels a large share of the hazard class.
- **DTM precision.** HiRISE DTMs have posts about 4× the image pixel (1–2 m) and vertical precision "in the
  tens of centimeters" (UA HiRISE DTM page). A height error of that size between posts 1–2 m apart is enough to
  move a slope by a few degrees. DTM facets and speckle near 20° are visible in our labels (K017, K023).
- **Misregistration.** 12 of 14 test sites are aligned only to about 3 px, and two are off by 10–16 px (K034,
  D042). In E031, the **true** map shifted by 5 px scored only AUROC 0.851 against itself. So even a perfect
  predictor of the DTM label would lose a visible share of AUROC to alignment alone.
- **Test labels are more borderline than val.** The near-limit share relative to hazards is 0.27 on test vs
  0.17 on val. This is one concrete reason the val → test drop (0.781 → 0.712) is expected, not a sign of a
  broken model.

### E3. The task asks the image for something it shows only partly (moderate, literature)
Slope at 1–2 m is geometry. A single image shows it only through shading and shadows, which depend on the sun
angle (our worst site, Polar, is low-sun). The closest same-task study (Driver et al.) is in our range.
Dedicated image-to-height networks still have metre-scale errors on 2 m pixels (Bauer et al.: 5.76 m RMSE),
far above what a 20° slope test needs. The JPL operations pipeline itself takes slope from a stereo DEM, not
from the image.

### E4. Generalisation is limited by the number of sites, not by model capacity (moderate)
- Train vs val per-site AUROC: 0.854 vs 0.722 (gap 0.132, E023).
- Out-of-fold models span 0.699–0.767, and val → test lost 0.07.
- The errors follow the site (terrain type, illumination, label quality), not the model. With 26 training sites
  the remedy would be more sites, which is new data and outside this project's scope.

### E5. Map gains hardly change routes (strong, measured: E031)
- Across our real maps, AUROC 0.691 → 0.766 raised route success only 0.432 → 0.460.
- Controlled corruptions show route success is set by **missed small hazards**: the true map with small hazard
  blobs removed keeps AUROC 0.914 but drops success from 0.764 to 0.465.
- Small hazards are exactly what a 1–2 m image-to-DTM-label model cannot see.
- So even a CNN improvement at the edge of noise (+0.02–0.04 AUROC) would be worth about +0.01 in route success.

**Conclusion of the argument.** With this input (one HiRISE image resampled to the 1–2 m DTM grid), these labels
(DTM thresholds with the noise above) and 26 training sites, our map sits on a plateau that several independent
model families reach and none exceeds. The plateau is explained by the labels and the input. The remaining
safety gap (route success 0.33 vs oracle 0.72) is therefore a **data limit, not a modelling shortfall**, and
that is the stronger thesis statement.

---

## 5. What we cannot claim, and the reviewer questions to prepare

| Question | Honest answer |
|---|---|
| "Did you try native resolution (0.25–0.5 m)?" | **No.** It is the most credible untested route: every working HiRISE system uses it, and it targets small hazards. We estimated +0.00 to +0.04 AUROC (2026-10-30 review, F2) at 15–18 GPU-hours per run. State it as future work. |
| "Is this one seed?" | Yes for each model. The noise band (0.699–0.767) comes from the out-of-fold models, which share one recipe. |
| "Isn't 0.712 test AUROC weak?" | It is moderate. The context: the site hazard share alone gives pooled 0.769 (K018), and mean per-site AUROC has no such shortcut. Driver et al. on the same kind of task are in the same band. |
| "Accuracy 0.845 is below the all-safe map (0.865)." | True, and stated by us. Accuracy rewards the 86 % safe class. mIoU and AUROC are the fair measures. |
| "Why not use the DTM as input?" | Then the input already contains the label. The CNN exists for where no stereo DTM exists: stereo coverage is limited, which MADNet's authors name as a long-standing barrier to large-area 3D mapping. |
| "Is the plateau just your recipe?" | Three recipes and initialisations, including an external Mars foundation model with its own fine-tuning recipe (D045), land in the same band. |

---

## 6. Suggested thesis wording (to adapt)

> We compared the pipeline CNN with an in-domain MAE-pretrained variant, a Mars foundation model (MOMO ViT-B/16)
> and five ensembles on the same validation pixels. All reached a mean per-site AUROC of 0.74–0.78, within the
> 0.70–0.77 range that retraining alone produces. The DTM-derived labels set a floor on what any model can reach:
> - On the test split, a pixel mass equal to 27 % of the hazard pixels lies within 10 % below the slope or
>   roughness limit.
> - Image and DTM are co-registered only to a few pixels.
> - A 5-pixel shift alone lowers the AUROC of the true map to 0.85.
>
> The closest study with the same kind of labels (Driver et al., 2023) reports a similar mIoU (52 vs our 56).
> Improving the map within this band changes route safety by about one percentage point. We therefore read the
> remaining gap to the oracle as a limit of single-image input and DTM-threshold labels, not of the network.
> Native-resolution input is the main untested route.

---

## 7. Sources (this search; earlier sources are listed in the two reviews named at the top)

- Ghilardi, L., Furfaro, R. Image-Based Lunar Hazard Detection in Low Illumination Simulated Conditions via
  Vision Transformers. *Sensors* 23(18):7844 (2023). doi:10.3390/s23187844.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10535458/ (full text read: data, labels, split, results figures).
- Ghilardi, L. thesis, Politecnico di Milano:
  https://www.politesi.polimi.it/retrieve/a81cb05d-5c5a-616b-e053-1605fe0a889a/Tesi_LucaGhilardi.pdf (HTTP 403,
  not read).
- Brito, R. Automatic Classification and Segmentation of Patterned Martian Ground Using Deep Learning
  Techniques. Western University thesis, 2023. https://uwo.scholaris.ca/handle/20.500.14721/37216 (abstract only).
- Georgia Tech repository record "Semantic Segmentation for Safe Planetary Landing Site Selection":
  https://repository.gatech.edu/entities/publication/e5622df1-287a-435c-b9c1-8347393ac3e6 (HTTP 403, not read).
- Spee, T.S. Deep Learning Obstacle Detection on a Planetary Rover. TU Delft MSc thesis, 2025.
  https://repository.tudelft.nl/record/uuid:ff6cab04-fe28-42ee-818d-fd86d7e0ad23 (unreachable; not used).
- HiRISE DTM description, University of Arizona: https://www.uahirise.org/dtm/about.php (post spacing about 4× the
  pixel scale; vertical precision "in the tens of centimeters", quoted from the page).
- Tao, Y. et al. Rapid Single Image-Based DTM Estimation from ExoMars TGO CaSSIS Images Using Generative
  Adversarial U-Nets. *Remote Sens.* 13(15):2877 (2021). doi:10.3390/rs13152877 (abstract read: stereo coverage as
  a barrier; CaSSIS 4.6 m/px, so its numbers are not used for HiRISE-scale slope).
- Kirk, R.L. et al. Ultrahigh resolution topographic mapping of Mars with MRO HiRISE stereo images. *J. Geophys.
  Res.* 113, E00A24 (2008). doi:10.1029/2007JE003000. **Not read** in this search; cite only after reading.

**Limits of this document.**
- One reviewer, no second screener.
- Several full texts were blocked.
- The near-limit share measures the safe side only.
- The DTM-error-to-slope step is a qualitative argument (no per-pixel DTM error map exists for our sites).
- All model comparisons are val, one seed each.
