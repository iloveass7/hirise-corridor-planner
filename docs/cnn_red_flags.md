# CNN red flags: line-by-line review findings

2026-10-30. Review only: **nothing was changed**. The pipeline itself is described in
[review_cnn.md](review_cnn.md). The fixes below are proposals for the owner; none has been applied.

**Status labels**
- **CONFIRMED (measured):** checked against data, checkpoints or logs in this review. The numbers are
  given.
- **CONFIRMED (code):** the behaviour follows directly from the code. Its effect on results was not
  measured.
- **PLAUSIBLE:** a likely mechanism, not tested.
- **UNVERIFIED:** needs a check before it is believed.

**Severity**
- **Critical:** invalidates a stated method or claim.
- **High:** likely to limit CNN quality or bias model selection.
- **Medium:** a real defect with a limited or unmeasured effect.
- **Low / Info:** bad practice or misleading code or docs.

**Scope.** The training data quality problems you asked to leave as they are (misregistered Canyon
Walls K016, failed DTMs K022, slope speckle K023, mixed DTM resolution K003) are mentioned only where a
code defect makes them worse. As you decided, a future CNN run should exclude those DTMs, or replace them
with *randomly selected* DTMs, not ones handpicked for performance.

## Summary

| ID | Severity | Status | One line |
|---|---|---|---|
| C1 | Critical | CONFIRMED (measured) | The MAE stage never trains the encoder: the "MAE-pretrained" weights are exactly ImageNet's |
| C2 | Critical (for the MAE claim) | CONFIRMED (code) | The MAE decoder sees the unmasked patches, so the reconstruction task gives the answer away |
| H1 | High | CONFIRMED (measured) | The checkpoint is chosen on pooled val PR-AUC; 94 % of val hazard pixels come from 3 sites, 35 % from the misregistered one |
| H2 | High | CONFIRMED (measured) | The best epoch is a noise peak: val PR-AUC wanders 0.507–0.573 with no trend while train loss keeps falling |
| H3 | High | PLAUSIBLE | Encoder learning rate 1e-5 was set for a domain-pretrained encoder that does not exist (C1); the ImageNet encoder barely adapts |
| M1 | Medium | CONFIRMED (measured) | A false hazard ring around every NoData area: valid pixels next to NoData are 97–100 % "hazard" |
| M2 | Medium | CONFIRMED (code) | Sigmoid inside the model + fp16 autocast + clamped probability loss: saturated wrong pixels get zero gradient |
| M3 | Medium | CONFIRMED (arithmetic) | "Roughness" is the std of raw elevation (not detrended), so it is mostly slope again, and its meaning changes with DTM resolution |
| M4 | Medium | PLAUSIBLE | Per-tile min-max image scaling, with no ImageNet normalisation for an ImageNet encoder |
| M5 | Medium | CONFIRMED (code), effect UNVERIFIED | The "saturation" tile filter is relative to each tile, so it drops bright-dominated terrain, not saturated pixels |
| M6 | Medium | CONFIRMED (code) | Training-time recall/precision/F1/mIoU are averages of per-batch values, not pooled |
| M7 | Medium (test integrity) | CONFIRMED (measured), effect UNVERIFIED | The ortho CRS is relabelled from the DTM without reprojecting (13 locations); one test site with a changed sphere radius has never had its alignment checked |
| M8 | Medium | CONFIRMED (code) | One dropout layer at stride 32 is the only MC-dropout source |
| L1–L12 | Low / Info | — | hard-coded hyperparameters and dead config, rotation on every sample, stale docs, determinism, and more (below) |

---

## C1. The MAE stage never trains the encoder (Critical, CONFIRMED by measurement)

**Evidence**
- `src/models/mae.py:67`: `_, patches, mask, ids_restore, _ = self.encoder(x, ...)`. The backbone
  output (first element) is thrown away.
- `mae.py:70`: the decoder works only from `patches`.
- So the loss has no path to `encoder.backbone`. Its gradients are `None`, and AdamW skips those
  parameters because `zero_grad(set_to_none=True)` is used (`scripts/train_mae.py:234`).

**Measured.** I compared `checkpoints/mae_best.pt` with torchvision's ImageNet MobileNetV3-Large after the
same 3→1 channel averaging (`scratchpad/mae_check.py`):
- **174 of 174** backbone weight and bias tensors are **identical**;
- only the **92 BatchNorm running-statistics** tensors differ, by up to 197 in `running_var`. They were
  updated by forward passes on the synthetic MAE input in train mode.

**What it means**
- `--init mae` is ImageNet initialisation plus altered BN statistics. Stage 3 re-estimates those
  statistics anyway.
- Any thesis wording such as "encoder pretrained with MAE on CTX" is not true of the trained model.
- A MAE-vs-ImageNet ablation would be expected to tie, because the weights are the same.
- The MAE stage cost about 8–12 GPU-hours and produced no learned features.

**Fix (not applied).**
- If MAE is kept: feed the backbone output into the decoder and train the backbone on *real* image
  patches (see C2).
- Simpler: drop the MAE claim and describe the model as ImageNet-initialised.

## C2. The MAE task gives the answer away (Critical for the method claim, CONFIRMED by code)

- `encoder.py:239` returns `patches`, the patch embeddings **before** masking, not `patches_masked`.
- The decoder reconstructs each masked patch from that patch's own embedding plus a positional
  embedding (`decoder.py:107-111`). That is a per-patch autoencoder, not masked modelling.
- The reconstruction panels in `results/mae_verification/` therefore look good whether or not anything
  useful was learned.
- **A separate design problem:** even in the intended design, the backbone would see a 32×32 token grid
  upsampled 8× to 256² and projected to one channel (`encoder.py:221-235`). That input looks nothing like
  the real 512² image it sees in stage 3, so the features would not transfer.

## H1. Model selection is dominated by three val sites, one of them misregistered (High, CONFIRMED by measurement)

- **Mechanism:**
  - the checkpoint is picked on `val_pr_auc` pooled over all 7 val locations (`train_cnn.py:621-635`);
  - pixel-level PR-AUC weights each location by its hazard-pixel count.
- **Measured** on every 10th val tile (382 tiles), share of all val hazard pixels:

  | Location | Share |
  |---|---|
  | Canyon Walls_059382 | **35 %** |
  | Craters_017719 | 33 % |
  | Gullies_012459 | 25 % |
  | Dunes, Polar, Valleys, Volcanic together | **6 %** |
- Canyon Walls_059382 is the site with a 13–19 px image/DTM shift (K016).
- **Effect:** the selected epoch is the one that best fits three hazard-dense sites, including one where
  the image and labels don't line up. The four rare-hazard sites, where hazard recall is 3–16 % (E028),
  have almost no say.
- **Fix (not applied):** select on the mean of per-location PR-AUC (already computed every 5 epochs in
  `validate_per_location`), on a site set that excludes known-misregistered sites, or on val loss.

## H2. The "best" epoch is a noise peak; the model stops generalising after epoch 1–2 (High, CONFIRMED by measurement)

From `data/processed/cnn_v3clean_s42_train_log.csv`, 30 epochs:

| | Epoch 1 | Epoch 15 (selected) | Epochs 1–30 |
|---|---|---|---|
| Train loss | 0.0422 | 0.0296 | falls steadily to 0.0273 |
| Val loss | 0.0427 | 0.0432 | 0.0418–0.0470, lowest at epoch 14, no downward trend |
| Val PR-AUC | 0.507 | **0.573** | 0.507–0.573, mean about 0.53 |

- The val PR-AUC curve is flat noise around about 0.53. Picking its maximum (0.573) gives an
  optimistically biased val number (winner's curse).
- That biased number is then reused for all downstream val development, so the downstream val results
  are optimistic in the same way.
- The train/val gap opening from epoch 1 is the usual sign that the model memorises site-specific
  appearance. Ten noisy, label-shifted sites (H1, K016, K023) make this worse.
- **Fix (not applied):**
  - report the val-loss-selected or last-epoch model next to the peak;
  - expect test to land nearer 0.53 than 0.57;
  - for a new run, use stronger regularisation or early stopping on per-location mean PR-AUC
    (see H1).

## H3. The encoder learning rate assumes pretraining that doesn't exist (High, PLAUSIBLE)

- `train_cnn.py:538-541` hard-codes encoder lr 1e-5 and decoder lr 1e-3. The comment's reason is
  "MAE-pretrained" encoder vs "fresh" decoder.
- Because of C1, the encoder holds ImageNet natural-image features. They need to adapt to single-channel,
  orbital, shadow-dominated HiRISE images.
- With warm-up from ×0.1, the encoder trains at 1e-6 → 1e-5. Together with the flat val curves (H2),
  the backbone has likely moved very little from ImageNet.
- **Hypothesis test (not run):** compare one short run with encoder lr 1e-4 and one with the encoder
  frozen, both against E019, on per-location val PR-AUC. If frozen ≈ E019, the encoder isn't adapting.

## M1. False "hazard" ring around every NoData area (Medium, CONFIRMED by measurement)

- **Cause:**
  - `src/data/dem_processing.py:102-104` fills NoData elevation with the **mean of the whole DTM**. The
    comment says "local mean"; the code computes a global mean.
  - The real terrain next to a hole or DTM edge then sits beside a jump of tens to hundreds of metres.
  - `np.gradient` (slope, 1 px reach) and the 7×7 `uniform_filter` (roughness, 3 px reach) turn that jump
    into steep slope and high roughness on **valid** pixels.
  - Only the NoData pixels themselves are reset to 0 (`:112`, `:153`).
- **Measured** on the 7 val DTMs (full rasters):

  | Location | Valid px ≤ 1 px from NoData | 2–3 px from NoData | Interior (> 10 px) |
  |---|---|---|---|
  | Canyon Walls_059382 | 99.5 % hazard | 96.6 % | 32.8 % |
  | Craters_017719 | 99.8 % | 98.1 % | 25.0 % |
  | Dunes_022534 | 99.5 % | 96.6 % | **0.5 %** |
  | Gullies_012459 | 99.4 % | 93.7 % | 19.7 % |
  | Polar_057851 | 99.3 % | 93.8 % | **0.6 %** |
  | Valleys_042016 | 99.9 % | 99.1 % | 4.3 % |
  | Volcanic_046700 | 97.3 % | 90.2 % | 2.3 % |

- **Size inside the tiles** (most tiles have no NoData, because of the 10 % reject):
  - 0.2 % of all val hazard pixels;
  - but **4.9 % at Polar**, 2.1 % Dunes, 1.5 % Volcanic, 1.0 % Valleys. Those are the rare-hazard sites
    where the CNN's recall is weakest.
- **Shortcut risk:** in those tiles the image is near-black at NoData (mean 0.000–0.006, except Canyon
  Walls 0.44). So "edge of a black region → hazard" is an easy shortcut for the CNN to learn.
- **Planner effect:** the same rings appear in the planner's true-cost maps, so paths near NoData are
  scored as crossing hazards.
- **Fix (not applied):** compute slope and roughness with NoData-aware operators (fill with NaN and use a
  normalised convolution), or mark every pixel within 3 px of NoData as invalid. This changes all labels,
  so it is a relabel and retrain, not a patch.

## M2. Sigmoid inside the model + fp16 autocast + clamped probability loss (Medium, CONFIRMED by code; size not measured)

- **The chain:**
  - the model ends in `nn.Sigmoid()` (`risk_model.py:173-176`) and runs under fp16 autocast in training
    (`trainer.py:56-58`);
  - fp16 rounds probabilities above about 0.9995 to exactly 1.0;
  - `focal_loss` then casts to fp32 and clamps to [1e-6, 1 − 1e-6] (`losses.py:104`). `clamp` passes
    **no gradient** for values outside the range.
- **Effect:** a confidently wrong pixel (sigmoid saturated in fp16) gets zero gradient, so the worst
  errors stop being corrected. The same applies at the low end.
- **Standard practice:** have the model output logits and compute the focal loss or `BCEWithLogits` on
  logits, e.g. `torchvision.ops.sigmoid_focal_loss`. Apply the sigmoid only at inference.

## M3. "Roughness" is mostly slope again, and resolution-dependent (Medium, CONFIRMED by arithmetic)

- **Definition:** roughness is the std of *raw* elevation in a 7×7 px window (`dem_processing.py:149-152`),
  with no plane or trend removed.
- **On a perfectly smooth plane of slope θ,** that std is 2·g·tanθ (g = pixel size). It reaches the
  2.0 m limit at:
  - **45°** on a 1 m DTM;
  - **26.6°** on a 2 m DTM.
- So on 2 m DTMs the "roughness" criterion fires on smooth slopes just above the 20° slope limit. On
  1 m DTMs it adds little beyond slope. The roughness term isn't measuring surface roughness, and it
  behaves differently on the 15 DTMs at 2 m (K003).
- **Conventional definition:** RMS of the residual after a local plane fit (detrended), over a window
  fixed in **metres**.
- **Fix (not applied):** a label change, so it needs a relabel and the D-log.

## M4. Image scaling is per-tile min-max, with no ImageNet normalisation (Medium, PLAUSIBLE)

- `tiling.py:77-89` scales each tile with its own min and max over all pixels.
  - One bright or dark outlier, such as a specular rock or a black NoData collar, compresses the
    contrast of the whole tile.
  - Albedo differences between terrains, such as dark dunes vs bright plains, are erased.
  - Overlapping tiles show the same ground at different intensities.
- The ImageNet-initialised encoder (C1) gets [0, 1] input without the ImageNet mean and std. BN after
  the first conv absorbs part of this during training.
- **Conventional:** robust per-scene or per-location percentile scaling (e.g. 1st–99th), then a fixed
  normalisation.

## M5. The "saturation" tile filter is relative, so it drops bright terrain (Medium, CONFIRMED by code; effect UNVERIFIED)

- **What it does:** `tiling.py:92-96` rejects a tile when more than 30 % of its pixels are ≥ 0.95 **after
  per-tile min-max**.
- **What the docstring says:** "within 5 % of the pixel bit-depth max". The code doesn't do that.
- **Effect:** the filter removes tiles whose histogram is dominated by their brightest values. That can
  happen on bright ice, bright dunes, or any tile with a dark shadow occupying a small part of it. It is
  a content-based selection, not a quality filter.
- **Size unknown:** the rejection counts aren't in the manifest. The tiling logs, if kept, would give
  them.
- **Fix:** test raw DN against the sensor's bit depth instead.

## M6. Training-time threshold metrics are per-batch averages (Medium, CONFIRMED by code)

- `trainer.py:134-140, 166` averages recall, precision, F1 and mIoU over batches. A batch with no hazard
  pixels contributes recall ≈ 0 (`tp / (0 + eps)`).
- So the logged `val_hazard_recall` and related values aren't pooled metrics and are biased downward on
  sparse sites. E028's numbers come from a separate script; check that it pools before relying on any
  `val_*` threshold value from the training logs.
- Model selection is unaffected (it uses PR-AUC).

## M7. Ortho CRS relabelled without reprojecting; one test site unchecked (Medium for test integrity, CONFIRMED by measurement; effect UNVERIFIED)

- **What the code does:** `hirise_loader.py:146-177` copies the DTM's `lat_ts`, `lat_0` and `R` into the
  ortho's CRS before `gdalwarp`, and never reprojects.
- **Measured** (CRS headers of all 50 pairs):
  - 13 locations had `lat_ts`/`lat_0` swapped (7 train, 2 val, 4 test; ortho `lat_ts = 0`,
    `lat_0 = X`; DTM the reverse);
  - two of them also had a different sphere radius: Gullies_014081 (train) and Gullies_005943 (test),
    with ortho R 3,396,190 m vs DTM 3,389,570 / 3,387,890 m.
- **Why it matters:** relabelling R without reprojecting is only correct if the ortho's coordinates were
  really computed on the DTM's sphere. Otherwise a 0.2 % scale error far from the projection origin
  becomes a shift of hundreds of metres or more.
- **Train is fine:** the existing alignment check shows Gullies_014081 within 1 px (K022 table), so the
  relabelling is right there.
- **Test is unchecked:** Gullies_005943 is the only location with a 1 m `RED_C` ortho. Its alignment has
  never been checked, because test is untouched.
- **Done (2026-10-30, owner-approved, geometry only):** all 14 test locations were checked (K034,
  `results/tables/phase5_test_alignment.csv`).
  - Gullies_005943 aligns (median shift 1.6 px), so the R relabelling is fine there too.
  - 12 of 14 sites are within about 3 px.
  - **Canyon Walls_074900 (≈ −10 px) and Valleys_029246 (≈ −16 px)** show a consistent column shift, the
    same pattern as val Canyon Walls_059382 (K016). Neither had its CRS relabelled, so the cause is
    something else, still unknown.

## M8. One dropout layer is the only MC-dropout source (Medium for uncertainty claims, CONFIRMED by code)

- The only `nn.Dropout` is in the ASPP projection, at 16×16 resolution (`risk_model.py:110`).
- MC-dropout spread therefore reflects uncertainty in the stride-32 context features only. It can't
  express pixel-level boundary uncertainty.
- That is consistent with uncertainty-aware planning giving no gain (E027). It should be stated as a
  limitation of the uncertainty method, not of uncertainty in general.

## Low / Info

| ID | Where | Finding |
|---|---|---|
| L1 | `train_cnn.py:538-548`, `risk_model.py`, `augmentations.py:131-145`, `tiling.py:39-48`, `trainer.py:121` | Key hyperparameters are hard-coded: encoder/decoder LRs, warm-up length and start factor, eta_min, ASPP rates, dropout, augmentation strengths, tiling thresholds, ranking-metric sample size. Meanwhile `configs/cnn.yaml` has fields nothing reads (`training.lr`, `optimizer`, `lr_schedule`, `model.pretrained_imagenet`, `checkpoints.*`, `logging.*`, `pin_memory`), and `configs/datasets/dem.yaml` `tiling:` and `splits:` are never read. The config doesn't describe the run. |
| L2 | `augmentations.py:186-193` | Rotation is applied to **every** training sample (angle U(−15°, 15°), never skipped), with bilinear resampling. Train images are always slightly smoothed; val and test never are. Reflection padding also fills the rotated corners with mirrored terrain and labels. |
| L3 | `train_cnn.py:89-93`, `run_oof_cnn.sh:13`, `make_oof_folds.py:26` | The D010/D011 exclusion list is copied in three places, and `cnn_head_refit_v3.py` has a fourth copy. They can drift apart. |
| L4 | `losses.py:145-151` | The TV smoothness term covers NoData pixels too; it isn't masked by validity. |
| L5 | `manifest_dataset.py:37-40` | v3 risk tiles (NaN at NoData) are loaded and bilinearly rotated every step, then thrown away. This wastes I/O; it does no harm. |
| L6 | `train_cnn.py:188-202` | Seeds are set, but `cudnn.deterministic` and `use_deterministic_algorithms` aren't, so reruns aren't bit-identical. The production CNN is a **single seed**; the planned seeds 123 and 7 (docs/cnn_retrain.md Phase 3) weren't trained. |
| L7 | `tiling.py:223-229` | Tile files are written only when they're missing or `--overwrite` is given. A re-tile after a label change, without `--overwrite`, silently keeps the old arrays while the manifest is rewritten. |
| L8 | `hirise_loader.py:291` | The ortho (0.25–0.5 m) is downsampled 2–8× with gdalwarp `bilinear`. Whether gdalwarp widens the bilinear kernel when downsampling depends on the GDAL version. If it doesn't, the image is aliased. UNVERIFIED; check the GDAL docs for the installed version, or use `-r average`. |
| L9 | `encoder.py:147-156` | The MAE hooks are on `features[1]` ("stride-4"; really stride 2) and `features[-2]` ("stride-32"; really the 160-ch block, not the 960-ch output). The labels are wrong; it only matters for C1/C2. |
| L10 | `normalize.py:57-106`, `mae.py:13`, `decoder.py:46`, `risk_model.py:8-17` | Stale docs and dead code: `to_cnn_input` replicates to 3 channels for a 1-channel model, and the docstrings say 3-channel / 768-dim patches. A reader gets the wrong picture. |
| L11 | `dem_processing.py:107-108` | Slope uses central differences over 2 px, which amplifies sub-metre DTM noise into salt-and-pepper hazards (already recorded as K023). |
| L12 | Whole pipeline | The same 7 val locations pick the CNN epoch, the OOF CNNs' epochs, every planner variant and the judge. Every val number in the project is somewhat optimistic for that reason; only the single test run removes the bias. |

## Checked and found OK

- **Splits are by location, and footprints don't overlap.** I checked the DTM bounds of all 50
  locations: no train/val/test footprint overlaps. The closest cross-split pair is Volcanic_046252
  (train) and Volcanic_064700 (test), centres 22 km apart.
- **Val stays out of training.** `train_cnn.py:254` refuses train/val location overlap, and
  `filter_locations` refuses to drop val locations. The OOF folds hold out whole locations.
- **Every model parameter is trained.** All of them are in `features` or `decoder`, and both groups are
  in the optimiser.
- **Spatial augmentations keep the mask consistent.** Masks use nearest + round and stay in {0, 1}.
- **Validity masks** are applied in the focal loss, the threshold metrics and the PR-AUC sample. The val
  prevalence check passed (0.1535 = 0.1535).
- **Reflect padding is negligible:** 11 of 19,075 train tiles touch it (0.01 % of pixels), and no val
  tiles do.
- **The image is black on less than 0.35 % of valid DTM pixels** in every val location.
- **MC dropout keeps BatchNorm in eval mode** (`cnn_maps.py:69-84`), and inference matches
  `precompute_graphs.py`.
- **Run safeguards work:** refusal to overwrite, resume-flag matching, the run-name guard, atomic
  checkpoint saves.

## What may explain the weak CNN

Ranked by how much each could plausibly matter. **None of this is tested yet.**

1. **No domain pretraining, plus a frozen-ish encoder** (C1, H3). The encoder is essentially ImageNet,
   adapting at 1e-5.
2. **Label definition and label noise** (M3, M1, K023, K016). Part of the target isn't learnable from
   the image: smooth 2 m slopes labelled as "rough", DTM speckle, misregistration, NoData rings.
3. **Selection and overfitting** (H1, H2). The epoch is picked on three hazard-dense sites, at a noise
   peak, after the model has started memorising sites.
4. **Optimisation detail** (M2). Saturated wrong pixels stop learning.
5. **Input handling** (M4, M5, L2). Contrast changes from tile to tile, content-based tile dropping, and
   a train/eval blur mismatch.

Only C1/C2 (wording) and M7 (a pre-test check) need action without a new CNN run. Every other fix
means relabelling and/or retraining. That is a new pre-registered experiment and your decision; D015
currently says no CNN rework.

## How these were checked (scripts in the session scratchpad; read-only; CPU)

- `mae_check.py`: compares `mae_best.pt` with ImageNet weights (C1).
- `label_checks.py`: compares CRS headers for all 50 pairs (M7); measures hazard rate vs distance to
  NoData on the val DTMs (M1); measures the black-image share.
- `tile_ring.py`: per-location hazard-pixel shares, the ring share inside tiles, and image values at
  NoData (H1, M1).
- `overlap.py`: DTM footprint overlap between splits.
- `pad_check.py`: share of tiles touching the reflect padding.
- `trainlog.py`: the per-epoch E019 curves (H2).
