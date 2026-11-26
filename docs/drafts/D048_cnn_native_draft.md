# DRAFT - D048: cnn native (2x-resolution input) retrain (pre-registration)

Status: draft, written 2026-11-08. Nothing trained yet. This file is not the decision log. The owner copies
section 3 into `docs/decision_log.md` **before** the full training run (runbook step 4), after filling the
three placeholders (marked `[OWNER]`). Plan: `docs/superpowers/plans/2026-11-08-cnn-native.md` (section
"Owner runbook" lists the commands in order).

Planned IDs: **D048** (this rule), **E048** (training, run `cnn_native_s42`), **E049** (comparison with A),
**E050** (val pipeline, only after the gate).

## 1. In plain words

- **cnn native** is the A recipe (E035 / D043) with one change: the image goes in at 2x the DTM grid
  (1024^2 image for the same ground footprint as today's 512^2 tile). Labels, pixels, train rows and
  exclusions are unchanged.
- Output stays 512^2 (decoder output = input / 2).
- Batch 4 x grad_accum 2 (effective 8, as A) if batch 8 does not fit 8 GB; fixed after the GPU smoke.
- Comparison with A on the E012 pixels, `--tie_margin 0`. Gate: the val pipeline runs only on `accept_new_cnn`.

## 2. Measured smoke facts (not results; no training number exists yet)

Registration check, smoke (`--check 3`, 7 val sites, 3 tiles per site, tiles in
`data/processed/smoke_tiles_native2`; source: `.superpowers/sdd/2026-11-08-cnn-native/task-1-report.md`):
passed at all 7 sites; median r0 0.9963-0.9996, min r0 >= 0.9939; best shift (0,0) share 1.0 at every site.
Rebuilt smoke: r0 >= 0.994, share 1.0.

```
site                           n  median_r0   min_r0  share_shift00
Canyon Walls_059382            3     0.9995   0.9993          1.000
Craters_017719                 3     0.9996   0.9992          1.000
Dunes_022534                   3     0.9969   0.9963          1.000
Gullies_012459                 3     0.9994   0.9992          1.000
Polar_057851                   3     0.9963   0.9939          1.000
Valleys_042016                 3     0.9987   0.9955          1.000
Volcanic_046700                3     0.9993   0.9991          1.000
```
(smoke check, 3 tiles per site)

Full registration-check tables (owner, runbook step 2):
- `--split val --check 20`: `[OWNER: paste table]`
- `--split train --check 5`: `[OWNER: paste table]`

CPU micro-smoke (a CPU run; not a timing figure for GPU): batch 2 x grad_accum 4 (owner-approved; batch 1
fails in the BatchNorm of the ASPP pooling branch), 8 train / 2 val tiles, 1 epoch, 1 optimiser step, finite
loss, 81.6 s on CPU.

Facts for choosing the batch: plan default CN_BATCH=4, CN_ACCUM=2; fallback 2 x 4. BatchNorm needs batch >= 2
in training.

GPU smoke (runbook step 3):
- batch 8 x accum 1 tried first: fits / OOM `[OWNER fills]` (section 0 allows 4 x 2 only if batch 8 does not fit 8 GB)
- batch / grad_accum actually used: `[OWNER]`
- smoke epoch time and peak memory: `[OWNER]`

## 3. Entry text (decision-log format)

D048 - 2026-11-08 - cnn native: design and decision rule, written BEFORE the full training run (plan: docs/superpowers/plans/2026-11-08-cnn-native.md; planned IDs E048 training, E049 comparison, E050 val pipeline). - PURPOSE: test whether feeding the CNN an image at 2x the DTM grid raises the within-location ranking of the pipeline CNN, with the A recipe otherwise unchanged. - BASELINE: A = checkpoints/cnn_recipe2_s42_best.pt (E035 / D043), mean per-site val AUROC 0.7813 on the E012 pixels. - NAME: the CNN is cnn native, the run is the native run; run name cnn_native_s42, architecture key deeplab_mbv3_native2, CNN set native, tile tag native2, val graph dir data/processed/graphs_N_ad_s0p5. - INPUT: image at 2x the DTM grid for every site (1 m-DTM sites get 0.5 m images, 2 m-DTM sites get 1 m images). Each tile has the same ground footprint as today's 512^2 tile, as a 1024^2 image, warped from data/processed/tif_cache/browse/<ortho>.tif onto the DTM grid scaled by 1/2 with bilinear resampling (as A's tiles) and the same CRS fix (fix_browse_crs_to_match_dem); per-tile min-max normalised (src/data/tiling._normalise_image) and stored as uint8 (about 23 GB for train + val). - LABELS AND PIXELS: unchanged, the existing v3 512^2 risk/hazard/valid npy files; the native manifest is the v3 manifest with only image_npy replaced. - MODEL: RiskEstimator with decoder output size = input size / 2; hazard and aux outputs are (B, 1, 512, 512) for a (B, 1, 1024, 1024) input. - TRAINING: exactly A's recipe (E035 / D043): --init imagenet --target v3 --encoder_lr 1e-4 --loss_on_logits --aux_risk_weight 0.1 --select_on per_location_pr_auc --seed 42, same train manifest rows and exclusions. Only differences: the input, and batch / grad_accum, set to 4 x 2 (effective 8, as A) if batch 8 does not fit 8 GB; batch / accum actually used: [OWNER: fill after the GPU smoke], smoke epoch time: [OWNER: fill after the GPU smoke], registration-check table: [OWNER: paste the --check 20 (val) and --check 5 (train) tables]. - DECISION: eval_cnn_compare.py --tie_margin 0; cnn native beats A iff its mean per-site val AUROC on the E012 pixels is strictly higher than A's (0.7813). - REPORTED, NOT DECIDING: delta with paired CI, delta without Canyon Walls_059382, per-site values, PR-AUC, recall at FPR. - READING BANDS: delta >= +0.03 clear; +0.01 to +0.03 within single-seed noise; < +0.01 no gain. - GATE: the val pipeline runner refuses to start unless results/tables/cnn_native_val_decision.json says accept_new_cnn. - VAL PIPELINE (E050, only after the gate): graphs adaptive x0.5 with cnn native; check_graphs and merge stats; corridor base on all 76,400 val pairs, keys oracle, px, sp_k1, grid_k1, 5 shards; timing base; threshold metrics at p >= 0.5 on val for A and cnn native; readout vs A's existing fp_val_ad_s0p5_base run, with A's lean timing fp_timing_val_ad_s0p5_base_lean_timing.json, dropping Canyon Walls_059382. - NEVER: test tiles, test graphs or --final_test with cnn native. There are no native test tiles; any test request must fail. - DISCLOSURES: (a) single seed (42); a delta below about +0.03 is inside single-seed noise and is reported as such. (b) BatchNorm batch: [OWNER: if the 2 x 4 fallback is used, state it] batch 4 (or 2) per step instead of A's 8 changes BatchNorm statistics; the input also changes at the same time, so the two are not separated. (c) 8-bit storage: tiles are stored as uint8 after min-max normalisation (quantisation step 1/255), A's tiles are float. (d) Bilinear warp as A: the native image is a bilinear resample of the browse ortho, as A's image is; no sharper resampling is used. (e) 2 m-DTM sites get a 1 m image, not 0.5 m, so the factor of 2 is relative to the DTM grid, not a common ground resolution. (f) The test split cannot be used: no native test tiles exist, and Gullies_005943's test ortho is only 1 m, so a native test run is impossible. (g) A and cnn native are compared on the same 7 val sites (shared optimism, as D013 f). (h) Edge tiles: past the bottom/right raster edge the native image is reflect-padded on the DEM grid (each native pixel keeps its position inside its DEM pixel), the same mirror as A's labels and images; the 2x2 block mean of a native edge tile equals the DEM-grid reflect pad exactly (unit test test_edge_pad_mirrors_at_dem_grid). Inside the padded strip the image is still a mirror, not real terrain, as for A. (i) Warper: native tiles are warped with rasterio WarpedVRT (bilinear) from tif_cache/browse, while A's tiles came from gdalwarp-aligned tifs; same GDAL warper family, not pixel-exact (smoke registration r0 >= 0.994, best shift (0,0)). (j) Normalisation: per-tile min-max is taken over the 1024^2 native tile, versus 512^2 for A, so the contrast differs slightly. - alternatives: stop at A with no native run; native test tiles (impossible, see f). - consequences: if accept_new_cnn, the E050 val pipeline runs; otherwise E049 is reported as "no gain over A" and nothing downstream changes.

## 4. Owner steps (from the plan's runbook)

Runbook steps 0-3 come first (tiles, registration check, GPU smoke), then step 4 copies section 3 into
docs/decision_log.md with the placeholders filled, then step 5 (train, E048), step 6 (compare, E049) and
step 7 (val pipeline, E050, only on `accept_new_cnn`). Exact commands: plan section "Owner runbook".
