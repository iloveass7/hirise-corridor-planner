# CNN architecture review: how the hazard CNN is built, end to end

2026-10-30. Read-only review of the code that produces the production CNN
`checkpoints/cnn_v3clean_s42_best.pt` (E019) and its four out-of-fold (OOF) copies. Nothing was changed.
Problems found along the way are listed separately in [cnn_red_flags.md](cnn_red_flags.md). This file only
describes what the code does, in pipeline order, with file references and the values actually in use.

```
HiRISE DTM (.IMG) ──► GeoTIFF ──► slope, roughness ──► hazard label (v3) ─┐
HiRISE ortho (.JP2) ─► GeoTIFF ─► warp onto DTM grid ─────────────────────┼─► 512×512 tiles ─► manifests
                                                                          │       (stride 256)
CTX tiles ─► "MAE" stage 0 ─► encoder checkpoint ─────────────────────────┘
                                         │
tiles + manifests ─► TilePair / HazardTargetTilePair ─► augment ─► MobileNetV3 + DeepLabV3+ ─► sigmoid map
                                                                          │
                                       focal + TV loss (valid pixels) ◄───┘   select epoch on val PR-AUC
```

## 1. Raw inputs

| Input | Where | Notes |
|---|---|---|
| Location list | `data/raw/mars_terrain_vault.csv` | alias, terrain, DTM file, ortho file, status. Only `status == Verified` rows are used (`src/data/dem_loader.py:155`) |
| DTMs | `data/raw/dem/*.IMG` (PDS) | 50 locations, 7 terrain types. Two grid sizes: about 1.0 m/px (35 locations) and about 2.0 m/px (15 locations: 11 train, 1 val, 3 test; K003) |
| Orthoimages | `data/raw/hirise_browse/*.JP2` | Called "browse" in the code, but they are the DTM's ortho products: `_RED_A_` (0.25 m), `_RED_B_` (0.5 m), and one `_RED_C_` (1 m, test location Gullies_005943) |
| CTX tiles (stage 0) | `data/raw/ctx/sliced_tiles_{1,2}` | Used only by the MAE stage |

## 2. Conversion and alignment: `scripts/process_dems.py`

For each location, run in parallel worker processes:

1. **DTM → GeoTIFF** (`dem_loader.py:62-98`). Float32. The NoData value is rewritten to the canonical
   `-3.40282e+38`.
2. **Ortho JP2 → GeoTIFF** (`hirise_loader.py:57-94`). Cast to uint16; the JP2's NoData tag is dropped.
3. **CRS repair** (`hirise_loader.py:146-177`). Where the ortho's `lat_ts`/`lat_0` differ from the DTM's,
   or its sphere radius `R` does, the ortho CRS is relabelled with the DTM's values. Nothing is
   reprojected. This fired for 13 of the 50 locations; 2 of them also had a different `R`.
4. **Warp the ortho onto the DTM grid** (`hirise_loader.py:257-310`). `gdalwarp` uses the DTM's
   extent, width and height, with bilinear resampling. The image now has exactly the DTM's pixel grid:
   1 or 2 m. The ortho is downsampled by 2–8× to get there.
5. **Labels** (`src/data/dem_processing.py:245-350`):
   - **Validity:** `elevation != nodata`.
   - **Slope:** `arctan(|∇z|)` from `np.gradient`, i.e. central differences over 2 px. The pixel size is
     read from the GeoTIFF transform. NoData pixels are first filled with the mean elevation of the whole
     DTM.
   - **Roughness:** standard deviation of the raw elevation in a 7×7 px window (`uniform_filter`), with
     the same NoData fill.
   - Writes `<alias>_{slope,roughness,risk,hazard,validity}.tif` to `data/processed/labels/`. These
     labels follow the legacy rule.

## 3. The hazard rule in use: physical_v3

All limits come from `configs/base.yaml` → `hazard:`, read through `src/data/hazard_rule.py`.

| Parameter | Value |
|---|---|
| Slope limit X | 20° (from rover capability, Ono et al.) |
| Roughness limit Y | 2.0 m (a design choice) |
| Roughness window | 7 px, i.e. 7 m or 14 m depending on the DTM |
| Pixel hazard | `slope >= 20° OR roughness >= 2.0 m` (`hazard_rule.py:84-94`) |
| Risk | `clip(max(slope/20, rough/2), 0, 1)`, exactly 1.0 on hazard pixels (`hazard_rule.py:97-117`) |
| Node truth (graphs) | ≥ 50 % of a node's valid pixels are hazardous |

`scripts/relabel.py` recomputes risk and hazard from the cached slope and roughness tifs with this rule.
It writes them to `data/processed/labels_physical_v3/`. With `--tiles`, it cuts them on the existing
tile grid and checks that the cut validity matches the old `*_valid.npy` for every tile. It then writes
`tile_manifest_physical_v3_{train,val}.csv`. Image and validity tiles are reused from the legacy tiling;
only the risk and hazard tiles are new.

## 4. Tiling: `scripts/tile_dataset.py` → `src/data/tiling.py`

- Tiles are 512×512 with stride 256 (50 % overlap). Each raster is reflect-padded on the right and bottom
  to cover the edge (`tiling.py:55-74`).
- A tile is rejected if more than 10 % of it is DTM NoData (`tiling.py:99-102`).
- A tile is also rejected if more than 30 % of its pixels are ≥ 0.95 *after* per-tile min-max scaling
  (`tiling.py:92-96`).
- **Image:** per-tile min-max to [0, 1] over all 512² pixels (`tiling.py:77-89`). There is no global or
  ImageNet normalisation anywhere downstream.
- **Saved per tile:** `_image.npy` (float32), `_risk.npy` (float32; NaN filled with 0.05 in the legacy
  tiles, NaN kept in v3), `_hazard.npy` (uint8), `_valid.npy` (uint8).
- **Tile counts:**

  | Split | Tiles | Locations | Note |
  |---|---|---|---|
  | train | 19,075 | 29 | 16,345 tiles / 26 locations after the D010/D011 exclusions |
  | val | 3,820 | 7 | |
  | test | — | 14 | cut but never loaded during development |

## 5. Splits: `src/data/splits.py`

- **Location-level split, stratified by terrain:** per terrain, 1 val, 2 test, the rest train, with
  seed 42.
- **Resulting split:** train 29, val 7 (one per terrain), test 14 locations.
- **No geographic overlap:** no DTM footprint overlaps another (checked for this review). The closest
  cross-split pair is Volcanic_046252 (train) and Volcanic_064700 (test), whose centres are 22 km apart.
- **OOF folds** (`scripts/make_oof_folds.py`): 4 location-grouped folds over the 26 clean train
  locations, spreading terrain types across folds. Fold *k* is trained with the D010/D011 locations and
  fold *k*'s locations excluded (`scripts/run_oof_cnn.sh`).

## 6. Dataset and augmentation (training time)

- `HazardTargetTilePair` (`src/data/manifest_dataset.py:29-40`) loads the four arrays.
  - It augments them together, then sets `risk := hazard` (0/1).
  - The loss binarises "risk" at 0.7, so the training target is exactly the v3 hazard mask.
  - The validity mask is `valid_npy`.
  - At start-up, `train_cnn.py:476-482` checks that the val prevalence seen by the loss (0.1535) equals
    the manifest's. Train prevalence is 0.1667.
- **Train augmentation** (`src/data/augmentations.py:115-200`):
  - spatial: horizontal and vertical flips, each with p = 0.5;
  - spatial: rotation by U(−15°, 15°) on **every** sample, via `grid_sample` with reflection padding
    (bilinear for image and risk, nearest + round for hazard and validity);
  - image only: brightness ±0.2, contrast ±0.2 around the tile mean, Gaussian noise σ ~ U(0, 0.02), each
    clamped to [0, 1].
- **Val and test:** no augmentation.
- **Batch:** `image (B,1,512,512)`, `risk (B,512,512)`, `hazard`, `valid`, `alias`, `row`, `col`.

## 7. Stage 0: the "MAE" encoder (`scripts/train_mae.py`, `src/models/{mae,encoder,decoder}.py`)

The intended design is MAE pretraining on CTX, with the MobileNetV3 encoder transferred to stage 3.

**What the code does:**

1. A 16×16 patch embedding (conv, 64-d) plus a positional embedding turns the 512² image into 1,024
   tokens (`encoder.py:213-214`).
2. 75 % of tokens are replaced by a mask token (`encoder.py:158-190`).
3. The masked token grid (32×32×64) is upsampled to 256×256 and projected to 1 channel. This synthetic
   image goes through the MobileNetV3 backbone, which starts from ImageNet weights with its first conv
   averaged to 1 channel (`encoder.py:221-235`, `train_mae.py:177-181`).
4. The encoder returns the **unmasked** patch embeddings (`encoder.py:239`). `MaskedAutoencoder.forward`
   discards the backbone output (`mae.py:67`). The 4-layer MLP decoder reconstructs every patch from its
   own unmasked embedding, plus a positional embedding (`mae.py:70`, `decoder.py:87-113`).
5. The loss is per-patch-normalised MSE on masked patches (`decoder.py:120-152`).
6. Training: AdamW, lr 1.5e-4, weight decay 0.05, cosine schedule, 200 epochs, batch 64, AMP.
   `mae_best.pt` holds `encoder.state_dict()`.

**Consequence**, confirmed against the checkpoint (red flag C1): the backbone never receives a gradient.
`mae_best.pt`'s backbone weights are the ImageNet weights, unchanged. Only the BatchNorm running
statistics differ, because the backbone ran forward on the synthetic input in train mode. So "MAE init"
in stage 3 is in practice ImageNet init with altered BN statistics.

## 8. Stage 3 model: `src/models/risk_model.py`

| Part | Detail | Shape |
|---|---|---|
| Input | 1-channel tile in [0, 1] | (B, 1, 512, 512) |
| Encoder | torchvision `mobilenet_v3_large().features`; first conv averaged 3→1 channels (`encoder.py:44-61`) | — |
| Skip tap | forward hook on `features[2]` | (B, 24, 128, 128), stride 4 |
| Deep tap | forward hook on `features[-1]` | (B, 960, 16, 16), stride 32 |
| ASPP | 1×1, three 3×3 atrous convs (rates 6, 12, 18), image pooling; concat → 1×1 → 256, BN, ReLU, **Dropout 0.5** | (B, 256, 16, 16) |
| Decoder | upsample to stride 4; concat with 48-ch skip projection; two 3×3 convs → 256 | (B, 256, 128, 128) |
| Head | bilinear upsample to 512; 1×1 conv → 1; **Sigmoid** inside the model | (B, 1, 512, 512) probabilities |

- **Initialisation** (`build_risk_model`, `risk_model.py:341-377`):
  - `--init mae` builds a randomly initialised backbone, adapts its first conv, then loads every
    `backbone.features.*` tensor from `mae_best.pt`. The log reports "308/308 weights", which counts
    BN buffers.
  - The decoder starts from PyTorch's default initialisation.
- **Size:** about 11.7 M parameters.

## 9. Loss, optimiser and schedule (`src/training/losses.py`, `scripts/train_cnn.py`, `configs/cnn.yaml`)

| Item | Value | Where it is set |
|---|---|---|
| Loss | focal, α 0.75, γ 2.0, on `target > 0.7`, averaged over valid pixels; plus 0.01 × total variation of the probability map over all pixels | `cnn.yaml` `loss:`; `losses.py:76-117, 145-151, 192-232` |
| Optimiser | AdamW, weight decay 1e-4; encoder lr **1e-5**, decoder lr **1e-3** | hard-coded, `train_cnn.py:538-541` (the config's `lr: 1e-4` is not used) |
| Schedule | linear warm-up ×0.1 → ×1 over 5 epochs, then cosine with T_max = 55, eta_min 1e-6; stepped once per epoch | hard-coded, `train_cnn.py:542-548` |
| Batch / epochs | 8 / up to 60 | `cnn.yaml` |
| Early stopping | patience 15 on `val_pr_auc` | `cnn.yaml` |
| Precision | AMP (fp16 autocast) in training, with gradient clipping at 1.0 after unscaling; validation in fp32 | `trainer.py:55-63` |
| Workers / seed | `num_workers` 2; seed 42 for Python, NumPy, torch and the shuffling generator. cuDNN determinism is not set | `train_cnn.py:188-202` |

## 10. Training loop and model selection (`scripts/train_cnn.py:583-685`, `src/training/trainer.py`)

- **Every epoch:**
  - one training pass;
  - one val pass over all 3,820 val tiles;
  - `scheduler.step()`;
  - checkpoints `best` (if improved), `epoch_XXXX` and `latest`;
  - the CSV log is rewritten.
- **Val metrics:**
  - loss components, averaged per batch;
  - recall, precision, F1 and mIoU at prediction threshold 0.5, computed per batch and then averaged
    over batches (`trainer.py:134-140, 166`);
  - PR-AUC and AUROC over a random sample of up to 20,000 valid pixels per batch, pooled over the epoch
    (`trainer.py:121-174`).
- **Selection:** the best `val_pr_auc`, **pooled over all 7 val locations**.
- **Per-location val metrics:** logged every 5 epochs, not used for selection.
- **Production run (E019):**
  - 30 epochs, then early stopping;
  - best epoch **15**, val PR-AUC 0.5733 (AUROC 0.834);
  - over epochs 1–30, val PR-AUC moves between 0.507 and 0.573 with no trend;
  - train loss falls steadily, 0.042 → 0.027, while val loss is lowest at epoch 14 (0.0418), about the
    same as epoch 1 (0.0427).
- **Outputs:**
  - `checkpoints/<run>_{best,latest,epoch_XXXX}.pt`;
  - `data/processed/<run>_train_log.csv`;
  - `results/stage3_<run>/` (`run_meta.json` with config, environment and data summary; loss curves;
    prediction panels);
  - `results/logs/<run>.log`.
- **Safeguards:**
  - refuses to overwrite outputs;
  - `--resume` checks that data, target and seed flags match;
  - refuses to drop val locations.

## 11. Inference and downstream use (`src/evaluation/cnn_maps.py`)

- **Which checkpoint:**
  - val tiles use `cnn_v3clean_s42_best.pt`;
  - train tiles use the OOF fold CNN that never saw that location (`oof_cnn_folds.csv`);
  - the test split is refused.
- **Forward pass:** `model.eval()`, `no_grad`, a 1-channel `(1,1,512,512)` tile, sigmoid output. This
  matches `scripts/precompute_graphs.py`, so graph node feature `x[:,5]` is the node mean of this map.
- **MC dropout** (`cnn_maps.py:69-84`): only `nn.Dropout` modules are switched to train mode, and BN
  stays in eval. There is a single dropout layer, in the ASPP projection, at stride 32.
- **Val ensemble** (D028): the full CNN plus the 4 fold CNNs.

## 12. Where each number lives

| Number | Source of truth |
|---|---|
| Hazard limits 20° / 2.0 m / 7 px / node fraction 0.5 | `configs/base.yaml` `hazard:` |
| Tile size 512 / stride 256 / NoData reject 10 % / saturation 30 % at 0.95 | constants in `src/data/tiling.py:39-48` (`configs/datasets/dem.yaml` repeats them but is not read) |
| Focal α, γ, TV weight, target threshold | `configs/cnn.yaml` `loss:` (defaults in `losses.py:34-39`) |
| Encoder / decoder learning rates, warm-up, eta_min | hard-coded in `scripts/train_cnn.py:538-548` |
| ASPP rates, dropout 0.5, skip width 48, decoder width 256 | hard-coded in `src/models/risk_model.py` |
| Augmentation strengths | defaults of `TrainAugmentation` (`augmentations.py:131-145`) |
| Ranking-metric sample (20,000 px per batch) | `trainer.py:121` |
| D010/D011 excluded train locations | `train_cnn.py:89-93`, `scripts/run_oof_cnn.sh:13`, `scripts/make_oof_folds.py:26` (three copies) |
