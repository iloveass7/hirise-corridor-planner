# CNN native (sharper image input) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the pipeline CNN on 2× sharper HiRISE input ("cnn native"). Compare it with CNN A on val. Only if it
beats A, run the val pipeline (graphs → corridor → timing → readout) with it. Test is never touched.

**Architecture:**
- New 1024² image tiles are cut from the full-resolution orthos already on disk, at 2× the DTM grid. The labels stay
  the existing 512² v3 tiles.
- A subclass of the existing DeepLabV3+/MobileNetV3 model decodes straight to the label grid, so its output is
  512²: no new parameters, same state_dict keys.
- Everything else reuses the existing scripts through four opt-in flags. Every default stays bit-identical.

**Tech Stack:** Python 3.12, PyTorch 2.5.1, rasterio (WarpedVRT), NumPy, unittest, bash + PowerShell launchers (Git Bash).

**Spec:**
- §0 below (the design agreed in conversation on 2026-11-08).
- Background: `docs/research/cnn_comparison_and_ceiling_2026-11-08.md` §4–§5.
- Existing recipe (unchanged): `docs/decision_log.md` D043.

---

## 0. Design (the spec)

- **Name:**
  - The CNN is **cnn native**; the run is the **native run**.
  - Run name `cnn_native_s42`, architecture key `deeplab_mbv3_native2`, CNN set `native`.
  - Tile tag `native2`, val graph dir `data/processed/graphs_N_ad_s0p5`.
- **Input:**
  - Image at **2× the DTM grid** for every site (input factor 2): 1 m-DTM sites get 0.5 m images, 2 m-DTM sites
    get 1 m images.
  - Each tile is the same ground footprint as today's 512² tile, as a **1024² image**.
  - Warped from `data/processed/tif_cache/browse/<ortho>.tif` onto the DTM grid scaled by 1/2, with bilinear
    resampling (as A's tiles), and the same CRS fix (`fix_browse_crs_to_match_dem`).
  - Per-tile min-max normalised (`src/data/tiling._normalise_image`), stored as **uint8** (disk: about 23 GB for
    train + val; 47 GB free).
- **Labels and pixels:** unchanged, i.e. the existing v3 512² `risk/hazard/valid` npy files. The native manifest
  is the v3 manifest with only `image_npy` replaced.
- **Model:** `RiskEstimator` with decoder output size = input size / 2. The forward, forward_logits and
  forward_train hazard and aux outputs are all (B, 1, 512, 512) for a (B, 1, 1024, 1024) input.
- **Training:** exactly A's recipe (E035 / D043): `--init imagenet --target v3 --encoder_lr 1e-4 --loss_on_logits
  --aux_risk_weight 0.1 --select_on per_location_pr_auc --seed 42`, same train manifest rows and exclusions.
  - **Only differences:** the input, and batch 4 × grad_accum 2 (effective 8, as A) if batch 8 does not fit
    8 GB. The batch is fixed after the smoke run, before D048.
- **Decision (D048, owner writes it before the full run):**
  - `eval_cnn_compare.py --tie_margin 0`: cnn native **beats A** iff its mean per-site val AUROC on the E012 pixels
    is strictly higher than A's (0.7813).
  - Reported, not deciding: Δ with paired CI, without Canyon Walls_059382, per site, PR-AUC, recall at FPR.
  - Reading bands: Δ ≥ +0.03 clear; +0.01 to +0.03 within single-seed noise; < +0.01 no gain.
- **Gate:** the val pipeline runner refuses to start unless `results/tables/cnn_native_val_decision.json` says
  `accept_new_cnn`.
- **Val pipeline (only after the gate):**
  - Graphs adaptive ×0.5 with cnn native.
  - check_graphs, merge stats.
  - Corridor base on all 76,400 val pairs, keys oracle,px,sp_k1,grid_k1, 5 shards.
  - Timing base.
  - Threshold metrics at p ≥ 0.5 on val for A and cnn native.
  - Readout vs A's existing `fp_val_ad_s0p5_base` run, with A's lean timing
    `fp_timing_val_ad_s0p5_base_lean_timing.json`, dropping Canyon Walls_059382.
- **Never:** test tiles, test graphs or `--final_test` with cnn native. There are no native test tiles; any test
  request must fail.

## Global Constraints

- **Git:** no git commits (owner rule). Every "Commit" step below is "no commit; record files in the ledger".
- **Never overwrite** `data/`, `checkpoints/`, `results/` outputs. New names only; every writer refuses to
  overwrite.
- **Run Python** with `conda run -n research python …` (sets GDAL_DATA). Tests:
  `conda run -n research python -m unittest tests.<module> -v`.
- **Defaults unchanged:** every existing default path stays bit-identical (A, MOMO, the D040 runners). All
  existing tests must still pass:
  `conda run -n research python -m unittest discover -s tests -p "test_*.py"`. Note the 3 known rasterio
  DLL-load errors of `test_hazard_rule` under discover only, E023.
- **Line endings:** preserve them (repo files are LF); do not rewrite files through Python `write_text` on Windows
  without `newline="\n"`.
- **Long runs:** subagents run unit tests and smokes of a few minutes at most. Tile building, training, eval and
  the val runner are **owner-run**.
- **Machine:** one heavy job at a time; 16 GB RAM. Every runner refuses to start if another `train_cnn.py`,
  `corridor_p0.py` or `precompute_graphs.py` python process is alive (reuse the busy-check pattern of
  `scripts/run_final_test.sh`).
- **IDs:** next IDs are D048 (rule), E048 (training), E049 (eval), E050 (val pipeline). Registry rows are written
  after each run, numbers first, no verdict words.

## Review Focus

1. **Edge tiles.** Today's tiles at the right/bottom raster edge include reflect-padded rows (`src/data/tiling._pad_to_multiple`). A native window that crosses the edge must be reflect-padded the same way, or the image and label disagree there. → Task 1 test `test_edge_window_reflects_like_base`.
2. **Geometry off by a pixel** (transform or CRS mistake). The 2×2 block mean of a native tile must match today's 512² tile with correlation peaking at shift (0, 0). → Task 1 test `test_registration_peak_at_zero` (synthetic), plus the owner-run `--check` gate in the runbook.
3. **A native checkpoint loaded by a path that builds a plain `RiskEstimator`** (`precompute_graphs.py` does `build_risk_model()` + strict load). It would load silently and output 1024² maps. → Task 5 test `test_precompute_refuses_native_without_image_manifest`.
4. **cnn native reaching test** through `--final_test` or `--set test`. → Task 5 test `test_native_set_refuses_test`; Task 1 test `test_builder_refuses_test_split`.
5. **Disk filling mid-build, or an interrupted build.** A partial manifest must never be written, and a re-run must resume. → Task 1 tests `test_manifest_written_only_when_complete` and `test_resume_skips_finished_tiles`.

---

## File map

| File | Status | Responsibility |
|---|---|---|
| `src/data/native_tiles.py` | create | native constants, image I/O, VRT window read, block mean, registration score |
| `scripts/make_native_tiles.py` | create | build 1024² uint8 tiles + native manifest per split; `--check` registration report |
| `src/models/risk_model.py` | modify | `_out_size()` hook; `NativeRiskEstimator`; `build_risk_model(input_factor=1)` |
| `src/models/load_segmenter.py` | modify | builder for `deeplab_mbv3_native2` |
| `src/data/label_generation.py` | modify | `TilePair` loads images through `load_image_npy` |
| `scripts/train_cnn.py` | modify | `--arch deeplab_mbv3_native2`, input-factor check |
| `scripts/run_cnn_native.sh`, `scripts/start_cnn_native_window.ps1` | create | resumable training launcher (mirrors `run_cnn_recipe2.sh` / its ps1) |
| `scripts/eval_cnn_compare.py` | modify | `--new_image_manifest` |
| `scripts/bennu_threshold_metrics.py` | modify | `--reference_csv/--reference_model`; images via `load_image_npy` |
| `src/evaluation/cnn_maps.py` | modify | `CNN_SETS["native"]`, `cnn_input_image()` |
| `scripts/corridor_p0.py` | modify | CNN input from `cnn_input_image` (plan, cost, timing) |
| `scripts/precompute_graphs.py` | modify | `--cnn_image_manifest`; load via `load_segmenter`; refuse non-default arch without it |
| `scripts/run_native_val.sh`, `scripts/start_native_val_window.ps1` | create | gated val pipeline runner |
| `tests/test_native_tiles.py`, `tests/test_cnn_native.py`, `tests/test_native_pipeline.py` | create | tests per task |
| `docs/drafts/D048_cnn_native_draft.md` | create | pre-registration text for the owner |

---

### Task 1: Native tiles (I/O, builder, registration check)

**Files:**
- Create: `src/data/native_tiles.py`, `scripts/make_native_tiles.py`, `tests/test_native_tiles.py`

**Interfaces:**
- Consumes: `src.data.tiling._normalise_image(raw) -> float32 [0,1]`, `src.data.tiling.TILE_SIZE` (512),
  `src.data.hirise_loader.fix_browse_crs_to_match_dem(browse_crs, dem_crs)`.
- Produces:
  - `NATIVE_FACTOR: int = 2`, `NATIVE_TAG: str = "native2"`
  - `native_manifest_path(split: str) -> Path` → `<root>/data/processed/tile_manifest_physical_v3_{split}_native2.csv`;
    raises `ValueError` for `split == "test"`
  - `native_tile_dir(split: str) -> Path` → `<root>/data/processed/tiles_native2/{split}`
  - `load_image_npy(path) -> np.ndarray` float32 in [0, 1]: uint8 → `/255`; any other dtype → `.astype(np.float32)`
    (bit-identical to today's `np.load(p).astype(np.float32)`)
  - `quantise_unit(img: np.ndarray) -> np.ndarray` uint8 = `round(clip(img, 0, 1) * 255)`
  - `native_vrt(dem_tif: Path, browse_tif: Path, factor: int = 2)` context manager → `rasterio.vrt.WarpedVRT`
    with `src_crs = fix_browse_crs_to_match_dem(...)`, `crs = dem.crs`, `transform = dem.transform * Affine.scale(1 / factor)`,
    `width/height = factor × dem`, `resampling = Resampling.bilinear`
  - `read_native_window(ds, row: int, col: int, factor: int = 2, tile: int = 512) -> np.ndarray` of shape
    `(tile*factor, tile*factor)`. Reads rows `[factor*row, factor*row + tile*factor)` clipped to `ds.height`
    (same for cols), then `np.pad(..., mode="reflect")` on bottom/right to full size. `ds` is anything with
    `.height`, `.width`, `.read(1, window=Window)`.
  - `block_mean(img: np.ndarray, factor: int) -> np.ndarray`
  - `registration_score(native: np.ndarray, base: np.ndarray, factor: int = 2, max_shift: int = 2) -> dict` with
    keys `r0` (Pearson r at shift 0 of `block_mean(native)` vs `base`) and `best_shift` (dy, dx) of the maximum r
- Script `scripts/make_native_tiles.py`:
  - CLI: `--split {train,val}` (no test choice), `--workers N` (default 3), `--min_free_gb` (default 30),
    `--max_tiles_per_site K` with `--out_dir` (smoke; out_dir must contain `smoke`), `--check K` (report mode).
  - **Smoke mode** (`--out_dir` given): tiles go to `<out_dir>/<split>/`. The manifest goes to
    `<out_dir>/tile_manifest_physical_v3_{split}_native2.csv` and holds only the built rows. The completeness rule
    applies to those rows.
  - **Build mode:**
    - Per site (vault: `data/raw/mars_terrain_vault.csv`, DEM `tif_cache/dem/<dtm stem>.tif`, browse
      `tif_cache/browse/<ortho stem>.tif`), each manifest row gives `native_tiles/<split>/<stem>_image.npy`
      (uint8 1024²).
    - Skips files that already exist with the right shape and dtype.
    - Refuses if free disk < `--min_free_gb`.
    - Writes the manifest (v3 rows with `image_npy` replaced, plus column `image_factor=2`) and
      `<manifest>.meta.json` (counts, input manifest sha256, factor, resampling, timings) **only when every tile
      exists**.
    - Refuses an existing manifest.
  - **`--check K` mode:** for K evenly strided tiles per site, prints `site, median r0, min r0, share of best_shift
    == (0,0)`. Exits 1 if any site has median r0 < 0.90 or share < 0.8. Writes
    `results/tables/native_tiles_check_<split>.csv` (refuses overwrite).

- [ ] **Step 1: Write the failing tests** in `tests/test_native_tiles.py`:
  - `test_load_image_npy_uint8_and_float32`: uint8 [0, 255] → float32 [0, 1.0] exact; a float32 array →
    identical bytes.
  - `test_edge_window_reflects_like_base`: a synthetic 600×700 array `A2` read through a fake ds at row 256,
    col 384, factor 1, tile 512 equals `np.pad(A2, reflect)[256:768, 384:896]` (the `_pad_to_multiple` rule). Same
    check at factor 2 on a 1200×1400 array.
  - `test_registration_peak_at_zero`: a random smooth image I (1024²) and `base = block_mean(I, 2)` give
    `best_shift == (0, 0)` and `r0 > 0.99`. Shifting I by 2 native px gives `best_shift != (0, 0)`.
  - `test_native_vrt_identity_grid`: in-memory GeoTIFFs (rasterio MemoryFile, same CRS). A DEM at 2 m and a browse
    at 1 m on the same origin give a native VRT read equal to the browse values at interior pixels (`atol=1e-3`).
  - `test_builder_refuses_test_split`: `native_manifest_path("test")` raises; the script parser rejects
    `--split test`.
  - `test_manifest_written_only_when_complete`: the builder's `write_manifest(rows, out)` raises if any
    `image_npy` file is missing, and does not create `out`.
  - `test_resume_skips_finished_tiles`: `tile_done(path) -> bool` is True only for an existing uint8 (1024, 1024) npy.
- [ ] **Step 2: Run to see them fail.** Run: `conda run -n research python -m unittest tests.test_native_tiles -v`.
  Expected: ImportError / FAIL.
- [ ] **Step 3: Implement** `src/data/native_tiles.py` and `scripts/make_native_tiles.py`
  (helpers `tile_done`, `write_manifest` live in the script). Use a `ProcessPoolExecutor` per site. Each worker
  opens its own VRT and **never reads a whole raster into memory**.
- [ ] **Step 4: Run tests until they pass.** Same command. Expected: all OK.
- [ ] **Step 5: Real-data smoke (≤ 10 min).**
  ```
  conda run -n research python scripts/make_native_tiles.py --split val --max_tiles_per_site 3 --out_dir data/processed/smoke_tiles_native2
  conda run -n research python scripts/make_native_tiles.py --split train --max_tiles_per_site 1 --out_dir data/processed/smoke_tiles_native2
  conda run -n research python scripts/make_native_tiles.py --split val --check 3 --out_dir data/processed/smoke_tiles_native2
  ```
  Expected:
  - 21 val tiles and 29 train tiles (every train site, including the three excluded ones).
  - The check passes (median r0 ≥ 0.90, best shift (0,0)) for all 7 val sites.

  Report the table. If any site fails, **stop and report**; do not tune.
- [ ] **Step 6: No commit;** add the files to the ledger.

### Task 2: Native model, loader and dataset

**Files:**
- Modify: `src/models/risk_model.py` (RiskEstimator `_decode` 297–311, `forward_train` 329–345, `build_risk_model` 399–440),
  `src/models/load_segmenter.py` (ARCH_BUILDERS), `src/data/label_generation.py:79` (TilePair image load)
- Test: `tests/test_cnn_native.py`

**Interfaces:**
- Consumes: `load_image_npy` (Task 1).
- Produces:
  - `RiskEstimator._out_size(self, x) -> tuple[int, int]` = `(x.shape[-2], x.shape[-1])`, used by `_decode` and
    `forward_train` instead of the inline size (bit-identical)
  - `class NativeRiskEstimator(RiskEstimator)` with `input_factor: int = 2`. It overrides only `_out_size` →
    `(H // f, W // f)`, and raises `ValueError` if H or W is not divisible by f.
  - `build_risk_model(mae_checkpoint=None, pretrained_imagenet=False, aux_risk=False, input_factor: int = 1)`.
    `input_factor` 1 → `RiskEstimator` (unchanged), 2 → `NativeRiskEstimator`.
  - `NATIVE_ARCH = "deeplab_mbv3_native2"` in `src/models/load_segmenter.py`. Its builder is
    `build_risk_model(input_factor=2)` + strict `load_state_dict`.
  - `TilePair.__getitem__` loads the image with `load_image_npy(rec["image_npy"])`.

- [ ] **Step 1: Write the failing tests** in `tests/test_cnn_native.py`:
  - `test_native_output_shapes`: `NativeRiskEstimator(aux_risk=True)` on a (2, 1, 256, 256) input gives
    `forward`, `forward_logits` and both `forward_train` outputs of shape (2, 1, 128, 128).
  - `test_native_state_dict_keys_match`: the keys and shapes equal `RiskEstimator(aux_risk=True)`'s.
  - `test_factor1_bit_identical`: with seed 0, `build_risk_model()` and `RiskEstimator()` outputs are equal
    (`torch.equal`) on the same input.
  - `test_odd_size_refused`: a 255² input to `NativeRiskEstimator` raises `ValueError`.
  - `test_load_segmenter_native_roundtrip`: save `{"model": sd, "run_meta": {"arch": "deeplab_mbv3_native2"}}`;
    `load_segmenter` returns a `NativeRiskEstimator` in eval mode whose output is 128² for a 256² input.
  - `test_tilepair_native_shapes`: temp files (uint8 1024² image; float32 512² risk / hazard / valid) → TilePair
    "val" sample gives image (1, 1024, 1024) float32 in [0, 1] and risk (512, 512). The "train" split
    (augmentation) keeps the same shapes.
- [ ] **Step 2: Run to see them fail.** `conda run -n research python -m unittest tests.test_cnn_native -v`. Expected: FAIL.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run the new tests and the regression tests.**
  `conda run -n research python -m unittest tests.test_cnn_native tests.test_load_segmenter tests.test_cnn_recipe2 tests.test_cnn_retrain -v`.
  Expected: all OK.
- [ ] **Step 5: No commit;** ledger.

### Task 3: Training flag and launcher

**Files:**
- Modify: `scripts/train_cnn.py`:
  - `ARCH`/`ARCHS` at 209–211
  - arch validation at 286–300
  - model build at 885–905
  - docstring 42–60
- Create: `scripts/run_cnn_native.sh`, `scripts/start_cnn_native_window.ps1`
- Test: `tests/test_cnn_native.py` (append)

**Interfaces:**
- Consumes: `NATIVE_ARCH`, `build_risk_model(input_factor=2)` (Task 2), `load_image_npy` (Task 1).
- Produces:
  - `ARCHS = (ARCH, MOMO_ARCH, NATIVE_ARCH)`. The native arch requires `--target v3` and `--loss_on_logits`;
    `--layer_decay` must be 1.0.
  - `input_factor_of(arch: str) -> int`: 2 for native, else 1.
  - `check_input_factor(records: list[dict], factor: int) -> None`. It loads the first record's `image_npy` and
    `risk_npy` shapes and raises `ValueError` unless image side == factor × risk side.
  - Called on the train and val records before the model is built, for **every** arch: so A with a native manifest
    fails, and native with a v3 manifest fails.
  - `run_meta["arch"] = "deeplab_mbv3_native2"`, `run_meta["input_factor"] = 2`. `input_factor` joins
    `_RESUME_MUST_MATCH` (a missing key counts as 1).
- `scripts/run_cnn_native.sh` mirrors `scripts/run_cnn_recipe2.sh`:
  - python pick, CUDA check, finished-run skip, resume from `checkpoints/<run>_latest.pt`, crash-move, attempts
    loop, console log.
  - **Fixed command:** `train_cnn.py --arch deeplab_mbv3_native2 --init imagenet --target v3 --manifest_train data/processed/tile_manifest_physical_v3_train_native2.csv --manifest_val data/processed/tile_manifest_physical_v3_val_native2.csv --exclude_locations "Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307" --seed 42 --encoder_lr 1e-4 --loss_on_logits --aux_risk_weight 0.1 --select_on per_location_pr_auc --batch_size $CN_BATCH --grad_accum $CN_ACCUM --run_name $CN_RUN_NAME`.
  - Defaults: `CN_RUN_NAME=cnn_native_s42`, `CN_BATCH=4`, `CN_ACCUM=2`. Refuses unless
    `CN_BATCH × CN_ACCUM == 8`.
  - Refuses if either native manifest is missing, or a heavy python job is alive.
  - `DRY_RUN=1` prints the command and exits 0.
- `scripts/start_cnn_native_window.ps1` mirrors `start_cnn_recipe2_window.ps1`: new window, inherits the `CN_*`
  env, Enter to close.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_cnn_native.py`):
  - `test_arch_validation`: native arch with `--target legacy` or without `--loss_on_logits` → `ValueError`; with
    `--layer_decay 0.65` → `ValueError`.
  - `test_check_input_factor`: temp npy files. A 1024/512 pair passes with factor 2 and fails with factor 1; a
    512/512 pair passes with factor 1 and fails with factor 2.
  - `test_launcher_dry_run`: `DRY_RUN=1 bash scripts/run_cnn_native.sh` prints a line containing
    `--arch deeplab_mbv3_native2`, both native manifests, `--aux_risk_weight 0.1`, `--batch_size 4 --grad_accum 2`
    and `--run_name cnn_native_s42`. `CN_BATCH=3` → non-zero exit.
- [ ] **Step 2: Run to see them fail.** `conda run -n research python -m unittest tests.test_cnn_native -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run tests** (`tests.test_cnn_native tests.test_cnn_recipe2 tests.test_momo_launch`) → OK.
- [ ] **Step 5: CPU micro-smoke (≤ 5 min)** on the Task 1 smoke tiles. Use the full native training command of
  `run_cnn_native.sh`, but with the smoke manifests
  `data/processed/smoke_tiles_native2/tile_manifest_physical_v3_{train,val}_native2.csv` and
  `--run_name cnn_native_cpusmoke --max_train_tiles 2 --max_val_tiles 2 --max_epochs 1 --device cpu --batch_size 1 --grad_accum 8`.
  Expected: one epoch, finite loss, checkpoint `run_meta.arch == deeplab_mbv3_native2`.
  Then move the smoke outputs to `results/logs/crashed/`; never delete.
- [ ] **Step 6: No commit;** ledger.

### Task 4: Evaluation flags

**Files:**
- Modify: `scripts/eval_cnn_compare.py`:
  - args at 251–275
  - tile loop 312–319 (image load)
  - panels 223
- Modify: `scripts/bennu_threshold_metrics.py`:
  - args
  - image load at line ~113 (`np.load(r["image_npy"])`)
  - D014 check at lines ~124–135
- Test: `tests/test_native_pipeline.py`

**Interfaces:**
- Consumes: `load_image_npy`, `native_manifest_path` (Task 1); `load_segmenter` dispatch (Task 2).
- Produces:
  - `image_lookup(manifest_csv: Path) -> dict[tuple[str, int, int], str]`, in `src/data/native_tiles.py`
    (key = alias, row, col).
  - `eval_cnn_compare.py --new_image_manifest PATH` (default None = unchanged). When given:
    - the **new** model reads its input from `image_lookup(PATH)[(alias,row,col)]` via `load_image_npy`;
    - the old model, the pixels and the labels stay from `--val_manifest`;
    - a missing key → `sys.exit`;
    - the path goes into `_meta.json`.
  - `bennu_threshold_metrics.py --reference_csv PATH --reference_model NAME` (defaults = today's D014 check). The
    E012-sample AUROC check runs against the given table's rows with `model == NAME`. Images are loaded via
    `load_image_npy`. `--manifest` may be the native val manifest (labels identical).

- [ ] **Step 1: Write the failing tests** in `tests/test_native_pipeline.py`:
  - `test_image_lookup_keys_and_missing`: keys from a 3-row temp manifest; an unknown key raises `KeyError`.
  - `test_eval_parser_new_image_manifest_default_none`: `parse_args([... --out_prefix x])` gives
    `new_image_manifest is None`.
  - `test_bennu_reference_defaults_unchanged`: the parser defaults equal the D014 path and model `new`.
- [ ] **Step 2: Run to see them fail.** `conda run -n research python -m unittest tests.test_native_pipeline -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests.test_native_pipeline tests.test_eval_cnn_compare tests.test_bennu_metrics` → OK.
- [ ] **Step 5: GPU smoke (≤ 5 min, only if the GPU is idle).** With the CPU-smoke checkpoint, it must use a prefix
  containing `smoke`:
  `eval_cnn_compare.py --smoke --old_ckpt checkpoints/cnn_recipe2_s42_best.pt --old_expected results/tables/cnn_recipe2_val_per_location.csv --old_expected_model new --new_ckpt <cpusmoke best> --new_image_manifest data/processed/smoke_tiles_native2/tile_manifest_physical_v3_val_native2.csv --max_tiles_per_location 3 --tie_margin 0 --no_panels --out_prefix results/tables/smoke/cnn_native_val`.
  Expected: runs end to end on the smoke tiles. The verdict is not valid (smoke).
- [ ] **Step 6: No commit;** ledger.

### Task 5: Pipeline plumbing (CNN set, corridor, graphs)

**Files:**
- Modify: `src/evaluation/cnn_maps.py`:
  - `CNN_SETS` at 26–32
  - new `cnn_input_image`
- Modify: `scripts/corridor_p0.py`:
  - `load_tile` 163–187
  - `cost_pred_for` 122–140 (MC input)
  - timing block 715–745
- Modify: `scripts/precompute_graphs.py`:
  - CNN build at 240–268
  - image use at 322–360
  - args at 496–565
- Test: `tests/test_native_pipeline.py` (append)

**Interfaces:**
- Consumes: `image_lookup`, `native_manifest_path`, `load_image_npy` (Tasks 1, 4); `load_segmenter` (Task 2).
- Produces:
  - `CNN_SETS["native"] = ("checkpoints/cnn_native_s42_best.pt", "checkpoints/cnn_native_oof_f{k}_s42_best.pt")`
    (fold CNNs do not exist; train use fails loudly as for B).
  - `CNN_IMAGE_SETS = {"native"}`.
  - `cnn_input_image(rec: dict, split: str, cnn_set: str) -> np.ndarray`:
    - for sets not in `CNN_IMAGE_SETS`, `np.load(rec["image_npy"]).astype(np.float32)` (bit-identical);
    - for `native`, `load_image_npy(image_lookup(native_manifest_path(split))[(alias,row,col)])`, cached per split;
    - `split == "test"` → `ValueError`.
  - `corridor_p0.load_tile` sets `T["cnn_image"] = cnn_input_image(...)`:
    - `mapper.prob` and `cost_pred_for`'s `prob_mc` use `T["cnn_image"]`;
    - `T["image"]` (512²) stays for anything else;
    - timing mode times the CNN on `cnn_input_image`, and SLIC / segment_only on the 512² image.
  - `precompute_graphs.py --cnn_image_manifest PATH` (default None = unchanged path, `build_risk_model()` + strict
    load):
    - When given, the CNN is `load_segmenter(cnn_ckpt)` and its input is `load_image_npy(image_lookup(PATH)[key])`;
      `build_graph(image=<512² v3 image>, h_learned=<512² map>)` is unchanged.
    - **Guard:** if the checkpoint's `run_meta.arch` is anything but `deeplab_mbv3` and `--cnn_image_manifest` is
      missing → `sys.exit`.
    - Refuses `--final_test` together with `--cnn_image_manifest`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_native_pipeline.py`):
  - `test_cnn_input_image_default_bit_identical`: for `recipe2` it returns the same bytes as
    `np.load(...).astype(np.float32)`.
  - `test_native_set_refuses_test`: `cnn_input_image(rec, "test", "native")` raises `ValueError`.
  - `test_native_input_from_manifest`: with a monkeypatched `native_manifest_path` pointing at a temp manifest, it
    returns a float32 1024² array.
  - `test_precompute_refuses_native_without_image_manifest`: the guard function
    `check_cnn_arch(run_meta: dict, cnn_image_manifest) -> None` raises `SystemExit` for
    `{"arch": "deeplab_mbv3_native2"}` with None and passes with a path; `{}` with None passes.
  - `test_corridor_cnn_set_choice`: `"native"` is accepted by the `corridor_p0` parser's `--cnn_set`.
- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests.test_native_pipeline tests.test_cnn_maps tests.test_corridor tests.test_corridor_settings tests.test_final_test_guard tests.test_budget_sweep` → OK.
- [ ] **Step 5: No commit;** ledger.

### Task 6: Gated val pipeline runner

**Files:**
- Create: `scripts/run_native_val.sh`, `scripts/start_native_val_window.ps1`
- Test: `tests/test_native_pipeline.py` (append)

**Interfaces:**
- Consumes: every flag from Tasks 4–5. Existing scripts: `check_graphs.py`, `fp_merge_graph_stats.py`,
  `pipeline_readout.py`, `bennu_threshold_metrics.py`. Patterns: `scripts/run_final_pipeline_val.sh`
  (stage timing, `run_logged`, `fail`, skip-if-done, shard done = per_pair + meta) and `scripts/run_final_test.sh`
  (busy check, lock).
- Produces, in this order. Each stage is skipped if its outputs exist, and stops on a partial set.
  0. **Gate:**
     - `results/tables/cnn_native_val_decision.json` must exist with `"verdict": "accept_new_cnn"` and
       `"smoke": false`. Otherwise print the verdict and exit 3.
     - Busy check and lock.
     - `checkpoints/cnn_native_s42_best.pt` must exist; record its sha256 in the stage log.
  1. **Graphs:**
     - `precompute_graphs.py --cnn_ckpt checkpoints/cnn_native_s42_best.pt --cnn_image_manifest data/processed/tile_manifest_physical_v3_val_native2.csv --manifest data/processed/tile_manifest_physical_v3_val.csv --split val --out_dir data/processed/graphs_N_ad_s0p5 --stats_csv data/processed/graphs_N_ad_s0p5/graph_stats_val.csv --budget_scale 0.5 --allocation adaptive --device cuda`
     - then `check_graphs.py` (must be 0 bad / 0 leaky)
     - then `fp_merge_graph_stats.py … --out data/processed/graphs_N_ad_s0p5/graph_stats_val_combined.csv`
     - then the marker `fp_build_val.done`.
  2. **Corridor:** `corridor_p0.py --mode plan --set val --cnn_set native --graph_dir data/processed/graphs_N_ad_s0p5 --num_shards 5 --shard_index i --keys oracle,px,sp_k1,grid_k1 --cost_family base --cost_knob 1.0 --setting_name base --out_prefix results/tables/fp_val_native_ad_s0p5_base` (5 shards in parallel).
  3. **Timing:** `corridor_p0.py --mode timing --set val --cnn_set native --graph_dir data/processed/graphs_N_ad_s0p5 --cost_family base --cost_knob 1.0 --setting_name base --timing_per_location 50 --repeats 3 --out_prefix results/tables/fp_timing_val_native_ad_s0p5_base` (alone).
  4. **Threshold metrics:**
     - `bennu_threshold_metrics.py --ckpt checkpoints/cnn_recipe2_s42_best.pt --reference_csv results/tables/cnn_recipe2_val_per_location.csv --reference_model new --out_prefix results/tables/bennu_threshold_val_A`
     - `bennu_threshold_metrics.py --ckpt checkpoints/cnn_native_s42_best.pt --manifest data/processed/tile_manifest_physical_v3_val_native2.csv --reference_csv results/tables/cnn_native_val_per_location.csv --reference_model new --out_prefix results/tables/bennu_threshold_val_native`
  5. **Readout:** `pipeline_readout.py --runs "A=results/tables/fp_val_ad_s0p5_base,native=results/tables/fp_val_native_ad_s0p5_base" --reference A --graph_stats "A=data/processed/graphs_A_ad_s0p5/graph_stats_val_combined.csv,native=data/processed/graphs_N_ad_s0p5/graph_stats_val_combined.csv" --timing "A=results/tables/fp_timing_val_ad_s0p5_base_lean_timing.json,native=results/tables/fp_timing_val_native_ad_s0p5_base_timing.json" --split val --drop_locations "Canyon Walls_059382" --n_boot 2000 --boot_seed 0 --out_prefix results/tables/fp_readout_val_native_vs_A`
- Env:
  - `DRY_RUN=1` prints every command with its run/skip decision and the gate state, and runs nothing.
  - `SMOKE=1` runs 7 tiles with `smoke_` prefixes and `--max_tiles 7 --num_shards 1` / `--timing_per_location 1 --repeats 1`.
  - `FN_DECISION=<path>` overrides the decision path. For tests only: a real run (DRY_RUN=0, SMOKE=0) refuses
    non-default paths.
- Logs: `results/logs/native_val_*.log`, `results/logs/native_val_stage_times.log`, console
  `results/logs/native_val_runner.console.log`.

- [ ] **Step 1: Write the failing tests** (append):
  - `test_gate_refuses_without_decision`: `DRY_RUN=1 FN_DECISION=<missing>` → exit 3.
  - `test_gate_refuses_keep_old`: a decision json with `keep_old_cnn` → exit 3.
  - `test_gate_refuses_smoke_decision`: `"smoke": true` → exit 3.
  - `test_dry_run_lists_all_stages`: an accept decision in a temp file gives exit 0, and the output lists the five
    stage commands in order, with `--cnn_set native` in the corridor and timing commands and `--final_test` nowhere.
- [ ] **Step 2: Run to see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests.test_native_pipeline` → OK. Run `bash -n scripts/run_native_val.sh` → no output.
- [ ] **Step 5: No commit;** ledger.

### Task 7: Pre-registration draft and final review

**Files:**
- Create: `docs/drafts/D048_cnn_native_draft.md`

- [ ] **Step 1: Write the D048 draft.** Text: §0 Decision + Gate + Never, with these placeholders the owner fills
  in after the smoke run:
  - the batch / accum actually used;
  - the smoke epoch time;
  - the registration-check table.

  Also state the planned registry IDs (E048 training, E049 eval, E050 val pipeline) and the disclosures:
  - single seed;
  - BatchNorm batch 4 vs 8 if used;
  - 8-bit storage;
  - bilinear warp as A;
  - 2 m-DTM sites at 1 m image;
  - the test split cannot be used (and Gullies_005943's test ortho is only 1 m, so a native test run is
    impossible).

  The owner copies it into `docs/decision_log.md` **before** the full training run.
- [ ] **Step 2: Full test suite.** `conda run -n research python -m unittest discover -s tests -p "test_*.py"`.
  Expected: everything passes except the 3 known rasterio DLL errors under discover (E023).
- [ ] **Step 3: Whole-branch review** (subagent-driven-development final reviewer) against this plan's §0 and
  Review Focus.
- [ ] **Step 4: Stop for the owner** with the runbook below.

---

## Owner runbook (after Task 7; the owner runs these, in order)

0. **Before anything:** close Chrome and qBittorrent. Run the 12-min RAM copy test (0 flips) and keep nothing
   else heavy running. All commands run from the repo root in the `research` env.
1. **Build tiles** (CPU, about 1–2 h, about 23 GB):
   `conda run -n research python scripts/make_native_tiles.py --split val --workers 3`
   `conda run -n research python scripts/make_native_tiles.py --split train --workers 3`
2. **Registration check (gate 1):**
   `conda run -n research python scripts/make_native_tiles.py --split val --check 20`
   `conda run -n research python scripts/make_native_tiles.py --split train --check 5`
   Any failing site → stop; do not train.
3. **GPU smoke** (about 10 min; fixes the batch):
   `conda run -n research python scripts/train_cnn.py --arch deeplab_mbv3_native2 --init imagenet --target v3 --manifest_train data/processed/tile_manifest_physical_v3_train_native2.csv --manifest_val data/processed/tile_manifest_physical_v3_val_native2.csv --exclude_locations "Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307" --seed 42 --encoder_lr 1e-4 --loss_on_logits --aux_risk_weight 0.1 --select_on per_location_pr_auc --batch_size 4 --grad_accum 2 --max_train_tiles 40 --max_val_tiles 21 --max_epochs 2 --run_name cnn_native_smoke`
   - On CUDA out-of-memory, repeat with `--batch_size 2 --grad_accum 4 --run_name cnn_native_smoke2`.
   - Note the epoch time and peak memory.
4. **Write D048** into `docs/decision_log.md`, from the draft with the smoke numbers filled in.
5. **Train (E048, about 25–35 h, resumable):**
   PowerShell: `$env:CN_BATCH = "4"; $env:CN_ACCUM = "2"; powershell -ExecutionPolicy Bypass -File scripts\start_cnn_native_window.ps1`
6. **Compare with A (E049, about 10 min GPU):**
   `conda run -n research python scripts/eval_cnn_compare.py --old_ckpt checkpoints/cnn_recipe2_s42_best.pt --old_expected results/tables/cnn_recipe2_val_per_location.csv --old_expected_model new --new_ckpt checkpoints/cnn_native_s42_best.pt --new_image_manifest data/processed/tile_manifest_physical_v3_val_native2.csv --tie_margin 0 --panel_dir results/diagnostics/cnn_native_panels --out_prefix results/tables/cnn_native_val`
7. **Only if** `results/tables/cnn_native_val_decision.json` says `accept_new_cnn`: run the val pipeline
   (E050, about 3 h):
   `powershell -ExecutionPolicy Bypass -File scripts\start_native_val_window.ps1`
   (Check first with `DRY_RUN=1 bash scripts/run_native_val.sh`.)
   Otherwise stop: report E049 as "no gain over A".
