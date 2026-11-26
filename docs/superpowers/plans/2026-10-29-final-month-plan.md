# Final Month (to ~25 Nov 2026) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish the experiments the thesis still needs: the corridor-ranking ceiling (Step 0), the corridor vs pixel A\* timing, the map-quality vs path-safety study (idea B), one gated extra (GNN corridor judge, or the CNN-miss analysis plus a benchmark package), and one final test run. Then write.

**Architecture:** Everything reuses the E026/E027 planning harness (`scripts/corridor_p0.py`, `src/planning/corridor.py`, `src/evaluation/path_scoring.py`, `src/evaluation/cnn_maps.py`). New code lives in new files, and the only edits to existing modules are opt-in flags with unchanged defaults. Each experiment is pre-registered in `docs/decision_log.md`, run detached, registered in `docs/experiment_registry.md`, and read out mechanically.

**Tech Stack:** Python 3.12 via `conda run -n research`, NumPy, SciPy (`ndimage`), scikit-image MCP, PyTorch 2.5 (CNN inference only), existing E026 modules. No new dependency.

**Spec:** this conversation's decisions (2026-10-29), `docs/idea_candidate_corridor_ranking.md` (Step 0, §6), `docs/superpowers/plans/2026-10-16-astar-baseline.md` (A\* timing), and the salvage memo's idea B as summarised in `docs/published_comparison.md` §3, rows 2 and 12.

## Roadmap and gates

| Days | Phase | Tasks | Gate / output |
|---|---|---|---|
| 1 | Step 0 ceiling | 1–2 | D032 verdict: `judge_go` / `judge_stop` |
| 1–2 | A\* timing | 3 | D034 verdict (bar 2.0×) |
| 3–9 | Idea B | 4–7 | E031 + figure + D036 readout |
| 10–15 | **If `judge_go`:** GNN corridor judge | 8 | separate detailed plan, hard stop at day 14 |
| 10–12 | **If `judge_stop`:** CNN-miss anatomy + benchmark package | 9–10 | E032, `release/` folder |
| 13–16 | Final test run (once) | 11–12 | E033 |
| 17–27 | Writing | 13 | thesis draft |

## Global Constraints

- Run Python as `conda run -n research python <file>`; multi-line `-c` fails under conda run, so scratch code goes in files. Tests: `conda run -n research python -m unittest tests.<module> -v`.
- **No git commits, no destructive git** (owner, 2026-10-29). No commit steps anywhere in this plan.
- Never overwrite existing checkpoints, graphs, tables or logs. New output prefixes only; every script refuses to overwrite and requires `smoke` in the prefix for partial runs.
- Val only for development. **The test split is touched exactly once, in Tasks 11–12, after D037 freezes everything.**
- K030: nothing CPU- or GPU-heavy runs beside another heavy job. K031: long runs go through a detached launcher window (the `scripts/start_*_window.ps1` pattern).
- Pre-set rules go into `docs/decision_log.md` BEFORE the run they govern. Numbering assumes this order: D031 Step-0 rule → E029 → D032; D033 A\* rule → E030 → D034; D035 B rule → E031 → D036; E032 (judge or miss anatomy); D037 test-run protocol → E033. If any number is taken first, use the next free one and update the cross-references in this file.
- Statistics as in E026/E027: pooled pair-weighted success, location bootstrap 2,000 resamples, seed 0 (`scripts.evaluate_dem_v2.boot_weights`, `ci`, `wilcoxon_p`), per-location values, Wilcoxon floor 0.0156 (K019).
- Planner of record: 1-ring superpixel corridor + pixel MCP (`sp_k1` in E026). Pairs: the first 10 pairs per val tile of `results/pairs/pairs_val.csv` (38,200, as E027) unless a task says otherwise.
- After code changes run `graphify update .` if the command exists; it is not installed today, so note it and move on.
- Owner-set thresholds (2026-10-29): Step 0 bar **+0.03, CI lower bound > 0**; A\* efficiency bar **2.0×**; final test run **yes, once**.

## Review Focus

1. **Test split leaks in early.** Any script given test tiles without the explicit `--final_test` flag must exit with an error. Test in Task 11.
2. **The Step 0 ceiling mixes in full-tile variants.** Only the 21 `|k1|success` columns may enter the best-of-K. Test in Task 2.
3. **Corruption touches the truth used for scoring.** `corrupt_risk` must return a new array and leave `risk` and `hazard` unchanged; scoring always uses the original `hazard`. Test in Task 5.
4. **Shifted maps wrap around.** A shift must not move hazards in from the opposite edge; vacated pixels take the edge value (nearest). Test in Task 5.
5. **Invalid (NoData) pixels change.** Corruptions act on valid pixels only; invalid pixels keep their original value, so `pixel_cost_grid` treats them as before. Test in Task 5.

---

### Task 1: Log the Step 0 rule (D031)

**Files:** Modify `docs/decision_log.md` (append one line, the file's single-line entry style).

- [ ] **Step 1:** Append `D031 — <date> — Corridor-ranking Step 0: best-of-K ceiling rule (BEFORE any computation)` stating:
  - Data: E027 `results/tables/riskaverse_p1_val_shard{0..4}of5_per_pair.csv` (38,200 val pairs).
  - Candidates: the 21 1-ring variants `base|1`, `scale|{1.5,2,3,4,6}`, `mean|{1,1.5,2,3,4}`, `ucb|{0.5,1,2,4,8}`, `ucb_mc|{0.5,1,2,4,8}`, each `|k1|success`. Full-tile (`px`) variants are excluded.
  - S_bestK per pair = 1 if any candidate is hazard-free.
  - Reference: `base|1|k1|success`.
  - Rule: `judge_go` iff S_bestK − S_base ≥ **0.03** pooled AND the location-bootstrap CI lower bound **> 0**; else `judge_stop`.
  - Reported, not deciding: per-location values, without Canyon Walls_059382, the diversity share (pairs where some candidate succeeds and base fails), and the same ceiling over `px` variants.
  - Caveat: the truth chooses, so this bounds selectors over these candidates only.
- [ ] **Step 2:** Run `grep -c "^D031" docs/decision_log.md`. Expected: `1`.

### Task 2: Compute the Step 0 ceiling (E029, D032)

**Files:**
- Create: `scripts/corridor_rank_step0.py`
- Test: `tests/test_corridor_rank_step0.py`

**Interfaces:**
- Consumes: `scripts.corridor_p0.LocStats`, `scripts.evaluate_dem_v2.boot_weights`, `ci`; the E027 per-pair CSVs.
- Produces:
  - `K1_VARIANTS: list[str]` (the 21 column stems, e.g. `"scale|1.5|k1"`)
  - `best_of_k(row: dict, variants: list[str]) -> float` (1.0 if any `f"{v}|success"` == 1.0, NaN only if every variant is NaN)
  - `diversity(row: dict, variants: list[str], base: str) -> float` (1.0 if base failed and some variant succeeded)
  - `label(delta: float, ci_lo: float) -> str` (`"judge_go"` iff delta ≥ 0.03 and ci_lo > 0, else `"judge_stop"`)
  - Outputs `results/tables/corridor_rank_step0_{summary,per_location}.csv` and `_verdict.json` (keys `S_bestK`, `S_base`, `delta`, `ci_lo`, `ci_hi`, `n_loc_positive`, `diversity`, `label`).

- [ ] **Step 1: Write the failing tests:**
  - `test_best_of_k_any_success`: row with base 0, `mean|4|k1|success` 1 → 1.0
  - `test_px_columns_ignored`: row where only `base|1|px|success` = 1 and every `k1` = 0 → 0.0 (Review Focus 2)
  - `test_k1_variants_count`: `len(K1_VARIANTS) == 21` and every entry ends with `|k1`
  - `test_diversity`: base 0 / some 1 → 1.0; base 1 → 0.0
  - `test_label_rule`: delta 0.031 with ci_lo 0.001 → `judge_go`; delta 0.031 with ci_lo −0.001 → `judge_stop`; delta 0.029 with ci_lo 0.01 → `judge_stop`
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_corridor_rank_step0 -v`. Expected: import error.
- [ ] **Step 3:** Implement the script: read the 5 shards, add `bestK|success` and `diversity` per row, aggregate with `LocStats`, and apply the D031 rule in `label(delta, ci_lo) -> str`.
- [ ] **Step 4:** Run the tests. Expected: 5/5 OK.
- [ ] **Step 5:** Run `conda run -n research python scripts/corridor_rank_step0.py --out_prefix results/tables/corridor_rank_step0`. Check by hand that `S_base` equals E027's `base|1|k1` pooled success to 4 decimals.
- [ ] **Step 6:** Append E029 (numbers) and D032 (mechanical label) to the registry and decision log. **Stop for the owner.**

### Task 3: Pixel A\* timing (E030, D034)

**Files:** Modify `docs/superpowers/plans/2026-10-16-astar-baseline.md`, then execute it.

- [ ] **Step 1:** In that plan, renumber D030 → D033, E028 → E030, D031 → D034, and set A1's bar to **2.0×** (median R ≥ 2.0 AND per-location median R ≥ 2.0 at ≥ 6/7 locations). Remove the "[owner confirm]" marks and its "Owner decisions" item 1.
- [ ] **Step 2:** Execute that plan's Tasks 1–5 as written (its own tests: `tests/test_astar_effort.py` 4/4).
- [ ] **Step 3:** Expected outputs: `results/tables/astar_p0c_*`, `docs/reports/report_astar_p0c.md`, E030, D034. **Stop for the owner.**

### Task 4: Log the idea-B design and rule (D035)

**Files:** Modify `docs/decision_log.md`.

- [ ] **Step 1:** Append `D035 — <date> — Map quality vs path safety (idea B): design and readout rules (BEFORE any run)` with the design below. All choices here are the planner's calls; the owner may change them before logging.
  - **Maps (26), all on val, planned with the planner of record:**
    - `true` (identity).
    - `noise|{0.1,0.2,0.4}`: r′ = clip(r + N(0, σ), 0, 1).
    - `blur|{2,4,8}`: Gaussian σ in px.
    - `shift|{5,10,15}`: px shift in a per-tile random direction, edges nearest, no wrap; 15 px mimics K016.
    - `miss_small|{16,64,256}`: hazard components (8-connected, valid) with area < A px set to the tile's median valid non-hazard risk.
    - `miss_large|{0.25,0.5}`: that fraction of components with area ≥ 256 px set the same way.
    - `erode|{2,4}`: pixels removed by binary erosion → median non-hazard risk.
    - `dilate|{2,4}`: pixels added by binary dilation → 1.0.
    - Real CNN maps: `cnn_july` (`cnn_epoch_0007.pt`), `cnn_full` (`cnn_v3clean_s42_best.pt`), `cnn_f0`…`cnn_f3` (fold CNNs, all blind to val locations), `cnn_ens` (mean of the 5-CNN val ensemble).
    - RNG `default_rng([0, t_idx, map_idx])`, with `map_idx` = the map's position in the fixed list above.
  - **Truth convention:** v3 `risk_npy` is 1.0 exactly on hazard pixels, < 1 elsewhere (checked on 21 val tiles, 2026-10-29). Scoring always uses the original `hazard_npy` with `score_path`.
  - **Path metrics per map:** success (hazard-free), hazard_len_m, rel_regret (vs the E026 oracle), found.
  - **Map metrics per map and location:**
    - global AUROC and PR-AUC on the E012 sample (2,048 px/tile, `e012_pixels`), from 4,096-bin histograms;
    - **corridor AUROC**: AUROC over valid pixels within **8 px** of the union of the tile's oracle paths (the first 10 pairs).
  - **Readouts (descriptive; reading rules fixed now):**
    - B1, error type: per family, interpolate success at mean per-location AUROC 0.80 and 0.90. "Error type matters" iff two families reaching the same level differ by ≥ 0.05.
    - B2, metric: Spearman ρ across the 26 maps × 7 locations between success and (a) global AUROC, (b) corridor AUROC. "Corridor AUROC predicts better" iff Δρ = ρ_b − ρ_a has a location-bootstrap CI lower bound > 0.
    - B3: report where the 7 CNN points sit relative to the family curves (nearest family by success residual at their AUROC).
- [ ] **Step 2:** Run `grep -c "^D035" docs/decision_log.md`. Expected: `1`.

### Task 5: Map corruptions

**Files:**
- Create: `src/evaluation/map_corruption.py`
- Test: `tests/test_map_corruption.py`

**Interfaces:**
- Produces:
  - `FAMILIES: dict[str, tuple[float, ...]]`, the D035 levels exactly
  - `corrupt_risk(risk: np.ndarray, hazard: np.ndarray, valid: np.ndarray, family: str, level: float, rng: np.random.Generator) -> np.ndarray` (float32, same shape, a new array)
  - `safe_fill_value(risk, hazard, valid) -> float` (median risk over valid non-hazard pixels; 0.0 if none)

- [ ] **Step 1: Write the failing tests** (synthetic 64×64 maps, hazards are risk 1.0):
  - `test_inputs_unchanged`: copies of `risk` and `hazard` are equal before and after every family (Review Focus 3)
  - `test_true_identity`: `family="true"` returns values equal to `risk`
  - `test_shift_no_wrap`: a hazard block at the right edge shifted right by 5 leaves the left 5 columns with their original non-hazard values (Review Focus 4)
  - `test_invalid_untouched`: pixels with `valid=False` keep their original value for every family (Review Focus 5)
  - `test_miss_small_removes_only_small`: a 3×3 and a 20×20 hazard with A = 16 → the 3×3 pixels become `safe_fill_value`, the 20×20 stays 1.0
  - `test_dilate_erode_direction`: `dilate|2` raises the count of pixels == 1.0; `erode|2` lowers it; neither changes pixels farther than 2 px from a hazard boundary
  - `test_noise_bounds_and_seed`: output in [0, 1]; the same rng seed gives the same output
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_map_corruption -v`. Expected: import error.
- [ ] **Step 3:** Implement with `scipy.ndimage` (`gaussian_filter`, `shift(order=0, mode="nearest")`, `label` with an 8-connected structure, `binary_erosion`/`binary_dilation` with a disk of radius k). Draw the shift direction angle from `rng.uniform(0, 2π)`.
- [ ] **Step 4:** Run the tests. Expected: 7/7 OK.

### Task 6: Map metrics, including corridor AUROC

**Files:**
- Create: `src/evaluation/map_metrics.py`
- Test: `tests/test_map_metrics.py`

**Interfaces:**
- Consumes: `scripts.eval_nodes_val.score_hist`, `ap_from_hist`.
- Produces:
  - `N_BINS = 4096`
  - `class HistAUROC` with `add(group: int, scores: np.ndarray, labels: np.ndarray)`, `auroc(group: int) -> float`, `prauc(group: int) -> float`, `merge(other)`
  - `path_band_mask(paths: list[list[tuple[int, int]]], shape, d: int = 8) -> np.ndarray` (bool; the union of the rasterised paths, dilated by a disk of radius d)

- [ ] **Step 1: Write the failing tests:**
  - `test_hist_auroc_matches_sklearn`: 5,000 random scores and labels → |`HistAUROC` − `roc_auc_score`| < 1e-3
  - `test_perfect_and_constant`: perfect separation → 1.0; constant scores → 0.5
  - `test_band_mask_width`: one horizontal path on a 50×50 grid with d = 3 → mask rows exactly path_row ± 3
  - `test_merge_equals_joint`: two halves merged give the same AUROC as one joint add
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_map_metrics -v`. Expected: import error.
- [ ] **Step 3:** Implement. Rasterise paths with `src.evaluation.path_scoring.rasterize_polyline`; clip scores to [0, 1] before binning.
- [ ] **Step 4:** Run the tests. Expected: 4/4 OK.

### Task 7: Run idea B (E031, D036)

**Files:**
- Create: `scripts/map_quality_b.py`, `scripts/run_map_quality_b.sh`, `scripts/start_map_quality_b_window.ps1`, `docs/reports/report_map_quality_b.md`
- Modify: `docs/experiment_registry.md`, `docs/decision_log.md`

**Interfaces:**
- Consumes:
  - `scripts.corridor_p0`: `SETS`, `read_set`, `load_tile` (truth, `pm`, `cost_true`, pipeline-CNN `prob`), `write_csv`
  - `src.planning.corridor`: `build_coarse_graph`, `coarse_path`, `polyline`, `regions_on_points`, `corridor_mask`, `mcp_search`
  - `pixel_cost_grid`, `score_path`, `CnnMapper`, `VAL_ENSEMBLE`
  - Task 5 `corrupt_risk`, Task 6 `HistAUROC`, `path_band_mask`
- Produces:
  - `results/tables/map_quality_b_val_shard{i}of{n}_per_pair.csv`, with columns `pair_id, stem, alias, difficulty`, then `<map>|{found,success,hazard_len_m,rel_regret}` for the 26 map keys
  - `…_shard{i}of{n}_hist.npz` (per map, per location: global and corridor pos/neg histograms)
  - `map_quality_b_summary.csv` (per map: success + CI, mean per-location AUROC, PR-AUC, corridor AUROC), `_per_location.csv`, `_readout.json` (B1–B3), and `results/figures/map_quality_b_success_vs_auroc.png`

- [ ] **Step 1:** Implement mode `plan` (`--num_shards --shard_index --max_tiles --out_prefix`; smoke needs `smoke` in the prefix; refuse to overwrite). Per tile:
  - Load with `load_tile`. Its node-mean check on `cnn_full` stays.
  - Build the 26 risk maps; `cnn_ens` = mean of `CnnMapper.prob_stack(image, VAL_ENSEMBLE)`.
  - Per map: cost = `pixel_cost_grid(map, valid & isfinite(map), params)`, coarse graph on `pm`, then for each of the first 10 pairs `coarse_path` → `polyline` → `regions_on_points` → `corridor_mask(k=1)` → `mcp_search` → `score_path` on `T["cost_true"], T["hazard"], T["valid"]`. A missing corridor or path gives `found=0, success=0`, as E026.
  - Oracle path per pair: `mcp_search(T["cost_true"], s, g)`. Add the E012 sample and the band mask to the histograms.
- [ ] **Step 2: Smoke run** on 7 tiles (one per location) into the scratchpad. Expected:
  - `true|success` equals E026 `true_k1|success` for the same pairs;
  - `cnn_full|success` equals E026 `sp_k1|success` for the same pairs;
  - `cnn_full` global AUROC per location is within 0.02 of D014 (smoke-sample tolerance).
- [ ] **Step 3:** Implement mode `aggregate` (location bootstrap via `LocStats`; B1 interpolation; B2 Spearman with bootstrap Δρ; B3 residuals; the figure, one line per family and points for the CNN maps). Run it on the smoke output: every field present.
- [ ] **Step 4: Full run.** 5 shards via the detached window, nothing else running. Record the wall time.
- [ ] **Step 5:** Aggregate; write E031, D036 (readouts as the rules give them) and a report of at most 2 pages. **Stop for the owner.**

### Task 8 (only if D032 = `judge_go`): GNN corridor judge

**Files:** Create `docs/superpowers/plans/<date>-corridor-judge.md`.

- [ ] **Step 1:** Write a separate detailed plan (superpowers:writing-plans) from `docs/idea_candidate_corridor_ranking.md` §3, §7 and §8. It must include:
  - candidates on train with OOF maps only;
  - the lowest-CNN-cost non-learned rival;
  - an MLP scorer before the GNN; 3 seeds (42/123/7);
  - the pass rule logged first: success ≥ base 1-ring + 0.02 AND above the lowest-CNN-cost pick, CI lower bound > 0;
  - a **hard stop on day 14**: if not ahead by then, report it as negative.
- [ ] **Step 2:** Owner review, then execute. Results as E032.

### Task 9 (only if D032 = `judge_stop`): why the CNN misses hazards (E032)

**Files:**
- Create: `scripts/cnn_miss_anatomy.py`, `tests/test_cnn_miss_anatomy.py`, `docs/report_cnn_miss_anatomy.md`

**Interfaces:**
- Produces:
  - `component_stats(hazard: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]` (an 8-connected label image, and the area in px per label)
  - `boundary_distance(hazard: np.ndarray) -> np.ndarray` (px from each hazard pixel to the nearest non-hazard pixel; `scipy.ndimage.distance_transform_edt`)
  - `best_shift(prob: np.ndarray, hazard: np.ndarray, max_px: int = 20) -> tuple[int, int, float]` (the integer shift that maximises the correlation of `prob` with `hazard`)
  - `results/tables/cnn_miss_anatomy_{by_size,by_depth,by_cause,shift}.csv`

- [ ] **Step 1: Write the failing tests:**
  - `component_stats` areas on two known blobs;
  - `boundary_distance` = 1 on the edge of a 5×5 block and 3 at its centre;
  - `best_shift` recovers a known (4, −3) shift of a random blob map.
- [ ] **Step 2:** Run the tests. Expected: import error.
- [ ] **Step 3:** Implement. For `cnn_full` on val (every valid pixel, threshold 0.5 as D030), report the miss rate (hazard & p < 0.5) per location by:
  - component-area bins {< 16, 16–64, 64–256, 256–1024, ≥ 1024 px};
  - boundary-distance bins {1, 2–3, 4–8, > 8 px};
  - cause (slope-only, roughness-only, both), using the slope and roughness rasters that `scripts/cnn_label_mismatch.py` loads for `truths_from_rasters`;
  - `best_shift` per location (K016 check: expect ≈ 15 px at Canyon Walls_059382).
- [ ] **Step 4:** Run the tests (3/3 OK), then the full run (about 5 min GPU). Write E032 and a 1-page report.

### Task 10 (only if D032 = `judge_stop`): benchmark package

**Files:** Create `release/orbital_path_safety/README.md` and `scripts/export_benchmark.py`.

- [ ] **Step 1:** Check and record the HiRISE image and DTM terms of use from the official HiRISE / PDS pages (cite the URL in the README; do not assume them).
- [ ] **Step 2:** `export_benchmark.py --out release/orbital_path_safety` copies:
  - `results/pairs/pairs_val.csv`;
  - the val tile manifest with paths made relative, and a site list;
  - `src/evaluation/path_scoring.py` and `src/planning/corridor.py`, unchanged;
  - a `score_submission.py` that takes per-pair paths and prints hazard-free success with the location bootstrap.
  Test: exporting twice gives identical file hashes, and `score_submission.py` on the oracle paths of 20 pairs gives success equal to E026 `oracle|success`.
- [ ] **Step 3:** The README covers: the task, the hazard rule (v3), the splits by location, the metrics, the baseline numbers (E026, E029–E031) and the limitations (K016, K017, K023).

### Task 11: Freeze and prepare the final test run (D037)

**Files:**
- Modify `src/evaluation/cnn_maps.py`: `ckpt_for_location(alias, split, folds_csv=FOLDS_CSV, allow_test: bool = False)`. `split == "test"` returns `FULL_CKPT` only when `allow_test` is set; otherwise it keeps the current `ValueError`.
- Modify `scripts/corridor_p0.py`: add `SETS["test"]` and a `--final_test` flag. Without the flag `--set test` exits.
- Modify `scripts/bennu_threshold_metrics.py`: a `--final_test` flag lifts its val-only check.
- Test: `tests/test_final_test_guard.py`.

- [ ] **Step 1:** Append `D037 — <date> — Final test protocol (frozen)`:
  - planners `oracle, px, sp_k1, grid_k1, true_k1` on the pipeline CNN;
  - the D030 threshold metrics and per-location AUROC;
  - if E032 is the judge, its frozen checkpoint;
  - 20 pairs per tile (`make_pairs.py --seed 0`);
  - the location bootstrap;
  - no re-runs, and every number reported whatever it is.
- [ ] **Step 2: Write the failing tests** (Review Focus 1): `ckpt_for_location("X", "test")` raises; `ckpt_for_location("X", "test", allow_test=True) == FULL_CKPT`; `corridor_p0.py --mode plan --set test --num_shards 1 --shard_index 0 --max_tiles 0 --out_prefix <scratch>/smoke_guard` without `--final_test` exits non-zero (run via `subprocess`).
- [ ] **Step 3:** Run the tests. Expected: failure. Implement. Run them again: 3/3 OK. Also run `tests.test_cnn_maps` (6/6) and `tests.test_corridor` (7/7) to confirm the defaults are unchanged.
- [ ] **Step 4:** Build the v3 test tiles: `conda run -n research python scripts/relabel.py --rule physical_v3 --split test --tiles`. Confirm a test manifest is written (name per the script's output, expected `data/processed/tile_manifest_physical_v3_test.csv`) with 14 locations.
  - QC per location: nodata share, hazard prevalence, and a visual check of one tile, as D010/D011.
  - Report broken DTMs to the owner **before** excluding anything; exclusions are logged as a D-number.
- [ ] **Step 5:** Build the test graphs:
  ```bash
  python scripts/precompute_graphs.py --cnn_ckpt checkpoints/cnn_v3clean_s42_best.pt --manifest data/processed/tile_manifest_physical_v3_test.csv --split test --out_dir data/processed/graphs_v3cnn --stats_csv data/processed/graphs_v3cnn/graph_stats_test.csv
  ```
  (~2 h GPU), then `scripts/check_graphs.py data/processed/graphs_v3cnn` (0 bad, 0 leaky). Then the pairs:
  ```bash
  python scripts/make_pairs.py --split test --manifest data/processed/tile_manifest_physical_v3_test.csv --graph_dir data/processed/graphs_v3cnn --out results/pairs/pairs_test.csv --n_per_tile 20 --seed 0
  ```

### Task 12: Run the final test once (E033)

- [ ] **Step 1:** `corridor_p0.py --mode plan --set test --final_test`, 5 shards, detached; then `--mode aggregate` for test only, written to `results/tables/final_test_*`.
- [ ] **Step 2:** `bennu_threshold_metrics.py --manifest data/processed/tile_manifest_physical_v3_test.csv --final_test --out_prefix results/tables/final_test_bennu`. The D014 consistency check does not apply to test; skip it under `--final_test`.
- [ ] **Step 3:** Register E033 with every number and the val-vs-test comparison per planner. Add a test column to `docs/published_comparison.md` §2/§3. **Stop for the owner.**

### Task 13: Writing (days 17–27)

**Files:** `docs/drafts/thesis_text_drafts.md`, plus the owner's thesis files.

- [ ] **Step 1:** The chapter spine, each chapter citing its E-numbers:
  1. Pipeline and fair evaluation (E008, E015, K007, K018).
  2. Where path safety is lost (E015, E024, E026).
  3. Which map errors cost paths (E031, E032).
  4. Corridor planning and its cost (E026, E030).
  5. Negative results: node GNN, edge costs, uncertainty, and the judge if run (E017, E018, E024, E025, E027, E029).
  6. Data quality and limitations (K016, K017, K021, K023).
  7. Test results (E033).
- [ ] **Step 2:** Work through the `docs/START_HERE.md` §4 disclosure checklist; tick each item with its location in the text.
- [ ] **Step 3:** Verify every citation's metadata from a real source (CLAUDE.md); `docs/published_comparison.md` §4 lists the ones already checked.
