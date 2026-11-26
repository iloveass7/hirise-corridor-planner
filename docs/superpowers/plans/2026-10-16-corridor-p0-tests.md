# Corridor P0 Tests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, on the CNN-predicted map, whether corridor planning on the superpixel graph is accurate, fast, and worth a learned (GNN) corridor. One script, one run, one table of verdicts.

**Architecture:** A new module `src/planning/corridor.py` holds the reusable pieces: pixel search with an expansion count, a coarse graph built from any partition, k-ring corridors, and a uniform-grid partition. A new module `src/evaluation/cnn_maps.py` recomputes the CNN probability map per tile with the leak-free checkpoint for that tile. A new script `scripts/corridor_p0.py` runs every planner on every start–goal pair, scores every path on the TRUE map, aggregates with location-bootstrap CIs, applies the pre-set rules, and times each stage.

**Tech Stack:** Python 3.12 (`conda run -n research`), NumPy, scikit-image `MCP_Geometric`, NetworkX, PyTorch 2.5.1 (CNN inference only), existing project modules.

**Spec:** `docs/research/GNN rover planning improvements.md` (P0a–P0c, the k-ring baseline, and the R1 learned corridor), plus §"Experiments and decision rules" below. No separate spec exists: this plan is where the experiment design is fixed.

## Global Constraints

- Run Python with `conda run -n research python …`; tests use `unittest` (`python -m unittest tests.<module> -v`).
- No commits and no destructive git (START_HERE §5 rule 1, which overrides the skill's commit steps). The owner commits.
- New files only. Do not edit `scripts/way2_ceiling.py`, `src/planning/grid_astar.py`, `src/graph/graph_builder.py` or any existing data, checkpoint, graph or table. Outputs go to new names under `results/tables/corridor_p0_*`, `results/logs/corridor_p0_*`, `results/pairs/pairs_train_oof_p0.csv`.
- Val only plus OOF train maps. The test split is not touched.
- Leak rule: a train tile's CNN map comes ONLY from the OOF fold checkpoint that did not see its location (`results/tables/oof_cnn_folds.csv`, D020). Val tiles use `checkpoints/cnn_v3clean_s42_best.pt` (D014).
- Planning on a predicted map never uses DEM-derived arrays. Its cost grid is `pixel_cost_grid(prob, np.isfinite(prob), params)`. DEM `risk/hazard/valid` are used only for the oracle and for scoring.
- Every path is scored with `src.evaluation.path_scoring.score_path` on the TRUE cost grid, hazard map and valid mask, with `pixel_size_m` from the manifest.
- Decision rules (§D026 below) are written into `docs/decision_log.md` BEFORE any full run. Next IDs: D026 (design and rules), D027 (verdict), E026 (run).
- Nothing else may run on the machine during the timing mode (K030).

## Experiments and decision rules

All experiments use the same pairs and the same scorer. Planners (column prefix in the per-pair table):

| Key | Experiment | Search space | Costs used to plan |
|---|---|---|---|
| `oracle` | reference | full tile | TRUE |
| `true_k0/1/2` | reference: corridor on the true map (E024 measured only k=1) | k-ring around the superpixel path | TRUE |
| `px` | **P0a** full-tile pixel search on the CNN map | full tile | CNN |
| `sp_path` | reference: graph polyline only (no refinement) | — | CNN |
| `sp_k0/1/2` | **P0b** k-ring corridor, superpixel graph | k-ring around the superpixel path | CNN |
| `oc_k0/1` | **P0d** oracle-corridor ceiling: the best any learned corridor (R1) could do | k-ring around the superpixels of the TRUE oracle path | CNN |
| `grid_k0/1/2` | **P0e** uniform-grid control at the same cell count as the tile's graph | k-ring around the grid path | CNN |

- **P0c (timing):** a separate mode on a fixed 350-pair val subsample. It times the CNN forward pass, the graph build excluding the CNN, the coarse search, the corridor search and the full-tile search.
- **P0f (33 locations):** every planner runs on the 7 val locations AND the 26 clean train locations with OOF maps. Results are reported for val-7, train-26 and all-33.
- **P0g (failure attribution):** a per-pair column. For `px` paths that cross true hazards, it records the mean CNN probability on those hazard pixels. A low value means the CNN called the hazard safe, i.e. map error.

Coarse path for every partition: touching edges under 4-connectivity, edge cost = `segment_cost` on the planning cost grid between rounded centroids, Dijkstra from the start pixel's region to the goal pixel's region. Corridor k: regions touched by the rasterised polyline (or by the oracle pixel path, for `oc`), plus k rings of touching neighbours. Pixel search inside the corridor: MCP with cells outside the mask set to `inf`. Expansions = cells whose final cumulative cost is ≤ the goal's cost.

Notation (pooled hazard-free success over pairs, location-bootstrap 95 % CI, 2,000 resamples, seed 0): S_or, S_px, S_k (= `sp_k`), S_oc0, S_oc1, S_grid_k; A_x = median corridor area as a share of the tile; t_x = median search time per pair.

**D026 rules** (to log verbatim before the full run; values marked [owner confirm] need the owner's OK first):

| Q | Question | Rule | Verdict label |
|---|---|---|---|
| Q1 | How much room remains on the CNN map? | H = S_or − S_px, reported with CI. If H < 0.05 [owner confirm], the accuracy route for any learned planner is closed. | `headroom_small` / `headroom_open` |
| Q2 | Is a simple corridor already good enough? | Non-inferiority: S_1 − S_px ≥ −0.01 and its CI lower bound ≥ −0.02 [owner confirm]. | `kring_sufficient` / `kring_loses` |
| Q3a | Can a learned corridor gain ACCURACY? | max(S_oc0, S_oc1) − max_k S_k ≥ 0.03, CI lower bound > 0, and positive at ≥ 5/7 val locations [owner confirm]. | `r1_accuracy_room` / `none` |
| Q3b | Can a learned corridor gain EFFICIENCY? | S_0 < S_1 − 0.01 AND S_oc0 ≥ S_1 − 0.01 AND A_oc0 ≤ 0.6 · A_1 [owner confirm]: a narrow corridor fails without learning but would work if it were placed right. | `r1_efficiency_room` / `none` |
| Q4 | Does the graph save time? | speedup = t_px / (t_coarse + t_corridor_k1) ≥ 3 AND break-even N* = t_build_noCNN / (t_px − t_coarse − t_corridor_k1) ≤ 20 queries per tile [owner confirm]. | `efficiency_claim` / `no_efficiency_claim` |
| Q5 | Do adaptive superpixels beat a plain grid? | \|S_1 − S_grid_1\| < 0.01 and A_1 / A_grid_1 within 0.9–1.1 → `grid_equivalent`; otherwise report which one dominates. | `grid_equivalent` / `superpixel_better` / `grid_better` |

Q1–Q5 are decided on all-33 locations. Val-7 is reported next to them and must agree in sign. If it doesn't, the verdict is labelled `unstable` and the owner decides.

**What each outcome means for the paper** (record in D027):
- Q3a or Q3b = room → train the learned corridor (R1), time-boxed, with its own pre-set gate. RA-L becomes possible.
- Q3a and Q3b = none, Q4 = claim → analysis paper plus efficiency result; R1 is not trained.
- Q3a and Q3b = none, Q4 = none → analysis paper (abstraction regret, node-level redundancy); the corridor is presented as the refinement baseline.
- Q5 = `grid_equivalent` → drop "adaptive" as a claim.

## Review Focus

1. Start and goal in the same coarse region (common for grid cells): the coarse path is one node and the corridor is that region plus its rings. No crash, and the path is found.
2. A corridor mask that must contain the start and goal pixels: pixel search inside it must always find a path, because the polyline or oracle path lies inside the mask.
3. A train tile planned with the full CNN instead of its fold CNN: this is a silent leak. `ckpt_for_location` must raise on an unknown alias and map every fold alias to its fold.
4. A grid partition where 512 is not divisible by the cell size: labels must be 0..n−1 with no empty label, and edge cells may be smaller.
5. Expansion counting with `inf` cells outside the mask: `inf` cells are never counted, and full-tile expansions are ≥ corridor expansions for the same pair.

---

### Task 1: Log the design and rules (D026)

**Files:**
- Modify: `docs/decision_log.md` (append one line, the format of D021)

- [ ] **Step 1:** Ask the owner to confirm or change every [owner confirm] value in the D026 table. Do not continue without an answer.
- [ ] **Step 2:** Append `D026 — 2026-10-?? — Corridor P0 design and rules (written BEFORE any P0 code run)`. It contains the planner table, the coarse-path, corridor and expansion definitions, the data (val pairs `results/pairs/pairs_val.csv` + train pairs from Task 4), the checkpoint rule, rules Q1–Q5 with the confirmed values, and the outcome mapping above.
- [ ] **Step 3:** Verify with `grep -c "^D026\|— D026" docs/decision_log.md`. Expected: `1`.

### Task 2: Corridor primitives

**Files:**
- Create: `src/planning/corridor.py`
- Test: `tests/test_corridor.py`

**Interfaces:**
- Consumes: `skimage.graph.MCP_Geometric`, `src.planning.theta_star.segment_cost(cost, r0, c0, r1, c1) -> float`, `src.graph.touching.touching_edges(pm, 4) -> (pairs (E,2) int, boundary_len)`, `src.evaluation.path_scoring.rasterize_polyline(points) -> (rr, cc)`.
- Produces:
  - `SearchResult` (dataclass): `path: list[tuple[int,int]] | None`, `cost: float`, `expansions: int`, `seconds: float`
  - `mcp_search(cost: np.ndarray, start: tuple[int,int], goal: tuple[int,int], mask: np.ndarray | None = None) -> SearchResult` crops to the mask's bounding box, sets cells outside the mask to `inf`, uses `fully_connected=True`, and returns the path in full-tile coordinates.
  - `CoarseGraph` (dataclass): `pm: np.ndarray`, `centroids: np.ndarray (n,2) int64`, `nbr: list[set[int]]`, `G: networkx.DiGraph` (weights `w`)
  - `build_coarse_graph(pm: np.ndarray, cost: np.ndarray) -> CoarseGraph`
  - `coarse_path(cg: CoarseGraph, start, goal) -> list[int]` (Dijkstra; `[n]` if both endpoints are in region n)
  - `polyline(cg, nodes: list[int], start, goal) -> list[tuple[int,int]]` (start → centroids → goal)
  - `regions_on_points(pm, points) -> set[int]` rasterises the points if they are a polyline; a pixel path rasterises to itself.
  - `corridor_mask(pm, nbr, seed: set[int], k: int) -> np.ndarray[bool]`
  - `grid_partition(shape: tuple[int,int], n_cells: int) -> np.ndarray[int64]` (square cells of side `max(1, round(sqrt(H*W/n_cells)))`, labels 0..n−1 row-major)

- [ ] **Step 1: Write the failing tests** in `tests/test_corridor.py` (unittest, small synthetic grids):
  - `test_mcp_matches_grid_mcp`: on a random 40×40 positive cost grid, `mcp_search(...).cost` equals `grid_mcp(...)[1]` within 1e-9, and the path starts and ends at the endpoints.
  - `test_mask_blocks_and_counts`: with a wall of mask=False and a gap, the path passes through the gap, `expansions` ≤ `mask.sum()`, and full-tile expansions ≥ masked expansions for the same pair (Review Focus 5).
  - `test_mask_unreachable_returns_none`: goal outside the mask → `path is None`, `cost == inf`.
  - `test_coarse_same_region`: 2-region pm with start and goal both in region 0 → `coarse_path == [0]` and the corridor at k=0 contains both endpoints (Review Focus 1).
  - `test_corridor_contains_polyline`: on a 4×4 grid partition of 64×64, for k in {0,1,2}, `corridor_mask` is True on every pixel of `rasterize_polyline(polyline(...))`, mask sizes are non-decreasing in k, and `mcp_search` inside the k=0 mask finds a path (Review Focus 2).
  - `test_grid_partition_labels`: `grid_partition((512,512), 197)` has labels exactly `0..n−1`, every label non-empty, and n within ±20 % of 197; `grid_partition((10,7), 5)` also has contiguous labels (Review Focus 4).
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_corridor -v`. Expected: errors on importing `src.planning.corridor`.
- [ ] **Step 3:** Implement the interfaces above in `src/planning/corridor.py`. `expansions = int(np.sum(np.isfinite(cum) & (cum <= cum[goal])))` on the cropped array. Time the search with `time.perf_counter` around `find_costs` + `traceback` only. Compute centroids as rounded mean pixel coordinates, clipped into the region: if the rounded centroid falls outside the region, use the region's pixel nearest to the mean.
- [ ] **Step 4:** Run the same command. Expected: 6/6 OK. Also run `conda run -n research python -m unittest tests.test_touching tests.test_grid_astar -v`: still OK.

### Task 3: Leak-safe CNN maps

**Files:**
- Create: `src/evaluation/cnn_maps.py`
- Test: `tests/test_cnn_maps.py`

**Interfaces:**
- Consumes: `src.models.risk_model.build_risk_model()`, checkpoints `ckpt["model"]` (as `scripts/precompute_graphs.py` loads them), `results/tables/oof_cnn_folds.csv` (`alias,terrain,fold,n_tiles`).
- Produces:
  - `ckpt_for_location(alias: str, split: str, folds_csv: str = "results/tables/oof_cnn_folds.csv") -> str` returns `checkpoints/cnn_v3clean_s42_best.pt` for split `val` and `checkpoints/cnn_v3clean_oof_f{k}_s42_best.pt` for split `train`. Raises `KeyError` for a train alias not in the fold table; raises `ValueError` for split `test`.
  - `CnnMapper(device: str = "auto")` with `.prob(image: np.ndarray, ckpt: str) -> np.ndarray (H,W) float32 in [0,1]`. It caches one loaded model per checkpoint path and reproduces the forward pass in `precompute_graphs.py:296-301` (`(1,1,H,W)` input, `no_grad`, `eval()`).

- [ ] **Step 1: Write the failing tests:**
  - `test_fold_mapping`: `Craters_003125` (fold 0) → `…oof_f0…`; `Craters_003156` (fold 1) → `…oof_f1…`; any alias with `split="val"` → `cnn_v3clean_s42_best.pt`; `"Nowhere_000000"` with `split="train"` raises `KeyError`; `split="test"` raises `ValueError` (Review Focus 3).
  - `test_reproduces_stored_node_means` (integration; skipped if the checkpoint is missing): for the first 3 tiles of `graphs_v3cnn/val` and the first 3 of `graphs_v3cnn_oof/train`, the per-region mean of `.prob(image, ckpt)` over `pixel_membership` equals `data.x[:, 5]` within 1e-3 absolute.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_cnn_maps -v`. Expected: import error.
- [ ] **Step 3:** Implement `src/evaluation/cnn_maps.py`.
- [ ] **Step 4:** Run the same command. Expected: 2/2 OK. If the reproduction check fails, stop and report: the graphs and the maps would disagree, so every later number would be wrong.

### Task 4: Train pairs for the OOF locations

**Files:**
- Output: `results/pairs/pairs_train_oof_p0.csv` (new; via the existing `scripts/make_pairs.py`, no code change)

- [ ] **Step 1:** Run `conda run -n research python scripts/make_pairs.py --split train --manifest data/processed/tile_manifest_physical_v3_train.csv --graph_dir data/processed/graphs_v3cnn_oof --out results/pairs/pairs_train_oof_p0.csv --n_per_tile 5 --seed 0`.
- [ ] **Step 2:** Verify with a one-off pandas check. Expect: 26 unique `alias` values, none of `Volcanic_006712`, `Canyon Walls_067718`, `Canyon Walls_036307`; between 75,000 and 81,725 rows; columns identical to `pairs_val.csv`.

### Task 5: Per-pair planning (P0a, P0b, P0d, P0e, P0f, P0g)

**Files:**
- Create: `scripts/corridor_p0.py` (mode `plan`)
- Test: smoke run (below)

**Interfaces:**
- Consumes: Task 2 and Task 3 interfaces; `pixel_cost_grid`, `score_path`, `load_planning_config`; manifests; pairs CSVs.
- Produces: `results/tables/corridor_p0_{set}_shard{i}of{n}_per_pair.csv` with one row per pair. Columns: `pair_id, stem, alias, split, difficulty, n_regions, n_grid_cells`, then for every planner key `K` in the experiment table: `K|found, K|success, K|cost_true, K|rel_regret, K|hazard_len_m, K|length_ratio, K|area_px, K|expansions, K|search_s`. Also `px|haz_mean_prob` (NaN if `px` succeeds; P0g). `rel_regret` and `length_ratio` are relative to `oracle`. `area_px` is the tile area for full-tile planners.

- [ ] **Step 1:** Implement mode `plan` with arguments `--set {val,train}`, `--num_shards`, `--shard_index`, `--max_tiles`, `--out_prefix`. Smoke runs require `smoke` in the prefix, as in `way2_ceiling.py`. Loop per tile:
  1. Load the graph and assert `use_target_for_slic is False` (D017).
  2. Load the image and the TRUE arrays from the manifest.
  3. Compute `prob` with the Task 3 checkpoint, then `cost_pred = pixel_cost_grid(prob, np.isfinite(prob))` and `cost_true` as `way2_ceiling.tile_arrays` builds it.
  4. Build three coarse graphs: superpixels on `cost_pred`, superpixels on `cost_true`, and `grid_partition(shape, n_regions)` on `cost_pred`.
  5. For each pair, run every planner key and score each with `score_path` on the true arrays.
- [ ] **Step 2: Smoke run:** `conda run -n research python scripts/corridor_p0.py --mode plan --set val --max_tiles 7 --out_prefix <scratchpad>/corridor_p0_smoke`. Expected:
  - Every `*|found` = 1.
  - `oracle|cost_true` ≤ every other `*|cost_true` on each row.
  - `oracle|cost_true` matches `results/tables/phase2_val_per_pair.csv` for the same `pair_id`, within 1e-9 relative.
  - `true_k1|success` matches the `iii_c|success` column of the E024 tables for those pairs on ≥ 99 % of rows. The coarse planners differ slightly (Dijkstra on touching edges vs E024's A*), so report any mismatch rather than forcing it.
- [ ] **Step 3: Full runs** (CPU, 5 shards each, in a separate window per K031; val first): `--set val` then `--set train`, with `--out_prefix results/tables/corridor_p0`. Log to `results/logs/corridor_p0_{set}_shard{i}.log`. Record the wall time.

### Task 6: Aggregate and apply the rules

**Files:**
- Modify: `scripts/corridor_p0.py` (add mode `aggregate`)

**Interfaces:**
- Consumes: Task 5 per-pair CSVs; `scripts.evaluate_dem_v2.boot_weights, ci, wilcoxon_p`; the D026 thresholds hard-coded as module constants named `Q1_H_MIN, Q2_MARGIN, Q2_CI_MIN, Q3A_MIN, Q3A_MIN_LOCS, Q3B_MARGIN, Q3B_AREA, Q4_SPEEDUP, Q4_BREAKEVEN, Q5_SUCC, Q5_AREA_LO, Q5_AREA_HI` with the confirmed values.
- Produces: `results/tables/corridor_p0_summary.csv` (planner × set {val7, train26, all33} × metric: mean, CI low, CI high, median area share, median search ms, median expansions); `corridor_p0_per_location.csv`; `corridor_p0_verdict.json` (Q1–Q5 values, CIs, location counts, verdict labels, val7 sign agreement).

- [ ] **Step 1:** Implement mode `aggregate`: location-bootstrap as in E024, paired differences per location for Q2/Q3a/Q5, and `wilcoxon_p` over per-location paired means (reported, not deciding). Also produce Canyon Walls_059382 excluded (K016) and Polar_057851 separately as extra rows.
- [ ] **Step 2:** Run it on the smoke outputs. Expected: the JSON has all five Q keys with finite values or explicit `"insufficient_data"`.
- [ ] **Step 3:** Run it on the full outputs. Open `corridor_p0_verdict.json` and check by hand that each label follows from its numbers and the D026 constants.

### Task 7: Timing (P0c)

**Files:**
- Modify: `scripts/corridor_p0.py` (add mode `timing`)

**Interfaces:**
- Produces: `results/tables/corridor_p0_timing.csv`, with one row per stage: `cnn_gpu, cnn_cpu, graph_build_noCNN, coarse_graph, coarse_search, corridor_k0, corridor_k1, corridor_k2, px_full`. Columns: median, p90, n. Also `corridor_p0_timing.json` with speedup and N* (Q4), filled into the verdict JSON.

- [ ] **Step 1:** Implement mode `timing`: 50 pairs per val location (350, `default_rng(0)`, one pair per tile where possible). Single process, `torch.set_num_threads(1)` for the CPU CNN, 3 repeats per stage, median of the repeats. `graph_build_noCNN` = `build_graph(image, prob, use_target_for_slic=False, …)` with the E020 graph settings from `configs/gnn.yaml`.
- [ ] **Step 2:** Run it with nothing else running. Write CPU model, GPU, Python and library versions into the JSON.
- [ ] **Step 3:** Re-run `aggregate` so Q4 is filled.

### Task 8: Record and report

**Files:**
- Modify: `docs/experiment_registry.md` (E026), `docs/decision_log.md` (D027 verdict, applied mechanically from the JSON)
- Create: `docs/reports/report_corridor_p0.md`

- [ ] **Step 1:** Write E026 in the registry format: commands, data, checkpoints, wall time, environment, key numbers, caveats. Caveats include: CNN costs use probability in place of risk (scale caveat as E015); MCP is Dijkstra, not A*, so speedups are relative to the same engine; fold CNNs are weaker than the full CNN (R2: 0.683 vs 0.722).
- [ ] **Step 2:** Write D027: Q1–Q5 verdicts and the outcome mapping that follows.
- [ ] **Step 3:** Write a plain-language report of at most 2 pages: one ladder table (oracle → px → sp_k → oc_k → grid_k), one timing table, per-location success dots, and the decision. Stop for the owner.
