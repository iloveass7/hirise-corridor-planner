# Risk-Averse Planning on the CNN Map — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether planning more cautiously on the CNN-predicted map — with or without pixel-level uncertainty — raises hazard-free success on the TRUE map, at an acceptable path-length cost. The test also has to separate "uncertainty helps" from "just being more cautious helps".

**Architecture:**
- A new module `src/planning/risk_costs.py` turns CNN probability maps into risk maps for three cost families: plain scale-up, ensemble mean, and upper-confidence bound (UCB).
- `src/evaluation/cnn_maps.py` gains a 5-CNN val ensemble and CNN MC dropout.
- A new script `scripts/riskaverse_p1.py` plans every pair under every family and knob value with the same pixel search as E026, scores on the true map, and picks each family's knob by leave-one-location-out (LOLO) on val. It then applies pre-set rules.

**Tech Stack:** Python 3.12 (`conda run -n research`), NumPy, scikit-image MCP, PyTorch 2.5.1 (CNN inference), existing E026 modules (`src/planning/corridor.py`, `src/evaluation/path_scoring.py`).

**Spec:** this plan, §"Design and decision rules". Motivation: E026/D027 found the remaining 0.35 success gap on the predicted map is mostly map error (77.8 % of failed paths cross hazards the CNN scores < 0.5); about 22 % cross hazards the map does flag, so a more cautious cost may help. The earlier null for the uncertainty penalty (E018) was on the coarse graph planner, where planning error dominated. On pixel search, map error is the only error left, so this is the first fair test.

## Owner decisions before Task 1

1. **Uncertainty source.** No CNN *seed* ensemble exists: the calibrated "seed ensemble" (E010, ECE 0.029) is a GNN node-level ensemble on old graphs. Options:
   - **(a) recommended, free:** 5-CNN val ensemble = `cnn_v3clean_s42_best` + `cnn_v3clean_oof_f{0..3}_s42_best`. None of the five saw a val location. Members differ in training data, not seed, and the fold models are slightly weaker.
   - **(b) free, secondary:** CNN MC dropout, 10 passes, BatchNorm kept in eval mode.
   - **(c) costs GPU:** train 2 more full CNN seeds (~4.6 h GPU each, reverses D015) for a true 3-seed ensemble.

   The plan runs (a) as primary and (b) as secondary. (c) would be a separate plan.
2. **Thresholds** marked [owner confirm] in the D028 table.

## Global Constraints

- Run Python with `conda run -n research python …` (`conda run` rejects multi-line `-c`; use script files). Tests: `python -m unittest tests.<module> -v`.
- No commits, no destructive git (START_HERE §5). New files only, except an additive change to `src/evaluation/cnn_maps.py`; its existing functions and tests stay unchanged.
- Val only (7 locations), because only on val tiles does every ensemble member hold the location out. Test split untouched.
- Planning uses only CNN-derived maps; the DEM is used only for the oracle and for scoring (`score_path` on true cost/hazard/valid).
- Same pixel engine as E026 (`mcp_search`, Dijkstra) for every family, so the families stay comparable. The `base` family must reproduce E026 `px|success` on the same pairs exactly.
- Knob selection only by LOLO over val locations. A location's reported result never uses a knob chosen with that location's own pairs.
- D028 (rules) is logged before any full run; E027 and D029 (verdict) afterwards. Nothing else runs on the machine during full runs (K030); launch detached (K031).

## Design and decision rules

**Pairs:** the first 10 pairs of every val tile in `results/pairs/pairs_val.csv` (38,200 pairs, 3,820 tiles, 7 locations). This halves CPU time. Each tile's first 10 pairs are a fixed, pre-declared subset.

**Maps per tile:**
- `p_full` = pipeline CNN.
- `p_mean`, `p_std` = mean and std over the 5-CNN ensemble.
- `p_mc`, `s_mc` = mean and std over 10 MC-dropout passes of the pipeline CNN (torch seed 0).

**Risk families.** Cost = `pixel_cost_grid` formula `exp(s·r)·(b + a·r)/L` with s = 3 · m.

| Family | Risk r | Knob values | What it isolates |
|---|---|---|---|
| `base` | p_full | m = 1 | E026 baseline (reproduction check) |
| `scale` | p_full | m ∈ {1.5, 2, 3, 4, 6} | plain caution, no uncertainty |
| `mean` | p_mean | m ∈ {1, 1.5, 2, 3, 4} | better map from averaging, no uncertainty term |
| `ucb` | clip(p_mean + κ·p_std, 0, 1) | κ ∈ {0.5, 1, 2, 4, 8}, m = 1 | ensemble uncertainty (primary) |
| `ucb_mc` | clip(p_mc + κ·s_mc, 0, 1) | κ ∈ {0.5, 1, 2, 4, 8}, m = 1 | MC-dropout uncertainty (secondary) |

Every family also gets a 1-ring corridor run (superpixel graph of the tile, coarse costs from the same risk map). This is descriptive only: does the corridor stay non-inferior under cautious costs?

**LOLO knob choice.** For each family and each held-out val location L:
- Pick the knob value with the highest pooled success on the other 6 locations, among values whose median `length_ratio` on those 6 is ≤ 1.30 [owner confirm].
- If no value meets the cap, take the one with the smallest median length ratio.
- L is then scored with that knob. A family's LOLO result is the pooled set of its 7 held-out results.

**D028 rules** (pooled hazard-free success, location-bootstrap 95 % CI, 2,000 resamples, seed 0; ≥ k/7 = number of locations where the difference is > 0):

| ID | Question | Rule | Label |
|---|---|---|---|
| R1 (primary) | Does cautious planning help at all? | best of {scale, mean, ucb} (LOLO) − base ≥ 0.05 [owner confirm], CI lower > 0, ≥ 6/7 | `caution_helps` / `caution_no_gain` |
| R2 (primary) | Does uncertainty add beyond caution? | ucb (LOLO) − max(scale, mean) (LOLO) ≥ 0.02 [owner confirm], CI lower > 0, ≥ 6/7 | `uncertainty_adds` / `uncertainty_no_gain` |
| R3 (reported) | Is the ensemble mean a better map? | mean (LOLO) − base, with CI | — |
| R4 (reported) | What does caution cost? | median length ratio and relative regret of every LOLO result; success vs median length-ratio curve per family | — |
| R5 (reported) | Is MC dropout an adequate substitute? | ucb_mc (LOLO) − ucb (LOLO) | — |

Two primary tests only: n = 7, Wilcoxon floor 0.0156 needs 7/7. The "≥ 6/7" condition is descriptive (sign-test p 0.125) and is stated as such.

**Outcomes** (logged in D029):
- R1 helps and R2 adds → positive method result: uncertainty-aware planning on predicted orbital maps.
- R1 helps and R2 no gain → "a cautious cost helps; ensemble uncertainty adds nothing beyond it". Report the cheapest family that reaches the best result.
- R1 no gain → planning-side levers on this map are exhausted. Map quality is the only lever; thesis framing stays the analysis paper (D027).

## Review Focus

1. **σ = 0 must reduce to the mean.** UCB with κ·σ = 0 must equal `mean` at m = 1, and r must stay within [0, 1] after the shift.
2. **MC dropout must touch only Dropout.** BatchNorm running statistics must be unchanged after MC passes, and model weights must be untouched.
3. **No location tunes its own knob.** LOLO must never pick a knob using the held-out location's pairs; a location with no pair meeting the length cap must still get a knob.
4. **`base` must reproduce E026.** It must match E026 px success pair by pair. If not, the comparison with E026 is broken.
5. **The ensemble must hold out val.** Ensemble membership must be exactly the 5 val-blind checkpoints; a train-location tile must be refused.

---

### Task 1: Log D028

**Files:** Modify `docs/decision_log.md` (append one line).

- [ ] **Step 1:** Get the owner's answers to "Owner decisions" (uncertainty source; [owner confirm] values).
- [ ] **Step 2:** Append `D028 — <date> — Risk-averse planning design and rules (written BEFORE any run)` with the pairs subset, maps, family table, LOLO rule, R1–R5 with the confirmed values, and the outcomes.
- [ ] **Step 3:** Run `grep -c "^D028" docs/decision_log.md`. Expected: `1`.

### Task 2: Risk maps and cautious costs

**Files:**
- Create: `src/planning/risk_costs.py`
- Test: `tests/test_risk_costs.py`

**Interfaces:**
- Produces:
  - `FAMILIES: dict[str, list[float]]`: knob grid per family, as in the design table (`base: [1.0]`).
  - `risk_map(family: str, maps: dict[str, np.ndarray], knob: float) -> np.ndarray`. `maps` holds keys `p_full, p_mean, p_std, p_mc, s_mc`. Returns float64 r in [0, 1]. For `scale`/`mean`/`base` the knob is m and r ignores it; for `ucb`/`ucb_mc` the knob is κ.
  - `scale_mult(family: str, knob: float) -> float`: m for `base`/`scale`/`mean`, 1.0 for `ucb`/`ucb_mc`.
  - `cautious_cost(r: np.ndarray, params: dict, m: float) -> np.ndarray` = `pixel_cost_grid(r, isfinite(r), {**params, "risk_exp_scale": params["risk_exp_scale"] * m})`.

- [ ] **Step 1: Write the failing tests:**
  - `test_base_matches_pipeline_cost`: `cautious_cost(risk_map("base", maps, 1.0), params, 1.0)` equals `pixel_cost_grid(p_full, isfinite(p_full), params)` exactly.
  - `test_ucb_zero_std_equals_mean`: with `p_std = 0`, `risk_map("ucb", maps, 4.0)` equals `risk_map("mean", maps, 1.0)` (Review Focus 1).
  - `test_ucb_clipped_and_monotone`: values in [0, 1]; for κ1 < κ2, r(κ1) ≤ r(κ2) everywhere.
  - `test_scale_monotone_cost`: for m1 < m2 and r > 0, `cautious_cost(r, m1) < cautious_cost(r, m2)`; equal where r = 0.
  - `test_unknown_family_raises`: `risk_map("foo", …)` raises `KeyError`.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_risk_costs -v`. Expected: import error.
- [ ] **Step 3:** Implement `src/planning/risk_costs.py`.
- [ ] **Step 4:** Run the same command. Expected: 5/5 OK.

### Task 3: Val ensemble and MC dropout maps

**Files:**
- Modify: `src/evaluation/cnn_maps.py` (additive only)
- Test: `tests/test_cnn_maps.py` (add tests; existing 2 unchanged)

**Interfaces:**
- Produces:
  - `VAL_ENSEMBLE: list[str]` = `[FULL_CKPT] + [FOLD_CKPT.format(k=k) for k in range(4)]`
  - `ensemble_ckpts(alias: str, split: str) -> list[str]`: `VAL_ENSEMBLE` for split `val`; raises `ValueError` otherwise (Review Focus 5).
  - `CnnMapper.prob_stack(image, ckpts: list[str]) -> np.ndarray (n, H, W) float32`
  - `CnnMapper.prob_mc(image, ckpt: str, n: int = 10, seed: int = 0) -> np.ndarray (n, H, W) float32`. Only `nn.Dropout` modules switch to train mode during the passes; the model returns to eval afterwards.

- [ ] **Step 1: Write the failing tests:**
  - `test_val_ensemble_membership`: `ensemble_ckpts("Craters_017719", "val")` has 5 distinct paths, the full CNN and folds 0–3, all existing; `split="train"` raises `ValueError`.
  - `test_mc_dropout_bn_frozen` (skip if checkpoint missing): on one val tile, snapshot every BatchNorm `running_mean`/`running_var` and every parameter; after `prob_mc(image, FULL_CKPT, 3)` all are identical; the 3 passes are not all equal; the model is back in eval mode (`not any(m.training for m in model.modules())`) (Review Focus 2).
  - `test_mc_seed_reproducible`: two `prob_mc` calls with seed 0 return identical arrays.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_cnn_maps -v`. Expected: the 3 new tests error (attributes missing); the 2 old tests pass.
- [ ] **Step 3:** Implement the additions.
- [ ] **Step 4:** Run the same command. Expected: 5/5 OK.

### Task 4: Per-pair planning under every family

**Files:**
- Create: `scripts/riskaverse_p1.py` (mode `plan`), `scripts/run_riskaverse_p1.sh`, `scripts/start_riskaverse_p1_window.ps1` (copies of the E026 launcher pattern)

**Interfaces:**
- Consumes: Tasks 2–3; `src.planning.corridor` (`mcp_search`, `build_coarse_graph`, `coarse_path`, `polyline`, `regions_on_points`, `corridor_mask`); `score_path`; `load_tile` logic as in `scripts/corridor_p0.py` (re-implemented in the new script, not imported, so E026 code stays frozen).
- Produces: `results/tables/riskaverse_p1_val_shard{i}of{n}_per_pair.csv`, one row per pair. Columns: `pair_id, stem, alias, difficulty`, `oracle|cost_true`, `oracle|length_px`, then for every `F|knob` (e.g. `ucb|2`) and every planner `P` ∈ {`px`, `k1`}: `F|knob|P|{found, success, cost_true, rel_regret, hazard_len_m, length_ratio, search_s}`. Also per tile: `std_mean`, `std_p99` of `p_std` and `s_mc`, written to `_per_tile.csv`.

- [ ] **Step 1:** Implement mode `plan`: arguments `--num_shards --shard_index --max_tiles --pairs_per_tile 10 --out_prefix`. Smoke runs need `smoke` in the prefix. Refuse to overwrite. Per tile:
  1. Recompute `p_full` and check region means against stored `x[:, 5]` (abort > 1e-3, as E026).
  2. Compute `prob_stack` over `ensemble_ckpts` and `prob_mc`.
  3. Compute the oracle once on the true cost.
  4. For each family and knob: build the cost and run full-tile `mcp_search`. For the corridor, build the coarse graph on that cost, run `coarse_path` and use the 1-ring corridor.
  5. Score everything on the true map.
- [ ] **Step 2: Smoke run** on 7 tiles chosen as the first tile of each val location (one per location), `--pairs_per_tile 10`. Expected:
  - `base|1|px|success` equals E026 `px|success` for the same `pair_id` on 100 % of rows (Review Focus 4).
  - Every `found` = 1; no `cost_true` below `oracle|cost_true`.
  - Seconds per pair recorded, to confirm the ~3 h full-run estimate.
- [ ] **Step 3: Full run:** 5 shards, detached window, logs `results/logs/riskaverse_p1_val_shard{i}.log`. Record wall time.

### Task 5: LOLO aggregation and verdict

**Files:**
- Modify: `scripts/riskaverse_p1.py` (add mode `aggregate`)
- Test: `tests/test_riskaverse_lolo.py`

**Interfaces:**
- Produces:
  - `lolo_choose(table: dict[str, dict[float, tuple[int, int, np.ndarray]]], held_out: str, cap: float) -> float`. `table[location][knob] = (n_success, n_pairs, length_ratios)` for one family. Over all locations except `held_out` it computes pooled success = Σ n_success / Σ n_pairs and pooled median = median of the concatenated `length_ratios`. It returns the knob with the highest pooled success among knobs whose pooled median ≤ `cap`; if none meet the cap, the knob with the smallest pooled median. Ties go to the smaller knob (less cautious).
  - Outputs `results/tables/riskaverse_p1_{summary,per_location,curves}.csv` and `riskaverse_p1_verdict.json` (R1–R5 values, CIs, k/7, labels, the chosen knob per family per location).
- Constants `R1_MIN, R2_MIN, MIN_LOCS, LEN_CAP` hold the confirmed D028 values.

- [ ] **Step 1: Write the failing tests** in `tests/test_riskaverse_lolo.py`:
  - `test_lolo_never_uses_held_out`: a table where the held-out location alone favours knob 4 and the other 6 favour knob 1 → returns 1 (Review Focus 3).
  - `test_lolo_respects_length_cap`: knob 8 has the best success but median length ratio 1.5 > cap 1.3 → returns the best knob within the cap.
  - `test_lolo_fallback_when_none_meet_cap`: all knobs above the cap → returns the knob with the smallest median length ratio.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_riskaverse_lolo -v`. Expected: import error.
- [ ] **Step 3:** Implement `lolo_choose` and mode `aggregate`. Use the location bootstrap via `scripts.evaluate_dem_v2.boot_weights`/`ci`/`wilcoxon_p`. Pooling is pair-weighted, as in E026.
- [ ] **Step 4:** Run the same command. Expected: 3/3 OK. Then run `aggregate` on the smoke output. Expected: a verdict JSON with R1–R5 present (values may be noisy).
- [ ] **Step 5:** Run `aggregate` on the full output. Check by hand that each label follows from its numbers and the constants.

### Task 6: Record and report

**Files:** Modify `docs/experiment_registry.md` (E027) and `docs/decision_log.md` (D029). Create `docs/reports/report_riskaverse_p1.md`.

- [ ] **Step 1:** Write E027 in the registry format. Include the caveats:
  - The 5-CNN ensemble is a data-subsample ensemble, not a seed ensemble.
  - The pairs are a 10-per-tile subset.
  - Dijkstra engine.
  - Probability is used as risk.
  - Val only (n = 7).
  - K016 (Canyon Walls).
- [ ] **Step 2:** Write D029: R1/R2 labels applied mechanically, R3–R5 values, the outcome line.
- [ ] **Step 3:** Write a report of at most 2 pages:
  - one table: base, and each family's LOLO success / median length ratio / k-of-7;
  - one figure: success vs median length ratio, one curve per family;
  - per-location success for base vs the best family;
  - the outcome.

  Stop for the owner.
