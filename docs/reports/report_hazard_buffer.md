# Hazard buffer / conformal margin (idea A): E034, rules D041

**Question.** The CNN map misses hazards. If the planner treats a margin around every detected hazard as hazard too, do routes get safer? And can the margin be sized so that it covers a promised share of the true hazard pixels at a new site?

**Setup.**
- **Rules:** fixed in advance in D041. The study is descriptive: no pass/fail threshold, no verdict label.
- **Operator:** mark every pixel with CNN probability ≥ t as hazard, grow that set by r pixels, and set the grown area to probability 1.0. The 13 variants are `none` plus t ∈ {0.3, 0.5} × r ∈ {0, 2, 4, 8, 12, 16} px.
- **Planner:** the normal 1-ring superpixel corridor + pixel search (E026 `sp_k1`), run on the buffered map.
- **Picks, made on train only:** 32,690 train pairs (26 locations), each mapped by a CNN fold that never saw that location.
  - `P_best` is the variant with the highest train success.
  - `P_cal(c)` is the least-marking variant whose 2nd-worst train location still covers ≥ c of the true hazard pixels. This is a split-conformal bound with n = 26 and α = 0.1.
- **Evaluation:** 38,200 val pairs (7 locations). The test set was never touched.
- **Statistics:**
  - Success means the route touches no true-DEM hazard.
  - Values are pair-pooled.
  - CIs are 95 % location-bootstrap intervals (2,000 resamples, seed 0).
  - Δ is the paired difference to `none`.

## Picks (train)

| Pick | Variant | Why |
|---|---|---|
| `P_best` | t 0.5, r 2 px | highest train success: 0.3300 vs 0.3294 for `none` |
| `P_cal(0.5)` | t 0.3, r 16 px | the only coverage target any variant reaches: 2nd-worst train location covers 0.507 of hazard pixels; marks 81 % of train pixels |
| `P_cal(0.7)`, `P_cal(0.9)` | none (unreachable) | no variant's 2nd-worst train location exceeds 0.507 coverage |

## Results (val)

| Method | Success [95 % CI] | Δ vs none [95 % CI] | Median rel. regret | Pixels marked |
|---|---|---|---|---|
| No buffer (`none`) | 0.387 [0.203, 0.645] | — | 0.92 | 0 |
| `P_best` (t 0.5, r 2) | 0.388 [0.204, 0.646] | +0.0003 [−0.0004, +0.0011] | 0.96 | 0.20 |
| `P_cal(0.5)` (t 0.3, r 16) | 0.361 [0.186, 0.614] | −0.026 [−0.052, −0.008] | 1.12 | 0.68 |
| All t = 0.5 variants | 0.384–0.388 | −0.003 to +0.0003, every CI includes 0 | | 0.18–0.30 |
| All t = 0.3 variants | 0.361–0.374 | −0.026 to −0.014, every CI below 0 | | 0.53–0.68 |
| Oracle (true map, quoted) | 0.715 | — | | |

- **Found rate:** every variant found a path for every pair (1.0).
- **Mean hazard length on the route:** 44.7 m for `none`, 47.1 m for `P_best`, 48.1 m for `P_cal(0.5)`.
- **Solvable pairs** (oracle route hazard-free): 0.542 for `none`, 0.542 for `P_best`, 0.505 for `P_cal(0.5)`.
- **Without Canyon Walls_059382** (misregistered, K016): 0.468 for `none`, 0.468 for `P_best` (Δ +0.0004 [−0.0004, +0.0013]) and 0.436 for `P_cal(0.5)` (Δ −0.032 [−0.059, −0.012]).
- **Coverage promise on val:** `P_cal(0.5)` covers ≥ 0.5 of the true hazard pixels at 7 of 7 val locations (min 0.667 Dunes, median 0.871). `P_best` covers a median of 0.200.

**Per location** (val success, `none` / `P_best` / `P_cal(0.5)`):

| Location | none | P_best | P_cal(0.5) |
|---|---|---|---|
| Canyon Walls | 0.004 | 0.004 | 0.004 |
| Craters | 0.169 | 0.168 | 0.138 |
| Dunes | 0.712 | 0.713 | 0.701 |
| Gullies | 0.605 | 0.605 | 0.511 |
| Polar | 0.822 | 0.824 | 0.799 |
| Valleys | 0.319 | 0.321 | 0.307 |
| Volcanic | 0.577 | 0.578 | 0.570 |

**Train (in-sample, 26 locations):** 0.329 for `none`, 0.330 for `P_best` (Δ +0.0006 [−0.0027, +0.0033]) and 0.304 for `P_cal(0.5)` (Δ −0.026 [−0.043, −0.011]). This is the same pattern as val.

## Reading

- **A small margin changes nothing.** The train-chosen buffer leaves val success at 0.388 (Δ +0.0003, CI includes 0), so it neither helps nor hurts.
- **A calibrated margin keeps its pixel promise but costs safety.** It covers at least half of the true hazard pixels at every val site. To do so it marks 68 % of the val tile as hazard, and success drops by 0.026 with longer, costlier routes. Coverage of 0.7 or 0.9 could not be calibrated at all.
- **This fits the earlier results:**
  - In idea B (E031), maps that under-draw hazards lose the most success.
  - Most failures cross hazards the CNN scored below 0.5 (E026 failure analysis).
- **Possible mechanism, not tested:**
  - A margin only grows hazards the CNN already found, so it cannot reach the ones it missed.
  - A margin wide enough to cover those also covers most of the safe ground. The planner then has little left to tell routes apart.
- **What remains:** together with the GNN judge (E032), this is a second planner-side change that does not recover the safety lost to the map.

## Checks

- `none` reproduces E026 `sp_k1` found and success on 38,200 of 38,200 val pairs and 32,690 of 32,690 train pairs, with 0 mismatches (`results/tables/hazard_buffer_{val,train}_check.json`).
- A unit test confirms the distance-transform operator equals binary dilation with the D036 disk (`tests/test_hazard_buffer.py` 8/8; script tests `tests/test_hazard_buffer_script.py` 12/12).
- Code, data and checkpoint SHA-256 hashes are in `results/tables/hazard_buffer_{val,train}_meta.json`.

## What this does and does not show

- **Shows:** on these maps and this planner, a hazard margin does not raise hazard-free success, and the calibrated margin lowers it. The pixel-coverage calibration held on val (7/7 sites at c = 0.5).
- **Does not show:**
  - It does not show that margins never help: a better map with fewer large misses could behave differently.
  - The coverage guarantee is about pixels, not path safety.
  - It does not establish the mechanism above.
- **Limits:**
  - The conformal bound assumes exchangeable sites.
  - Choosing across the two thresholds is not a nested family, so the per-variant bound is not exact after that choice.
  - Train maps come from the weaker OOF fold CNNs.
  - 7 val locations give wide CIs.
  - The Canyon Walls site is misregistered (K016).
  - The CNN carries the D028 val-epoch-selection caveat and the MAE no-op (C1/C2 in `docs/cnn_red_flags.md`).
- **Test (D040):** `none`, `P_best` and `P_cal(0.5)` go into the test protocol as arms. `P_cal(0.7)` and `P_cal(0.9)` are unreachable and get no arm.

**Outputs:**
- `results/tables/hazard_buffer_summary.csv`
- `results/tables/hazard_buffer_per_location.csv`
- `results/tables/hazard_buffer_picks.json`
- `results/tables/hazard_buffer_{val,train}_{per_pair,per_tile}.csv`
- logs in `results/logs/hazard_buffer_*.log`
