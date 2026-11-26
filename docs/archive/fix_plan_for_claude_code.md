# PA-GNN fix plan — implementation spec for Claude Code

> **Status 2026-10-13: historical.** Phases 0–6 were carried out as E006–E018 (see `START_HERE.md`). The current plan is `way2_edge_costs.md`.


Written 2026-10-11. Source: the review of the six open problems and a code read of this repo.
This file tells Claude Code WHAT to build and WHY. Work through it phase by phase, in order.

---

## 0. Ground rules (read first, apply to every task)

1. **Follow `CLAUDE.md`.** Small, reversible, tested changes. Read code before changing it. Never claim a test passed unless it ran and passed.
2. **Do NOT commit.** The owner will decide when to commit. Never run `git reset`, `git clean`, `git checkout -- <file>`, `git stash` or any other destructive git command. 105 files are uncommitted on purpose.
3. **Never use the test split for development.** All tuning, checks and comparisons run on **val** locations. Test is run exactly once, in Phase 6, and only when the owner says so.
4. **Do not modify `data/`, `checkpoints/` or existing files in `results/`** without asking. Write new outputs to new, clearly named files (e.g. `results/tables/phase1_val_*.csv`).
5. **Do not overwrite existing behaviour.** Add new options behind config flags; keep the old behaviour available so before/after can be compared.
6. **Log every experiment** in `docs/experiment_registry.md` (next ID after E005): date, stage, command + config, seed(s), data, checkpoint, results, runtime, environment, notes. Record "uncommitted working tree" as the code version until the owner commits.
7. **Log every decision** in `docs/decision_log.md` (format: date — decision — alternatives — evidence — consequences) and every bug found in `docs/known_issues.md` (format: ID — area — evidence file:line — impact — fix).
8. **Report negative results honestly.** If a fix does not help, say so with numbers. Do not change metrics or thresholds to make results look better.
9. **Statistics:** report mean ± std over 3 seeds (42, 123, 7), location-level bootstrap 95% CIs (the method already in `scripts/evaluate_dem_v2.py`), and paired tests (Wilcoxon over locations) where comparing methods.
10. **Stop and ask the owner** wherever this file says **DECISION NEEDED**.

Environment (from registry E002): conda env `research`, Python 3.12, torch 2.5.1+cu121, PyG 2.7.0, RTX 3060 Ti 8 GB. Check APIs with Context7 when unsure.

---

## Phase 0 — One hazard rule everywhere

### Problem
The repo has four hazard definitions that disagree:

| Location | Rule now |
|---|---|
| `src/data/dem_processing.py` ~L49–50, L200–203 (risk label) | `risk = max(clip(slope/30°), clip(roughness/3.0 m))`; downstream code calls `risk > 0.7` hazardous → about 21° or 2.1 m |
| `src/data/dem_processing.py` ~L53–54, `compute_hazard_mask` ~L220–245 | slope > 15° OR roughness > 1.0 m |
| `configs/datasets/dem.yaml` L29–39 | `0.6 × clamp(slope/20) + 0.4 × norm_roughness` (weighted sum — code uses max), and `slope > 15°` OR `roughness > 0.6 × tile_max` — **not used by the code** |
| `configs/base.yaml` L59 | `slope_limit_deg: 15.0` |

Also: the `compute_risk_label` docstring (~L198) says invalid pixels are NaN, but the registry (E001) says node labels average a 0.05 NoData fill. One of them is wrong.

### Tasks
0.1 **DECISION NEEDED:** the owner picks the hazard rule, as physical limits `slope_limit_deg = X`, `roughness_limit_m = Y`. Placeholder until decided: **X = 20°, Y = 2.0 m**. The owner should cite a rover source (e.g. official NASA/JPL MSL or Mars 2020 pages) for X and Y.

0.2 Create a single source of truth: a `hazard:` block in `configs/base.yaml` with `slope_limit_deg`, `roughness_limit_m`, `roughness_window_px` (currently 7) and the pixel size in metres. All code reads from it (or from module constants that are loaded from it — one place only).

0.3 Define the label so the number in code = the number in the thesis:
   - `risk = max(slope / slope_limit_deg, roughness / roughness_limit_m)`, clipped to [0, 1] (keep the existing label-smoothing clamp only if training needs it; document it).
   - Then `risk >= 1.0` (before clamping) ⇔ hazardous. If a 0–1 probability-style label is still needed, keep `risk > 0.7` OUT of the definition; the hazard decision is "slope ≥ X or roughness ≥ Y".
   - `compute_hazard_mask` must use the same X and Y.
   - Remove or clearly mark as deprecated the unused rules in `configs/datasets/dem.yaml`.

0.4 Find every hard-coded `0.7` that means "hazardous" (at least: `scripts/train_gnn.py` ~L219 `target > 0.7`, `src/planning/astar.py` `hazard_threshold=0.7`, `scripts/evaluate_dem_v2.py` default `thr 0.7`, `src/evaluation/metrics.py` HCR functions, graph `hazard flag` node feature). List them in `known_issues.md` and route them through the new config.

0.5 Fix the NoData mismatch: check what is actually saved in the risk `.npy` files for invalid pixels (NaN or 0.05). Make the docstring match reality, and make sure node labels `y` in `scripts/precompute_graphs.py` exclude invalid pixels instead of averaging the fill value.

0.6 Write a test `tests/test_hazard_rule.py`: synthetic slope/roughness arrays → check label and mask agree at the limits (X−ε, X, X+ε; Y−ε, Y, Y+ε), and invalid pixels are excluded.

0.7 Relabel + rebuild graphs **for val only** first (`scripts/relabel.py`, `scripts/precompute_graphs.py` to a NEW directory, e.g. `data/processed/graphs_v3_val`). Ask the owner before the full rebuild (~5.5 h, registry E001).

### Done when
`grep` for slope/roughness limits in `src/` and `configs/` finds one rule; tests pass; decision logged.

---

## Phase 1 — Fix the planner

### Problem 1: A* heuristic is in the wrong units (found by code reading; not yet measured)
- `src/planning/astar.py` (`build_graph`-style function, ~L110–135): edge cost =
  `exp(3·risk_ij) · (0.6·risk_ij + 0.25·dist_ij + 0.15·slope_diff)`, where `dist_ij = pixel_distance / tile_diag`. One step costs well under 1.
- `src/planning/heuristics.py` `physics_aware_heuristic`: `h = w · pixel_distance · (1 + 0.4·risk + 0.1·slope)` with `w = 1.5` and **raw pixel distance** (up to ~580 px).
- So h is far larger than the true remaining cost → A* behaves like greedy best-first ("go straight to the goal") and largely ignores the risk map. Likely reason GNN vs baseline paths barely differ (E005: DEM-HCR 0.1166 vs 0.1174).

### Problem 2: one start/goal per tile
`scripts/evaluate_dem_v2.py` uses start (50,50) → goal (460,460) for every tile. Too little to judge a planner.

### Tasks
1.1 **Measure first** (reproduce before fixing): new script `scripts/diag_heuristic.py` — on ~50 val graphs, compute the true cost-to-go from the start (Dijkstra on the same graph) and compare with h(start). Report the ratio h/true (median, range). Log in `known_issues.md`.

1.2 Add an **admissible heuristic** in the same units as the edge cost:
   `h(n) = c_min · (pixel_distance(n, goal) / tile_diag)`, where `c_min` = the smallest possible cost per unit normalised distance. With the current formula and risk ≥ 0, slope_diff ≥ 0: `c_min = 0.25` (because `exp(3·0)·0.25 = 0.25`). Derive c_min from the actual cost function in code (don't hard-code 0.25 if weights are configurable) and add a comment proving it never overestimates.
   Note: A* also uses a `closed` set; an admissible but inconsistent heuristic can still return suboptimal paths with a closed set. Show the heuristic is consistent (it is, since it's a scaled straight-line distance with c_min ≤ cost per unit along any edge) — add a unit test.

1.3 Keep the old heuristic available: config option `planner.heuristic: {admissible, physics_weighted_legacy}`, default = `admissible`. Keep `heuristic_weight` (WA*) as a separate option, default 1.0.

1.4 Tests (`tests/test_astar.py`): tiny hand-built graphs where the optimal path is known (e.g. a short path through high risk vs a longer safe detour). Check A* with the admissible heuristic returns the same cost as Dijkstra; check the legacy heuristic can fail this (documents the bug).

1.5 **Start–goal pairs:** new script `scripts/make_pairs.py` → writes `data/splits/pairs_val.csv` (NEW file; ask before writing into `data/` — alternatively `results/pairs/pairs_val.csv`): 20 pairs per val tile, seeded (seed 0), both points on valid pixels, minimum straight-line distance (e.g. ≥ 200 px), each pair labelled `easy` (straight line crosses no true hazard) or `hard`. Same file used by every method afterwards.

1.6 Run on val: {legacy heuristic, admissible heuristic} × {GNN seeds 42/123/7, baseline = node-mean of H_learned} with the pair file. Outputs to `results/tables/phase1_val_*.csv`. Report true hazard crossing (DEM-based, `hazard_crossing_rate_dem`), path length ratio, nodes expanded, runtime. Registry entry.

### Done when
The admissible heuristic matches Dijkstra on tests; the val table shows before/after; finding logged.

---

## Phase 2 — Oracle path test (headline result)

### Goal
Measure how far planned paths are from the best possible path, and split the gap into **planner error** and **map error**.

### Design
For each start–goal pair, three paths, **all scored with the same cost function on the TRUE (DEM) risk map**:

| Path | Planned on | Planner |
|---|---|---|
| `P_oracle` | true DEM risk map | pixel-grid A* (8-connected), admissible heuristic |
| `P_planner` | true DEM risk map, aggregated to the superpixel graph | the project's superpixel A* |
| `P_pipeline` | predicted map (GNN or baseline) | the project's superpixel A* |

`total regret = C(P_pipeline) − C(P_oracle) = [C(P_planner) − C(P_oracle)] (planner error) + [C(P_pipeline) − C(P_planner)] (map error)`

### Tasks
2.1 New module `src/planning/grid_astar.py`: 8-connected A* on a 2-D cost grid (512×512), admissible heuristic, invalid pixels impassable. Use a heap; keep it fast enough (NumPy arrays, no NetworkX for the grid). Tests on tiny grids with known answers, compared against Dijkstra (`scipy.sparse.csgraph` is fine).

2.2 New module `src/evaluation/path_scoring.py`: rasterise any path (superpixel centroid sequence → straight segments between centroids → pixels) and score it on the true map with ONE cost function. Define the pixel-level cost to be consistent with the graph cost (distance × f(risk)); document the formula. Also compute: true hazard length in metres (pixels where the Phase-0 rule says hazardous × pixel size), success (= zero true-hazard pixels), length ratio vs oracle, failure (no path).

2.3 New script `scripts/eval_paths_oracle.py`: reads the Phase-1 pair file, runs the three planners, writes `results/tables/phase2_val_*.csv` (per pair, per tile, per location, summary). Location bootstrap CIs (reuse code from `evaluate_dem_v2.py`). Split all results by `easy` / `hard`.

2.4 Report: relative regret `(C(plan) − C(oracle)) / C(oracle)` median and 90th percentile; share of regret from planner vs map; hazard length; success rate; for GNN (3 seeds) and baseline.

2.5 Val only. Registry entry.

### Done when
A table like "X % of the regret comes from the map, Y % from the planner", with CIs, on val.

---

## Phase 3 — GNN fixes (time box: 2 weeks, then decide)

### Problem (registry E002–E005)
- Val AUC flat from epoch 1 (0.920–0.923); seed 123 best model = epoch 1.
- Oversmoothing: layer-2 node cosine similarity ≥ 0.9994.
- Training target: BCE on `target > 0.7` (`scripts/train_gnn.py` ~L219–221) — docs say SmoothL1. Node MAE 0.266 vs baseline 0.173.
- Bar to beat: baseline = node mean of H_learned (test AUC 0.844, GNN 0.835).
- Motivation: the GNN takes the CNN map as input, so "GNN replaces the slow CNN" is false. **DECISION NEEDED:** owner chooses motivation A (GNN refines the CNN map) or B (small/low-res CNN + GNN matches the full CNN; superpixel planning is cheaper).

### Tasks — one change per run, each on val with 3 seeds, each logged
Read `src/models/gnn_model.py`, `src/models/gatv2_physics.py`, `src/graph/node_features.py`, `src/graph/edges.py`, `scripts/train_gnn.py` first.

3.1 **MLP baseline** (no message passing): same 11-D node features, same head, same loss. Config flag `model.type: mlp`. If it ties the GNN, edges add nothing.

3.2 **Residual output:** `logit_out = logit(clamp(mean_H_learned_node)) + g(x, graph)`, where g is the GNN; initialise g's last layer to zero so the model starts exactly at the baseline. Flag `model.residual_output: true`.

3.3 **Anti-oversmoothing:** 2 message-passing layers; initial-residual / skip connection from the input embedding (GCNII/APPNP-style); z-score node features using train-split statistics only; LayerNorm. Log layer-wise mean cosine similarity each epoch; target well below 0.99.

3.4 **Edge features with new information** (only things available at inference; NEVER the HiRISE label DEM): |Δ mean H_learned|, |Δ image intensity mean/std| (texture), shared boundary length, centroid distance. Use an edge-aware layer (GATv2 with `edge_dim`, or GINE). Check what `src/graph/edges.py` and `scripts/precompute_graphs.py` already store before adding; if graphs must be rebuilt, rebuild val (+train) only into a new directory and ask first.

3.5 **Better target:** soft target = fraction of valid pixels in the node that are hazardous under the Phase-0 rule; loss = BCE with soft targets, weighted by node pixel count. Keep the old loss behind a flag. Fix the docs/code mismatch (SmoothL1 vs BCE) in `docs/known_issues.md`.

3.6 (Only for motivation B) Timing script: CNN, SLIC, graph build, GNN, planner timed separately on the same val tiles, GPU and CPU, warm-up excluded. Plus a half-resolution CNN + GNN variant.

3.7 Ablation table on val (3 seeds, location CIs): baseline mean-H | MLP | GNN | GNN+residual | +anti-oversmoothing | +edge features | +soft target. Node AUROC, PR-AUC, MAE, Brier, and Phase-2 path metrics.

### Decision rule (owner decides)
GNN is kept as a contribution only if it beats the baseline on val by more than the seed spread, location CIs exclude zero, and Phase-2 path metrics improve. Otherwise report a negative result with the ablations.

---

## Phase 4 — Uncertainty that changes paths

### Problem (E005)
- MC dropout runs on the GNN (oversmoothed → samples nearly identical).
- `src/planning/astar.py` ~L133 and `configs/gnn.yaml` L114: penalty only if `uncertainty > 0.3`; max observed variance 0.018–0.024 → penalty never fires; paths with/without uncertainty identical on 100% of tiles.

### Tasks
4.1 Replace the hard cut-off with a continuous penalty: `cost *= (1 + k · u_norm)`, where `u_norm` = uncertainty scaled to [0, 1] using val-split statistics (e.g. divide by the val 99th percentile, clip). Config `planner.uncertainty_k` (default 0 = off). Keep the legacy threshold behind a flag.

4.2 Uncertainty source, in this order:
   a. **Seed ensemble** of the 3 existing GNN checkpoints (`gnn_noleak_s{42,123,7}.pt`): mean = risk, std = uncertainty. Costs no training.
   b. If Phase 3 shows the GNN adds nothing, use an ensemble of CNNs instead (**DECISION NEEDED**: training 3 CNN seeds costs GPU time).
   c. Keep MC dropout as a comparison. Check BatchNorm is in eval mode during MC passes (CLAUDE.md checklist).

4.3 Temperature scaling fit on **val** only (`src/uncertainty/calibration.py` — read it first).

4.4 Evaluation on val (new script `scripts/eval_uncertainty.py`): reliability diagram + ECE (equal-count bins), Brier; sparsification curve + AUSE (remove most-uncertain nodes first vs oracle order by true error); AUROC of uncertainty for detecting wrong predictions; per-location mean uncertainty vs per-location AUROC.

4.5 Planner use: run the Phase-2 evaluation with k ∈ {0, 0.5, 1, 2}; plot true hazard length vs path length per k. Report honestly if it does not help.

---

## Phase 5 — CNN audit and baselines (val only)

5.1 **Label audit tool** `scripts/audit_labels.py`: 50 random val tiles (seeded) → PNG panels: image, risk label overlay, hazard mask overlay, DEM hillshade. Save to `results/diagnostics/label_audit/`. The owner marks each tile right / wrong / unclear in a CSV template the script also writes.

5.2 **Per-location analysis:** val AUROC and PR-AUC per location vs hazard share, and vs sun incidence/azimuth if available in tile metadata (check `src/data/hirise_loader.py`). Scatter plots to `results/figures/`.

5.3 **Alignment check:** for a few val tiles, cross-correlate image vs DEM hillshade to estimate pixel offset. Report offsets.

5.4 **Baselines** (`scripts/baselines_cnn.py`), pixel-level on val with the Phase-0 rule:
   - prevalence (predict the location's hazard share) — PR-AUC floor
   - hand-crafted texture/gradient features + logistic regression (scikit-learn), fit on train
   - coarse-DEM slope if a coarse DEM (CTX/MOLA) is available in `data/` — otherwise skip and note it
   - current CNN (`checkpoints/cnn_epoch_0007.pt`, selected on val per E001; do NOT use `cnn_best.pt`, which was selected on test)
   Metrics: AUROC, PR-AUC (with prevalence shown), recall at fixed FPR, Brier, ECE; per location + pooled, location bootstrap CIs.

5.5 Thesis text fix (owner does the writing; Claude Code can draft): AUROC 0.80 is a **validation** number; report test separately.

---

## Phase 6 — Thresholds, scope, final test run

6.1 **Sensitivity table** on val: main results (node AUROC/PR-AUC, Phase-2 regret and hazard length, GNN vs baseline) with the slope limit at 15°, 20°, 25°, 30° (roughness limit scaled correspondingly or fixed — **DECISION NEEDED**). Requires relabelling val per setting into separate directories.

6.2 **Decision threshold on predictions** (replaces 0.7): chosen on val by a written rule — the lowest threshold reaching a target recall (default 0.90, **DECISION NEEDED**) on calibrated outputs, computed over locations.

6.3 **Methods table** (markdown, `docs/thresholds_table.md`): every threshold, value, unit, source (rover spec / val rule / design choice), sensitivity range tested. Include SLIC tiers 0.25 / 0.60.

6.4 **Scope framing** (for thesis text): "A pipeline that turns orbital imagery into safe rover paths. Shown on Mars HiRISE. Hazards are defined in physical units, so the same pipeline can be set up for another body's imagery." Do NOT claim it works for any planet. Moon (LROC NAC + DTMs) is future work. Optional: hold out all Polar val/train locations as an "unseen terrain" probe — only if time allows.

6.5 **Final test run — only when the owner says so, after the owner commits.** One script, all methods, all metrics, fixed settings, outputs to `results/tables/final_test_*.csv`, registry entry. No changes after this run. The thesis must state that test was viewed during development (E005 and earlier).

---

## Reference: key facts from the current repo (verified 2026-10-11)

- Leak-free graphs: `data/processed/graphs_noleak_e7` — train 19,075 / val 3,820 / test 9,741.
- GNN checkpoints: `checkpoints/gnn_noleak_s{42,123,7}.pt` (+ epoch snapshots).
- CNN checkpoint for all work: `checkpoints/cnn_epoch_0007.pt`.
- DEM-based HCR: `src/evaluation/metrics.py` `hazard_crossing_rate_dem` (~L319), tests in `tests/test_eval_metrics.py`.
- Evaluation script: `scripts/evaluate_dem_v2.py` (E005 results in `results/tables/eval_dem_v2_*.csv`).
- Validity key is `"valid"` (`src/evaluation/evaluate_dem.py` ~L177).
- `docs/decision_log.md` and `docs/known_issues.md` contain headers only — fill them as you go.

## Reference: literature (verify before citing — CLAUDE.md rule)
Checked earlier: Ovadia et al. 2019 (arXiv:1906.02530); Angelopoulos et al., Conformal Risk Control (arXiv:2208.02814); Elkan 2001, cost-sensitive learning.
From memory, verify: Lakshminarayanan et al. 2017 (deep ensembles); Guo et al. 2017 (temperature scaling); Ilg et al. 2018 (sparsification/AUSE); Chen et al. 2020 (GCNII); Gasteiger et al. 2019 (APPNP); Brody et al. 2022 (GATv2); Li, Han, Wu 2018 (oversmoothing); Ono et al. 2016 (Mars 2020 traversability).
