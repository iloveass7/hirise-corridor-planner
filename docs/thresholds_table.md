# Thresholds and fixed constants (fix plan 6.3)

Status 2026-10-11. "Source" says where a value comes from: **rover spec** (to be cited
by the owner), **val rule** (chosen on val by a written rule), **design** (a choice,
not derived from data), **blueprint** (inherited from the design document, never
tuned), **legacy** (deprecated, kept only to reproduce E001–E005). "Tested" lists
the sensitivity range actually run; "—" means not tested yet.

## Hazard definition (configs/base.yaml `hazard:`, src/data/hazard_rule.py)

| Name | Value | Unit | Source | Tested |
|---|---|---|---|---|
| slope_limit_deg (X) | 20 | deg | rover spec: Ono et al. (JPL), Mars 2020 traversability — ~20° climb limit in cohesive terrain, > 20° untraversable (D007) | node level: 15 / 20 / 25 / 30 (results/tables/phase6_val_sensitivity_nodes.csv) |
| roughness_limit_m (Y) | 2.0 | m (std of elevation, not detrended, K021) | design choice — DTM-scale ruggedness cap, no rover spec exists for this measure (D007) | node level: fixed 2.0 and scaled X/10 (same file) |
| roughness_window_px | 7 | px (= 7 m or 14 m, K003) | blueprint | — |
| hazardous pixel | slope ≥ X OR roughness ≥ Y | — | design (D002) | — |
| risk label | clip(max(slope/X, roughness/Y), 0, 1); 1.0 ⇔ hazardous | — | design (D002, D003) | — |
| node_hazard_fraction | 0.5 | fraction of valid pixels | design (D004) | — |
| legacy risk scales | 30, 3.0 | deg, m | legacy | — |
| legacy label clamp | [0.05, 0.95] | — | legacy | — |
| legacy truth threshold | risk > 0.7 (≈ 21° / 2.1 m) | — | legacy | — |
| legacy evaluation mask | slope > 15° OR roughness > 1.0 m | deg, m | legacy | — |
| legacy NoData fill in risk tiles | 0.05 | — | legacy (K002) | — |

## Data and tiling (src/data/tiling.py)

| Name | Value | Unit | Source | Tested |
|---|---|---|---|---|
| tile size / stride | 512 / 256 | px | blueprint | — |
| NoData reject | > 10 % of tile | fraction | blueprint | — |
| saturation reject | > 30 % of pixels ≥ 0.95 (normalised) | fraction | blueprint | — |

## Graph construction (configs/gnn.yaml `graph:`)

| Name | Value | Unit | Source | Tested |
|---|---|---|---|---|
| SLIC tier flat_threshold | 0.25 | H_learned | blueprint | — |
| SLIC tier hazard_threshold | 0.60 | H_learned | blueprint | — |
| K (KNN) | 5 | neighbours | blueprint | — |
| compactness / gamma / n_min / n_max / block | 10 / 1.5 / 1 / 4 / 32 px | — | blueprint | — |
| node feature 9 "hazardous flag" | H_learned > 0.7 | probability | blueprint (hazard.graph_hazard_flag_threshold; frozen GNN input contract) | — |

## Planner (configs/gnn.yaml `planning:` / `uncertainty:`)

| Name | Value | Unit | Source | Tested |
|---|---|---|---|---|
| edge cost weights risk / distance / slope-texture | 0.6 / 0.25 / 0.15 | — | blueprint | — |
| risk exponent scale | 3.0 | — | blueprint | — |
| heuristic | admissible (c_min · distance / tile diagonal) | — | design (K007) | admissible vs physics_weighted_legacy (E007, E008) |
| WA* heuristic weight | 1.0 (legacy 1.5) | — | design | 1.0, 1.5 |
| uncertainty penalty (legacy) | ×(1 + 2.0 u) if u > 0.3 (variance) | — | legacy (never fired, E005) | — |
| uncertainty penalty (continuous) | ×(1 + k · mean u_norm), u_norm = clip(std / 0.0992, 0, 1) | — | val rule (scale = val 99th pct of seed-ensemble std, phase4_val_uncertainty_meta.json) | k ∈ {0, 0.5, 1, 2} (Phase 4.5) |

## Evaluation

| Name | Value | Unit | Source | Tested |
|---|---|---|---|---|
| decision threshold on predictions (replaces 0.7) | highest t with recall ≥ 0.90 on temperature-calibrated val outputs; ensemble t = 0.139 (raw 0.102), baseline t = 0.467 (raw 0.487), pooled over val nodes | probability | val rule — target recall 0.90 (D008) | pooled vs per-location-min rule (results/tables/phase6_val_threshold.csv) |
| temperature | ensemble 1.193, baseline 0.378, MC 1.291 | — | val rule (NLL on all val) | LOO-location cross-fit reported |
| start–goal pairs | 20 per tile, ≥ 200 px apart, endpoints valid + non-hazard, seed 0 | px | design | — |
| easy / hard pair | straight segment crosses 0 / ≥ 1 true-hazard pixel | — | design | — |
| pixel cost for path scoring | exp(3r)(0.25 + 0.6r) / tile diagonal per px; invalid = r 1 | — | design (path_scoring.py) | — |
| ECE bins | 15, equal count | — | design | — |
| recall at FPR | 5 %, 10 % | — | design | — |
| location bootstrap | 2000 resamples, seed 0 | — | design (E005 method) | — |
