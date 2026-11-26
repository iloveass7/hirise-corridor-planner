# GNN Corridor Judge (Design B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether a learned per-query judge, which picks one of several non-learned 1-ring corridor candidates per start–goal pair, raises hazard-free success on the TRUE val terrain above the current 1-ring corridor (`base|1|k1`) and above a non-learned "lowest CNN-map cost" pick. Results go in as E032.

**Architecture:**
- Candidates are the single-CNN cost variants of `src/planning/risk_costs.py`. Each is planned as a 1-ring corridor plus pixel MCP, exactly as in E027.
- A new script plans them on train (OOF fold-CNN maps only) and on val. It stores label-free features apart from the true-map outcomes.
- A pooled-feature MLP and a GATv2 GNN on the touching-superpixel graph score the K candidates of a pair with a listwise softmax. Selection and fallback are then table lookups on the stored per-candidate outcomes.

**Tech Stack:** Python 3.12 via `conda run -n research`, NumPy, SciPy, scikit-image MCP, PyTorch 2.5.1, PyG 2.7 (`GATv2Conv`, `Batch`), and the existing E026/E027 modules. No new dependency.

**Spec:** `docs/idea_candidate_corridor_ranking.md` (§3 design, §7 baselines/ablations/metrics, §8 leakage traps, §9 effort), Step-0 result D031–D033 / E029, `docs/superpowers/plans/2026-10-29-final-month-plan.md` Task 8.

## Global Constraints

- **No git commits, no destructive git** (owner rule). There are no commit steps in this plan.
- Run Python as `conda run -n research python <file>`. Multi-line `-c` fails under conda run, so scratch code goes in files under the scratchpad. Tests: `conda run -n research python -m unittest tests.<module> -v`.
- Never overwrite an existing checkpoint, graph, table or log. Use new prefixes only. Every script refuses to overwrite, and a partial run (`--max_tiles`) requires `smoke` in its prefix.
- **Test split is never touched.** Every new function and script that takes a split or set raises/exits on `test` (anything other than `train`/`val`).
- **Pass rule, logged as decision D_J BEFORE any training** (D_J = the next free D-number; see Task 1). The judge passes iff both hold:
  - its val hazard-free success ≥ `base|1|k1` + **0.02**, with location-bootstrap 95 % CI lower bound of the difference **> 0**;
  - its success is **>** that of the non-learned lowest-CNN-map-cost pick, with CI lower bound of the difference **> 0**.

  Bootstrap: 2,000 resamples, `numpy.random.default_rng(0)`, `scripts.evaluate_dem_v2.boot_weights` / `ci`. GNN vs MLP is reported, not deciding. Numbers go in as **E032**; the verdict is the next free D-number after D_J.
- **Candidates (leakage decision, proposal §8): the 11 single-CNN k1 variants** `base|1`, `scale|{1.5,2,3,4,6}`, `ucb_mc|{0.5,1,2,4,8}`, on BOTH splits.
  - The `mean` and `ucb` families (5-CNN ensemble) are dropped on train and on val. On a train location only one of the 5 ensemble members (its OOF fold CNN, D020) is location-blind, so no leak-free ensemble exists without training new CNNs.
  - Every kept variant is computed from ONE location-blind CNN plus its 10-pass MC dropout. On train that is `ckpt_for_location(alias, "train")` = the fold CNN. On val it is `cnn_v3clean_s42_best`.
  - Dropping these families also removes the D028 val-epoch caveat of the ensemble members from the judge.
  - E029's 21-variant ceiling is quoted as context only. The 11-variant ceiling is recomputed from E027 tables and reported.
- Candidates on train are planned on OOF maps only. No candidate is ever planned on the true map.
- Labels = `success` of each candidate's path scored by `score_path` on the TRUE map (path found AND hazard-free; not found = failure).
- **Forbidden as features:** `hazard`, `risk`, `valid` (the DEM NoData mask: `score_path` does not count invalid pixels as hazards, so corridors through NoData look safer), `cost_true`, graph `y`/`y_haz_frac`/`tier`, and the pairs-file columns `straight_hazard_px` and `difficulty` (both derived from the true hazard map).
- **Scorer target: (b) listwise softmax over the K candidates of a pair**, fixed now. The target is uniform over that pair's hazard-free found candidates, and pairs where none or all succeed are excluded from the loss.
  - Why (b): the judge's only decision is the within-pair argmax. Per-candidate BCE would spend capacity on pair difficulty, which all K candidates share and which carries most of the variance in success.
- Hyperparameters:
  - Network sizes, optimiser, batch size and max epochs are fixed in this plan, with no search.
  - The epoch count is chosen on train by 4-fold location-grouped CV. The folds are those of `results/tables/oof_cnn_folds.csv`. Full LOLO would take 26 GNN trainings per configuration and does not fit the time box.
  - The K=3 subset is chosen on train only (pooled 26 locations), with LOLO stability reported.
  - Nothing is chosen on val. Val is scored once, after the last training epoch.
- Feature standardisation (mean/std) is fitted on train candidates and nodes only and stored in the checkpoint.
- Seeds 42/123/7 for every learned scorer. Report mean ± std over seeds, location-bootstrap CIs, per-location deltas, Wilcoxon over 7 locations (floor 0.0156, K019).
- Val pairs: the first 10 per tile of `results/pairs/pairs_val.csv` (38,200 pairs, 3,820 tiles, 7 locations; same as E027). Train pairs: `results/pairs/pairs_train_oof_p0.csv` (81,725 pairs, 5 per tile, 16,345 tiles, 26 locations). Graphs: `data/processed/graphs_v3cnn/val`, `data/processed/graphs_v3cnn_oof/train`.
- Compute: one machine (RTX 3060 Ti 8 GB).
  - K030: no heavy job runs beside another (candidate generation and GPU training never overlap).
  - K031: long runs go through a detached window (`scripts/start_*_window.ps1` pattern).
  - Planning uses 5 CPU shards as in E026/E027.
- **Time box: 5 working days, hard stop at the end of day 5.**
  - If the primary judge is not ahead of `base|1|k1` on val by then, the negative result is reported as E032.
  - GNN gate: if the 3 primary GNN seeds are not trained by the end of day 4, the MLP becomes the primary judge. E032 records the switch.
- After code changes, run `graphify update .` if the command exists. If it does not, note that and move on.

## Review Focus

1. **Truth reaches a feature.** A feature computed from a forbidden array or column would make val success look learnable when it is not. Test `test_features_invariant_to_truth` in Task 3.
2. **Train candidates or uncertainty come from a location-aware CNN.** `cnn_v3clean_s42_best` and the ensemble saw every train location. Test `test_train_maps_use_fold_ckpt_only` in Task 2.
3. **Train and val features differ in kind or order** (variant order, feature names, uncertainty columns). This makes the val scores meaningless without any error. Test `test_split_schema_mismatch_raises` in Task 5.
4. **A not-found candidate is chosen, or the fallback differs between arms.** A candidate without a path must never win. All-not-found falls back to `base|1|px` in every arm, and a not-found pick counts as failure. Tests `test_not_found_masked` (Task 5) and `test_choose_with_fallback` (Task 7).
5. **Val leaks into model or subset selection.** This covers early stopping on val, a val location in the training set, or a K=3 subset picked on val. Tests `test_train_set_has_no_val_location` (Task 5) and `test_choose_epochs_uses_train_folds_only` (Task 6).

---

### Task 1: Log the pass rule (D_J) before anything runs

**Files:** Modify `docs/decision_log.md` (append one line, the file's single-line entry style).

- [ ] **Step 1: Find D_J.** Run `grep -o "^D0[0-9]*" docs/decision_log.md | tail -1`. D_J = that number + 1, skipping every number an existing entry reserves ("verdict as Dxxx"; D034 reserves **D035** today). The final-month plan's idea-B rule/readout may take numbers first; if so, take the next free one. Record D_J in the plan-execution notes. Expected today: D_J = D036 if the idea-B rule is not yet logged.
- [ ] **Step 2:** Append `D_J — <date> — GNN corridor judge (Design B, Step 1): design and pass rule (BEFORE any candidate generation or training)`, containing, verbatim from Global Constraints:
  - the 11 candidates and the leakage reason for dropping mean/ucb;
  - labels, forbidden features and target (b);
  - the pass rule and its numbers (+0.02, CI lower > 0 for both differences, 2,000 resamples, seed 0);
  - primary judge = GNN, with the per-pair success averaged over the 3 seeds;
  - the day-4 GNN gate (MLP becomes primary) and the day-5 hard stop;
  - reported-not-deciding items: MLP, both ablations, K=3, fixed train-best variant, the 11- and 21-variant ceilings, `base|1|px`, oracle, without Canyon Walls_059382 (K016), Polar_057851 separately;
  - "numbers as E032, verdict as the next free D-number".
- [ ] **Step 3:** Run `grep -c "GNN corridor judge (Design B, Step 1)" docs/decision_log.md`. Expected: `1`.

### Task 2: Candidate variants and leak-safe maps

**Files:**
- Create: `src/planning/judge_candidates.py`
- Test: `tests/test_judge_candidates.py`

**Interfaces:**
- Consumes: `src.planning.risk_costs.FAMILIES, risk_map, cautious_cost, scale_mult`; `src.evaluation.cnn_maps.CnnMapper, ckpt_for_location, FULL_CKPT, FOLD_CKPT`; `src.planning.corridor.build_coarse_graph, coarse_path, polyline, regions_on_points, mcp_search, CoarseGraph`; `src.evaluation.path_scoring.path_cost, rasterize_polyline`.
- Produces:
  - `JUDGE_VARIANTS: tuple[tuple[str, float], ...]`: the 11 pairs in this order: base 1; scale 1.5, 2, 3, 4, 6; ucb_mc 0.5, 1, 2, 4, 8
  - `variant_key(family: str, knob: float) -> str` → `f"{family}|{knob:g}|k1"` (E027 `col` naming without the metric)
  - `MC_PASSES = 10`, `MC_SEED = 0`
  - `judge_maps(image: np.ndarray, alias: str, split: str, mapper) -> dict[str, np.ndarray]`, with keys `p_full, p_mc, s_mc`, all from `ckpt_for_location(alias, split)`. Raises `ValueError` unless split ∈ {"train","val"}.
  - `variant_plans(pm: np.ndarray, maps: dict, params: dict) -> dict[str, tuple[np.ndarray, CoarseGraph]]`, keyed by `variant_key`
  - `corridor_nodes(nbr: list[set[int]], seed: set[int], k: int = 1) -> np.ndarray` (sorted int64 node ids; same BFS as `corridor_mask`)
  - `@dataclass Cand: key: str; path: list[tuple[int,int]] | None; nodes: np.ndarray; area_px: int; own_cost: float`
  - `plan_candidate(pm, cost, cg, s, g, key) -> Cand` (coarse_path → polyline → regions_on_points → corridor_nodes → mask = `isin(pm, nodes)` → `mcp_search(cost, s, g, mask)`; no coarse path gives `path=None, nodes=empty`)
  - `cnn_cost(path, base_cost: np.ndarray) -> float` (`path_cost` on the base-variant cost grid; `nan` if path is None). This is the rival's yardstick: one common map for all variants, because each variant's own cost is on a different scale.

- [ ] **Step 1: Write the failing tests** in `tests/test_judge_candidates.py`:
  - `test_variants_are_the_11_single_cnn_variants`: `len(JUDGE_VARIANTS) == 11`; `{f for f, _ in JUDGE_VARIANTS} == {"base","scale","ucb_mc"}`; every pair is in `FAMILIES`; `JUDGE_VARIANTS[0] == ("base", 1.0)`.
  - `test_judge_maps_refuses_test_split`: `judge_maps(img, "Craters_003125", "test", stub)` raises `ValueError`.
  - `test_train_maps_use_fold_ckpt_only`: a stub mapper records the ckpt of every `prob`/`prob_mc` call and fails on `prob_stack`. For `("Craters_003125","train")`, every recorded ckpt `== FOLD_CKPT.format(k=0)` and `FULL_CKPT` is never requested (Review Focus 2).
  - `test_val_maps_use_pipeline_ckpt`: for `("Craters_003125","val")` (any alias), every recorded ckpt `== FULL_CKPT`. `prob_mc` is called with `n=10, seed=0`.
  - `test_corridor_nodes_matches_mask`: `pm = grid_partition((64,64), 16)`, `nbr` from `build_coarse_graph(pm, ones)`, seed `{5}`. Then `np.array_equal(np.isin(pm, corridor_nodes(nbr,{5},1)), corridor_mask(pm, nbr, {5}, 1))`.
  - `test_base_cost_equals_e026_cost_pred`: for random `p` in [0,1] 32×32, `variant_plans(...)["base|1|k1"][0]` equals `pixel_cost_grid(p, np.isfinite(p), params)` exactly.
  - `test_not_found_candidate`: a 32×32 cost with a full-height column of `np.inf` between start and goal gives `cand.path is None`, and `cnn_cost(None, c)` is nan.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_judge_candidates -v`. Expected: ImportError.
- [ ] **Step 3:** Implement the Interfaces above in `src/planning/judge_candidates.py`. Do not edit `risk_costs.py`, `corridor.py` or `cnn_maps.py`.
- [ ] **Step 4:** Run the tests. Expected: 7/7 OK.

### Task 3: Label-free features

**Files:**
- Create: `src/planning/judge_features.py`
- Test: `tests/test_judge_features.py`

**Interfaces:**
- Consumes: Task 2 `Cand`, `JUDGE_VARIANTS`; `rasterize_polyline`.
- Produces:
  - `FORBIDDEN = {"hazard","risk","valid","cost_true","y","y_haz_frac","tier","straight_hazard_px","difficulty"}`
  - `NODE_FEATURES`: 16 names = `x0..x10` (stored graph `x`, image + CNN derived), `p_max`, `p_p90`, `s_mc_mean`, `s_mc_max`, `area_frac`
  - `CAND_FEATURES`: 13 names, then one-hot `var:<key>` × 11. The 13 are `found`, `len_ratio` (length_px / dist_px), `cnn_cost_norm` (cnn_cost / dist_px), `cnn_cost_rel` (cnn_cost / min found cnn_cost in the pair − 1), `p_mean_path`, `p_max_path`, `p_p90_path`, `cnn_haz_frac` (path length on p_full ≥ 0.5 / length_px), `s_mc_mean_path`, `s_mc_max_path`, `corr_area_frac`, `corr_node_frac`, `iou_base` (node-set Jaccard with the base candidate).
  - `UNC_NODE = ("s_mc_mean","s_mc_max")`, `UNC_CAND = ("s_mc_mean_path","s_mc_max_path")`
  - `pred_view(T: dict) -> dict` (the copy the feature code may see: drops every FORBIDDEN key)
  - `node_features(x_stored: np.ndarray, pm: np.ndarray, maps: dict) -> np.ndarray` (n, 16) float32
  - `candidate_features(cands: list[Cand], base_cost: np.ndarray, maps: dict, n_nodes: int, dist_px: float) -> np.ndarray` (11, 24) float32. A not-found row is all zeros except its one-hot.
  - `pair_node_inputs(centroids: np.ndarray, start_node: int, goal_node: int, s, g) -> np.ndarray` (n, 4): is_start, is_goal, d_start/512, d_goal/512 (Euclidean centroid distance in px)
- [ ] **Step 1: Write the failing tests:**
  - `test_feature_name_counts`: `len(NODE_FEATURES) == 16`, `len(CAND_FEATURES) == 24`, and the UNC names are members.
  - `test_node_features_values`: two regions with p_full 0.2 / 0.8 and s_mc 0.01 / 0.03 give `p_max == [0.2, 0.8]`, `s_mc_max == [0.01, 0.03]`, and `area_frac.sum() == 1.0`.
  - `test_candidate_features_path_stats`: a straight 10-px path over pixels with p = 0.6 gives `cnn_haz_frac == 1.0` and `p_mean_path ≈ 0.6` (1e-6). A not-found candidate gives `found == 0` and zeros in all 13 numeric columns.
  - `test_signatures_take_no_truth`: no parameter name of `node_features`, `candidate_features` or `pair_node_inputs` is in `FORBIDDEN`.
  - `test_pred_view_drops_truth`: given a dict with every `load_tile` key plus `y`, `set(pred_view(T)) & FORBIDDEN == set()`, and `"pm"` stays.
  - `test_features_invariant_to_truth` (Review Focus 1): build a synthetic tile and compute all three feature arrays from `pred_view(T)`. Repeat after setting `T["hazard"] = 1 - T["hazard"]`, `T["valid"][:] = False` and `T["risk"][:] = 1`. All outputs are `np.array_equal`.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_judge_features -v`. Expected: ImportError.
- [ ] **Step 3:** Implement with per-region `np.bincount` and per-region sorting for p90/max. Path statistics come from the rasterised path pixels.
- [ ] **Step 4:** Run the tests. Expected: 6/6 OK.

### Task 4: Candidate generation on train and val

**Files:**
- Create: `scripts/judge_candidates.py`, `scripts/run_judge_candidates.sh`, `scripts/start_judge_candidates_window.ps1` (copy of the `start_riskaverse_p1_window.ps1` pattern)
- Test: `tests/test_judge_candidates_script.py`

**Interfaces:**
- Consumes: `scripts.corridor_p0.SETS, read_set, write_csv`; `load_planning_config`; Task 2 and Task 3 APIs; `torch.load` of the graph (check `graph_stats["use_target_for_slic"] is False`, D017); the node-mean check of `load_tile` (`NODE_MEAN_TOL = 1e-3` against stored `x[:, 5]`).
- Produces (prefix `results/tables/judge_cands`, set ∈ {train, val}):
  - `<prefix>_<set>_shard{i}of5_outcomes.csv`. One row per pair: `pair_id, stem, alias, dist_px`, then for each of the 11 keys `<key>|{found,success,cost_true,hazard_len_m,length_px,cnn_cost}`. This is the only file holding true-map numbers.
  - `results/judge/cands_<set>_shard{i}of5.npz`, label-free. Arrays:
    - `pair_id` (P,), `tile_idx` (P,)
    - `node_off` (T+1,), `node_x` (ΣN, 16), `edge_off` (T+1,), `edge_pairs` (ΣE, 2) (touching pairs of `build_coarse_graph`'s `nbr`), `centroids` (ΣN, 2)
    - `start_goal` (P, 4) int (s_r, s_c, g_r, g_c) and `start_node`, `goal_node` (P,) (`pm[s]`, `pm[g]`)
    - `cand_off` (P·11+1,), `cand_nodes` (CSR corridor node ids), `cand_x` (P, 11, 24)
    - `variant_keys` (11,), `node_names`, `cand_names`
  - `<prefix>_<set>_shard{i}of5_per_tile.csv` (`stem, alias, n_nodes, node_mean_diff, seconds`)
  - CLI: `--mode {plan,check,timing} --set {train,val} --num_shards 5 --shard_index i --pairs_per_tile N --max_tiles M --out_prefix P`. `--set` has argparse `choices=["train","val"]`. Default `--pairs_per_tile`: 10 on val, 5 on train.

- [ ] **Step 1: Write the failing tests:**
  - `test_set_test_rejected`: running the script via `subprocess` with `--set test` gives a non-zero return code.
  - `test_refuses_overwrite_without_smoke`: with an existing outputs file and a prefix without `smoke`, `run_plan` raises `SystemExit`.
  - `test_max_tiles_needs_smoke`: `--max_tiles 2` without `smoke` in the prefix gives `SystemExit`.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_judge_candidates_script -v`. Expected: failures.
- [ ] **Step 3: Implement mode `plan`.** Per tile:
  - load the graph, image and truth arrays; `maps = judge_maps(...)`; node-mean check; `variant_plans`;
  - per pair, `plan_candidate` × 11, then `score_path(path, cost_true, hazard, valid, px_m)` for the outcomes CSV;
  - features ONLY from `pred_view(T)`, maps, `x_stored` and the Cands.

  Mode `check`, all must hold or exit non-zero:
  - (val) for `base|1` and the 5 `scale` keys, `|k1|found` and `|k1|success` equal E027 `riskaverse_p1_val_shard*_per_pair.csv` on every pair;
  - (val) `ucb_mc` keys agree on ≥ 0.999 of pairs (MC on GPU may not be bit-exact); print the mismatch count;
  - (train) `base|1|k1|success` equals E026 `corridor_p0_train_shard*_per_pair.csv` `sp_k1|success` on every pair (same cost and engine);
  - both: no NaN in `cand_x`, `node_x`; `variant_keys` and names identical across shards.
- [ ] **Step 4: Smoke** (7 val tiles, one per location, and 7 train tiles, into the scratchpad prefix `.../judge_cands_smoke`). Then run `--mode check` on it; expected: all checks pass. Record seconds per tile per set from `_per_tile.csv`.
- [ ] **Step 5: Cost estimate and subsample rule** (write it into the plan-execution notes before launching).
  - Basis, E027: 38,200 pairs × 21 variants × 2 planners = 1.604 M searches in 3 h 44 min on 5 shards = 8.4 ms wall per search unit, per-tile overhead included (5 CNN + 10 MC passes, 21 cost grids, 21 coarse graphs, oracle).
  - Train: 81,725 × 11 × 1 = 0.899 M units, about **2.1 h**. Val: 38,200 × 11 = 0.420 M units, about **1.0 h**.
  - This is conservative: k1 searches cost 10.2 ms vs 38.3 ms for px (E026 P0c), and there is no oracle search here. Train has 2× the tile overhead per pair (5 vs 10 pairs per tile).
  - Rule: project from the smoke seconds per tile. **If the projected train wall time exceeds 6 h**, set `--pairs_per_tile 3` on train (pairs `k < 3` of every tile, 49,035 pairs). This keeps every tile and every location in its original proportion. Otherwise run all 81,725.
- [ ] **Step 6: Full run.** `run_judge_candidates.sh` runs val (5 shards in parallel) and then train (5 shards in parallel), skipping finished shards. Launch with `powershell -File scripts/start_judge_candidates_window.ps1`, nothing else running (K030/K031). Then run `--mode check --set val` and `--mode check --set train`; expected: all pass. Record the wall time.

### Task 5: Dataset, scorers and listwise loss

**Files:**
- Create: `src/data/judge_dataset.py`, `src/models/corridor_judge.py`
- Test: `tests/test_corridor_judge.py`

**Interfaces:**
- Consumes: Task 4 npz + outcomes CSVs; `results/tables/oof_cnn_folds.csv`; `data/processed/tile_manifest_physical_v3_val.csv` (val aliases).
- Produces:
  - `class JudgeData(set_name: str, variants: list[str] | None = None, drop_unc: bool = False)`: loads all 5 shards. Attributes: `aliases (P,)`, `success (P,K) float32`, `found (P,K) bool`, `cand_x (P,K,Fc)`, `variant_keys`, `cand_names`, `node_names`. Methods: `pair_graph(i) -> torch_geometric.data.Data` and `pooled(i) -> np.ndarray (K, 2·16)` (mean and max of node_x over each candidate's nodes). `set_name` must be train or val. `variants` selects a subset of columns (K=3 ablation). `drop_unc` removes `UNC_NODE`/`UNC_CAND` columns.
  - `check_schema(a: JudgeData, b: JudgeData) -> None`: raises `ValueError` if `variant_keys`, `cand_names` or `node_names` differ.
  - `class Standardiser`: `fit(train: JudgeData) -> self`, `apply(d: JudgeData) -> None`, `state_dict() / load_state_dict()`. Statistics come only from the data passed to `fit`.
  - `pair_graph(i)` returns a `Data` with these fields:
    - `x` = [node_x 16 (or 14), pair_node_inputs 4, K mask bits]
    - `edge_index` = touching edges restricted to the union of the pair's K corridors, both directions
    - `cand_ptr`, `cand_nodes` (local ids per candidate)
    - `cand_x (K, Fc)`, `success (K,)`, `found (K,)`
  - `listwise_loss(logits: Tensor (B,K), success: Tensor (B,K), found: Tensor (B,K)) -> Tensor`: not-found logits are masked to −inf; target = success·found normalised per row; rows with 0 or all-found successes are excluded; returns the mean over informative rows (0.0 if none, no NaN).
  - `informative(success, found) -> Tensor (B,) bool`
  - `class PooledMLPJudge(nn.Module)(fc: int, fn: int, hidden: int = 128, dropout: float = 0.1)`: `forward(cand_x (B,K,Fc), pooled (B,K,2fn)) -> logits (B,K)`, a shared 2-hidden-layer MLP per candidate.
  - `class GnnJudge(nn.Module)(fn_in: int, fc: int, hidden: int = 64, heads: int = 4, layers: int = 2, dropout: float = 0.1)`: Linear → `layers` × `GATv2Conv(hidden, hidden, heads=heads, concat=False, add_self_loops=True, dropout=dropout)` with a residual and LayerNorm → per-candidate [mean, max] of node embeddings over `cand_nodes`, concatenated with `cand_x` → the same head as the MLP. `forward(batch) -> logits (B,K)`.
  - `rank_found(logits: np.ndarray (K,), found: np.ndarray (K,)) -> list[int]`: found candidates by score, descending, ties → lower index; `[]` if none found.

- [ ] **Step 1: Write the failing tests:**
  - `test_listwise_loss_value`: logits zeros (1,3), success [1,0,1], found all True → loss ≈ `log(3)` within 1e-6.
  - `test_uninformative_rows_excluded`: rows with success all 0 or all 1 give loss `== 0.0`, finite.
  - `test_not_found_masked` (Review Focus 4): logits [0,100,0], found [T,F,T], success [1,0,0] → finite loss; `rank_found(...)` does not contain 1.
  - `test_rank_found_ties_and_empty`: scores [1,1,0], found all → [0,1,2]; found none → [].
  - `test_output_shapes`: 4 synthetic pairs, K=11 → `PooledMLPJudge` and `GnnJudge` both return (4, 11).
  - `test_gnn_self_loops`: every `GATv2Conv` in `GnnJudge` has `add_self_loops is True` (K032).
  - `test_gnn_node_permutation_invariant`: permuting the node order of a pair graph (and remapping `cand_nodes` / `edge_index`) changes the logits by < 1e-5 in eval mode.
  - `test_split_schema_mismatch_raises` (Review Focus 3): two `JudgeData` stubs whose `cand_names` differ in order → `check_schema` raises `ValueError`.
  - `test_train_set_has_no_val_location` (Review Focus 5): on smoke npz files, `set(JudgeData("train").aliases) & val_aliases == set()`, and `JudgeData("test")` raises `ValueError`.
  - `test_standardiser_train_only`: fit on A, apply to B; the stored mean equals A's column mean, and applying to B leaves the stored statistics unchanged.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_corridor_judge -v`. Expected: ImportError.
- [ ] **Step 3:** Before coding, check the PyG 2.7 `GATv2Conv` signature (`add_self_loops`, `concat`, `dropout`) and `Batch.from_data_list` incremental attributes (`__inc__` for `cand_nodes`) with Context7. Then implement.
- [ ] **Step 4:** Run the tests. Expected: 10/10 OK.

### Task 6: Training (train split only), epoch choice and K=3 subset

**Files:**
- Create: `scripts/train_judge.py`, `scripts/run_judge_train.sh`, `scripts/start_judge_train_window.ps1`
- Test: `tests/test_train_judge.py`

**Interfaces:**
- Consumes: Task 5 APIs; `results/tables/oof_cnn_folds.csv` (fold 0–3 per train alias).
- Produces:
  - `choose_epochs(curves: np.ndarray (n_folds, max_epochs)) -> int`: 1-based argmax of the fold mean; ties → the smaller epoch.
  - `greedy_subset(success: np.ndarray (P,K), keys: list[str], k: int = 3, forced: str = "base|1|k1") -> list[str]`: forced key first, then greedy forward selection maximising pooled best-of-subset success; ties → lower column index.
  - `cv_folds() -> dict[str, int]`: train alias to OOF fold.
  - CLI modes:
    - `--mode cv --model {mlp,gnn}` (seed 42, 4 folds, writes `results/tables/judge_cv_<model>.csv` with held-out top-1 success per fold per epoch, and `.json` with E*)
    - `--mode subset` (writes `results/tables/judge_k3_subset.json`: the subset on all 26 train locations, plus the 26 LOLO subsets and the agreement count)
    - `--mode fit --model {mlp,gnn} --seed {42,123,7} --tag {main,nounc,k3} --epochs E` (trains on all 26 train locations for exactly E epochs, saves `checkpoints/judge/judge_<model>_<tag>_s<seed>.pt` with the Standardiser state, then scores val ONCE and writes `results/tables/judge_scores_<model>_<tag>_s<seed>_val.csv` with `pair_id` + 11 (or 3) logits)
  - Fixed hyperparameters: AdamW lr 1e-3, weight decay 1e-4, batch 256 pairs, max epochs 40, grad clip 1.0, `torch.manual_seed(seed)`, `numpy` rng(seed) for shuffling. Checkpoints are saved with `src.utils.atomic_save.atomic_torch_save` (K031).
- [ ] **Step 1: Write the failing tests:**
  - `test_choose_epochs`: curves `[[.1,.3,.3],[.2,.4,.1]]` → 2. Curves `[[.2,.2]]` → 1.
  - `test_choose_epochs_uses_train_folds_only` (Review Focus 5): the CV fold builder over the smoke train npz yields held-out sets whose aliases are all train aliases. Every alias is held out in exactly one fold, and no val alias appears.
  - `test_greedy_subset`: success columns A=[1,0,0,0], B=[0,1,1,0], C=[0,1,0,0], D=[0,0,0,1], forced A, k=3 → `[A, B, D]`.
  - `test_fit_refuses_overwrite`: an existing checkpoint path gives `SystemExit`.
  - `test_val_scored_after_training_only`: run a 1-epoch `fit` on smoke data with a counting stub. The val loader is created exactly once, after the last optimiser step.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_train_judge -v`. Expected: failures.
- [ ] **Step 3:** Implement. CV: for fold f, train on the other 3 folds' locations and record held-out top-1 success (via `rank_found`; not-found or empty counts as failure) after every epoch.
- [ ] **Step 4:** Run the tests. Expected: 5/5 OK. Then run a smoke `fit` (1 epoch, mlp and gnn) on the smoke npz into a scratchpad prefix; expected: it finishes and writes a scores CSV with 70 rows.
- [ ] **Step 5: Runs** (GPU, through the detached window, nothing else running), in this order:
  1. `--mode subset` (CPU, seconds).
  2. `--mode cv --model mlp`, then `--mode fit --model mlp --tag main` for seeds 42/123/7 with E*_mlp.
  3. `--mode cv --model gnn`, then GNN `main` for 3 seeds with E*_gnn. **Day-4 gate** (Global Constraints).
  4. Ablations with E*_gnn, 3 seeds each: `--tag nounc` (`drop_unc=True`) and `--tag k3` (variants = `judge_k3_subset.json` subset).

  Estimate: each GNN fit at about 15 min (to confirm from the smoke epoch time) gives 4 CV + 9 fits ≈ 3.5 h; the MLP takes minutes. If the smoke epoch time projects the GNN beyond day 4, drop `k3` first, then `nounc`, and record the drop in E032.

### Task 7: Selection, rival, statistics, verdict and E032

**Files:**
- Create: `scripts/judge_eval.py`, `docs/reports/report_corridor_judge.md`
- Modify: `docs/experiment_registry.md` (row E032), `docs/decision_log.md` (verdict line), `docs/known_issues.md` (only if a bug is found)
- Test: `tests/test_judge_eval.py`

**Interfaces:**
- Consumes: Task 4 val outcomes CSV; Task 6 val score CSVs and `judge_k3_subset.json`; train outcomes (for the fixed train-best variant); E027 `riskaverse_p1_val_shard*_per_pair.csv` (`base|1|px|{found,success,hazard_len_m}`, `oracle|cost_true`, `oracle|success`); `scripts.corridor_p0.LocStats`; `scripts.evaluate_dem_v2.boot_weights, ci, wilcoxon_p`.
- Produces:
  - `choose_with_fallback(ranked: list[int], outcomes_row: dict, keys: list[str], px_row: dict) -> tuple[dict, str]`: the outcome of the first found candidate in `ranked`; if `ranked` is empty, the `base|1|px` outcome. The str is `"first" | "next" | "full_tile"`.
  - `rival_pick(cnn_costs: np.ndarray (K,), found: np.ndarray (K,)) -> list[int]`: found candidates by ascending `cnn_cost`, ties → lower index.
  - `fixed_best(train_success: np.ndarray (P,K)) -> int`: the variant with the highest pooled TRAIN success (reported baseline).
  - `judge_verdict(d_base, lo_base, d_rival, lo_rival) -> str`: `"judge_pass"` iff `d_base >= 0.02 and lo_base > 0 and d_rival > 0 and lo_rival > 0`, else `"judge_fail"`.
  - Outputs:
    - `results/tables/judge_eval_val_per_pair.csv` (`pair_id, alias` + per arm `success, hazard_len_m, rel_regret, route`)
    - `judge_eval_summary.csv`: per arm, pooled success + CI, seed mean ± std, hazard_len_m mean, rel_regret median/p90, found and fallback rates
    - `judge_eval_per_location.csv`
    - `judge_eval_verdict.json`
    - `judge_eval_timing.json`
  - CLI: `--mode {aggregate,timing}`; there is no set argument (val only, hard-coded).

- [ ] **Step 1: Write the failing tests:**
  - `test_choose_with_fallback` (Review Focus 4): ranked [2,0] with found[2]=0 picks candidate 0, route `"next"`. `ranked == []` gives the px outcome, route `"full_tile"`. A not-found pick never returns `success == 1`.
  - `test_rival_tiebreak`: costs [5,3,3], found all → [1,2,0]. Costs [1,3], found [F,T] → [1].
  - `test_pass_rule`: `(0.025,0.001,0.01,0.002)` → pass; `(0.019,0.01,0.01,0.01)` → fail; `(0.03,0.0,0.01,0.01)` → fail (strict); `(0.03,0.01,0.0,0.01)` → fail.
  - `test_seed_average`: per-pair successes [1,0,1] over 3 seeds → 2/3, and the pooled mean of the averaged values equals the mean of the per-seed pooled means.
  - `test_ceiling11_le_ceiling21`: on 200 rows of E027 shard 0, best-of-11 ≤ best-of-21 per pair, and best-of-11 ≥ `base|1|k1` per pair.
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_judge_eval -v`. Expected: ImportError.
- [ ] **Step 3: Implement mode `aggregate`.**
  - Arms on 38,200 val pairs:
    - `base|1|k1`, `base|1|px`, each of the 11 single variants;
    - `fixed_train_best`, `rival_cnncost`;
    - `judge_gnn_main` (primary), `judge_mlp_main`, `judge_gnn_nounc`, `judge_gnn_k3`;
    - `ceiling11` (truth picks; bound), `ceiling21` (E029, quoted), `oracle`.
  - Each judge arm per seed and seed-averaged per pair.
  - Statistics: `boot_weights(7, 2000, default_rng(0))`, `LocStats`, per-location deltas, Wilcoxon.
  - Apply `judge_verdict` to the primary arm vs `base|1|k1` and vs `rival_cnncost`. Report the same numbers for the MLP as "secondary, not deciding".
  - Also report without Canyon Walls_059382, Polar_057851 alone, and the K=3 subset with its LOLO agreement.
  - `rel_regret = (cost_true − oracle|cost_true) / oracle|cost_true` over found paths.
- [ ] **Step 4:** Run the tests. Expected: 5/5 OK. Run `aggregate` on the smoke outputs into a scratchpad prefix; expected: every arm and every verdict field present.
- [ ] **Step 5: Timing** (alone on the machine). Use E026's 350 val timing pairs: `default_rng(0)`, 50 tiles per location, the first pair per tile, as in `corridor_p0.run_timing`. Median of 3 repeats of:
  - per tile: maps (1 forward + 10 MC passes, GPU) + 11 cost grids + 11 coarse graphs;
  - per pair: 11 × (corridor + search + features), judge inference (GPU and 1-thread CPU) for MLP and GNN;
  - `base|1|k1` and `base|1|px` for reference.

  Report total per-pair time vs both references. No efficiency claim is made.
- [ ] **Step 6: Full aggregate**, then write:
  - registry row **E032** (commands, seeds, data versions, checkpoints, wall times for candidate generation and each training run, env `conda research`, torch 2.5.1, PyG 2.7, RTX 3060 Ti);
  - the verdict line (next free D-number), applied mechanically to `judge_eval_verdict.json`;
  - `docs/reports/report_corridor_judge.md`, at most 2 pages. It keeps measured results apart from hypotheses and lists the limitations, confounders and alternative explanations (Risks below).

  If the verdict is `judge_fail` or the hard stop was hit, E032 still records every number. **Stop for the owner.**

---

## Schedule (5 working days, hard stop end of day 5)

| Day | Work | Gate |
|---|---|---|
| 1 | Task 1; Tasks 2–3; Task 4 code + smoke + checks; launch full candidate generation (≈ 3 h, detached) | D_J logged before Task 4 Step 6 |
| 2 | Task 4 checks; Task 5; Task 6 code + smoke; subset; MLP CV + 3 fits | E032 consistency checks pass |
| 3 | GNN CV + 3 main fits | — |
| 4 | Ablations `nounc`, `k3` | **GNN gate** (else MLP primary) |
| 5 | Task 7 aggregate, timing, verdict, E032, report | **Hard stop** |

## Decisions left open

- None. The owner may veto the 11-variant leakage decision at review. If so, a fold-matched train ensemble would have to be trained first, which is outside this time box, and no substitute is planned.

## Risks

- **Low ceiling after the leakage cut.** Dropping `mean`/`ucb` lowers the best-of-K bound below E029's 0.5265. The scale family alone reached 0.4619, so the 11-variant ceiling stays well above +0.02, but it is reported, not assumed.
- **Train/val shift in candidate features.**
  - Train maps come from the weaker fold CNNs (trained on fewer locations); val maps come from the full CNN.
  - The val CNN's epoch was chosen on val PR-AUC (D014/D028 caveat).
  - The judge may learn fold-CNN error patterns that do not transfer.
- **Weak rival.** `cnn_cost` is the base-cost path cost, and the base path is near-optimal under it, so the rival will mostly pick `base`. Passing the rival is then close to passing base. `fixed_train_best` is reported as the stronger non-learned baseline.
- **No new information** (E017/E018, D025): the judge sees the same image and CNN outputs. A tie with `fixed_train_best` or the MLP is a likely outcome.
- **Few informative pairs.** Only pairs where some but not all candidates succeed carry gradient (estimated 15–25 %). Location effects (7 val locations, Canyon Walls_059382 misregistration K016, Polar) dominate the CIs. The Wilcoxon floor of 0.0156 needs 7/7 locations.
- **MC-dropout nondeterminism on GPU** may make `ucb_mc` candidates differ slightly from E027. This is tolerated at ≥ 0.999 agreement and reported.
- **Runtime.** The judge runs 11 corridor searches plus 11 coarse graphs per pair, which is likely slower than one full-tile pixel search. The corridor-efficiency story (D034) does not carry over and is reported as measured.
- **Machine stability** (K030/K031: power cuts, memory pressure). Candidate generation is restartable per shard; training writes atomically (`src/utils/atomic_save.atomic_torch_save`). A lost day eats into the time box and the hard stop is not moved.
- **Label limits:** DEM hazards below DTM resolution, and speckle (K017, K023).
