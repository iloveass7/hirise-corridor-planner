# Final Pipeline, Budget Sweep and Final Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish the research. Build the adaptive-SLIC graphs from the final CNN. Plan corridors with four fixed cost settings. Measure the node-budget trade-off curve against uniform SLIC. Freeze a test protocol, run the test once, and write a numbers-first readout.

**Architecture:** No new pipeline stages. Five small flags plus one descriptive readout script on top of the existing chain: `scripts/precompute_graphs.py` (CNN map → adaptive SLIC → graph), then `scripts/corridor_p0.py` (coarse path on the superpixel graph → 1-ring corridor → pixel search in the corridor, scored against the pixel oracle on the true DEM map). Every flag defaults to today's behaviour. Runs are owner-started. Decisions are the owner's. Scripts only report numbers.

**Tech Stack:** Python 3.12, PyTorch 2.5.1+cu121, scikit-image SLIC, NumPy 2.4.4, SciPy; conda env `research`. The `momo` env is not needed any more.

**Spec:** this plan plus the owner's decisions in `docs/decision_log.md` (D043 OWNER CALL, D045 OWNER CALL 2026-11-02) and the conversation decisions recorded in §0.3. No other spec exists.

**Execution method (owner, 2026-11-02):** subagent-driven (`superpowers:subagent-driven-development`). Use a fresh implementer per task and a fresh reviewer gate before the next task. Run the whole-branch review at the end. Commits are still forbidden (Global Constraints), so reviewers review the working-tree diff. Tasks 5–7 are owner-started runs. The session prepares the runner scripts and commands, then stops at each `owner_decision`.

---

## 0. Context for a fresh session (read first)

### 0.1 Where the project stands (2026-11-02, all numbers val)
- **Pipeline CNN (final):** `checkpoints/cnn_recipe2_s42_best.pt`. This is candidate A, recipe v2 with ImageNet init, sha256 `f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42`. Mean per-location val AUROC is 0.7813 (E035, D043 OWNER CALL).
  - In code it is `CNN_SETS["recipe2"]` (`src/evaluation/cnn_maps.py:27-32`).
  - Older maps: E019 (`cnn_v3clean_s42_best.pt`, 0.7221) and B (`cnn_recipe2_maev2_s42_best.pt`, 0.7562, ablation only).
- **MOMO / ensembles:** done. Result `keep_cnn` (D045 OWNER CALL 2026-11-02, E041, E043). Nothing from them enters this plan.
- **GNN:** not used. The node GNN and the GNN corridor judge were negative (E017/E018, E032/D039: judge +0.008, no better than the fixed cautious setting `scale|4`). The owner decided on 2026-11-02 to run no GNN.
- **Hazard buffers (E034):** dropped from the test by the owner on 2026-11-02. Their files stay on disk, untouched.
- **Reference path numbers on E019 (val, 38,200 pairs pooled; E032 report):**
  - normal 1-ring corridor `sp_k1` hazard-free success 0.387 [0.203, 0.645];
  - fixed cautious `scale|4` 0.399;
  - best of 11 candidates 0.496;
  - pixel oracle on the true map 0.715.
- **E026 / E030 efficiency facts:**
  - The 1-ring corridor expands 1.66× fewer cells than full-tile pixel A\* (CI 1.48–1.94). It was below the pre-set 2× bar, so D035 is `no_astar_efficiency_claim`.
  - Against Dijkstra it expands 3.40× fewer.
  - The efficiency story therefore has to rest on node reduction plus measured end-to-end latency. Task 1 adds that timing.
- **Partial folder:** `data/processed/graphs_recipe2/` holds 35 of 3,820 val graphs from a stopped build. **Do not delete it and do not reuse its name.** All new graph dirs get the names in §0.4.
- **Owner PC RAM:** single-bit flips were seen on 2026-11-01 (memory note `owner-pc-ram-bitflips`). Before every run longer than about 2 h, run the copy test and require 0 flips over 12 minutes:
  `conda run -n research python "C:/Users/borsh/AppData/Local/Temp/claude/D--Physics-Aware---Graphical-Neural-Network-for-Planetary-Path-Planning-pa-gnn/836cc7fc-b404-467e-b379-c8da06a9a20a/scratchpad/memtest12.py"`.
  If that scratch file is gone, it is: copy a 448 MB float32 random array repeatedly for 720 s and count XOR-mismatching words.

### 0.2 Existing code this plan builds on (read before editing)
| File | What it does | Relevant lines |
|---|---|---|
| `scripts/precompute_graphs.py` | CNN map → `build_graph` → `.pt` graphs + `graph_stats` csv; `--num_shards/--shard_index` | args 420-490; config read 172-176, 313-316; leak-free `use_target_for_slic=False` 304-320 |
| `src/graph/adaptive_slic.py` | `continuous_node_budget` (N_b = n_min + (n_max−n_min)·H^γ per 32-px block, 16×16 blocks), `assign_tier_budget`, `adaptive_slic_segmentation` (two-pass SLIC, coarse pass `n_segments = max(80, int(total_budget*0.4))`) | 135-166, 183-258, 306-420 |
| `src/graph/graph_builder.py` | `build_graph(image, h_learned, …, allocation_mode, gamma, n_min, n_max, compactness, sigma, use_target_for_slic)` | 105-252 |
| `configs/gnn.yaml` `graph:` | allocation_mode continuous, gamma 1.5, n_min 1, n_max 4, compactness 10, sigma 1, K 5, flat 0.25, hazard 0.60, block_size 32 | 5-34 |
| `configs/gnn.yaml` `planning:` | risk_weight 0.6, dist_weight 0.25, risk_exp_scale 3.0 | 116-121 |
| `scripts/corridor_p0.py` | modes plan/aggregate/timing; `SETS` val/train; `--cnn_set`, `--graph_dir`; `load_tile` (node-mean check vs stored `x[:,5]`, tol `NODE_MEAN_TOL`); `plan_pair` gives keys oracle, px, sp_path, sp_k0/1/2, grid_k*, true_k*, oc_k0/1 | SETS 50-56; load_tile 101-119; plan_pair 137-185; aggregate 347+ (prints Q-verdicts, so this plan does not use it); timing 412-480 |
| `src/planning/risk_costs.py` | `risk_map(family, maps, knob)`, `scale_mult`, `cautious_cost(r, params, m)`: cost = exp(s·m·r)·(b + a·r)/L | whole file |
| `src/planning/judge_candidates.py` | `judge_maps` (builds `p_full`, `p_mc`, `s_mc` with MC passes 10, seed 0) and per-variant `build_coarse_graph(pm, cost)` | 22-55 |
| `src/evaluation/cnn_maps.py` | `CNN_SETS`, `ckpt_for_location(alias, split, folds_csv, cnn_set)` (raises for split "test"), `CnnMapper.prob`, `prob_mc(image, ckpt, n=10, seed=0)` | 27-104 |
| `src/evaluation/path_scoring.py` | `pixel_cost_grid`, `score_path` | 62-120 |
| `scripts/evaluate_dem_v2.py` | `boot_weights`, `ci`, `wilcoxon_p` (location bootstrap) | — |
| `scripts/relabel.py` | `--rule physical_v3 --split test --tiles` builds v3 test tiles + manifest | — |
| `scripts/make_pairs.py` | `--split --manifest --graph_dir --out --n_per_tile --min_dist --seed --overwrite` | — |
| `scripts/check_graphs.py` | graph integrity and leak check over a graph dir | — |
| `scripts/bennu_threshold_metrics.py` | map threshold metrics (D030); val-only check | — |
| `data/processed/tile_manifest.csv` | legacy manifest, split counts train 19,075 / val 3,820 / **test 9,741** (14 locations). No v3 test manifest exists yet | — |

### 0.3 Owner decisions this plan implements (2026-11-02)
1. Graphs, adaptive SLIC, corridor and path planning are built from CNN A.
2. **No GNN, no hazard-buffer arms.**
3. **Four corridor cost settings**, all fixed in advance with no tuning. Each uses the 1-ring superpixel corridor on its own cost:
   - `dist`: family `scale`, knob 0.5 (risk exponent ×0.5, distance-focused);
   - `base`: family `base`, knob 1.0 (today's pipeline cost);
   - `safe`: family `scale`, knob 4.0 (the E032 train-chosen cautious setting);
   - `unc`: family `ucb_mc`, κ = 1.0 (MC-dropout, r = clip(p_mc + 1.0·s_mc, 0, 1), 10 passes, seed 0).
4. **Node-budget sweep on val:** budget scales 0.5, 1, 2, 3, 4 for adaptive SLIC, each with a **uniform-SLIC baseline matched to the same node count per tile**. The owner reads the val curve and **picks the shipped budget and the corridor setting(s)**. The test reports the pick as the main result and the whole curve as description.
5. **No pass/fail rules anywhere.** Scripts write numbers, CIs and paired deltas. No verdict, label or bar. Decisions are recorded by the owner as `owner_decision` lines.

### 0.4 Names fixed by this plan
- **Graph dirs:**
  - adaptive: `data/processed/graphs_A_ad_s{0p5,1p0,2p0,3p0,4p0}`;
  - uniform: `data/processed/graphs_A_un_s{0p5,1p0,2p0,3p0,4p0}`;
  - a split subfolder under each (`val/`, later `test/`).
- **Corridor run prefixes:** `results/tables/fp_<split>_<graph-tag>_<setting>`, e.g. `results/tables/fp_val_ad_s1p0_base`. Here `<graph-tag>` is `ad_s1p0` or `un_s2p0`, and `<setting>` is one of `dist`, `base`, `safe`, `unc`.
- **Readout prefix:** `results/tables/fp_readout_<split>_<name>`.
- **Numbers:**
  - next free E-numbers start at **E044**; D-numbers start at **D046**;
  - **D040 is reserved for the frozen test protocol** and **E033 for the final test** (D042, D037 history);
  - E040 and E042 are reserved by the MOMO plan (not run). Do not reuse them.

## Global Constraints
- **No git commits, no `git add`, no destructive git (owner rule).** Leave all changes in the working tree. Replace the skill's "Commit" steps with "record in the ledger".
- **Never overwrite** existing checkpoints, graphs, tables or logs (`checkpoints/`, `data/`, `results/`). Use new names only (§0.4). Partial and smoke runs carry `smoke` in their name.
- **Val only until D040 is written.** Test tiles are touched only by Task 6 (labels/graphs/pairs, no model scores) and Task 7 (the single run).
- **Every new flag's default reproduces today's behaviour exactly.** These tests must keep passing in env `research`: `tests.test_corridor`, `tests.test_cnn_maps`, `tests.test_cnn_retrain`, `tests.test_eval_cnn_compare`, `tests.test_map_quality_b`, `tests.test_load_segmenter`. Run with `CUDA_VISIBLE_DEVICES=-1` on CPU.
  - Known CPU-only flakes, not regressions: `test_cnn_maps.TestMcDropout.test_mc_seed_reproducible` and `test_reproduces_stored_node_means` (1.01e-3 vs 1e-3 tolerance on CPU). They pass on GPU. Rerun a failing one once and report both results.
- **Leak-free graphs:** SLIC is always driven by the CNN map (`use_target_for_slic=False`), and `load_tile` refuses graphs without it (D017).
- **Run real-data map/planning jobs on `cuda`.** CPU floats can trip the 1e-3 node-mean check against GPU-built graphs.
- **One heavy GPU job at a time on the owner PC** (K030). Timing runs happen alone on the machine.
- **Line endings:** preserve each edited file's existing endings (`tr -cd '\r' < FILE | wc -c`; 0 = LF). Write UTF-8.
- **Number-first wording, no new data sources, no pass/fail bars** (owner preference, memory `soft-framing-no-new-data`).
- **Misregistered sites (D042):** every readout reports the main numbers plus a sensitivity row without them. Val drops `Canyon Walls_059382`. Test drops `Canyon Walls_074900` and `Valleys_029246`.
- **`graphify update .` is not installed:** skip it. Context7 for library APIs if uncertain (scikit-image `slic`, SciPy).

## Review Focus
1. **Budget 0.5× rounding to zero nodes in flat blocks.** Every block keeps at least 1 node. Pinned by `test_budget_scale_min_one_per_block` (Task 1).
2. **Uniform baseline not matched.** The uniform graph of a tile must have a node count within ±10 % of the adaptive graph's at the same scale, otherwise the curve compares unequal sizes. The realized count is logged per tile. Pinned by `test_uniform_matched_count` (Task 1).
3. **Cost variant silently changing the CNN map.** For `dist`/`safe`/`unc`, the node-mean check still uses the plain `p_full` map, and only the planning cost changes. The `base` setting must reproduce the default `sp_k1` per pair exactly. Pinned by `test_cost_setting_base_is_default` (Task 2) and the val replication step (Task 4).
4. **Test split reachable by accident.** Any `--set test` or `split="test"` path must exit unless `--final_test` is given. Pinned by `tests/test_final_test_guard.py` (Task 3).
5. **Timing contaminated by a concurrent job.** The timing mode records `nvidia-smi` compute processes and CPU load at start and refuses when another python/GPU job is running, unless `--force_timing` is given. Pinned by `test_timing_refuses_busy_machine` (Task 2).

---

### Task 1: Budget scale and matched uniform SLIC in graph building, plus per-tile build timing

**Files:**
- Modify: `src/graph/adaptive_slic.py` (`continuous_node_budget`, `assign_tier_budget`, `adaptive_slic_segmentation`)
- Modify: `src/graph/graph_builder.py` (`build_graph` pass-through)
- Modify: `scripts/precompute_graphs.py` (flags, stats)
- Test: `tests/test_budget_sweep.py` (new)

**Interfaces:**
- Consumes: the existing `build_graph(...)` / `adaptive_slic_segmentation(...)` signatures.
- Produces:
  - `continuous_node_budget(complexity, n_min=1, n_max=4, gamma=1.5, budget_scale: float = 1.0) -> np.ndarray[int32]`. Per block: `max(1, round(budget_scale * (n_min + (n_max - n_min) * c**gamma)))`. With `budget_scale == 1.0` the output is identical to today's `np.round(...)`, so do not add the `max(1, …)` for scale 1.0. Today's minimum is already n_min = 1.
  - `assign_tier_budget(..., budget_scale: float = 1.0)` and `adaptive_slic_segmentation(..., budget_scale: float = 1.0, allocation: str = "adaptive")`, where `allocation ∈ {"adaptive", "uniform_matched"}`.
    - `"uniform_matched"` first runs the adaptive segmentation at the same `budget_scale` to get its node count `n_ad` for this tile. It then runs one plain `skimage.segmentation.slic(image, n_segments=n_ad, compactness, sigma, start_label=0, channel_axis=None)` with no tiers. It applies the same `_ensure_connectivity` + `_relabel_contiguous`, and returns those labels.
    - `slic_stats` gains `allocation`, `budget_scale`, `n_nodes_adaptive_matched` (= n_ad) and `n_nodes`.
  - `build_graph(..., budget_scale: float = 1.0, allocation: str = "adaptive")`, passed through.
  - `precompute_graphs.py` flags:
    - `--budget_scale` (float, default 1.0, must be > 0);
    - `--allocation {adaptive,uniform_matched}` (default `adaptive`);
    - both written into each graph's `graph_stats` and into the stats csv.
  - Stats csv gains per-tile `cnn_seconds`, `slic_seconds`, `graph_seconds`, `n_nodes`, `n_edges`. Each `*_seconds` is wall time from `time.perf_counter()`, with `torch.cuda.synchronize()` before reading the CNN time on cuda.

- [ ] **Step 1: Write the failing tests** in `tests/test_budget_sweep.py`:
```python
def test_scale_one_is_identical():           # random complexity (16,16) seed 0: continuous_node_budget(c) == continuous_node_budget(c, budget_scale=1.0) exactly
def test_budget_scale_min_one_per_block():   # c = zeros((16,16)), budget_scale=0.5 -> all blocks == 1
def test_budget_scale_doubles():             # c = ones((16,16)) -> scale 2.0 gives 8 per block (n_max 4 * 2)
def test_uniform_matched_count():            # synthetic 512x512 image + h map (seed 0): uniform_matched node count within ±10 % of adaptive at scale 1.0 and 2.0
def test_uniform_matched_is_connected():     # every label of the uniform result is one 4-connected component
def test_default_graph_unchanged():          # build_graph on a synthetic tile with defaults == build_graph(..., budget_scale=1.0, allocation="adaptive"): same pixel_membership and x
def test_precompute_flags_default():         # precompute_graphs parse_args([...required...]) -> budget_scale 1.0, allocation "adaptive"
def test_budget_scale_must_be_positive():    # --budget_scale 0 -> SystemExit
```
- [ ] **Step 2: Run them to see them fail.** Run `conda run -n research python -m unittest tests.test_budget_sweep -v`. Expected: ImportError / AttributeError / assertion failures.
- [ ] **Step 3: Implement** the interfaces above. In the stats csv, keep every existing column in its place and append the new columns at the end.
- [ ] **Step 4: Run the tests again.** Run `tests.test_budget_sweep` plus the constraint suites (CPU). Expected: all PASS, apart from the known CPU flakes in Global Constraints.
- [ ] **Step 5: Real-data smoke on 7 val tiles (cuda).** Run, for each of `--budget_scale 1.0 --allocation adaptive` and `--budget_scale 2.0 --allocation uniform_matched`: `conda run -n research python scripts/precompute_graphs.py --cnn_ckpt checkpoints/cnn_recipe2_s42_best.pt --manifest data/processed/tile_manifest_physical_v3_val.csv --split val --out_dir data/processed/smoke_graphs_A_<tag> --stats_csv data/processed/smoke_graphs_A_<tag>/graph_stats_val.csv --limit 7 <flags>`.
  - Expected: 7 graphs each, and `check_graphs.py` reports 0 bad and 0 leaky.
  - The uniform node counts are within ±10 % of the adaptive scale-2.0 counts for the same tiles (run that adaptive smoke too).
  - The timing columns are filled.
- [ ] **Step 6: Record** the changed files and the test output in the plan ledger.

### Task 2: Corridor cost settings and a clean timing mode in `corridor_p0.py`

**Files:**
- Modify: `scripts/corridor_p0.py`
- Test: `tests/test_corridor_settings.py` (new)

**Interfaces:**
- Consumes: `src.planning.risk_costs.risk_map`, `cautious_cost`; `CnnMapper.prob_mc`; the existing `load_tile`, `plan_pair`, `build_coarse` and timing code.
- Produces:
  - Flags:
    - `--cost_family {base,scale,ucb_mc}` (default `base`) and `--cost_knob` (float, default 1.0);
    - `--setting_name` (string written into meta and rows, default `base`);
    - `--force_timing`;
    - `--keys` (comma list of planner keys to compute; default = all keys, as today). Sweep and setting runs pass `--keys oracle,px,sp_k1,grid_k1` to save time.
  - `cost_pred_for(T, mapper, ckpt, family, knob, params) -> np.ndarray`:
    - `base`/`scale`: `cautious_cost(T["prob"], params, scale_mult(family, knob))`;
    - `ucb_mc`: maps from `mapper.prob_mc(T["image"], ckpt, n=10, seed=0)` → `p_mc` = mean, `s_mc` = std over passes; then `cautious_cost(risk_map("ucb_mc", {"p_mc":…, "s_mc":…}, knob), params, 1.0)`.
    - With family `base`, knob 1.0 it must equal today's `T["cost_pred"]` bit for bit.
  - When the flags are non-default, `T["cost_pred"]` is replaced by `cost_pred_for(...)` *after* the node-mean check. The coarse graph `sp` is built on that cost (as E032 did). The oracle and `true_*` keys still use `cost_true`.
  - Every per-pair row and the shard meta record `cost_family`, `cost_knob`, `setting_name`, `graph_dir`, `cnn_set`, the CNN checkpoint sha256, and `graph_stats` `budget_scale`/`allocation` (read from the first graph).
  - `SETS` gains no test entry here (Task 3 does that).
  - Timing mode refuses when `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader` lists any python process other than itself, or when another `python.exe` with `precompute_graphs|corridor_p0|train_` in its command line exists, unless `--force_timing`. It writes those checks into the timing json.
  - Timing per pair adds `cnn_s` (one `CnnMapper.prob` call, synchronized), `graph_build_s` (`precompute`-equivalent `build_graph` on that tile with the run's `budget_scale`/`allocation`), `coarse_search_s`, `corridor_k1_s`, `px_full_s`, `astar_full_s` (if the E030 A\* engine exists in `scripts/astar_p0c.py`, import it; otherwise omit and say so in the json). Medians use the existing `--repeats`.

- [ ] **Step 1: Write the failing tests** in `tests/test_corridor_settings.py`:
```python
def test_cost_setting_base_is_default():     # synthetic T (prob, image, valid): cost_pred_for(..., "base", 1.0) == pixel_cost_grid(prob, isfinite(prob), params) exactly
def test_scale_half_lowers_risk_cost():      # risky pixel (p=0.9): cost with knob 0.5 < base < knob 4.0; safe pixel (p=0) equal in all three
def test_ucb_mc_uses_mean_plus_kappa_std():  # fake mapper.prob_mc returning fixed stack: risk = clip(mean + 1.0*std, 0, 1) reproduced
def test_keys_subset():                      # plan_pair with keys {"oracle","sp_k1"} returns only those keys (+ ids)
def test_flags_default():                    # parse_args minimal -> cost_family base, cost_knob 1.0, setting_name base, keys None
def test_timing_refuses_busy_machine():      # monkeypatched process probe reporting another python GPU job -> SystemExit without --force_timing
```
- [ ] **Step 2: Run them to see them fail.** Run `conda run -n research python -m unittest tests.test_corridor_settings -v`.
- [ ] **Step 3: Implement.** Keep `plan_pair`'s behaviour for the default keys exactly. Filter keys only when `--keys` is given.
- [ ] **Step 4: Run the tests again** plus `tests.test_corridor` and `tests.test_map_quality_b` (CPU). Expected: PASS.
- [ ] **Step 5: Replication smoke (cuda, research env).** On the existing E019 graphs: `scripts/corridor_p0.py --mode plan --set val --cnn_set e019 --graph_dir data/processed/graphs_v3cnn --max_tiles 7 --out_prefix results/tables/smoke_fp_e019_base`.
  - Expected: `sp_k1|success` and `px|success` equal `results/tables/corridor_p0_val_shard*of5_per_pair.csv` for those pairs (write a scratch comparison under the session scratchpad, not in the repo).
  - Then the same with `--cost_family ucb_mc --cost_knob 1.0 --setting_name unc --keys oracle,px,sp_k1 --out_prefix results/tables/smoke_fp_e019_unc`. Expected: it runs, and rows carry the setting fields.
- [ ] **Step 6: Record** in the ledger.

### Task 3: Final-test guard (code only; nothing touches test data yet)

**Files:**
- Modify: `src/evaluation/cnn_maps.py` (`ckpt_for_location`)
- Modify: `scripts/corridor_p0.py` (`SETS["test"]`, `--final_test`)
- Modify: `scripts/bennu_threshold_metrics.py` (`--final_test`)
- Modify: `scripts/precompute_graphs.py` (refuse `--split test` without `--final_test`)
- Test: `tests/test_final_test_guard.py` (new)

**Interfaces:**
- `ckpt_for_location(alias, split, folds_csv=FOLDS_CSV, cnn_set="e019", allow_test: bool = False)`. `split == "test"` returns the set's full checkpoint only when `allow_test` is set; otherwise it raises the same `ValueError` as today.
- `corridor_p0.SETS["test"] = dict(split="test", manifest="data/processed/tile_manifest_physical_v3_test.csv", pairs="results/pairs/pairs_test.csv", graph_dir=None)`. `graph_dir` must then come from `--graph_dir`.
  - `--set test` without `--final_test` exits with code 2 before reading any file.
  - The E015 oracle-cost check (`REF_ORACLE`) applies to val only.
- `bennu_threshold_metrics.py --final_test` lifts the val-only check. Without it, a test manifest exits.
- `precompute_graphs.py --split test` without `--final_test` exits 2.

- [ ] **Step 1: Write the failing tests:**
```python
def test_ckpt_test_raises():                 # ckpt_for_location("X", "test", cnn_set="recipe2") raises ValueError
def test_ckpt_test_allowed():                # ckpt_for_location("X", "test", cnn_set="recipe2", allow_test=True) == "checkpoints/cnn_recipe2_s42_best.pt"
def test_corridor_test_needs_flag():         # subprocess: corridor_p0.py --mode plan --set test --graph_dir x --max_tiles 0 --out_prefix <tmp>/smoke_guard -> returncode 2
def test_precompute_test_needs_flag():       # subprocess: precompute_graphs.py --cnn_ckpt c --split test --manifest m --out_dir <tmp> -> returncode 2
def test_bennu_test_needs_flag():            # subprocess on a 1-row temp manifest with split test -> non-zero
```
- [ ] **Step 2: Run them to see them fail.** Run `conda run -n research python -m unittest tests.test_final_test_guard -v`.
- [ ] **Step 3: Implement.** Defaults unchanged for val/train.
- [ ] **Step 4: Run the tests again** plus `tests.test_cnn_maps`, `tests.test_corridor`, `tests.test_corridor_settings`, `tests.test_budget_sweep`. Expected: PASS.
- [ ] **Step 5: Record** in the ledger.

### Task 4: Descriptive readout script (no verdicts)

**Files:**
- Create: `scripts/pipeline_readout.py`
- Test: `tests/test_pipeline_readout.py` (new)

**Interfaces:**
- Consumes:
  - per-pair csvs from Task 2 runs (`<prefix>_<split>_shard*_per_pair.csv` or `<prefix>_<split>_*_per_pair.csv`, exactly as `corridor_p0` names them);
  - graph stats csvs (Task 1);
  - timing jsons (Task 2);
  - `scripts.evaluate_dem_v2.boot_weights`, `ci`, `wilcoxon_p`.
- CLI: `pipeline_readout.py --runs <label>=<prefix>[,<label>=<prefix>…] --reference <label> --graph_stats <label>=<csv>[,…] --timing <label>=<json>[,…] --split {val,test} --drop_locations "<alias>,<alias>" --out_prefix results/tables/fp_readout_<split>_<name> [--n_boot 2000 --boot_seed 0]`.
- Produces (refuses to overwrite; writes atomically via temp files then `os.replace`):
  - `<out>_summary.csv`, one row per (run, planner key, scope ∈ {all, without_dropped}). Columns:
    - `n_pairs`, `found_rate`;
    - `success_pooled` with CI, and `success_location_mean` with CI;
    - `regret_median` = median of (path cost on the true map ÷ oracle cost − 1);
    - `path_len_median_m`;
    - `delta_success_vs_ref_pooled` with paired CI;
    - `delta_success_vs_ref_location_mean` with paired CI;
    - `wilcoxon_p_vs_ref`, `n_loc_higher_vs_ref`.
  - `<out>_per_location.csv`: the same columns per location.
  - `<out>_cost.csv`, one row per run: `n_nodes_mean/median/p10/p90`, pixels per node (262,144 ÷ nodes), and medians of every timing field (`cnn_s`, `graph_build_s`, `coarse_search_s`, `corridor_k1_s`, `px_full_s`, `astar_full_s`), plus `pipeline_s` = cnn + graph build + coarse + corridor.
  - `<out>_readout.json`: all of the above, the inputs with their sha256, the bootstrap settings, and a `note` that no thresholds or verdicts are applied.
- Paired CIs resample locations: the same bootstrap weight matrix for every run, and the difference is taken inside each resample.
- Runs must share the identical pair set (same `pair_id`s). Exit 1 and name the mismatch otherwise.

- [ ] **Step 1: Write the failing tests** with synthetic per-pair rows (3 locations × 4 pairs, 2 runs):
```python
def test_pooled_and_location_mean():          # hand-computed success_pooled and success_location_mean
def test_paired_delta_ci_zero_for_identical(): # run vs itself -> delta 0, CI [0, 0]
def test_drop_locations_scope():               # scope without_dropped excludes the named alias
def test_pair_set_mismatch_exits():            # one missing pair_id -> SystemExit
def test_regret_definition():                  # cost 1.2 vs oracle 1.0 -> regret 0.2
def test_no_verdict_fields():                  # readout json has no key containing "verdict", "pass", "fail", "label"
def test_refuses_overwrite():
```
- [ ] **Step 2: Run them to see them fail.** Run `conda run -n research python -m unittest tests.test_pipeline_readout -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests again.** Expected: PASS.
- [ ] **Step 5: Record** in the ledger.

### Task 5: Val runs — the four corridor settings and the budget sweep (owner-run; the session may launch them when the owner says so)

**Files:**
- Create: `scripts/run_final_pipeline_val.sh` and `scripts/start_final_pipeline_val_window.ps1`, following `scripts/run_corridor_p0.sh` / `start_corridor_p0_window.ps1`:
  - restartable, skipping finished shards and finished graph dirs;
  - one GPU job at a time;
  - logs in `results/logs/fp_*.log`.
- Docs: `docs/experiment_registry.md` rows E044 (settings), E045 (sweep), E046 (timing); `docs/decision_log.md` D046 (the run design below, written before the runs).

- [ ] **Step 1: Write D046** in `docs/decision_log.md` before any run. Content:
  - the four settings of §0.3.3;
  - budget scales 0.5/1/2/3/4, adaptive vs uniform_matched;
  - val pairs `results/pairs/pairs_val.csv`, all 76,400 pairs (20 per tile, as E026). E031/E032 used the first 10 per tile (38,200), so their numbers are not pair-identical to these;
  - planner keys;
  - readout metrics;
  - "no thresholds; the owner chooses the shipped budget and setting(s) from the val readout".
- [ ] **Step 2: Write the runner** with these stages, in order:
  1. Graphs `graphs_A_ad_s1p0/val` (scale 1.0 adaptive).
  2. Corridor `fp_val_ad_s1p0_{dist,base,safe,unc}` (5 shards each; `--keys oracle,px,sp_k1,grid_k1`; `--cnn_set recipe2 --graph_dir data/processed/graphs_A_ad_s1p0`).
  3. For scales 0.5, 2, 3, 4: graphs `graphs_A_ad_s<x>/val`, then corridor `fp_val_ad_s<x>_base`.
  4. For scales 0.5, 1, 2, 3, 4: graphs `graphs_A_un_s<x>/val` (`--allocation uniform_matched`), then corridor `fp_val_un_s<x>_base`.
  5. Timing (`--mode timing`, alone on the machine) for every graph dir with the `base` setting, plus `fp_val_ad_s1p0_{dist,safe,unc}`.
  6. Readouts:
     - `fp_readout_val_settings` (runs dist/base/safe/unc at ad_s1p0; reference `base`);
     - `fp_readout_val_sweep` (all ad/un runs with base; reference `ad_s1p0`);
     - each with `--drop_locations "Canyon Walls_059382"`.

  `bash -n` the script. Add a `SMOKE=1` mode that passes `--limit 7` / `--max_tiles 7` and `smoke` prefixes.
- [ ] **Step 3: Smoke the runner** with `SMOKE=1` (cuda). Expected: every stage finishes on 7 tiles and both readouts are written.
- [ ] **Step 4: Owner launches the full run** after the RAM check (§0.1): `powershell -ExecutionPolicy Bypass -File scripts/start_final_pipeline_val_window.ps1`.
  - Expected wall time, from E020/E026 rates: about 1–2 h per val graph build × 10 builds, and about 1–3 h per corridor run with 4 keys × 13 runs (shards in parallel). **Roughly 1.5–3 days in total.** The runner prints per-stage times so this can be replaced by measured ones.
  - The owner may drop scale 3× or the uniform 3× point to save time. Record any drop in D046 as an amendment before the stage would run.
- [ ] **Step 5: Register E044/E045/E046** with commands, sha256 of A, graph dirs, runtimes and the headline readout numbers. Write the numbers first, with no verdict wording.
- [ ] **Step 6: Stop for the owner.** The owner reads `fp_readout_val_settings_*` and `fp_readout_val_sweep_*` and records `D047 — owner_decision: shipped budget scale <x>, allocation adaptive, test settings <list>`.

### Task 6: Prepare the test data and freeze the protocol (D040)

**Files:**
- Docs: `docs/decision_log.md` (D040), `docs/START_HERE.md` (status line), `docs/experiment_registry.md`.
- No new code. This uses `relabel.py`, `precompute_graphs.py --final_test`, `check_graphs.py` and `make_pairs.py`.

- [ ] **Step 1: Build v3 test tiles.** Run `conda run -n research python scripts/relabel.py --rule physical_v3 --split test --tiles`. Confirm `data/processed/tile_manifest_physical_v3_test.csv` exists with 14 locations and 9,741 rows, or report a different count.
  - QC per location, as D010/D011: nodata share, hazard prevalence, one visual tile.
  - **Report broken DTMs to the owner before excluding anything.** Exclusions get their own D-number.
  - No CNN, planner or metric is computed in this step.
- [ ] **Step 2: Write D040** (frozen test protocol) from D047. It covers:
  - the CNN A sha256;
  - the shipped graph setting (scale, adaptive) plus the curve points to run on test (all, or a subset the owner names; each test graph build is about 2.5× a val build);
  - the corridor settings;
  - the planner keys `oracle, px, sp_k1, grid_k1`;
  - the D030 map threshold metrics and per-location AUROC;
  - test pairs: `make_pairs.py --seed 0 --n_per_tile 20`, built once on the shipped-setting test graphs and reused for every test run;
  - the location bootstrap (2,000, seed 0);
  - the D042 sensitivity row;
  - "run once, report every number, no re-runs, no thresholds".
- [ ] **Step 3: Build test graphs** for the D040 graph settings: `precompute_graphs.py --final_test --cnn_ckpt checkpoints/cnn_recipe2_s42_best.pt --manifest data/processed/tile_manifest_physical_v3_test.csv --split test --out_dir data/processed/graphs_A_<tag> --stats_csv data/processed/graphs_A_<tag>/graph_stats_test.csv <budget flags>`. Then run `check_graphs.py` on each; expected: 0 bad, 0 leaky.
- [ ] **Step 4: Make test pairs** once: `make_pairs.py --split test --manifest data/processed/tile_manifest_physical_v3_test.csv --graph_dir data/processed/graphs_A_<shipped-tag> --out results/pairs/pairs_test.csv --n_per_tile 20 --seed 0`.
- [ ] **Step 5: Record** in the ledger and START_HERE. **Stop for the owner** to confirm D040 before Task 7.

### Task 7: Run the final test once (E033)

**Files:**
- Create: `scripts/run_final_test.sh` + `scripts/start_final_test_window.ps1`. Same pattern as Task 5, every call with `--final_test`, prefixes `results/tables/fp_test_*`.
- Docs: `docs/experiment_registry.md` (E033).

- [ ] **Step 1: Runner.** The stages:
  1. Corridor runs for every D040 graph setting × corridor setting (`--set test --final_test --graph_dir …`).
  2. Timing on the shipped setting.
  3. `bennu_threshold_metrics.py --final_test --ckpt checkpoints/cnn_recipe2_s42_best.pt --manifest data/processed/tile_manifest_physical_v3_test.csv --out_prefix results/tables/fp_test_bennu`.
  4. `pipeline_readout.py --split test --drop_locations "Canyon Walls_074900,Valleys_029246"`, for the settings and for the curve.

  The script refuses to start if any `fp_test_*` output already exists.
- [ ] **Step 2: Owner launches once** after the RAM check.
- [ ] **Step 3: Register E033** with every number, its CI, and the val-vs-test comparison per setting and per budget point. Write the numbers first, with no verdict wording.
- [ ] **Step 4: Stop for the owner.**

### Task 8: Numbers-first readout for the thesis

**Files:**
- Modify: `docs/drafts/thesis_text_drafts.md` (append a section), `docs/START_HERE.md`.

- [ ] **Step 1: Write the readout paragraphs**, numbers first, each citing its E-number:
  1. CNN choice: E019 → A (E035, D043), the MAE ablation (E037/E039), MOMO and the fusions (E041/E043, keep_cnn).
  2. Corridor settings on val and test (E044, E033): success, regret, length, for dist/base/safe/unc.
  3. Budget curve (E045/E046, E033): nodes per tile vs success and vs pipeline time, adaptive vs uniform at matched size.
  4. Efficiency: pipeline_s vs pixel search; the E030 1.66× A\* fact stated as measured.
  5. Every disclosure:
     - one seed;
     - val reused for every choice (L12);
     - the D042 sensitivity row;
     - the MOMO possible pretraining overlap;
     - the RAM fault and the copy tests before runs;
     - the timing machine (RTX 3060 Ti, Ryzen 5 5600X).
- [ ] **Step 2: Update `docs/START_HERE.md`** so a new reader finds the final numbers and files.
- [ ] **Step 3: Record** in the ledger. Thesis prose beyond this readout is the owner's.
