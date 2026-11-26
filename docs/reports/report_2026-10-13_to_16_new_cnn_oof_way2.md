# Report 2026-10-13 → 2026-10-16: new CNN graphs, leak checks, Way 2 ceiling, OOF refit, GNN rerun

Plain summary of everything done in this block of work, what each step found, and what it means.
Detailed rows: `docs/experiment_registry.md` E020–E025; decisions `docs/decision_log.md` D015–D025;
issues `docs/known_issues.md` K028–K031. All numbers are on the **val split** (7 locations); the test
split was not touched.

---

## 1. The question this block tried to answer

Earlier work (E017/E018) showed that the GNN does **not** beat the CNN it builds on: node AUROC GNN
0.9187 vs "CNN score alone" baseline 0.9208, and a plain MLP (no graph) did as well as every GNN.
This block tested the three most likely reasons, one at a time:

1. **Old CNN** — maybe the July CNN was the bottleneck → rebuild graphs with the retrained CNN (E019).
2. **Leak** — maybe the GNN learned to "just copy the CNN" because on train tiles the CNN is unrealistically
   good (it was trained on them) → measure that (R2), then fix it with out-of-fold CNNs (OOF).
3. **Graph abstraction** — maybe a superpixel graph cannot represent good paths at all → measure the
   ceiling with the *true* hazard map (Way 2, W0).

## 2. What was done, in order

| # | Step | Entry | Result in one line |
|---|---|---|---|
| 0 | Logged D015 (no extra CNN seeds) and D016 (rerun node comparison on new CNN) | D015, D016 | — |
| 1 | Rebuilt train + val graphs with the new CNN `cnn_v3clean_s42_best.pt` (D010/D011 broken-DTM locations excluded) | E020 | 16,345 train + 3,820 val graphs, 0 failed, mean 197.5 nodes (val) |
| 2 | Node baseline (CNN score alone) on the new val graphs | E021 | Pooled AUROC 0.9099 (old CNN 0.9208); mean per-location AUROC 0.902 (old 0.900); per-location PR-AUC 0.440 (old 0.491) |
| 2a | K028 check: why Valleys PR-AUC dropped (map or partition?) | E022 | It is the **new CNN map**, not the superpixels (Valleys PR-AUC 0.600 → 0.336, map effect dominant) |
| 2b | R1 leak guard: `build_graph` defaulted to placing superpixels from the DEM truth | D017, K029 | Default changed to False + `check_graphs.py` assertion; existing graphs were clean (0 leaky) |
| 2b | R2: is the CNN much better on train than val? Rule fixed in advance (D018) | E023, D019 | **Fired**: mean per-location AUROC train 0.854 vs val 0.722 (gap +0.132 > 0.03) |
| W0 | Way 2 ceiling: plan on graphs using the TRUE hazard map | E024, D021–D023 | Graph paths reach 0.32–0.41 hazard-free success vs pixel oracle 0.715; corridor refinement recovers 0.70–0.71 |
| 3 | OOF CNN refit: 4 CNNs, each blind to ¼ of the train locations; every train graph rebuilt with the CNN that never saw it | E025, D020 | 4 folds done (best val PR-AUC 0.523 / 0.566 / 0.560 / 0.568; full CNN 0.573); 16,345 OOF train graphs, 0 failed, 0 leaky |
| 3 | R2 repeated on the OOF maps | E025 | Gap **closed**: train 0.683 vs val 0.722 (gap −0.039) |
| 3 | D016 GNN rerun on the OOF graphs (planned 9 runs) | E025, D025 | First run (GNN, seed 42): best val AUROC **0.9106** vs CNN-alone **0.9099** → no gain. **Stopped after 1 of 9 runs** (owner decision) |

## 3. Findings

### F1 — The new CNN does not help the graph stage
At node level the retrained CNN is about the same as the July CNN (mean per-location AUROC 0.902 vs 0.900),
worse in PR-AUC (0.440 vs 0.491). The drop is a property of the new CNN's map (E022), not of the graph.

### F2 — The leak was real, and the OOF refit removed it
| CNN map the GNN trains on | train | val | gap |
|---|---|---|---|
| Full CNN (saw the train tiles) | 0.854 | 0.722 | +0.132 |
| OOF fold CNNs (never saw the tile's location) | 0.683 | 0.722 | −0.039 |

(mean per-location pixel AUROC; D018 rule threshold 0.03.)

### F3 — Removing the leak did not make the GNN better
| | val AUROC (pooled) |
|---|---|
| CNN score alone, same val graphs | 0.9099 |
| GNN trained on OOF graphs, best of 100 epochs (epoch 46) | 0.9106 |

Training loss stayed flat at ~0.32 from epoch 3 to 100; val AUROC wandered 0.900–0.910. Same pattern as the
leaky E017 runs (GNN − baseline ≈ −0.002 to −0.004 there, +0.0007 here). Only one seed and only pooled AUROC
were measured (per-location and path evaluation were not run, because the runs were stopped).

**Interpretation (hypothesis, consistent with all three results):** the limit is the *information per node*.
Each superpixel carries 11 summary features; once the CNN's own score is one of them, the neighbours'
summaries add almost nothing for "is this node hazardous". A more elaborate GNN cannot add information that
is not in its input. This also explains why the MLP equals the GNN (E018).

### F4 — The graph itself limits path quality (W0)
With the **true** hazard map (no CNN, no GNN error at all), hazard-free success is:

| planner | success | gap to oracle recovered |
|---|---|---|
| pixel oracle (8-connected) | 0.715 | — |
| (i) current KNN graph, node means | 0.320 | 0 |
| (ii) touching-only edges | 0.347 | 0.07 |
| (iii) touching + true crossing cost | 0.411 | 0.23 |
| (v) portal routing | 0.411 | 0.23 |
| corridor: graph path → pixel search inside it | 0.701–0.707 | ≈ 0.98 |

61 % of the stored KNN edges connect superpixels that do not touch, so graph paths "jump" over terrain.
Better edge costs (Way 2) recover at most a quarter of the gap, so G0 failed (D022/D023). Using the graph to
pick a **corridor** and refining inside it reaches the oracle almost exactly.

### F5 — What this means for the thesis
- **Dead claim:** "the node-level GNN predicts hazards better than the CNN". Tested with the old CNN, the new
  CNN, leaky and leak-free training; it does not hold. This is a clean, reportable negative result.
- **Dead claim:** "better edge costs on the superpixel graph" (Way 2) as the main contribution (G0 failed).
- **Live direction:** the graph's value is as a **search-space reducer** — graph path → corridor → pixel
  refinement reaches oracle quality with the true map (F4). The next step is to train the GNN for that job
  (predict which superpixels lie on the optimal path between a given start and goal), where neighbourhood
  structure is actually needed. This keeps the graph at the centre of the method. See
  `docs/research/GNN rover planning improvements.md` (P0–P4).

## 4. Problems along the way (and fixes)

| When | Problem | Fix | Entry |
|---|---|---|---|
| 10-13 | CNN fold 0 crashed twice from Windows memory pressure | Retry-with-resume loops in the launchers; nothing runs beside CNN training | K030 |
| 10-13 | Session ended → background jobs died (~27 h lost) | Pipeline restartable stage by stage | K030 |
| 10-14 22:04 | Power cut | Checkpoint/graph saves made atomic (`src/utils/atomic_save.py`, tests 3/3); resumed graph builds no longer overwrite their stats table | K031 |
| 10-15 00:35 | Restart refused: leftover files from a run that never saved an epoch | Launcher moves such leftovers to `results/logs/crashed/` | K031 |
| 10-15 01:50 | Blue screen (bugcheck 0x7E, likely a driver; dump not analysed) | Resumed from epoch 5 | K031 |
| 10-15 ~19:40 | Second power cut during graph building | Resumed; partial graph left as `.tmp`, rebuilt | K031 |
| 10-15 21:00 | Claude Terminal panel reset killed the run | Pipeline moved to its own window: `scripts/start_oof_pipeline_window.ps1` | K031 |

Note: resumed runs do not restore the random-number state, so a resumed fold is not bit-identical to an
uninterrupted one (logged by `train_cnn.py`).

## 5. Code added or changed (all uncommitted)

- `scripts/precompute_graphs.py` — opt-in `--exclude_locations`, `--include_locations`, `--stats_csv`,
  `--num_shards/--shard_index`; atomic graph writes; `_resumeN.csv` stats on resumed builds.
- `src/graph/graph_builder.py` — `use_target_for_slic` default False (leak guard); `scripts/check_graphs.py`
  leak assertion.
- `scripts/train_cnn.py`, `scripts/train_gnn.py` — atomic checkpoint writes (contents unchanged).
- New: `src/utils/atomic_save.py`, `src/graph/touching.py`, `src/planning/theta_star.py`,
  `scripts/k028_partition_check.py`, `scripts/r2_cnn_train_val_gap.py`, `scripts/make_oof_folds.py`,
  `scripts/way2_ceiling.py`, `scripts/run_oof_cnn.sh`, `scripts/run_oof_pipeline.sh`,
  `scripts/start_oof_pipeline_window.ps1`.
- New tests: `tests/test_leak_guard.py` 3/3, `tests/test_touching.py` 8/8, `tests/test_theta_star.py` 5/5,
  `tests/test_atomic_save.py` 3/3.

## 6. What is kept, what was deleted

**Kept (needed):**
- `checkpoints/cnn_v3clean_s42_best.pt` (new CNN), `cnn_v3clean_oof_f{0..3}_s42_best.pt` (fold CNNs),
  `cnn_epoch_0007/0010/0036.pt` (July CNN), all earlier GNN/MLP checkpoints, `gnn_v3oof_s42.pt` (+ `_latest`).
- `data/processed/graphs_v3cnn/` (new-CNN graphs) and `data/processed/graphs_v3cnn_oof/` (11 GB, leak-free
  train graphs; needed to train the corridor GNN without the same leak).
- All result tables and logs, including the negative ones (they are the evidence for F1–F5).

**Deleted (D024, D025; ~26 GB):** per-epoch CNN checkpoints of the new CNN, the 4 folds and the July run
(except 0007/0010/0036); smoke-test checkpoints and output folders; the aborted `gnn_v3oof_s123` run
(1 epoch); per-epoch checkpoints of `gnn_v3oof_s42`.

**Not run (stopped by owner, D025):** D016 runs 2–9 (GNN seeds 123/7, MLP ×3, anti-oversmoothing GNN ×3)
and the E018-style evaluation (per-location node metrics, path metrics, uncertainty) of the OOF runs.
Consequence: F3 rests on one seed and pooled AUROC only.

## 7. Next steps (proposed, not started)

1. **P0 (cheap, CPU):** pixel A* and graph-corridor + pixel refinement on the *CNN* map (not the true map),
   with a runtime breakdown — shows whether the corridor idea survives CNN errors.
2. **P1:** write the corridor-GNN plan with pass/fail rules fixed in advance (decision log first).
3. **P2:** train the GNN to predict the start/goal-conditioned corridor on `graphs_v3cnn_oof`.
4. Owner actions still open: confirm the `[owner confirm]` thresholds, decide the Way 2 framing, commit the
   working tree.
