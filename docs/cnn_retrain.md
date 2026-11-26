# CNN retrain plan (v3 labels, clean train set)

> **Status 2026-10-13:** Phases 0–2b done (D013, D014, E019: new CNN accepted). Phase 3 (extra seeds) skipped by owner decision D015. Phase 4 changed by D016: rebuild graphs, node baseline, re-run MLP / reference GNN / anti-oversmoothing × 3 seeds, path test. See `START_HERE.md`.


Written 2026-10-13 for Claude Code. Execute phase by phase, in order.
Every phase ends with a **STOP** point: report results to the owner and wait for an OK before the next phase.

---

## 0. Why we are doing this (read first)

- **Decision:** D012 (decision log) pre-set that the outcome `owner_decides_full_retrain` means a full CNN retrain on v3 labels with the clean train set. E016 (registry) produced exactly that outcome.
- **Evidence (E016, val, v3 truth, same 7,823,360 pixels):**
  - Step 1: current CNN `cnn_epoch_0007.pt` scores AUROC 0.8429 on legacy truth and 0.8374 on v3 truth (Δ −0.0055).
  - Step 2 (final layer refit on v3, clean train): pooled AUROC −0.0070, but within-location AUROC rose at 5 of 7 locations: Polar_057851 +0.066 (0.325 → 0.391), Volcanic_046700 +0.025, Valleys_042016 +0.022, Dunes_022534 +0.021, Gullies_012459 +0.001; Canyon Walls_059382 −0.000, Craters_017719 −0.003.
  - Pooled vs per-location disagree because pooled AUROC mixes between-site score levels (K018). Per-location AUROC is the primary measure for this retrain.
- **What the retrain fixes:** (1) CNN trained on legacy target (risk > 0.7 on max(slope/30°, roughness/3 m)) but evaluated on v3 (slope ≥ 20° or roughness ≥ 2 m); (2) CNN trained on train DTMs later found broken (K022, D010, D011).
- **What it will NOT fix:** Polar_057851 (AUROC < 0.5 before and after the refit), small craters below DEM resolution, DTM noise speckle (K017, K023), Canyon Walls_059382 misregistration (K016). Report these as limitations.

---

## 1. Ground rules (apply to every phase)

1. **No commits, no destructive git** (`reset`, `clean`, `checkout --`, `stash`). Nothing is committed until the owner says so.
2. **Never overwrite existing files.** In particular, these must survive untouched:
   - all `checkpoints/cnn_epoch_*.pt`, `checkpoints/cnn_best.pt`, `checkpoints/mae_best.pt`, all `cnn_epoch_0007_headv3_*.pt`
   - `data/processed/cnn_train_log.csv`, `results/stage3/` (loss curve, prediction PNGs)
   - `data/processed/graphs_physical_v3/`, `data/processed/graphs_noleak_e7/`, all existing `results/tables/*`
   The current `scripts/train_cnn.py` + `configs/cnn.yaml` write to exactly those paths (`best_name: cnn_best.pt`, `periodic_name: cnn_epoch_{epoch:04d}.pt`, `log_csv: data/processed/cnn_train_log.csv`, `results_dir: results/stage3`). **Fix the output paths BEFORE any training run** (Phase 1.3).
3. **Test split is never loaded.** Train and val only. Test is used once, at the very end of the thesis, by owner instruction only.
4. **Change only two things** versus the July run: the training target (v3) and the train set (clean). Everything else (architecture, init, optimiser, LRs, schedule, loss family, augmentation, batch size, epochs, early stopping, AMP, grad clip, selection metric) stays identical. If a difference is unavoidable, stop and ask.
5. **Do not edit shared code in place if a run that uses it may be active.** Check `nvidia-smi` and running Python processes first. Prefer new flags with defaults that keep old behaviour.
6. **Log everything:** registry entries (next free E-number after E018), decision log entries (D013 onwards), known issues (next free K-number). Record seed, config, code state ("uncommitted working tree"), runtime, environment (conda env `research`).
7. **Never claim a test passed unless it ran and passed.** Run Python through `conda run -n research` (sets `GDAL_DATA`).

---

## 2. What stays fixed and what changes

| Item | July run (`cnn_epoch_0007.pt`) | Retrain |
|---|---|---|
| Architecture | DeepLabV3+ / MobileNetV3-Large (`src/models/risk_model.build_risk_model`) | same |
| Init | MAE encoder `checkpoints/mae_best.pt` (`--init mae`) | same |
| Optimiser | AdamW, weight decay 1e-4; differential LR encoder 1e-5 / decoder 1e-3 (hard-coded in `train_cnn.py`) | same |
| Schedule | 5-epoch linear warm-up → cosine to 1e-6; max 60 epochs | same |
| Early stopping / selection | patience 15, monitor `val_pr_auc` (max) | same |
| Loss | focal (α 0.75, γ 2.0) + 0.01·TV | same |
| Batch size, AMP, grad clip, workers | 8, on, 1.0, 2 | same |
| Augmentation | as in `train_cnn.py` / `src/data/augmentations.py` | same |
| **Positive pixel (target)** | `risk > 0.7` on legacy tiles (`data/processed/tiles`, `loss.hazard_threshold: 0.7`) | **v3 hazard mask** (`hazard_npy` in `tile_manifest_physical_v3_{train,val}.csv`) |
| **Train set** | all 29 train locations | **clean: exclude Volcanic_006712, Canyon Walls_067718 (D010), Canyon Walls_036307 (D011)** — confirm the exact list from D010/D011 and the E016 report (2,730 tiles dropped, 16,345 tiles / 26 locations remain) |
| Val set | 7 val locations, legacy target | 7 val locations, **v3 target** (`tile_manifest_physical_v3_val.csv`) |
| Seed | record what the July run used (check log/code); if none was set, note it | **seed 42** for the main run |

Before Phase 1, read the July run's settings from `configs/cnn.yaml`, `scripts/train_cnn.py`, `data/processed/cnn_train_log.csv` and any July log in `results/`, and list them in the Phase 1 report. If anything in the table above is wrong, stop and report.

---

## 3. Phase 0 — Pre-registration (before any code change)

Write **D013** in `docs/decision_log.md` now, before training:

- **Acceptance rule.** The retrained CNN replaces `cnn_epoch_0007.pt` as the pipeline CNN **only if** its **mean per-location val AUROC (v3 truth, 7 locations, same pixel sample as E012/E016)** is **higher** than the old CNN's on the same pixels. Otherwise keep `cnn_epoch_0007.pt` and report the retrain as an attempt.
- **Secondary (reported, not deciding):** pooled AUROC, pooled and per-location PR-AUC (with prevalence), recall at 5 % and 10 % FPR, Brier, ECE (15 equal-count bins), all with and without Canyon Walls_059382. Polar_057851 reported separately with its prevalence.
- **Tie rule:** a difference of less than 0.002 in mean per-location AUROC counts as "not higher" → keep the old CNN (simpler, already analysed).
- **Seeds:** one seed (42) decides. Extra seeds are an owner decision after Phase 2 (see Phase 3).
- **Selection caveat (disclose):** both CNNs pick their epoch on val PR-AUC and are then compared on val, so both comparisons share the same small optimism.

**STOP 0:** report that D013 is written (quote it).

---

## 4. Phase 1 — Code and safety changes (no training)

### 1.1 v3 target in training
- Add an option to `scripts/train_cnn.py` (e.g. `--target {legacy,v3}`, default `legacy` so old behaviour is unchanged) and `--manifest_train`, `--manifest_val`.
- With `--target v3`: load tiles from `tile_manifest_physical_v3_{train,val}.csv`; the positive pixel is `hazard_npy == 1`; the validity mask is `valid_npy`; image comes from `image_npy` (the manifest already points to the original image tiles). Do **not** threshold `risk_npy` for v3.
- Invalid pixels (NoData) are excluded from loss and metrics exactly as in the July run. Check how the July run masked them and keep it identical.
- The TV term operates on the predicted map as before (unchanged).
- Add a startup log line with: target mode, manifest paths, number of tiles and locations per split, positive-pixel prevalence per split.

### 1.2 Clean train set
- Add `--exclude_locations` (comma list) or read the exclusion list from a small new config key. Default: none (old behaviour).
- At start-up, assert that every excluded alias exists in the train manifest and that **no val location is excluded**. Log the number of tiles dropped per location.
- Expected: 16,345 train tiles in 26 locations (as in E016). If different, stop and report.

### 1.3 Output isolation (critical)
- Add `--run_name` (e.g. `cnn_v3clean_s42`). All outputs go to run-specific paths:
  - checkpoints: `checkpoints/cnn_v3clean_s42_best.pt`, `checkpoints/cnn_v3clean_s42_epoch_{epoch:04d}.pt`, `..._latest.pt`
  - train log: `data/processed/cnn_v3clean_s42_train_log.csv`
  - figures: `results/stage3_v3clean_s42/`
  - text log: `results/logs/cnn_v3clean_s42.log`
- Add a guard: if any target output file already exists, refuse to start (unless `--resume`).
- Keep `cnn_best.pt` / `cnn_epoch_*.pt` names reserved for the July run.

### 1.4 Seed and reproducibility
- Add `--seed` (sets Python, NumPy, torch, CUDA; DataLoader worker seeding; generator for shuffling). Log it.
- Record environment: Python, torch, CUDA, cuDNN, GPU, `cudnn.deterministic` setting (keep the July setting).

### 1.5 Tests (`tests/test_cnn_retrain.py`)
- v3 mode: on 2–3 tiles, positives in the loss equal `hazard_npy == 1` on valid pixels; legacy mode still gives `risk > 0.7`.
- Exclusion: excluded locations produce zero training samples; val unchanged; asserting on an unknown alias fails.
- Output guard: refuses to overwrite an existing checkpoint name.
- Legacy default: with no new flags, config and paths resolve to the July values (proves old behaviour is untouched).

### 1.6 Smoke run
- `--max_train_tiles 40 --max_val_tiles 21 --max_epochs 2` (add these limits if missing), run name `cnn_v3clean_smoke`.
- Check: it trains, saves only under the smoke run name, logs prevalence, writes the CSV log, val metrics compute.
- Measure **time per epoch** on the smoke subset and extrapolate to 16,345 train tiles. Also read the July log for its per-epoch time if available.

**STOP 1:** report: list of July settings (Section 2 table confirmed), code changes, all tests passed (paste the count), smoke outputs and paths, estimated full-run time. Wait for OK.

---

## 5. Phase 2 — Full training run (seed 42)

Command shape (adapt to the flags you added):

```
conda run -n research python scripts/train_cnn.py --init mae --target v3 \
  --manifest_train data/processed/tile_manifest_physical_v3_train.csv \
  --manifest_val   data/processed/tile_manifest_physical_v3_val.csv \
  --exclude_locations "Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307" \
  --seed 42 --run_name cnn_v3clean_s42 > results/logs/cnn_v3clean_s42.log 2>&1
```

- Check the GPU is free first (no GNN or other training running).
- The run uses checkpoint-every-epoch, so a power cut can resume with `--resume --run_name cnn_v3clean_s42`. If resumed, log it (RNG state may differ, as in E004).
- While it runs, do not edit `scripts/train_cnn.py`, `src/models/`, `src/data/`, `src/training/` or `configs/cnn.yaml`.

**Watch for (stop and report if seen):**
- NaN/inf loss; val PR-AUC never above its epoch-1 value; best epoch = 1; early stop before epoch 10.
- GPU out-of-memory.
- Val prevalence in the log differs from 0.154 (pixel) beyond rounding — means the wrong target or mask is used.

---

## 6. Phase 2b — Evaluation and the D013 decision (val only)

Evaluate **both** CNNs on the **same** val pixels as E012/E016 (2,048 valid px per tile, seed 0, 7,823,360 px), v3 truth:
- Old: `checkpoints/cnn_epoch_0007.pt`
- New: `checkpoints/cnn_v3clean_s42_best.pt` (epoch picked by val PR-AUC during training)

Reuse `scripts/cnn_label_mismatch.py` / `scripts/baselines_cnn.py` code paths where possible, or write `scripts/eval_cnn_compare.py`. Outputs to `results/tables/cnn_retrain_val_{pooled,per_location,diff}.csv` and `_decision.json`.

Report:

| Metric | Old CNN | New CNN | Δ |
|---|---|---|---|
| **Mean per-location AUROC (deciding)** | | | |
| Pooled AUROC [location CI] | | | |
| Pooled PR-AUC (prevalence 0.154) | | | |
| Recall at FPR 5 % / 10 % | | | |
| Brier, ECE | | | |
| Same, without Canyon Walls_059382 | | | |

Plus per-location AUROC and PR-AUC for both models, the per-location Δ, and Polar_057851 separately with its prevalence.

Also:
- Paired comparison over the 7 locations (Wilcoxon signed-rank; note the p-value floor 0.0156, K019).
- Compare to the E016 Step 2 head refit: does the full retrain beat a head-only refit at each location?
- 5 prediction panels (image | v3 label | old CNN | new CNN) for the same tiles as the label audit (Valleys_042016_r00768_c02560, Gullies_012459_r07424_c02560, Gullies_012459_r05376_c01536, Craters_017719_r08192_c02816, Craters_017719_r06400_c03584) → `results/diagnostics/cnn_retrain_panels/`.

Apply D013 mechanically and write the verdict (`accept_new_cnn` / `keep_old_cnn`) into the decision log as D014 and the registry entry.

**STOP 2:** report the table, per-location results, panels, verdict. Wait for OK.

---

## 7. Phase 3 — Extra seeds (owner decision, optional)

Only if the owner asks (e.g. if the margin is small or a reviewer-proof result is wanted):
- Train seeds 123 and 7 with identical settings, run names `cnn_v3clean_s123`, `cnn_v3clean_s7`.
- Report mean ± std of per-location AUROC over 3 seeds against the old CNN.
- **Downstream always uses the single seed-42 model** (pre-set here so the choice is not made after seeing seeds): seeds only measure how stable the result is.

---

## 8. Phase 4 — Downstream rebuild (only if D014 = accept_new_cnn)

Each step writes to NEW directories/files and ends with a short report. Order matters: each step uses the previous one.

| Step | What | Why | Rough cost |
|---|---|---|---|
| 4.1 | **Rebuild graphs** for train + val with the new CNN: `scripts/precompute_graphs.py --cnn_ckpt checkpoints/cnn_v3clean_s42_best.pt --manifest ...v3_{train,val}.csv --out_dir data/processed/graphs_v3cnn/` (`use_target_for_slic=False`, valid-only node labels). Exclude the D010/D011 train locations. Then `scripts/check_graphs.py`. | SLIC cuts and node features come from the CNN map | ~4 h (scaled from E001's 334 min for 32k graphs; measure on 50 graphs first) |
| 4.2 | **Node baseline** (superpixel mean of new CNN map) on val: AUROC, PR-AUC, per location | New bar for every node model | minutes |
| 4.3 | **Node models, 3 seeds each:** MLP, reference GNN, anti-oversmoothing GNN (same configs as E017) on `graphs_v3cnn` | Keeps the negative-result chapter on the final CNN; 9 runs, not 18 | ~9 × 85 min ≈ 13 h |
| 4.4 | **Path test (E015 design):** same `results/pairs/pairs_val.csv`; oracle unchanged (true map); superpixel planner on true map, baseline, best node model. If any pair's start/goal now fall in the same superpixel, drop that pair for **all** methods and report how many | Updated 0.318 / 0.300 numbers for the new graphs | ~30 min |
| 4.5 | **Uncertainty** (E010 design): seed ensemble of the 3 anti-oversmoothing models vs MC dropout; ECE, AUSE, per-location correlation | Uncertainty chapter on the final models | minutes |
| 4.6 | **Threshold rule** (E013) and **slope-limit sensitivity** (E014: 15/20/25/30°) at node level | Methods table and robustness | ~10 min each |

Old results (E005–E018) stay in the registry as the "July CNN" record; the thesis reports the new ones as main results and states that the pipeline CNN was retrained (D013/D014).

**STOP 4:** after 4.1 (graphs check), after 4.3 (node table), and after 4.6 (all done).

---

## 9. If D014 = keep_old_cnn

- Keep `cnn_epoch_0007.pt` and all existing graphs/results.
- Thesis sentence: "Retraining the CNN on the final label rule and a cleaned training set (D013/D014) did not improve mean per-location val AUROC (old X, new Y), so the original CNN was kept."
- Go directly to Way 2 (edge costs on touching superpixels), starting with its true-map ceiling check.

---

## 10. After this plan: Way 2

Way 2 (GNN predicts edge costs between touching superpixels) starts only after Phase 4 (or Phase 9). Its first step is the true-map ceiling check with four planners (KNN graph node-mean; touching edges node-mean; touching edges with worst true hazard along the crossing; corridor + pixel A*). Specified separately.

---

## 11. Thesis disclosure checklist (write these lines as results come in)

- [ ] The CNN was retrained on the final hazard rule (slope ≥ 20° or roughness ≥ 2 m) after a pre-registered check (D012, E016) — or kept, with numbers (Section 9).
- [ ] Three train locations with broken DTMs were excluded (Volcanic_006712, Canyon Walls_067718, Canyon Walls_036307; D010/D011).
- [ ] Per-location AUROC is the primary CNN measure because pooled AUROC is inflated by location mix (location-prevalence baseline alone scores 0.769, K018).
- [ ] Polar_057851 is reported separately (AUROC below 0.5; ice albedo hypothesis, unconfirmed).
- [ ] Canyon Walls_059382 is misregistered by ~15 px (K016); results given with and without it.
- [ ] Labels miss hazards smaller than the DEM's effective resolution (small craters, rocks under ~40 cm), and contain DTM-noise speckle near the slope limit (K017, K023).
- [ ] Only 7 val locations; Wilcoxon p-value floor 0.0156 (K019).
- [ ] Label audit: the owner reviewed 5 tiles and 3 locations (`results/diagnostics/label_audit/audit_owner.csv`); the remaining tiles were screened by an AI-assisted visual check (`audit_claude_assessment.csv`).
- [ ] Test split was viewed during earlier development (E005 and before); final settings were fixed on val.

---

## 12. One-page checklist

- [ ] Phase 0: D013 written (acceptance rule) — STOP
- [ ] Phase 1: July settings listed; `--target v3`, `--exclude_locations`, `--run_name`, `--seed` added with old-behaviour defaults; output guard; tests pass; smoke run; time estimate — STOP
- [ ] Phase 2: full seed-42 run, GPU free, no shared-code edits during the run
- [ ] Phase 2b: old vs new on E012 pixels; D013 applied; D014 + registry entry — STOP
- [ ] Phase 3 (optional): seeds 123, 7
- [ ] Phase 4 (if accepted): graphs → node baseline → 9 node runs → path test → uncertainty → thresholds/sensitivity — STOPs after 4.1, 4.3, 4.6
- [ ] Phase 9 (if rejected): document, keep old CNN
- [ ] Then Way 2
