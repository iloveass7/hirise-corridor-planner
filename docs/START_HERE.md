# START HERE — PA-GNN project status and next steps

Last updated: 2026-10-13 (handoff after the planning/review conversation).
Read this file first in any new Claude Code session. It points to everything else.
All numbers below are on the **val split** unless stated; the test split has not been used since E005.

---

> **Status 2026-11-08:** FINAL TEST DONE (E033, frozen protocol D040, run once; unc shard 4 resumed after an out-of-memory stop, same commands). Base: ours 0.329 hazard-free success vs full-map pixel search 0.331, straight line 0.274, oracle 0.716; corridor search 3.3× faster than full-map search. Supervisor summary `docs/reports/results_summary_2026-11-08.pdf` (`scripts/make_results_pdf.py`); paper figures/tables `scripts/paper_figures.py`. Test D042 map-metrics row: K036. No more experiment runs; next is writing.
>
> **Status 2026-11-01:** D043 owner call: candidate A (`checkpoints/cnn_recipe2_s42_best.pt`, mean per-location val AUROC 0.7813) is the pipeline CNN; B logged as E039 (ablation). MOMO plan started (D045 written; E040 probe not run); graphs / SLIC / corridor / paths wait for the E043 ensemble decision.
>
> **Status 2026-10-31:**
> - Three fix plans in `docs/superpowers/plans/`: `2026-10-31-cnn-fix.md`, `2026-10-31-mae-fix.md`, `2026-10-31-momo-integration.md`. Pre-run checks: `2026-10-31-plan-verification.md`.
> - **D043 adopted** (CNN recipe v2; lifts D015 for this attempt). Candidates A (ImageNet init) and B (MAE v2 init, by 2026-11-12). Tie margin 0; the owner makes the final call before D040.
> - Execution: subagent-driven. **Code is complete and final-reviewed for the CNN plan (Tasks 2–10) and the MAE plan (Tasks 1–5, 7); 210 tests pass (CPU). Nothing has been trained.** D044 and K035 are logged.
> - **Next (owner-run, in order):**
>   1. `python scripts/aux_grad_balance.py --out_json …` → append r and λ to D043.
>   2. E019 self-check (CNN plan, Task 8 Step 6).
>   3. E035 via `scripts/start_cnn_recipe2_window.ps1` (CR2_AUX_WEIGHT=λ).
>   4. MAE smoke + timing, then E037 via `scripts/start_mae_v2_window.ps1`.
>   5. Probe E038.
>   6. E039 (CR2_INIT=mae) by 2026-11-12.
>   7. CNN plan Task 11 owner call.
> - Progress ledgers: `.superpowers/sdd/2026-10-31-*/progress.md`.
> - MOMO (D045 + amendments): code done and reviewed 2026-11-01. Owner runs E041 (`scripts/start_momo_window.ps1`), then A's graphs + corridor reference, then Task 9 (3 deciding fusions + MOMO alone + disagreement) and Task 10 (paths).
>
> **Status 2026-10-30 (final-month plan `docs/superpowers/plans/2026-10-29-final-month-plan.md`; ledgers in `.superpowers/sdd/`):**
> - **Done (val only):**
>   - Step 0 best-of-K ceiling: E029 / D033.
>   - Pixel A\* baseline: E030 / D035. `no_astar_efficiency_claim`, R = 1.66×. Report `docs/reports/report_astar_p0c.md`. **Final system with compiled A\* (2026-11-25, D050, E054 val / E055 test):** R = 1.58× [1.50, 1.68] on test; compiled full-map A\* (10.0 ms) beats the shipped MCP corridor (12.0 ms), corridor A\* 6.1 ms; break-even 29 routes per tile.
>   - Idea B, map quality vs path safety: E031 / D037. Report `docs/reports/report_map_quality_b.md`.
>   - **GNN corridor judge:** E032 / D039, `judge_fail`. The judge gains +0.008 [+0.000, +0.015] hazard-free success over the normal corridor, below the +0.02 bar and no better than a fixed cautious setting. Report `docs/reports/report_corridor_judge.md`.
>   - **Hazard buffer / conformal margin (idea A):** E034 / D041, descriptive. The train-chosen buffer (t 0.5, r 2 px) leaves val success at 0.388 (Δ +0.0003 [−0.0004, +0.0011]). The calibrated margin (t 0.3, r 16 px) covers ≥ 0.5 of hazard pixels at 7/7 val sites but marks 68 % of the tile and lowers success to 0.361 (Δ −0.026 [−0.052, −0.008]). Coverage 0.7 and 0.9 could not be calibrated. Report `docs/reports/report_hazard_buffer.md`.
> - **Also 2026-10-30:** CNN code review `docs/review_cnn.md` + `docs/cnn_red_flags.md` (C1/C2: the MAE stage left the encoder at ImageNet weights); test-site alignment check K034 / D042 (two misregistered test sites → sensitivity row); scoping literature review `docs/research/lit_review_2026-10-30/review.md`.
> - **Next:**
>   - Write D040, the descriptive test protocol. Arms include `none`, `P_best` and `P_cal(0.5)` from E034, plus the D042 sensitivity row.
>   - Then the final test run (E033), once. Its protocol is descriptive: no new pass/fail bars.
>   - Open owner decision: whether to run one pre-registered CNN-fix experiment on val before the test. It conflicts with D015 and is not approved.
> - **Owner wording preference:** results are written number first, with the threshold as context. No new data sources.
> - Nothing committed (owner: no commits).

> **Update 2026-10-13 (external review):** `way2_edge_costs.md` is now **v2** (v1 archived in `archive/way2_edge_costs_v1.md`; Appendix S lists corrections checked against the code). Two checks now come before the D016 node runs and W0: **W-1** (label-free graph assertion + default change) and **W1b step 1** (CNN train-vs-val shift; OOF CNN maps and OOF train graphs only if the pre-set rule fires). W0 gains portal routing (G-P), an 8-grid planner and Theta*; H4 gains three controls (M-mlp-nodes, M-pool, M-gbdt).

> **Status 2026-10-13 evening (Claude Code session, owner away; decisions delegated):**
> - Done: D015/D016 logged; graphs rebuilt with the new CNN → `graphs_v3cnn` (E020); node baseline (E021); K028 map-vs-partition check (E022: the node PR-AUC drop is a map effect); R1 leak guard (D017, K029); R2 fired (D018 → D019: train-vs-val AUROC gap +0.132) → owner chose OOF refits; OOF protocol D020 (folds `results/tables/oof_cnn_folds.csv`).
> - **W0 done (E024): G0 FAILS** (gap(iii) 0.231 < 0.25, CI 0.148–0.381) → learned edge models not trained (D022; reconciled with plan v2 in D023). Corridor + pixel A* recovers 96–98 % of the gap on the true map. Owner decides the Way 2 framing.
> - **Running (unattended):** `bash scripts/run_oof_pipeline.sh` → 4 OOF CNN folds → OOF train graphs `graphs_v3cnn_oof` → check_graphs → R2 on OOF maps → 9 D016 node runs. Restartable; log `results/logs/run_oof_pipeline.console.log`. ~30 h total. K030: run nothing else on this machine while it trains (one OOM crash already).
> - Still to do after the pipeline: evaluate D016 like E018; deferred W0 items (grid8 planner, Theta* subsample, W-1 assertion on graphs_physical_v3).

## 1. What the project is now (one paragraph)

Orbital-imagery-to-rover-path pipeline on Mars HiRISE: CNN hazard map (DeepLabV3+/MobileNetV3, MAE-pretrained) → adaptive SLIC superpixel graph → GNN → A* planning, evaluated against a pixel-level oracle on the true DEM-derived hazard map. **Scope:** Mars only ("shown on Mars HiRISE; hazards defined in physical units, so the pipeline can be set up for another body's imagery"). Moon/Jovian moons are future work; do not claim "any planet". **Thesis novelty now lives in Way 2:** the GNN predicts **edge costs between touching superpixels** for the planner (plan: `docs/way2_edge_costs.md`). The node-level GNN ("GNN refines the CNN map") is a documented negative result.

---

## 2. Where things stand

### Done and documented
| Area | Result | Records |
|---|---|---|
| Hazard rule | One rule everywhere: slope ≥ 20° OR roughness ≥ 2.0 m (v3). NoData excluded from labels. | D001–D007, K001, K002, `thresholds_table.md` |
| A* heuristic bug | Old heuristic was in pixels while edge costs were normalised: overestimated ~166× (median), optimal on 4/50 graphs. Admissible heuristic: 50/50. Paths: success +1 pt, ~10 % fewer hazard pixels. | K007, E007, E008 |
| Evaluation design | 20 start–goal pairs/tile (`results/pairs/pairs_val.csv`), pixel-level oracle, DEM-based hazard crossing | K010, E008, E015 |
| **Oracle path test (key finding)** | Hazard-free success: oracle 0.715, superpixel planner on the TRUE map 0.318, CNN baseline 0.300, GNN 0.303. ~95 % of the gap comes from planning on superpixels, not from map quality. | E015, K020 |
| Node-level GNN (negative result) | 6 variants × 3 seeds: none beats the superpixel mean of the CNN map (0.9208); MLP without message passing ties every GNN; anti-oversmoothing is the only fix that helped (to "level"). Dunes-only per-site gain flagged. Paths unchanged. | E009, E017, E018, D009 |
| Uncertainty | Seed ensemble beats MC dropout (ECE 0.029 raw vs baseline 0.233); uncertainty penalty does not improve paths; per-site uncertainty vs error correlation −0.89 (7 sites: "consistent with", not proof) | E010, E018, K011, K015 |
| CNN audit | Pixel AUROC 0.837 pooled, but location-prevalence alone gives 0.769 → use per-location AUROC. Canyon Walls_059382 misregistered ~15 px; 3 broken train DTMs; DTM facets and slope speckle in labels. | E011, E012, K016–K018, K021–K023 |
| Thresholds / sensitivity | Decision threshold by recall-0.90 rule; GNN-vs-baseline conclusion holds at 15/20/25/30° | E013, E014, D008 |
| CNN label-mismatch check | Pre-registered; outcome `owner_decides_full_retrain` | D012, E016 |
| **CNN retrain** | `checkpoints/cnn_v3clean_s42_best.pt` (v3 labels, clean train set, seed 42) **accepted** as pipeline CNN by pre-set rule: mean per-location AUROC 0.691 → 0.722. Caveats: gain mostly Polar (0.325 → 0.557); Gullies dropped (0.791 → 0.647, unexplained); one seed; Wilcoxon p 0.30. | D013, D014, E019, K027 |
| Literature check for Way 2 | Closest competitor SuReNav (ICRA 2026, node costs, urban). Edge-cost GNN on superpixels from orbital imagery: not found in ~75 sources. | `research/GNN_directions_prior_work.md` |
| Label audit | Owner reviewed 5 tiles + 3 locations (`results/diagnostics/label_audit/audit_owner.csv`); the other 45 tiles have an AI-assisted assessment (`audit_claude_assessment.csv`). State it this way in the thesis. | K023 |

### Decided in conversation but NOT yet in the decision log — log these first
- **D015 — no extra CNN seeds.** The CNN is an input, not the thesis contribution; the oracle test shows map quality is not the main path bottleneck; single-seed result disclosed with the Polar dependence and the Gullies drop (K027). D014 stands.
- **D016 — re-run the node-level comparison on the new CNN.** After rebuilding graphs from `cnn_v3clean_s42_best.pt`, re-run MLP, reference GNN and anti-oversmoothing GNN with the SAME configs and seeds as E017 (42/123/7; 9 runs). Report ALL runs; the new-CNN table becomes the main node-level result whether better or worse than E017/E018. Residual / edge-feature / soft-target variants only if the GPU is idle. Purpose: one CNN throughout the thesis.

### Not done yet
1. Rebuild train+val graphs from the new CNN → `data/processed/graphs_v3cnn/` (~4 h GPU).
2. Node baseline on the new graphs; 9 node runs (~13 h GPU); E015-design path test on the new graphs.
3. **Way 2** (W0 → W9 in `docs/way2_edge_costs.md`).
4. Final test run (once, after commit, owner instruction only).
5. **Nothing is committed.** 144 files are uncommitted since commit 6ccd0d7. Commit before Way 2 starts (owner decision; see §6).

---

## 3. What to do next, in order

| # | Where | Step | Stop point |
|---|---|---|---|
| 0 | decision log | Write D015 and D016 (text in §2) | — |
| 1 | GPU | Rebuild graphs (`docs/cnn_retrain.md` Phase 4.1, output `graphs_v3cnn`) → `check_graphs.py` | report |
| 2 | CPU | Node baseline on new graphs (Phase 4.2) | — |
| 3 | GPU | 9 node runs (D016) → evaluate like E018 (node + path metrics) | report table |
| 3' | CPU, in parallel with 3 | Way 2 **W0** ceiling check → gate G0; then W1 (edge labels/features), W2 (non-learned baselines), W3 (λ on train pairs). **New files only** while step 3 trains. | report after W0 |
| 4 | GPU | Way 2 **W4** (learned edge models, 3 seeds) → **W5** decision (gate G1) | report |
| 5 | both | W6 ablations, W7 edge uncertainty (optional), W8 runtime | report |
| 6 | owner | Commit; then W9 test run once | — |

### Paste this as the first message of the new Claude Code session
```
Read docs/START_HERE.md, then docs/way2_edge_costs.md and docs/cnn_retrain.md (Phase 4 only).
Follow the rules in START_HERE §5. Do these in order and stop after each STOP point:
0. Write D015 and D016 into docs/decision_log.md exactly as described in START_HERE §2.
1. Phase 4.1: rebuild train+val graphs with checkpoints/cnn_v3clean_s42_best.pt into
   data/processed/graphs_v3cnn/ (D010/D011 locations excluded); time 50 graphs first; run
   check_graphs.py. STOP and report.
2. Phase 4.2: node baseline on val (pooled + per-location AUROC/PR-AUC).
2b. way2_edge_costs.md W-1 (label-free assertion on graphs_v3cnn, default change) and W1b step 1
   (CNN train-vs-val shift; pre-set rule logged first). If the rule fires, STOP and ask before OOF CNN refits.
3. D016: 9 node runs (MLP, reference GNN, anti-oversmoothing; seeds 42/123/7; same configs as
   E017) on graphs_v3cnn, then evaluate like E018 (node + path metrics, same pairs).
   While they train on the GPU: Way 2 W0 (true-map ceiling check) on the CPU, NEW files only.
   STOP after W0 with the G0 gate verdict, and after the 9-run table.
```

---

## 4. Thesis story (owner, 2026-11-06; supersedes the earlier Way 2 / GNN framing)

**Problem.** Long-range rover routes on Mars are planned on Earth from orbital images and sent up once per sol (Deep Space Network, direct or via Mars orbiters, a few contacts per sol), so the rover waits for the daily plan. Onboard local navigation (ENav, stereo cameras) only sees tens of metres and can get stuck in local minima / dead ends.

**Goal.** Onboard long-range planning: the rover gets an orbital HiRISE tile and a goal, runs a lightweight hazard CNN and a cheap planner itself, and drives autonomously. The orbital route is the global guide for large-scale hazards (DEM scale: slope >= 20 deg or roughness >= 2.0 m); the rover's own sensors handle sub-metre hazards (rocks < 40 cm).

**Constraints that motivate the design.** Weak radiation-hardened compute (RAD750, 110-200 MHz; NASA HPSC in development) and scarce power (MMRTG about 110 W), hence a small model and reduced search.

**Pipeline.** HiRISE tile -> DeepLabV3+/MobileNetV3 hazard CNN (candidate A, 11.7 M parameters; existing architecture, so do not give the CNN a new-model name) -> adaptive SLIC superpixel graph (about 170 nodes) -> coarse route -> 1-ring corridor (about 19 % of the tile) -> pixel search inside the corridor. Scored against a pixel oracle on the DEM-truth hazard map.

**Contributions (claim only what the numbers back).**
1. Evaluation: a learned orbital hazard map scored by the hazard-free success of planned routes against DEM truth, with the gap split into map error and planning-abstraction loss. Not found in the 2026-10-30 scoping review; a full literature review is needed before writing "to our knowledge".
2. Lightweight pipeline: the corridor matches full-map search on the same map (0.386 vs 0.388, E019 val) while searching about 19 % of the tile, and is 1.76x faster per route than pixel A* once the graph exists (E030), so it pays off when the rover replans many times on one tile. End-to-end timing for CNN A comes from E046.
3. Adaptive vs uniform superpixel budget at matched node counts (E045, pending).
4. Reporting rule (owner, 2026-11-06): the paper reports the final pipeline against baselines only (straight line, full-map pixel search, pixel A*/Dijkstra timing, uniform superpixels at matched size, oracle on the true map). No development history: earlier CNNs, MAE, GNNs and hazard buffers stay out unless an analysis paper is written later (owner, 2026-11-25: the MOMO comparison IS included in Paper 1 §7.1.2, and the results are in three parts: hazard map, corridor, route success). Still disclosed: settings chosen on val, one seed, the D042 sensitivity row, and that the test split was viewed early (E005). The name "PA-GNN" must not imply a GNN in the final system.

**Open points and limits (state them).** On E019 val the planned route crosses a large-scale hazard on 0.614 of pairs vs 0.674 for the straight line (oracle 0.285): the remaining error is the CNN map, and the CNN A run (E044) has to show the improvement; report the straight line as a baseline. Not timed on rover-class hardware; no energy measurement (an operation count per tile is possible without new data). One seed; val reused for every choice; D042 sensitivity row.

### Disclosure checklist (must appear in the thesis)
- [ ] CNN retrained once (seed 42) on the final label and clean train set by a pre-registered rule (D013/D014); gain mostly at Polar; Gullies dropped (K027); single seed (D015).
- [ ] Three train locations with broken DTMs excluded (Volcanic_006712, Canyon Walls_067718, Canyon Walls_036307; D010/D011).
- [ ] Per-location AUROC is primary; pooled AUROC inflated by location mix (K018).
- [ ] Polar_057851 reported separately (very low hazard share; below or near 0.5 AUROC).
- [ ] Canyon Walls_059382 misregistered ~15 px (K016): results with and without it.
- [ ] Labels miss hazards below DEM effective resolution (small craters, rocks < 40 cm) and contain DTM-noise speckle near 20° (K017, K023); roughness not detrended (K021); mixed 1 m / 2 m DEMs (K003).
- [ ] Only 7 val locations; Wilcoxon floor p = 0.0156 (K019).
- [ ] Label audit: owner reviewed 5 tiles + 3 locations; the rest AI-assisted.
- [ ] Test split viewed during earlier development (E005 and before); final settings fixed on val.
- [ ] The July CNN's epoch-7 checkpoint was not its own run's best (K025) — relevant only to the historical record.
- [ ] Rover reference: NASA Perseverance — 3 m long, 2.7 m wide, 52.5 cm wheels, drives over rocks up to 40 cm, designed for 45° tilt, drivers avoid > 30° (https://science.nasa.gov/mission/mars-2020-perseverance/rover-components/). The 20° limit cites Ono et al. (D007); verify both citations before use.

---

## 5. Rules for every Claude Code session (unchanged from the fix plan)
1. No commits and no destructive git (`reset`, `clean`, `checkout --`, `stash`) unless the owner asks.
2. Never overwrite existing checkpoints, graphs, tables or logs; new run names only.
3. Val only for development; test once at the very end by owner instruction.
4. Pre-set decision rules go into the decision log BEFORE the experiment they govern.
5. Log every run in `experiment_registry.md` (next: E020), every decision in `decision_log.md` (next: D015), every bug in `known_issues.md` (next: K028).
6. Do not edit code that a running GPU job imports; add new files instead.
7. Learned models: 3 seeds (42/123/7), mean ± std, per-location deltas, location bootstrap CIs, Wilcoxon (floor 0.0156).
8. Run Python with `conda run -n research` (sets GDAL_DATA). Never claim a test passed unless it ran and passed.
9. Verify every citation's metadata from a real source before it goes into the thesis (CLAUDE.md).

---

## 6. Commit (owner action, recommended now)
Everything since 6ccd0d7 (144 files: label rule, heuristic fix, evaluation scripts, retrain code, docs) is uncommitted. A commit gives every E-number a code version and protects the work. Suggested: review `git status`, then commit with a message such as "v3 labels, admissible A*, oracle evaluation, node ablation, CNN retrain (E006–E019)". Large data/checkpoints should stay out of git (check `.gitignore` first).

---

## 7. Document map
| File | What it is | Status |
|---|---|---|
| `docs/START_HERE.md` | This file | current |
| `docs/README.md` | Full docs index (reorganised 2026-11-27: reports in `docs/reports/`, superseded docs in `docs/archive/`; moves listed in `docs/archive/reorg_2026-11-27.md`) | current |
| `docs/way2_edge_costs.md` | Way 2 plan **v2** (W-1, W0–W9, gates G-1/G0/G0b/G1; Appendix S = code-checked corrections) | **next plan** |
| `docs/archive/way2_edge_costs_v1.md` | Way 2 plan v1 + Revision 1 | superseded |
| `docs/cnn_retrain.md` | CNN retrain plan | Phases 0–2b done (E019); Phase 3 skipped (D015); Phase 4 changed by D016 |
| `docs/archive/fix_plan_for_claude_code.md` | Original fix plan (Phases 0–6) | historical; mostly done (E006–E018) |
| `docs/research/GNN_directions_prior_work.md` | Literature report: Way 1a/1b/2 scores, SuReNav etc. | reference |
| `docs/experiment_registry.md` | E001–E019 | living |
| `docs/decision_log.md` | D001–D014 (+ D015/D016 to add) | living |
| `docs/known_issues.md` | K001–K027 | living |
| `docs/thresholds_table.md` | Every threshold, value, source, tested range | living |
| `docs/drafts/thesis_text_drafts.md` | Thesis text drafts | living |
| `results/tables/`, `results/diagnostics/`, `results/logs/` | All outputs referenced by E-numbers | — |
| claude.ai project docs `claude/eval_dem_diagnosis.md`, `claude/adaptive_threshold_plan.md` | Early diagnosis memos (before E006) | historical |
