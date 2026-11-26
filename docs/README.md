# PA-GNN docs index

Reorganised 2026-11-27; every move is listed in `archive/reorg_2026-11-27.md`.
Files that code in `src/`, `scripts/` or `tests/` cites by path stay in `docs/` root
(marked *code-cited*), so the frozen source files did not need editing.

## Read first
- `START_HERE.md`: current status, thesis story, session rules, disclosure checklist.
- `thesis_freeze_2026-11-26.md`: frozen environment, test status, exact commands, SHA-256 of the source.
- `../README.md`: repository layout.

## Living records (`docs/` root)
- `experiment_registry.md`: every run (E-numbers): config, seed, data version, result, conclusion.
- `decision_log.md`: design decisions and why (D-numbers).
- `known_issues.md`: bugs and inconsistencies (K-numbers).
- `research_log.md`: verified literature notes (source + URL/DOI checked).
- `thresholds_table.md`: every threshold with value, unit, source and tested range.
- `RUN_COMMANDS.md`: owner commands for the large runs.

## Plans, audits and proposals (`docs/` root)
- `way2_edge_costs.md` (*code-cited*): Way 2 plan v2 (edge costs between touching superpixels). v1 in `archive/`.
- `cnn_retrain.md` (*code-cited*): CNN retrain plan.
- `mae_audit.md` (*code-cited*): Stage 0 MAE audit (K035).
- `review_cnn.md`, `cnn_red_flags.md`: CNN code review and line-by-line findings (2026-10-30).
- `published_comparison.md` (*code-cited*): published results vs. ours.
- `idea_candidate_corridor_ranking.md` (*code-cited*): GNN-ranked candidate corridors (proposal).

## Folders
- `reports/`: result reports.
  - `final_results_2026-11-26.md`: final val and test results (generated from `results/tables/`).
  - `results_summary_2026-11-08.{pdf,html}`: supervisor summary of the final test (E033).
  - `report_astar_p0c.md` (E030), `report_corridor_p0.md`, `report_riskaverse_p1.md`, `report_map_quality_b.md` (E031),
    `report_corridor_judge.md` (E032), `report_hazard_buffer.md` (E034).
  - `report_2026-10-13_to_16_new_cnn_oof_way2.md`: summary of E020–E025 / D015–D025.
- `papers/`: Paper 1 (corridor planning pipeline) and Paper 2 (analytical study) drafts, the master thesis
  skeleton (`PAPER_THESIS_MASTER_SKELETON.md`) and the dataset/methodology write-up.
- `drafts/`: decision and registry drafts, thesis text drafts, MAE v1 disclosure.
- `research/`: literature reviews and prior-work reports, incl. `GNN rover planning improvements.md`
  (+ its sub-notes folder) and `uncertainty_gated_refinement/` (post-hoc bound and its read-only script).
- `superpowers/plans/`: implementation plans (dated). Progress ledgers are in `../.superpowers/sdd/`.
- `archive/`: superseded or historical documents: the original README and supervisor report (pre-pivot
  claims), `STAGE2_EVALUATION_REPORT.md`, `CHANGES.md` (Sept 2026 changelog), `implementation_plan.md`
  (PA-BMSSP plan, not built), `fix_plan_for_claude_code.md` (E006–E018), `setup_report.md`,
  `chatgpt_changes.md` (E053 change request), `debug_results_report.md`, `way2_edge_costs_v1.md`.

Run logs live in `../results/logs/`.
