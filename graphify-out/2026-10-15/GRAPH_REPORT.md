# Graph Report - pa-gnn  (2026-10-12)

## Corpus Check
- 184 files · ~195,192 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 3, .disabled 2, .bib 1)

## Summary
- 2781 nodes · 4903 edges · 206 communities (167 shown, 39 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 123 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `6ccd0d7c`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- argparse
- PhysicsAwareAStar
- evaluate_dem_v2.py
- torch
- Citation Quality Checklist
- matplotlib_pyplot
- MetadataExtractor
- Reporting guidelines
- test_hazard_rule.py
- Effect Sizes and Power Analysis
- metrics.py
- Statistical Reporting Standards
- gnn_variants.py
- test_eval_metrics.py
- visualization.py
- Workflow
- 1. Comparing Groups
- astar.py
- scientific-writing/scripts/_common.py
- Blank-Tile Bug — Step-by-Step Debug Results
- PA-GNN fix plan — implementation spec for Claude Code
- Core Workflow
- citation-management/scripts/_common.py
- plot_paths_v2.py
- losses.py
- train_gnn.py
- doe_designs.py
- CitationVerifier
- test_grid_astar.py
- adaptive_slic.py
- numpy
- path_scoring.py
- rasterize_polyline
- PAGNNPipeline
- sys
- DStarLite
- CitationValidator
- pandas
- evaluate_hirise.py
- MCDropoutEstimator
- BibTeXFormatter
- pipeline.py
- Technical Evaluation Report: Stage 2 Physics Feature Engine
- .mcp.json
- Physics-Aware Graph Neural Navigation (PA-GNN)
- GNNFFNBlock
- compute_physics_baseline_correlation
- encoder.py
- Experimental Design
- tile_dataset.py
- compute_edge_features
- Proposed Changes
- run_ablations.py
- PA-GNN: Physics-Aware Graph Neural Terrain Intelligence System
- run_validation_for_pair
- demo_ctx.py
- FailureDetector
- audit_claims.py
- PubMedSearcher
- [[TODO: verified title]]
- GNN Explainability — Full Reference
- Scaling GNNs — Full Reference
- eval_uncertainty.py
- evaluate_all.py
- ffn_module.py
- check_references.py
- math
- search_google_scholar.py
- Issue
- Statistical Analysis
- validate_one_epoch
- decoder.py
- ASPP
- validate_manifest.py
- PA-GNN: Physics-Aware Graph Neural Terrain Intelligence System
- statistics.py
- log_layer_variances
- graph_builder.py
- MAEEncoder
- calibration.py
- scaffold_manuscript.py
- select_reporting_guidelines.py
- Randomization, Blocking, Stratification, and Controls
- Building Heterogeneous GNN Models
- PubMed Search Guide
- OpenAlexSearcher
- Factorial and Design-of-Experiments (DOE)
- Local CLI Reference
- Statistical Assumptions and Diagnostic Procedures
- Bayesian Statistical Analysis
- verify_stage6_7.py
- 5.2 Detailed Component Breakdown
- PhysicsAwareGATv2Conv
- Pipeline (6 Sequential Steps)
- edges.py
- train_cnn
- build_risk_model
- heuristics.py
- test_uncertainty_eval.py
- test_review_fixes.py
- Tools and Scripts
- Design Types and the Replication Structure
- Core Workflow
- Safe Formatting for Reports and Manuscripts
- Evidence-Bound Scientific Writing Principles
- Link Prediction — Full Reference
- .run_stage8
- 10. Stage 8: Physics-Aware Path Planning
- lint_manuscript.py
- Citation Validation Guide
- 2. Methodology
- 3. Results
- Optional Figures and Tables
- Manuscript Structure and Consistency
- PyTorch Geometric (PyG)
- validate_graph
- node_features.py
- 12. Evaluation Framework and Metrics
- precompute_graphs
- sweep_gnn.py
- TemperatureScaling
- MemoryTracker
- PA-GNN — Project Instructions
- E-utilities API
- Sequential and Adaptive Designs
- [Literature Review Title]
- 8. Appendices
- generate_pdf.py
- Authorship, CRediT, AI, and Confidentiality
- Citation Integrity and Reference Formatting
- Reporting-Guideline Selection and Coverage
- Research Integrity and Responsible Open Science
- Custom Message Passing Layers
- save_reconstruction_samples
- Claude environment setup report (2026-10-10)
- 14. Key Design Decisions and Rationale
- 6. Stage 3: CNN Risk Estimator
- GNNVariant
- Best Practices
- Best Practices
- Validation Categories
- Validation Checklist
- Validation Workflow
- Example Workflows
- Filters and Limits
- Search Strategies
- Fail-Closed Report Formatting Guide
- Evidence and Provenance Workflow
- 3.1 Summary of Novel Contributions
- Thresholds and fixed constants (fix plan 6.3)
- 8. Stage 6: Physics-Aware GATv2 and FFN
- weighted_quantile_boot
- sparsification
- .message
- Common Issues and Solutions
- MeSH (Medical Subject Headings)
- 4. Discussion
- 6. Declarations
- Example Report Templates
- Custom graph datasets
- Release and verification notes
- ThroughputTracker
- Commands for the owner (big runs)
- 1. Problem Statement and Motivation
- 4. Stage 0: MAE Self-Supervised Pretraining
- 5. Stage 1: Data Preparation and Validation
- 4. Data Consistency
- Boolean Operators
- Tips and Best Practices
- Search Strategies
- Test-Specific Assumptions
- Running Statistical Tests
- Building GNN Models
- Thesis text drafts (fix plan 5.5, 6.4) — for the owner to edit
- 16. Configuration System
- 2. Core Thesis and Novel Contributions
- 9. Stage 7: MC Dropout Uncertainty Estimation
- DeepLabV3PlusDecoder
- ece_equal_count
- count_parameters
- 1. DOI Verification
- 3. Author Name Formatting
- 6. Format and Syntax
- Script Integration
- 1. Introduction
- Common Assumptions Across Tests
- Effect Sizes
- Core Concepts
- Task-Specific Patterns
- run_phase3_ablation.sh
- PipelineResult
- _sigmoid
- Example Workflow
- Power Analysis
- Phase 3 run plan
- arm_balance
- decision_log.md
- experiment_registry.md
- known_issues.md
- docs/README.md
- research_log.md

## God Nodes (most connected - your core abstractions)
1. `PhysicsAwareAStar` - 38 edges
2. `build_networkx_graph()` - 35 edges
3. `Issue` - 27 edges
4. `PhysicsAwareGNN` - 25 edges
5. `MetadataExtractor` - 23 edges
6. `load_gnn()` - 23 edges
7. `main()` - 21 edges
8. `main()` - 21 edges
9. `predict_nodes()` - 21 edges
10. `build_gnn_model()` - 20 edges

## Surprising Connections (you probably didn't know these)
- `Reference: key facts from the current repo (verified 2026-10-11)` --references--> `hazard_crossing_rate_dem()`  [INFERRED]
  docs/fix_plan_for_claude_code.md → src/evaluation/metrics.py
- `Tasks` --references--> `hazard_crossing_rate_dem()`  [INFERRED]
  docs/fix_plan_for_claude_code.md → src/evaluation/metrics.py
- `2. Elimination of $O(N \cdot P)$ Python Pixel Loop in Connectivity Guarantee` --references--> `_ensure_connectivity()`  [INFERRED]
  docs/CHANGES.md → src/graph/adaptive_slic.py
- `Geometric Deep Learning` --references--> `GNNFFNBlock`  [INFERRED]
  README.md → src/models/gnn_model.py
- `Problem 1: A* heuristic is in the wrong units (found by code reading; not yet measured)` --references--> `physics_aware_heuristic()`  [INFERRED]
  docs/fix_plan_for_claude_code.md → src/planning/heuristics.py

## Import Cycles
- None detected.

## Communities (206 total, 39 thin omitted)

### Community 0 - "argparse"
Cohesion: 0.05
Nodes (19): DOIConverter, main(), main(), read_identifiers(), main(), main(), main(), main() (+11 more)

### Community 1 - "PhysicsAwareAStar"
Cohesion: 0.07
Nodes (24): [MODIFY] [`astar.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/astar.py), [NEW] [`__init__.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/__init__.py), [NEW] [`pa_bmssp.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/pa_bmssp.py), [NEW] [`planning_types.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/planning_types.py), PA-BMSSP Planner (Phase 2), main(), nearest_node(), build_networkx_graph() (+16 more)

### Community 2 - "evaluate_dem_v2.py"
Cohesion: 0.08
Nodes (25): _abs(), main(), _abs(), ap_from_hist(), main(), score_hist(), _abs(), main() (+17 more)

### Community 3 - "torch"
Cohesion: 0.07
Nodes (11): main(), _abs(), main(), main(), _process_one_pair(), rebuild_stats(), _abs(), main() (+3 more)

### Community 4 - "Citation Quality Checklist"
Cohesion: 0.04
Nodes (45): 1 Day Before Submission, 1 Week Before Submission, 3 Days Before Submission, Acceptable Bibliography, Automated Validation, Before Submission, ✓ BibTeX Syntax, Biomedical Sciences (+37 more)

### Community 5 - "matplotlib_pyplot"
Cohesion: 0.11
Nodes (21): _alpha(), _array(), check_homogeneity_of_variance(), check_linearity(), check_normality(), check_normality_per_group(), check_regression_diagnostics(), _clean() (+13 more)

### Community 7 - "Reporting guidelines"
Cohesion: 0.05
Nodes (40): Contributions and references, Journal-policy examples, Publication ethics, authorship, and AI, Reporting guidelines, Research integrity and open science, Source Ledger, SW-S01 — ICMJE Recommendations, SW-S02 — ICMJE January 2026 update notice (+32 more)

### Community 8 - "test_hazard_rule.py"
Cohesion: 0.06
Nodes (9): _rule(), TestConfig, TestDemProcessingUsesTheRule, TestGraphLabels, TestInvalidPixels, TestLabelMaskAgreeAtLimits, TestNodeTruth, TestTorchNodeTarget (+1 more)

### Community 9 - "Effect Sizes and Power Analysis"
Cohesion: 0.05
Nodes (37): A Priori Power Analysis (Planning), Adjusted R², ANOVA, APA Style Guidelines, Bayes Factor (BF), Bayesian Evidence (Not an Effect Size), Bootstrap Confidence Intervals, Categorical Data Analysis (+29 more)

### Community 10 - "metrics.py"
Cohesion: 0.10
Nodes (14): bootstrap_ci(), _dem_hazard_flags(), expected_calibration_error(), gnn_delta(), hazard_crossing_rate(), hazard_precision(), hazard_recall(), mean_iou() (+6 more)

### Community 11 - "Statistical Reporting Standards"
Cohesion: 0.06
Nodes (34): Additional Resources, Always Report, ANOVA, Assumption Checks, Bayesian Statistics, Checklist for Statistical Reporting, Chi-Square Tests, Common Mistakes to Avoid (+26 more)

### Community 12 - "gnn_variants.py"
Cohesion: 0.12
Nodes (9): PhysicsAwareGNN, build_gnn_model(), fit_feature_stats(), _graph(), TestAntiOversmoothing, TestFactory, TestMLP, TestPredictNodes (+1 more)

### Community 13 - "test_eval_metrics.py"
Cohesion: 0.10
Nodes (12): evaluate_dem_multi_seed(), evaluate_dem_split(), evaluate_tile(), hazard_crossing_rate_dem(), h(), _pred_map(), _stub_pipeline(), fn() (+4 more)

### Community 14 - "visualization.py"
Cohesion: 0.12
Nodes (13): load_image(), save_inference_outputs(), fig1_physics_feature_grid(), fig2_adaptive_graph_resolution(), fig3_risk_comparison(), fig4_mae_pretraining(), fig5_gnn_refinement(), fig6_uncertainty_maps() (+5 more)

### Community 15 - "Workflow"
Cohesion: 0.07
Nodes (29): 10. Use figures and tables only when warranted, 11. Record non-scoring guideline coverage, 12. Lint and approve, 1. Establish the local workspace, 2. Select reporting guidance, 3. Build the evidence record, 4. Create an evidence outline, 5. Draft without adding facts (+21 more)

### Community 16 - "1. Comparing Groups"
Cohesion: 0.07
Nodes (28): 1. Comparing Groups, 2. Relationships Between Variables, 3. Agreement and Reliability, 4. Categorical Data Analysis, 5. Bayesian Alternatives, Agreement Between Methods, Binary Outcome, Contingency Tables (+20 more)

### Community 17 - "astar.py"
Cohesion: 0.09
Nodes (9): ensure_dir(), get_logger(), load_config(), load_json(), read_split_file(), save_json(), set_seed(), torch_device() (+1 more)

### Community 18 - "scientific-writing/scripts/_common.py"
Cohesion: 0.16
Nodes (18): _check_json_bounds(), _checked_file(), emit_input_error(), emit_report(), InputError, is_iso_date(), is_nonempty_string(), is_placeholder() (+10 more)

### Community 19 - "Blank-Tile Bug — Step-by-Step Debug Results"
Cohesion: 0.07
Nodes (27): Blank-Tile Bug — Step-by-Step Debug Results, Command to Run:, Commands to Run:, Commands to Run After implementing the Fix:, Exact Blank Tile Counts, Findings, Findings, Findings (+19 more)

### Community 20 - "PA-GNN fix plan — implementation spec for Claude Code"
Cohesion: 0.07
Nodes (27): 0. Ground rules (read first, apply to every task), Decision rule (owner decides), Design, Done when, Done when, Done when, Goal, PA-GNN fix plan — implementation spec for Claude Code (+19 more)

### Community 21 - "Core Workflow"
Cohesion: 0.08
Nodes (25): Building References for Manuscripts, Citation Counts, Comprehensive Metadata Extraction, Comprehensive Validation, Core Workflow, Core Workflow, Formatting and Cleaning, Google Scholar Search (+17 more)

### Community 22 - "citation-management/scripts/_common.py"
Cohesion: 0.10
Nodes (12): _ascii_fold(), citation_key(), format_pages(), _is_outer_braced(), _looks_like_initials(), parse_bibtex(), parse_bibtex_file(), protect_title() (+4 more)

### Community 23 - "plot_paths_v2.py"
Cohesion: 0.11
Nodes (12): _abs(), auc_exact(), _git_commit(), main(), per_tile_auc(), nearest_node(), NodeStats, path_metrics() (+4 more)

### Community 24 - "losses.py"
Cohesion: 0.11
Nodes (8): build_loss(), compute_metrics(), dice_loss(), focal_loss(), RiskLoss, RiskLossFocal, total_variation_loss(), weighted_bce_loss()

### Community 25 - "train_gnn.py"
Cohesion: 0.11
Nodes (8): dynamic_graph_warmup(), _forward(), load_config(), _loss(), main(), train_one_epoch(), validate(), EdgeAffinityMLP

### Community 26 - "doe_designs.py"
Cohesion: 0.20
Nodes (13): Choosing a design, Response-surface designs, box_behnken(), central_composite(), _decode_two_level(), _factor_names(), fractional_factorial(), full_factorial() (+5 more)

### Community 28 - "test_grid_astar.py"
Cohesion: 0.16
Nodes (6): grid_astar(), grid_mcp(), _passable(), _csgraph_cost(), _random_cost(), TestGridPlanners

### Community 29 - "adaptive_slic.py"
Cohesion: 0.15
Nodes (8): adaptive_slic_segmentation(), assign_tier_budget(), _assign_tier_labels(), compute_terrain_complexity(), continuous_node_budget(), _ensure_connectivity(), _relabel_contiguous(), TierBudget

### Community 30 - "numpy"
Cohesion: 0.17
Nodes (8): metrics(), _local_std(), recall_at_fpr(), sample_pixels(), texture_features(), TestRecallAtFpr, TestSampling, TestTextureFeatures

### Community 31 - "path_scoring.py"
Cohesion: 0.15
Nodes (7): path_cost(), pixel_cost_grid(), score_path(), _step_lengths(), true_node_inputs(), TestPathScoring, TestStrictSuccess

### Community 32 - "rasterize_polyline"
Cohesion: 0.15
Nodes (4): sample_pairs(), rasterize_polyline(), TestRasterize, TestSamplePairs

### Community 34 - "sys"
Cohesion: 0.14
Nodes (7): main(), _z(), _logit(), main(), download_dem_pair(), main(), verify_dataset()

### Community 37 - "pandas"
Cohesion: 0.21
Nodes (8): block_randomization(), cluster_randomization(), _count(), _labels(), _normalize_ratio(), simple_randomization(), stratified_block_randomization(), run_final_audit()

### Community 38 - "evaluate_hirise.py"
Cohesion: 0.14
Nodes (5): evaluate_crop(), evaluate_hirise_multi_seed(), evaluate_hirise_v3(), get_original_indices(), aggregate_seed_results()

### Community 41 - "pipeline.py"
Cohesion: 0.18
Nodes (4): _load_cnn_model(), _load_gnn_model(), PipelineConfig, _resolve_device()

### Community 42 - "Technical Evaluation Report: Stage 2 Physics Feature Engine"
Cohesion: 0.11
Nodes (17): 1. Architectural Comparison: Old Baseline vs. New `_f` Redesign, 1. Fundamental Root-Cause: The Monocular Photometric Limit, 1. Standalone Physics Discrimination vs. DEM Ground Truth, 2. Stage 4 Fusion Architecture & Integration, 2. Stage 4 Fusion Training Dynamics (Full 20-Epoch Head-to-Head), 2. The Illusion of the 0.9868 Recall in `_f`, 3. Reviewer Defense Vulnerabilities, A. Key Epochs Summary Table (+9 more)

### Community 43 - ".mcp.json"
Cohesion: 0.14
Nodes (17): GITHUB_PERSONAL_ACCESS_TOKEN, GITHUB_TOKEN, npx, uvx, context7, fetch, filesystem, git (+9 more)

### Community 44 - "Physics-Aware Graph Neural Navigation (PA-GNN)"
Cohesion: 0.11
Nodes (17): 1. Training the Pipeline, 2. Running Inference & Planning, 🎓 Citation, CNN Perception, Environment Setup, 📊 Evaluation & Scientific Metrics, Geometric Deep Learning, 🚀 Installation & Setup (+9 more)

### Community 46 - "compute_physics_baseline_correlation"
Cohesion: 0.18
Nodes (7): benchmark_speed(), compute_physics_baseline_correlation(), load_manifest(), load_tile_as_tensor(), main(), sanity_check(), save_visualisation()

### Community 47 - "encoder.py"
Cohesion: 0.13
Nodes (3): adapt_first_conv(), load_pretrained_encoder(), PatchEmbedding

### Community 48 - "Experimental Design"
Cohesion: 0.12
Nodes (15): Choosing a design, Citing Scientific Agent Skills, DOE matrices — `scripts/doe_designs.py`, Experimental Design, Generating the design, Installation, Key references, Overview (+7 more)

### Community 49 - "tile_dataset.py"
Cohesion: 0.18
Nodes (6): cut_tiles(), load(), main(), relabel_one(), main(), _tile_one_pair()

### Community 50 - "compute_edge_features"
Cohesion: 0.13
Nodes (6): load_graph_split(), compute_edge_features(), soft_target_loss(), TestEdgeFeatures, TestSoftTarget, TestTrainValidateLogging

### Community 51 - "Proposed Changes"
Cohesion: 0.12
Nodes (15): Automated Tests, Configuration, Documentation, File Structure After Implementation, Image Enhancement Module (Phase 1), Manual Verification, [MODIFY] [`base.yaml`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/configs/base.yaml), [MODIFY] [`src/planning/README.md`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/README.md) (+7 more)

### Community 52 - "run_ablations.py"
Cohesion: 0.17
Nodes (5): AblationCondition, _evaluate_condition(), _physics_weight_grid(), run_ablation_group(), path_length_ratio()

### Community 53 - "PA-GNN: Physics-Aware Graph Neural Terrain Intelligence System"
Cohesion: 0.12
Nodes (15): 11. Loss Functions and Training Procedures, 13. Experiment-Contribution Alignment, 15. Codebase Structure and File Map, 17. Technology Stack and References, 3. System Architecture Overview, Complete Thesis Reference Document, High-Level Pipeline Flow, Key Academic References (+7 more)

### Community 54 - "run_validation_for_pair"
Cohesion: 0.17
Nodes (7): _block_average(), _compute_slope_from_elevation(), _compute_sobel_proxy(), _load_mola_tile(), run_mola_validation(), run_validation_for_pair(), _write_placeholder_report()

### Community 55 - "demo_ctx.py"
Cohesion: 0.19
Nodes (6): _get_map(), _imshow(), passes_quality_filter(), run_ctx_demo(), _save_tile_visualisations(), select_demo_tiles()

### Community 57 - "audit_claims.py"
Cohesion: 0.21
Nodes (8): Verification procedure, audit_markdown(), build_parser(), claim_text_hash(), cli(), load_claims(), load_sources(), _split_evidence_ids()

### Community 59 - "[[TODO: verified title]]"
Cohesion: 0.13
Nodes (14): Abstract, AI-use disclosure, Author contributions, Competing interests, Data and code availability, Discussion, DRAFT — NOT FOR SUBMISSION, Ethics and consent (+6 more)

### Community 60 - "GNN Explainability — Full Reference"
Cohesion: 0.13
Nodes (14): AttentionExplainer, Available Algorithms, CaptumExplainer, Evaluation Metrics, Generating Explanations, GNN Explainability — Full Reference, GNNExplainer, Graph classification (+6 more)

### Community 61 - "Scaling GNNs — Full Reference"
Cohesion: 0.13
Nodes (14): 1. Neighbor Sampling (NeighborLoader), 2. Other Sampling Strategies, 3. Multi-GPU / Distributed Training, 4. torch.compile Support, 5. Performance Tips, ClusterLoader (ClusterGCN), DistributedDataParallel (DDP), GraphSAINTSampler (+6 more)

### Community 62 - "eval_uncertainty.py"
Cohesion: 0.24
Nodes (7): _abs(), _logit(), main(), ensemble_mean_std(), fit_temperature(), loo_location_temperature(), _nll()

### Community 63 - "evaluate_all.py"
Cohesion: 0.26
Nodes (8): _build_pipeline(), _device(), _format_result(), main(), run_dem_evaluation(), run_hirise_evaluation(), _save_csv(), _set_seed()

### Community 64 - "ffn_module.py"
Cohesion: 0.16
Nodes (3): ConvFFN, FFN, FFNBlock

### Community 65 - "check_references.py"
Cohesion: 0.24
Nodes (8): build_parser(), check_sources(), cli(), normalize_doi(), normalize_isbn(), normalize_title(), _record_duplicate(), valid_isbn()

### Community 66 - "math"
Cohesion: 0.31
Nodes (7): build_parser(), _check_fields(), cli(), _is_number(), _validate_ids(), validate_methods_results(), validate_numeric_facts()

### Community 68 - "Issue"
Cohesion: 0.30
Nodes (8): Issue, build_parser(), cli(), validate_accountability(), validate_ai_disclosure(), validate_declarations(), validate_people(), _validate_roles()

### Community 69 - "Statistical Analysis"
Cohesion: 0.14
Nodes (14): Analysis Workflow, Assumption Checking, Bayesian Statistics, Bundled Resources, Citing Scientific Agent Skills, Installation, Overview, Quick Reference: Choosing the Right Test (+6 more)

### Community 70 - "validate_one_epoch"
Cohesion: 0.18
Nodes (4): compute_auroc(), compute_pr_auc(), train_one_epoch(), validate_one_epoch()

### Community 71 - "decoder.py"
Cohesion: 0.18
Nodes (3): mae_loss(), patchify(), unpatchify()

### Community 72 - "ASPP"
Cohesion: 0.16
Nodes (3): ASPP, ASPPConv, ASPPPooling

### Community 73 - "validate_manifest.py"
Cohesion: 0.35
Nodes (8): build_parser(), _check_unknown_fields(), cli(), detect_kind(), _missing_or_placeholder(), _validate_human_gate(), validate_manuscript_manifest(), validate_source_manifest()

### Community 74 - "PA-GNN: Physics-Aware Graph Neural Terrain Intelligence System"
Cohesion: 0.15
Nodes (12): 1.1 Terrain Perception Under Extreme Uncertainty, 1.2 Limitations of Prior Work, 1. Challenges (X — What Problem Exists), 2.1 Scientific Motivation, 2.2 Engineering Motivation, 2.3 Why Graph Neural Networks?, 2. Motivation (Y — Why This Matters), 4. Experiment–Contribution Alignment (+4 more)

### Community 75 - "statistics.py"
Cohesion: 0.22
Nodes (4): bootstrap_ci(), paired_t_test(), significance_table(), wilcoxon_signed_rank()

### Community 76 - "log_layer_variances"
Cohesion: 0.22
Nodes (5): dirichlet_energy(), feature_variance(), log_layer_variances(), get_activation(), pairwise_cosine_similarity()

### Community 77 - "graph_builder.py"
Cohesion: 0.22
Nodes (4): compute_edge_weights(), build_graph(), build_graph_from_npy(), _fill_hazardous_neighbour_count()

### Community 78 - "MAEEncoder"
Cohesion: 0.22
Nodes (3): MAEDecoder, MAEEncoder, MaskedAutoencoder

### Community 79 - "calibration.py"
Cohesion: 0.26
Nodes (5): brier_score(), compute_calibration_stats(), expected_calibration_error(), maximum_calibration_error(), plot_reliability_diagram()

### Community 80 - "scaffold_manuscript.py"
Cohesion: 0.26
Nodes (6): build_parser(), cli(), generate(), _json_text(), _prepare_coverage(), _prepare_manifest()

### Community 81 - "select_reporting_guidelines.py"
Cohesion: 0.30
Nodes (6): build_parser(), check_coverage(), cli(), _condition_matches(), load_registry(), select_guidelines()

### Community 82 - "Randomization, Blocking, Stratification, and Controls"
Cohesion: 0.17
Nodes (10): Batch effects and plate layout (especially omics / HTS), Blinding, Blocking — removing known nuisance variation, Controls, Documentation, Methods (and when each is right), Randomization, Blocking, Stratification, and Controls, Randomization — why and how (+2 more)

### Community 83 - "Building Heterogeneous GNN Models"
Cohesion: 0.17
Nodes (11): Accessing data, Building Heterogeneous GNN Models, Creating HeteroData, Full-batch, Heterogeneous Graph Learning — Full Reference, Mini-batch with NeighborLoader, Option 1: Auto-convert with `to_hetero()`, Option 2: HeteroConv wrapper (different conv per edge type) (+3 more)

### Community 84 - "PubMed Search Guide"
Cohesion: 0.18
Nodes (10): Advanced Search Builder, Basic Search, Common Field Tags, Exact Phrase Search, Field Tags, Less Common But Useful Tags, Overview, PubMed Search Guide (+2 more)

### Community 86 - "Factorial and Design-of-Experiments (DOE)"
Cohesion: 0.18
Nodes (9): Factorial and Design-of-Experiments (DOE), Fractional factorial, Full factorial, Resolution and aliasing, Screening designs, Space-filling designs, Table of contents, Why factorial beats OFAT (+1 more)

### Community 87 - "Local CLI Reference"
Cohesion: 0.18
Nodes (10): Authorship and disclosure, Claim and citation audit, Exit behavior, Language, placeholder, and confidentiality lint, Local CLI Reference, Manifest validation, Numeric and methods-results consistency, Reference identifiers and duplicates (+2 more)

### Community 88 - "Statistical Assumptions and Diagnostic Procedures"
Cohesion: 0.18
Nodes (8): Current API sources, Design-specific planning, General Principles, Outlier Detection, Reporting Assumption Checks, Sample Size Considerations, Small Sample Considerations, Statistical Assumptions and Diagnostic Procedures

### Community 89 - "Bayesian Statistical Analysis"
Cohesion: 0.18
Nodes (11): Bayesian Statistical Analysis, Correlation with uncertainty in location and scale, Credible intervals and practical equivalence, Diagnostics and posterior predictive checks, Hierarchical group comparisons / Bayesian ANOVA, Model comparison, Primary API sources, Questions, priors and uncertainty (+3 more)

### Community 91 - "5.2 Detailed Component Breakdown"
Cohesion: 0.18
Nodes (11): 5.1 High-Level Pipeline Diagram, 5.2.1 Stage 0 — MAE Self-Supervised Pretraining, 5.2.2 Stage 3 — CNN Risk Estimator, 5.2.3 Stage 5 — Adaptive Superpixel Graph Construction, 5.2.4 Stage 6 — Physics-Aware GATv2 + FFN, 5.2.5 Stage 7 — MC Dropout Uncertainty + Temperature Scaling, 5.2.6 Stage 8 — Physics-Aware Path Planning, 5.2 Detailed Component Breakdown (+3 more)

### Community 93 - "Pipeline (6 Sequential Steps)"
Cohesion: 0.18
Nodes (11): 7. Stage 5: Adaptive Superpixel Graph Construction, Code Files, Output: PyG Data Object, Pipeline (6 Sequential Steps), Purpose, Step 1: Terrain Complexity Map, Step 2: Power-Law Node Budget (Core Scientific Contribution C3a), Step 3: Adaptive SLIC Segmentation (+3 more)

### Community 94 - "edges.py"
Cohesion: 0.25
Nodes (3): build_physics_knn_edges(), build_rag_edges(), _find_connected_components()

### Community 95 - "train_cnn"
Cohesion: 0.20
Nodes (6): _is_better(), load_config(), save_loss_curves(), save_prediction_samples(), train_cnn(), validate_per_location()

### Community 97 - "heuristics.py"
Cohesion: 0.25
Nodes (3): admissible_heuristic(), euclidean_heuristic(), physics_aware_heuristic()

### Community 98 - "test_uncertainty_eval.py"
Cohesion: 0.24
Nodes (4): threshold_for_recall(), uncertainty_auroc(), TestThresholdForRecall, TestUncAurocAndEnsemble

### Community 99 - "test_review_fixes.py"
Cohesion: 0.18
Nodes (3): TestExcludeLocations, TestGraphFlagThresholdIsSeparateKey, TestTrueNodeInputs

### Community 100 - "Tools and Scripts"
Cohesion: 0.20
Nodes (9): Bundled Script Reference, doi_to_bibtex.py, extract_metadata.py, format_bibtex.py, search_google_scholar.py, search_openalex.py, search_pubmed.py, Tools and Scripts (+1 more)

### Community 101 - "Design Types and the Replication Structure"
Cohesion: 0.20
Nodes (9): Cluster / group-randomized designs, Completely randomized design, Design Types and the Replication Structure, Latin square, Nested designs and pseudoreplication, Randomized complete block design, Repeated-measures and crossover, Split-plot designs (+1 more)

### Community 102 - "Core Workflow"
Cohesion: 0.20
Nodes (9): Core Workflow, Core Workflow, Phase 1: Planning and Scoping, Phase 2: Systematic Literature Search, Phase 3: Screening and Selection, Phase 4: Data Extraction and Quality Assessment, Phase 5: Synthesis and Analysis, Phase 6: Citation Verification (+1 more)

### Community 103 - "Safe Formatting for Reports and Manuscripts"
Cohesion: 0.20
Nodes (9): Archival handoff, Content before presentation, Fail-closed placeholder policy, Headings and navigation, References and declarations, Safe Formatting for Reports and Manuscripts, Tables, figures, and accessibility, Typography and layout (+1 more)

### Community 104 - "Evidence-Bound Scientific Writing Principles"
Cohesion: 0.20
Nodes (9): Accuracy before fluency, Complete reporting, Confirmatory and exploratory work, Draft status, Evidence-Bound Scientific Writing Principles, Language review, Limitations and generalizability, Methods and results (+1 more)

### Community 105 - "Link Prediction — Full Reference"
Cohesion: 0.20
Nodes (9): Common Pitfalls, Edge Splitting, Encoder-Decoder Pattern, Evaluation Metrics, Full-Batch Training Loop, Graph Autoencoders (GAE / VGAE), Heterogeneous Link Prediction, Link Prediction — Full Reference (+1 more)

### Community 106 - ".run_stage8"
Cohesion: 0.20
Nodes (4): [MODIFY] [`pipeline.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/pipeline.py), Pipeline Integration, make_planner(), TestPipelineUsesConfigHeuristic

### Community 107 - "10. Stage 8: Physics-Aware Path Planning"
Cohesion: 0.20
Nodes (10): 10. Stage 8: Physics-Aware Path Planning, A* Path Planner, Code Files, D* Lite (Also Implemented), Edge Cost Function, Output: Trajectory, Purpose, Start/Goal Selection (+2 more)

### Community 108 - "lint_manuscript.py"
Cohesion: 0.33
Nodes (4): build_parser(), cli(), lint_text(), load_manifest()

### Community 109 - "Citation Validation Guide"
Cohesion: 0.22
Nodes (8): Citation Validation Guide, Common Validation Issues, Issue 1: Metadata Mismatch, Issue 2: Special Characters, Issue 3: Incomplete Extraction (REQUIRES WEB SEARCH), Issue 4: Cannot Find Duplicate, Overview, Summary

### Community 110 - "2. Methodology"
Cohesion: 0.22
Nodes (9): 2.1 Protocol and Registration, 2.2 Search Strategy, 2.3 Tools and Software, 2.4 Inclusion and Exclusion Criteria, 2.5 Study Selection, 2.6 Data Extraction, 2.7 Quality Assessment, 2.8 Synthesis and Analysis (+1 more)

### Community 111 - "3. Results"
Cohesion: 0.22
Nodes (9): 3.1 Study Selection, 3.2 Bibliometric Overview, 3.3 Study Characteristics, 3.4.1 Theme 1: [Title], 3.4 Thematic Synthesis, 3.5 Methodological Approaches, 3.6 Meta-Analysis Results, 3.7 Knowledge Gaps (+1 more)

### Community 112 - "Optional Figures and Tables"
Cohesion: 0.22
Nodes (8): Captions and alt text, Choosing a form, Figures, Final manual review, Flow diagrams, Optional Figures and Tables, Provenance gate, Tables

### Community 113 - "Manuscript Structure and Consistency"
Cohesion: 0.22
Nodes (8): Cross-section audit, Declarations and end matter, Discussion, Introduction, Manuscript Structure and Consistency, Methods, Results, Title and abstract

### Community 114 - "PyTorch Geometric (PyG)"
Cohesion: 0.22
Nodes (9): Citing Scientific Agent Skills, Common Pitfalls, Custom Datasets, Explainability, Heterogeneous Graphs, Installation, PyTorch Geometric (PyG), Scaling to Large Graphs (+1 more)

### Community 115 - "validate_graph"
Cohesion: 0.22
Nodes (7): 1. Continuous Graph Budget Recalibration (Node Count Explosion Fix), 2. Elimination of $O(N \cdot P)$ Python Pixel Loop in Connectivity Guarantee, 4. Corrected GNN Input Feature Dimension in `configs/gnn.yaml`, 5. Cleanup of Oversized Legacy Graph Files, Changelog & System Refactoring Notes, Stage 5 & 6 Optimization and Bug Fixes (September 2026), validate_graph()

### Community 116 - "node_features.py"
Cohesion: 0.28
Nodes (3): 3. Vectorized Superpixel Area Calculation, compute_texture_maps(), extract_node_features()

### Community 117 - "12. Evaluation Framework and Metrics"
Cohesion: 0.22
Nodes (9): 12. Evaluation Framework and Metrics, Code Files, Failure Analysis (Automated Edge Case Detection), GNN Metrics (Stage 6), Over-Smoothing Metrics (Stage 6 Diagnostics), Path Planning Metrics, Segmentation Metrics (CNN Stage 3), Statistical Validation Protocol (+1 more)

### Community 118 - "precompute_graphs"
Cohesion: 0.22
Nodes (3): load_manifest(), precompute_graphs(), TestPrecomputeNeedsExplicitCnn

### Community 119 - "sweep_gnn.py"
Cohesion: 0.31
Nodes (4): build_model(), evaluate(), load_split(), main()

### Community 123 - "PA-GNN — Project Instructions"
Cohesion: 0.25
Nodes (7): Engineering, Experiments, Hard limits for setup/maintenance work, PA-GNN — Project Instructions, PA-GNN review checklist (flag, explain evidence, propose minimal fix; do NOT change automatically), Research integrity, Where things are (read on demand, do not load everything)

### Community 124 - "E-utilities API"
Cohesion: 0.25
Nodes (8): API Key Usage, E-utilities API, EFetch - Retrieve Records, ELink - Find Related Articles, ESearch - Search PubMed, ESummary - Get Summaries, Overview, Rate Limiting

### Community 125 - "Sequential and Adaptive Designs"
Cohesion: 0.25
Nodes (7): Adaptive designs, Group-sequential designs, Practical checklist, Sequential and Adaptive Designs, Tooling, When to use them, Why naive peeking fails

### Community 126 - "[Literature Review Title]"
Cohesion: 0.25
Nodes (7): 5. Conclusions, 7. References, 9. Supplementary Materials, Abstract, [Literature Review Title], Review Metadata, Usage Notes

### Community 127 - "8. Appendices"
Cohesion: 0.25
Nodes (8): 8. Appendices, Appendix A: Search Strings, Appendix B: PRISMA Checklist, Appendix C: Excluded Studies, Appendix D: Quality Assessment, Appendix E: Data Extraction Form, Appendix F: Meta-Analysis Details, Appendix G: Author Contacts

### Community 128 - "generate_pdf.py"
Cohesion: 0.43
Nodes (3): check_dependencies(), generate_pdf(), main()

### Community 129 - "Authorship, CRediT, AI, and Confidentiality"
Cohesion: 0.25
Nodes (7): AI-use disclosure, Authorship, CRediT, AI, and Confidentiality, Confidentiality boundary, COPE status as of the research date, CRediT, Human authorship and accountability, Validation

### Community 130 - "Citation Integrity and Reference Formatting"
Cohesion: 0.25
Nodes (7): Citation audit, Citation Integrity and Reference Formatting, Identifiers, NLM and journal styles, Quotations and paraphrases, Source choice, Verification before style

### Community 131 - "Reporting-Guideline Selection and Coverage"
Cohesion: 0.25
Nodes (7): Coverage record, Current major guidance as researched, Frequent errors, Purpose and limits, Reporting-Guideline Selection and Coverage, Selector, Workflow

### Community 132 - "Research Integrity and Responsible Open Science"
Cohesion: 0.25
Nodes (7): Corrections and versions, Integrity principles, Negative and null findings, Open science with safeguards, Prospective transparency, Reproducibility package, Research Integrity and Responsible Open Science

### Community 133 - "Custom Message Passing Layers"
Cohesion: 0.25
Nodes (7): Custom Message Passing Layers, Example: Dynamic EdgeConv (recomputes graph each layer), Example: EdgeConv Layer, Example: GCN Layer from Scratch, MessagePassing API, Methods to override, Utility Functions

### Community 134 - "save_reconstruction_samples"
Cohesion: 0.25
Nodes (3): _save_loss_curve(), save_reconstruction_samples(), train_mae()

### Community 135 - "Claude environment setup report (2026-10-10)"
Cohesion: 0.25
Nodes (7): Before-state, Claude environment setup report (2026-10-10), Files changed/created (all in project folder), MCP servers, Rollback, Skills / plugins, Your next steps (in Puku)

### Community 136 - "14. Key Design Decisions and Rationale"
Cohesion: 0.25
Nodes (8): 14. Key Design Decisions and Rationale, Decision 1: Removal of Stages 2 (Physics Engine) and 4 (Fusion), Decision 2: Continuous Power-Law vs. Discrete Tier Budget, Decision 3: Node Budget Calibration (n_min=1, n_max=4), Decision 4: Focal Loss over BCE + Dice + TV, Decision 5: SmoothL1 for GNN, Focal for CNN, Decision 6: GNN Targets DEM Risk, NOT H_learned, Decision 7: 2-Layer GNN with FFN

### Community 137 - "6. Stage 3: CNN Risk Estimator"
Cohesion: 0.25
Nodes (8): 6. Stage 3: CNN Risk Estimator, Architecture: DeepLabV3+ with MAE-Pretrained MobileNetV3-Large, Code Files, Important Implementation Note, Loss Function: Focal + Total Variation, Observed Results (sweep over 51 epochs), Purpose, Training Configuration

### Community 139 - "Best Practices"
Cohesion: 0.29
Nodes (6): Best Practices, Best Practices, BibTeX Quality, Metadata Extraction, Search Strategy, Validation

### Community 140 - "Best Practices"
Cohesion: 0.29
Nodes (7): 1. Validate Early and Often, 2. Use Automated Tools, 3. Write to a new file and diff before replacing, 4. Fix High-Priority First, 5. Document Exceptions, 6. Validate Against Journal Requirements, Best Practices

### Community 141 - "Validation Categories"
Cohesion: 0.29
Nodes (7): 2. Required Fields, 5. Duplicate Detection, Detection Methods, Required by Entry Type, Types of Duplicates, Validation Categories, Validation Script

### Community 142 - "Validation Checklist"
Cohesion: 0.29
Nodes (7): Completeness, Consistency, DOI Validation, Duplicates, Final Checks, Formatting, Validation Checklist

### Community 143 - "Validation Workflow"
Cohesion: 0.29
Nodes (7): Step 1: Basic Validation, Step 2: Review Report, Step 3: Fix Issues, Step 4: Apply the safe corrections, Step 5: Manual Review, Step 6: Re-Validate, Validation Workflow

### Community 144 - "Example Workflows"
Cohesion: 0.29
Nodes (6): Example 1: Building a Bibliography for a Paper, Example 2: Converting a List of DOIs, Example 3: Cleaning an Existing BibTeX File, Example 4: Finding and Citing Seminal Papers, Example Workflows, Example Workflows

### Community 145 - "Filters and Limits"
Cohesion: 0.29
Nodes (7): Age Groups, Article Types, Filters and Limits, Journal Categories, Sex, Species, Text Availability

### Community 146 - "Search Strategies"
Cohesion: 0.29
Nodes (7): Author Tracking, Comprehensive Systematic Search, Finding Clinical Trials, Finding Recent Papers, Finding Reviews, High-Quality Evidence, Search Strategies

### Community 147 - "Fail-Closed Report Formatting Guide"
Cohesion: 0.29
Nodes (6): Conversion gate, Fail-Closed Report Formatting Guide, Figures, Hierarchy, Safe default, Tables

### Community 148 - "Evidence and Provenance Workflow"
Cohesion: 0.29
Nodes (6): Claim markers, Core separation, Drafting gates, Evidence and Provenance Workflow, Final audit, Registries

### Community 149 - "3.1 Summary of Novel Contributions"
Cohesion: 0.29
Nodes (7): 3.1 Summary of Novel Contributions, 3.2 Path Planning Integration (Stage 8), 3. Contribution (Z — What We Did), Contribution C1 — Self-Supervised Domain Adaptation via MAE Pretraining (Stage 0), Contribution C2 — Weakly-Supervised CNN Risk Estimation (Stage 3), Contribution C3 — Continuous Adaptive Graph Construction with Physics-Aware GATv2 Attention (Stages 5–6), Contribution C4 — Calibrated Epistemic Uncertainty with Auto-Fallback (Stage 7)

### Community 150 - "Thresholds and fixed constants (fix plan 6.3)"
Cohesion: 0.29
Nodes (6): Data and tiling (src/data/tiling.py), Evaluation, Graph construction (configs/gnn.yaml `graph:`), Hazard definition (configs/base.yaml `hazard:`, src/data/hazard_rule.py), Planner (configs/gnn.yaml `planning:` / `uncertainty:`), Thresholds and fixed constants (fix plan 6.3)

### Community 151 - "8. Stage 6: Physics-Aware GATv2 and FFN"
Cohesion: 0.29
Nodes (7): 8. Stage 6: Physics-Aware GATv2 and FFN, Architecture, Code Files, FFN Diversity Module (Anti-Oversmoothing), Physics-Aware GATv2 Attention (Contribution C3b), Purpose, Training Configuration

### Community 154 - ".message"
Cohesion: 0.33
Nodes (3): Citation API contracts, Official sources, Verification evidence and limits

### Community 155 - "Common Issues and Solutions"
Cohesion: 0.33
Nodes (6): Common Issues and Solutions, Issue: API Rate Limiting, Issue: Duplicates from Different Sources, Issue: MeSH Term Not Found, Issue: Poor Quality Results, Issue: Zero Results

### Community 156 - "MeSH (Medical Subject Headings)"
Cohesion: 0.33
Nodes (6): Finding MeSH Terms, MeSH Explosion, MeSH Major Topic, MeSH (Medical Subject Headings), Using MeSH in Searches, What is MeSH?

### Community 157 - "4. Discussion"
Cohesion: 0.33
Nodes (6): 4.1 Main Findings, 4.2 Interpretation and Implications, 4.3 Strengths and Limitations, 4.4 Comparison with Previous Reviews, 4.5 Future Research, 4. Discussion

### Community 158 - "6. Declarations"
Cohesion: 0.33
Nodes (6): 6. Declarations, Acknowledgments, Author Contributions, Conflicts of Interest, Data Availability, Funding

### Community 159 - "Example Report Templates"
Cohesion: 0.33
Nodes (6): Bayesian Analysis, Example Report Templates, Independent T-Test, Multiple Regression, One-Way ANOVA, Reporting Results

### Community 160 - "Custom graph datasets"
Cohesion: 0.33
Nodes (5): Conversions, CSV node/edge alignment, Custom graph datasets, Disk-backed Dataset, InMemoryDataset

### Community 161 - "Release and verification notes"
Cohesion: 0.33
Nodes (4): Dataset and download contracts, Executed CPU coverage, Release and verification notes, Remaining execution boundaries

### Community 163 - "Commands for the owner (big runs)"
Cohesion: 0.33
Nodes (5): Commands for the owner (big runs), Step 1: Relabel the TRAIN split with the final hazard rule (≈ 20 min, ≈ 34 GB), Step 2: Phase 3 ablation training (6 variants × 3 seeds ≈ 36 GPU-hours), Step 3: Evaluation on val (I can run this, ≈ 2 h total), Step 4: Final TEST run (only after you commit; once)

### Community 164 - "1. Problem Statement and Motivation"
Cohesion: 0.33
Nodes (6): 1.1 The Core Problem, 1.2 Specific Challenges Addressed, 1.3 Limitations of Prior Work, 1.4 Why Graph Neural Networks?, 1.5 Engineering Motivation, 1. Problem Statement and Motivation

### Community 165 - "4. Stage 0: MAE Self-Supervised Pretraining"
Cohesion: 0.33
Nodes (6): 4. Stage 0: MAE Self-Supervised Pretraining, Architecture, Code Files, How MAE Weights Transfer to Stage 3, Key Implementation Details, Purpose

### Community 166 - "5. Stage 1: Data Preparation and Validation"
Cohesion: 0.33
Nodes (6): 5. Stage 1: Data Preparation and Validation, Code Files, Data Sources, Dataset Statistics, Hazard Label Generation, Processing Pipeline

### Community 167 - "4. Data Consistency"
Cohesion: 0.40
Nodes (5): 4. Data Consistency, Page Range Validation, URL Validation, Volume/Number Validation, Year Validation

### Community 168 - "Boolean Operators"
Cohesion: 0.40
Nodes (5): AND, Boolean Operators, Combining Operators, NOT, OR

### Community 169 - "Tips and Best Practices"
Cohesion: 0.40
Nodes (5): Optimizing Results, Quality Control, Search Construction, Staying Current, Tips and Best Practices

### Community 170 - "Search Strategies"
Cohesion: 0.40
Nodes (4): Google Scholar Best Practices, PubMed Best Practices, Search Strategies, Search Strategies

### Community 171 - "Test-Specific Assumptions"
Cohesion: 0.40
Nodes (5): ANOVA, Linear Regression, Logistic Regression, T-Tests, Test-Specific Assumptions

### Community 172 - "Running Statistical Tests"
Cohesion: 0.40
Nodes (5): ANOVA with Post-Hoc Tests, Bayesian T-Test, Linear Regression with Diagnostics, Running Statistical Tests, T-Test with Complete Reporting

### Community 173 - "Building GNN Models"
Cohesion: 0.40
Nodes (5): Building GNN Models, Choosing a Conv Layer, High-Level Model APIs, Lazy Initialization, Quick Start: Using Built-in Layers

### Community 174 - "Thesis text drafts (fix plan 5.5, 6.4) — for the owner to edit"
Cohesion: 0.40
Nodes (4): 5.5 CNN AUROC: which split?, 6.4 Scope framing, Hazard definition (methods paragraph), Thesis text drafts (fix plan 5.5, 6.4) — for the owner to edit

### Community 175 - "16. Configuration System"
Cohesion: 0.40
Nodes (5): 16. Configuration System, base.yaml: Global Configuration, cnn.yaml: Stage 3, gnn.yaml: Stages 5+6, mae.yaml: Stage 0

### Community 176 - "2. Core Thesis and Novel Contributions"
Cohesion: 0.40
Nodes (5): 2. Core Thesis and Novel Contributions, Contribution C1: Self-Supervised Domain Adaptation via MAE Pretraining (Stage 0), Contribution C2: Weakly-Supervised CNN Risk Estimation (Stage 3), Contribution C3: Continuous Adaptive Graph + Physics-Aware GATv2 Attention (Stages 5-6), Contribution C4: Calibrated Epistemic Uncertainty with Auto-Fallback (Stage 7)

### Community 177 - "9. Stage 7: MC Dropout Uncertainty Estimation"
Cohesion: 0.40
Nodes (5): 9. Stage 7: MC Dropout Uncertainty Estimation, Code Files, Method (Gal and Ghahramani, ICML 2016), Purpose, Temperature Scaling (Calibration)

### Community 182 - "1. DOI Verification"
Cohesion: 0.50
Nodes (4): 1. DOI Verification, Common Issues, How to Validate, What to Check

### Community 183 - "3. Author Name Formatting"
Cohesion: 0.50
Nodes (4): 3. Author Name Formatting, Proper Format, Special Cases, Validation Checks

### Community 184 - "6. Format and Syntax"
Cohesion: 0.50
Nodes (4): 6. Format and Syntax, BibTeX Syntax Rules, Common Syntax Errors, Validation

### Community 185 - "Script Integration"
Cohesion: 0.50
Nodes (4): Batch Searches, Extract Metadata, Script Integration, search_pubmed.py Usage

### Community 186 - "1. Introduction"
Cohesion: 0.50
Nodes (4): 1.1 Background and Context, 1.2 Scope and Objectives, 1.3 Significance, 1. Introduction

### Community 187 - "Common Assumptions Across Tests"
Cohesion: 0.50
Nodes (4): 1. Independence of Observations, 2. Normality, 3. Homogeneity of Variance (Homoscedasticity), Common Assumptions Across Tests

### Community 188 - "Effect Sizes"
Cohesion: 0.50
Nodes (4): Calculating Effect Sizes, Confidence Intervals for Effect Sizes, Effect Sizes, Quick Reference: Common Effect Sizes

### Community 189 - "Core Concepts"
Cohesion: 0.50
Nodes (4): Core Concepts, Datasets, Graph Data: `Data` and `HeteroData`, Transforms

### Community 190 - "Task-Specific Patterns"
Cohesion: 0.50
Nodes (4): Graph Classification, Link Prediction, Node Classification, Task-Specific Patterns

### Community 191 - "run_phase3_ablation.sh"
Cohesion: 0.67
Nodes (3): FLAGS, pick_python(), run_phase3_ablation.sh script

### Community 195 - "Power Analysis"
Cohesion: 0.67
Nodes (3): A Priori Power Analysis (Study Planning), Power Analysis, Sensitivity Analysis (Post-Study)

## Knowledge Gaps
- **9 isolated node(s):** `@modelcontextprotocol/server-filesystem`, `@modelcontextprotocol/server-github`, `GITHUB_PERSONAL_ACCESS_TOKEN`, `GITHUB_TOKEN`, `@modelcontextprotocol/server-sequential-thinking` (+4 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1521 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **39 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `PhysicsAwareGATv2Conv` connect `PhysicsAwareGATv2Conv` to `.message`, `gnn_variants.py`, `GNNFFNBlock`, `.aggregate`, `verify_stage6_7.py`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **What connects `@modelcontextprotocol/server-filesystem`, `@modelcontextprotocol/server-github`, `GITHUB_PERSONAL_ACCESS_TOKEN` to the rest of the system?**
  _9 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `argparse` be split into smaller, more focused modules?**
  _Cohesion score 0.053313587560162905 - nodes in this community are weakly interconnected._
- **Why does `Custom Layers via MessagePassing` connect `ThroughputTracker` to `.aggregate`, `Building GNN Models`, `.message`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `PhysicsAwareAStar` be split into smaller, more focused modules?**
  _Cohesion score 0.0675990675990676 - nodes in this community are weakly interconnected._
- **Why does `Building GNN Models` connect `Building GNN Models` to `ThroughputTracker`, `PyTorch Geometric (PyG)`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `evaluate_dem_v2.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07731694828469023 - nodes in this community are weakly interconnected._