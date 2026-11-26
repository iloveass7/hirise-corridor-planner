# PA-GNN — Project Instructions

Physics-Aware Graph Neural Terrain Intelligence for planetary rover navigation (target: IEEE RA-L).
Pipeline: MAE pretraining (CTX) -> DeepLabV3+/MobileNetV3 hazard segmentation (DEM-derived labels, HiRISE, MOLA validation)
-> adaptive SLIC superpixel graph (11-D node features, texture-KNN + RAG connectivity) -> physics-aware GATv2 + residual FFN
-> MC Dropout uncertainty + temperature scaling -> uncertainty-aware A* / D* Lite.

## Where things are (read on demand, do not load everything)
- Specification: `PA_GNN_COMPLETE_THESIS_REFERENCE.md` (sections 4-12 = stages; 15 = file map; 16 = config). It is a SPEC, not proof that claims are validated.
- Index of working docs: `docs/README.md` (experiment registry, decision log, known issues, research log).
- Code: `src/{data,graph,models,training,uncertainty,planning,evaluation,utils}`, entry scripts in `scripts/`, configs in `configs/*.yaml`.
- Status and frozen state: `docs/START_HERE.md`, `docs/thesis_freeze_2026-11-26.md`. Result reports: `docs/reports/`.
- `_archive/` (retired scratch code: old root `a.py x.py y.py z.py debug_*.py verify_cnn.py`) is no longer in the working tree (checked 2026-11-27); do not treat such files as library code if they reappear.
- Run logs: `results/logs/`. Old/superseded docs: `docs/archive/` (moves of 2026-11-27 listed in `docs/archive/reorg_2026-11-27.md`).

## Research integrity
- Never fabricate citations, DOIs, results, benchmarks or literature claims. Verify metadata from a real source before citing.
- Keep apart: established literature / project observations / hypotheses / new claims. No novelty claim without a documented literature review.
- Always list limitations, confounders, alternative explanations, possible leakage.
- Measured results vs. intended targets in the thesis doc must be labelled differently.

## Engineering
- Read existing code before proposing changes. Trace tensor shapes, config values and data contracts across stages.
- Small, reversible, tested changes. Reproduce a bug before fixing. Never say a test passed unless it was run and passed.
- When an API or version is uncertain (PyTorch, PyG, SciPy, scikit-image, NumPy), look it up with Context7 instead of guessing.
- No new dependencies or large rewrites without need.

## Experiments
- Keep train/val/test isolated; check spatial leakage between overlapping/neighbouring tiles.
- Fit preprocessing and calibration (incl. temperature) on train/val only.
- Record seed, dataset version, config, checkpoint, runtime, environment in `docs/experiment_registry.md`.
- Report mean ± std over seeds, 95% CIs and appropriate tests. Keep baselines; ablate each contribution separately.
- Investigate negative results; never silently change metrics or thresholds.

## PA-GNN review checklist (flag, explain evidence, propose minimal fix; do NOT change automatically)
MAE masking/loss/encoder transfer; grayscale input adaptation + feature hooks; co-registration, DEM labels, NoData, spatial splits;
adaptive SLIC budget + connectivity; edge construction; physics attention scoring/normalisation; GNN target leakage;
MC Dropout with BatchNorm in eval mode; temperature scaling; A* heuristic admissibility, weighted-search bounds, edge-cost consistency;
latency measurement incl. early MC termination; metric definitions, thresholds, seed reproducibility.

## Hard limits for setup/maintenance work
- Do not modify `data/`, `checkpoints/`, `results/`, or model/scientific logic unless the task is explicitly that.
- No destructive git operations. The working tree has many uncommitted changes/deletions — never reset/clean/checkout over them.
- No secrets in repo files; tokens come from environment variables only.
- Existing MCP servers (including `vision` configured outside this repo) must be preserved.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
