# PA-GNN: orbital hazard mapping and rover route planning on Mars

Thesis code for long-range rover route planning from orbital HiRISE imagery.
The project name is historical: **the final system contains no GNN.** The node-level
GNN is a documented negative result (see `docs/START_HERE.md`).

Final pipeline (thesis freeze 2026-11-26):

HiRISE tile → DeepLabV3+/MobileNetV3 hazard CNN (`checkpoints/cnn_recipe2_s42_best.pt`, 512 × 512)
→ adaptive SLIC superpixel graph → coarse route → 1-ring corridor → pixel search inside the corridor.
Routes are scored against a pixel oracle on the DEM-derived hazard map
(slope ≥ 20° or roughness ≥ 2.0 m).

Measured results are in `docs/reports/final_results_2026-11-26.md` (generated from
`results/tables/`). The original 7-stage plan this README used to describe is archived in
`docs/archive/README_original_plan_2026-09.md`. Do not reuse its claims: several no longer hold
(for example the MAE pretraining claim, see `docs/mae_audit.md`).

## Start here

| Read | For |
|---|---|
| `docs/START_HERE.md` | Current status, thesis story, rules, disclosure checklist |
| `docs/README.md` | Index of all working docs |
| `docs/thesis_freeze_2026-11-26.md` | Frozen environment, test status, exact commands, source hashes |
| `docs/experiment_registry.md`, `docs/decision_log.md`, `docs/known_issues.md` | Every run (E-numbers), decision (D-numbers) and known issue (K-numbers) |
| `docs/RUN_COMMANDS.md` | Owner commands for the large runs |
| `PA_GNN_COMPLETE_THESIS_REFERENCE.md` | Original specification. It is a spec, not evidence that its claims were validated |

## Repository layout

```text
pa-gnn/
├── src/                 Library code (frozen 2026-11-26; hashes in docs/thesis_freeze_2026-11-26.md)
│   ├── data/            Loaders, tiling, hazard rule, label generation, splits
│   ├── graph/           Adaptive SLIC, node features, edges, graph builder
│   ├── models/          CNN encoder/decoder, segmenter loading, GNN variants, corridor judge
│   ├── planning/        A* (Python, and compiled C via astar_c.py), D* Lite, Theta*, corridor, risk costs
│   ├── evaluation/      Map metrics, path scoring, pixel baselines, statistics
│   ├── training/, uncertainty/, utils/
│   └── pipeline.py, utils.py, visualization.py
├── scripts/             Entry points: training, graph building, evaluation, figures,
│                        run_*.sh batch runners, start_*_window.ps1 launchers
├── tests/               unittest suite (python -m unittest discover -s tests -t .)
├── configs/             base / cnn / gnn / mae YAML, plus configs/datasets/
├── docs/                Working docs (see docs/README.md)
├── Paper/               LaTeX supervisor report / thesis (PA-GNN_Supervisor_Report_FINAL/)
├── third_party/momo/    Vendored MOMO model code (pinned upstream, see UPSTREAM.md)
├── external/downloads/  Untrusted download area (MOMO source and weights); not imported
├── env/                 Environment files for the separate `momo` conda env
├── build/astar_c/       Compiled A* DLL, rebuilt on demand by src/planning/astar_c.py
├── data/                Raw and processed data (not in git)
├── checkpoints/         Model checkpoints (not in git)
├── results/             Tables, figures, logs referenced by E-numbers
└── graphify-out/        Code knowledge graph (graphify)
```

## Environment

Main env `research`: Python 3.12.13, torch 2.5.1+cu121, numpy 2.4.4 (from run metadata). Run
Python through `conda run -n research` so GDAL_DATA is set. MOMO code needs the separate `momo`
env (`env/momo_env.yml`). Test status at the freeze is in `docs/thesis_freeze_2026-11-26.md`.

## Licence

There is no licence file in this repository. The vendored MOMO code keeps its upstream MIT
licence (`third_party/momo/LICENSE`).
