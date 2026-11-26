# Stage 8 — PA-BMSSP Planner & Image Enhancement

Implement the full PA-BMSSP (Physics-Aware Bounded Multi-Source Shortest Path) planner and Kornia-based image enhancement pipeline as described in Blueprint §15. This replaces the current A*-only Stage 8 with a divide-and-conquer planner while keeping A* and D* Lite as fallback/comparison planners.

## User Review Required

> [!IMPORTANT]
> **The current Stage 8 is already labelled "Stage 8" in the codebase** — it's in `src/planning/` and called from `pipeline.py` as `run_stage8()`. The existing A* and D* Lite will be **kept as-is** and the PA-BMSSP planner will be **added alongside them** as the new primary planner. The pipeline will default to PA-BMSSP but can fall back to A*.

> [!WARNING]
> **Kornia dependency**: This adds `kornia` as a new project dependency. Kornia requires PyTorch ≥ 1.9. Since the project already uses PyTorch + torch-geometric, this should be compatible, but it's a new install.

> [!IMPORTANT]
> **No `configs/physics.yaml` currently exists** — only `configs/base.yaml`, `configs/cnn.yaml`, `configs/gnn.yaml`, `configs/mae.yaml`. Enhancement parameters will be added to `configs/base.yaml` under a new `enhancement` section to keep configuration centralised.

## Open Questions

> [!IMPORTANT]
> 1. **Default planner**: Should the pipeline default to PA-BMSSP and fall back to A* if PA-BMSSP fails, or should there be a config toggle? *(Plan assumes: PA-BMSSP primary, A* fallback, configurable via `planner_type` in config)*
> 2. **Image enhancement location**: Your spec says `src/physics/` but there's no physics module in the current codebase (physics features are computed inline in `node_features.py`). Should we create `src/physics/image_enhancer.py` or place it in `src/graph/image_enhancer.py` alongside the graph builder that consumes it? *(Plan assumes: `src/enhancement/image_enhancer.py` as a new standalone module)*
> 3. **Graph sizes**: The BMSSP flat-tier skip relies on tier information from graph construction. The current graph builder already produces tier labels (FLAT/COMPLEX/HAZARD). Is the mapping `tier=0 → flat, tier=1 → complex, tier=2 → hazard` correct for determining flat-tier skip eligibility?

---

## Proposed Changes

### Image Enhancement Module (Phase 1)

#### [NEW] [`image_enhancer.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/enhancement/image_enhancer.py)

New `src/enhancement/` package with Kornia-based image enhancement pipeline:

- **`ImageEnhancer(nn.Module)`** — PyTorch module with 5-step pipeline:
  1. **Data Normalization** — validate & clamp to `[0, 1]`
  2. **Bilateral Filter** — `kornia.filters.bilateral_blur()` for edge-preserving denoising
  3. **Domain-Specific Enhancement** — Morphological closing (DEM) or CLAHE (optical)
  4. **Gradient Pre-Conditioning** — Optional unsharp masking
  5. **Handoff** — returns enhanced tensor
- All parameters configurable: `kernel_size`, `sigma_color`, `sigma_space`, `clahe_clip_limit`, etc.
- Operates on GPU tensors — no CPU↔GPU transfers

#### [NEW] [`__init__.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/enhancement/__init__.py)

Package init exporting `ImageEnhancer`.

---

### PA-BMSSP Planner (Phase 2)

#### [NEW] [`pa_bmssp.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/pa_bmssp.py)

The core divide-and-conquer planner implementing:

- **`PhysicsAwareBMSSP`** class with:
  - `plan(G, node_data, start, goal, ...)` → `Trajectory` — main entry point
  - `_find_pivots(G, node_data, sources)` — select pivot nodes at terrain boundaries and bottlenecks using gradient magnitude `|∇H_final|`
  - `_bounded_bellman_ford(G, pivots, k)` — resolve short-hop nodes within `k` edges of pivots
  - `_bmssp_recursive(G, sources, targets, level)` — recursive divide-and-conquer core
  - `_flat_tier_skip(G, node_data, subgraph)` — detect uniform low-risk zones and resolve analytically
  - `_mini_dijkstra(G, sources, targets)` — base case small-frontier Dijkstra
- Uses the same `Trajectory`/`Waypoint` dataclasses from [`astar.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/astar.py)
- Reuses `build_networkx_graph()` from `astar.py` for graph construction (same physics-aware edge cost function `C_PA(i,j)`)
- Theoretical complexity: **O(m log^{2/3} n)** vs Dijkstra's O(m + n log n)

#### [MODIFY] [`astar.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/astar.py)

- Extract `Waypoint`, `Trajectory`, `build_networkx_graph`, `select_start_goal` into a new shared [`planning_types.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/planning_types.py) module to avoid circular imports
- `astar.py` imports from `planning_types.py` instead of defining them locally
- No logic changes to A* itself — it remains the fallback planner

#### [NEW] [`planning_types.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/planning_types.py)

Shared types extracted from `astar.py`:
- `Waypoint` dataclass
- `Trajectory` dataclass
- `build_networkx_graph()` function
- `select_start_goal()` function

#### [NEW] [`__init__.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/__init__.py)

Package init exporting all planners and shared types.

---

### Pipeline Integration

#### [MODIFY] [`pipeline.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/pipeline.py)

- **Image Enhancement**: Add enhancement step at the start of `run()`, before Stage 3. New method `run_enhancement(image)` using `ImageEnhancer`.
- **PA-BMSSP**: Update `run_stage8()` to try PA-BMSSP first, fall back to A* on failure.
- Add `planner_type` field to `PipelineConfig`: `"pa_bmssp"` (default) | `"astar"` | `"dstar"`
- Add `enhancement_enabled` field to `PipelineConfig` (default: `True`)
- Add enhancement config fields: `bilateral_kernel_size`, `bilateral_sigma_color`, `bilateral_sigma_space`, etc.

---

### Configuration

#### [MODIFY] [`base.yaml`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/configs/base.yaml)

Add new sections:

```yaml
# Image enhancement (before physics feature extraction)
enhancement:
  enabled: true
  bilateral:
    kernel_size: 5
    sigma_color: 0.1
    sigma_space: 1.5
  morphological_closing:
    enabled: true
    kernel_size: 3
  clahe:
    enabled: false
    clip_limit: 2.0
    grid_size: 8
  unsharp_mask:
    enabled: false
    kernel_size: 3
    sigma: 1.0
    amount: 0.5

# Path planning
planning:
  planner_type: "pa_bmssp"    # "pa_bmssp" | "astar" | "dstar"
  pa_bmssp:
    pivot_fraction: 0.1       # fraction of frontier nodes selected as pivots
    bellman_ford_k: 4         # bounded BF steps (proportional to mean degree)
    flat_risk_threshold: 0.15 # risk below this → eligible for flat-tier skip
  astar:
    heuristic_weight: 1.5
    use_physics_heuristic: true
```

---

### Documentation

#### [MODIFY] [`src/planning/README.md`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/planning/README.md)

Replace with the full Stage 8 documentation from the user's spec (the content provided in the request).

---

## File Structure After Implementation

```text
src/
├── enhancement/
│   ├── __init__.py              [NEW]
│   └── image_enhancer.py        [NEW] — Kornia-based 5-step enhancement pipeline
├── planning/
│   ├── __init__.py              [NEW]
│   ├── README.md                [MODIFIED] — Full Stage 8 documentation
│   ├── planning_types.py        [NEW] — Shared Waypoint, Trajectory, graph builder
│   ├── astar.py                 [MODIFIED] — Imports from planning_types
│   ├── dstar.py                 (unchanged)
│   ├── heuristics.py            (unchanged)
│   └── pa_bmssp.py              [NEW] — PA-BMSSP divide-and-conquer planner
├── pipeline.py                  [MODIFIED] — Enhancement + PA-BMSSP integration
└── ...
configs/
└── base.yaml                    [MODIFIED] — Enhancement + planning config sections
```

## Verification Plan

### Automated Tests

```bash
# 1. Import test — ensure all new modules load without errors
python -c "from src.enhancement.image_enhancer import ImageEnhancer; print('Enhancement OK')"
python -c "from src.planning.pa_bmssp import PhysicsAwareBMSSP; print('PA-BMSSP OK')"
python -c "from src.planning.planning_types import Waypoint, Trajectory, build_networkx_graph; print('Types OK')"

# 2. Verify existing A* still works through the refactored imports
python -c "from src.planning.astar import PhysicsAwareAStar; print('A* still OK')"

# 3. Run the inference pipeline end-to-end (if test data available)
python scripts/run_inference.py --input data/processed/tiles/tile_0.npy --profile

# 4. Run existing evaluation scripts to verify no regressions
python scripts/verify_stage6_7.py
```

### Manual Verification

- Verify PA-BMSSP produces valid trajectories on existing graph data
- Compare PA-BMSSP path quality (HCR, PLR) against A* baseline
- Profile PA-BMSSP latency vs A* on graphs with 500+ nodes
- Verify image enhancement doesn't degrade downstream metrics (ablation: enhanced vs unenhanced)
