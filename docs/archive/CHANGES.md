# Changelog & System Refactoring Notes

## Stage 5 & 6 Optimization and Bug Fixes (September 2026)

### 1. Continuous Graph Budget Recalibration (Node Count Explosion Fix)
* **Problem**: In `configs/gnn.yaml`, `n_min` was set to 8 and `n_max` to 64. Because a $512 \times 512$ tile has 256 blocks of size $32 \times 32$, this produced a baseline budget of $256 \times 8 = 2,048$ nodes even on flat terrain, and upwards of 5,600 budget on cratered terrain. With coarse SLIC and refinement, graphs were generating 2,200–2,600 nodes, triggering `failed validation: ['node_count_valid']` across all tiles and defeating the thesis goal of high-ratio state space compression.
* **Fix**: Recalibrated `n_min: 1` and `n_max: 4` across `configs/gnn.yaml`, `src/graph/adaptive_slic.py`, `src/graph/graph_builder.py`, and `scripts/precompute_graphs.py`.
* **Result**: Tiles now produce **120–200 nodes** on benign flat ground and **350–650 nodes** on extreme crater terrain, strictly adhering to the blueprint specifications (120–700 nodes) and cleanly passing `validate_graph()`.

### 2. Elimination of $O(N \cdot P)$ Python Pixel Loop in Connectivity Guarantee
* **Problem**: `_ensure_connectivity()` in `src/graph/adaptive_slic.py` iterated through every superpixel ID ($>2,000$) and ran nested Python loops over individual pixel coordinates and their 4-neighbors to merge fragments. This pure-Python loop consumed 5–7 seconds per tile, inflating total precomputation time to 74+ hours.
* **Fix**:
  1. `skimage.segmentation.slic(..., enforce_connectivity=True)` already guarantees topological connectivity in compiled C. When no hazard superpixel refinement occurs (`n_refined == 0`), the connectivity check is bypassed entirely (0.000s).
  2. When refinement does occur (`n_refined > 0`), neighbor search is fully vectorized using `scipy.ndimage.binary_dilation` and NumPy boundary indexing instead of Python pixel iteration.
* **Result**: Precomputation time per tile reduced by **~40× to 80×**, reducing expected dataset precomputation time from ~74 hours down to ~1–1.5 hours.

### 3. Vectorized Superpixel Area Calculation
* **Problem**: `extract_node_features()` in `src/graph/node_features.py` performed an initial loop of `mask = (labels == sp_id)` just to find `max_area`, duplicating expensive 2D boolean masking across all nodes.
* **Fix**: Replaced the area loop with `np.bincount(labels.ravel(), minlength=N)`, calculating all node areas in a single vectorized call.

### 4. Corrected GNN Input Feature Dimension in `configs/gnn.yaml`
* **Problem**: `configs/gnn.yaml` still specified `layer1.in_features: 14`. Following the Stage 2 & 4 refactoring (documented in `STAGE2_EVALUATION_REPORT.md`), node features were streamlined from 14 to 11 dimensions.
* **Fix**: Updated `configs/gnn.yaml` to `in_features: 11`.

### 5. Cleanup of Oversized Legacy Graph Files
* Cleaned up the 22 legacy graph `.pt` files generated prior to the budget recalibration via [`scripts/clean_legacy_graphs.py`](file:///d:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/scripts/clean_legacy_graphs.py).
* Any resume run will automatically regenerate these 22 tiles with the calibrated node count and dimensions.

