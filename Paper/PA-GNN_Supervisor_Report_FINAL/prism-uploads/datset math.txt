# Dataset and Methodology: PA-GNN for Planetary Terrain Path Planning

> **Dataset naming note.** The repository does not identify a dataset called “MD-DISH.” This document describes the HiRISE stereo-DEM dataset and PA-GNN pipeline present in this repository. Confirm the intended expansion/source for MD-DISH before using that name in a thesis or paper.

## 1. Study objective

The project builds a terrain traversability map from orbital planetary data, represents each map tile as a graph, predicts terrain risk with a graph neural network, and plans a low-cost rover route with A*. The data flow is:

\[
\text{HiRISE imagery + stereo DEM}\rightarrow\text{aligned 512×512 tiles}\rightarrow\text{slope/roughness}\rightarrow\text{risk and hazard labels}\rightarrow\text{terrain graph}\rightarrow\text{GNN prediction}\rightarrow\text{A* path}
\]

## 2. Dataset

### 2.1 Sources and coverage

- **Primary terrain source:** USGS Astrogeology HiRISE stereo Digital Terrain Models (DTMs), paired with HiRISE browse imagery. The dataset config describes 27 locations over seven terrain groups: craters, volcanic terrain, gullies, valleys, canyon walls, polar terrain, and dunes.
- **External image benchmark configured in the repository:** HiRISE Map-Projected v3 (Wagstaff et al.; DOI [10.5281/zenodo.2538136](https://doi.org/10.5281/zenodo.2538136)). It lists 10,433 original 227×227 grayscale crops and 73,031 total crops (originals plus six augmentations each). The config says to use originals for evaluation to avoid counting augmented copies as independent examples. This is a separate cross-domain image evaluation set, not the DEM tile count below.
- **Native sampling distance:** location-dependent; the active config notes approximately 1 m or 2 m per pixel. Use each GeoTIFF transform for physical distance calculations.

### 2.2 Tile construction and recorded sizes

The main tile config specifies 512×512 pixels, stride 256 pixels (50% overlap), rejection when more than 10% of DEM pixels are NoData, and rejection when more than 30% of image pixels are near-saturated. Each accepted tile contains 262,144 grid cells before masking.

The checked-in processed manifests contain:

| Manifest | Tiles |
|---|---:|
| `tile_manifest_physical_v3_train.csv` | 19,075 |
| `tile_manifest_physical_v3_val.csv` | 3,820 |
| `tile_manifest_physical_v3_test.csv` | 9,741 |
| **Combined** | **32,636** |

These counts correspond to 58.4% train, 11.7% validation, and 29.8% test. They do **not** match the nominal 70/15/15 ratios written in `configs/datasets/dem.yaml`; report the manifest counts and split policy actually used for the experiment rather than claiming the realized split is 70/15/15. The split config also mentions terrain quotas. Tiles overlap spatially, so splitting tiles from the same source location across partitions may create spatial dependence; for a strict generalization claim, split/group by source location and document that policy.

There are also native-resolution and alternative-version manifests. For example, `tile_manifest_physical_v3_test_native_final.csv` has 8,455 records. Do not combine its count with the standard 32,636 count; identify the exact manifest/version used for every reported experiment.

### 2.3 Graph dataset size (separate from tile count)

`data/processed/graph_stats.csv` contains **16,352 graph records**, not 32,636. Its split-wise counts and node/edge statistics are:

| Split | Graphs | Mean nodes | Median nodes | Node range | Mean edges | Median edges | Edge range |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 8,714 | 269.01 | 170 | 100–898 | 1,672.38 | 1,072 | 572–5,702 |
| Validation | 2,424 | 170.14 | 121 | 100–692 | 1,057.89 | 740 | 578–4,260 |
| Test | 5,214 | 203.45 | 144 | 100–773 | 1,269.32 | 876 | 590–4,784 |

These statistics describe the records currently in that CSV. The CSV does not itself prove which checkpoint/run consumed every graph. For a paper, link the counts to the exact graph directory, split manifest, config, and checkpoint used in the reported experiment.

## 3. DEM preprocessing and physical labels

### 3.1 Validity mask

Let `z_ij` be elevation at pixel `(i,j)`, and let `v_ij ∈ {0,1}` identify valid, non-NoData data. Invalid pixels are excluded from terrain statistics and labels. In label arrays, invalid risk values are represented as NaN before tiling; the tile writer may fill these with a numeric placeholder, so always consult the paired validity mask.

### 3.2 Slope

With ground sample distance `d_x,d_y` in metres per pixel, calculate elevation gradients and slope:

\[
p_{ij}=\frac{\partial z}{\partial x},\quad q_{ij}=\frac{\partial z}{\partial y},\quad
\theta_{ij}=\frac{180}{\pi}\tan^{-1}\left(\sqrt{p_{ij}^2+q_{ij}^2}\right).
\]

Gradients must use the raster’s physical pixel spacing, not assume every DEM is 1 m/pixel. Slope is in degrees.

### 3.3 Roughness

The active config uses standard deviation of elevations in a 7×7 pixel window. For valid samples `W_ij` in that window:

\[
\bar z_{ij}=\frac{1}{|W_{ij}|}\sum_{(a,b)\in W_{ij}}z_{ab},\qquad
R_{ij}=\sqrt{\frac{1}{|W_{ij}|}\sum_{(a,b)\in W_{ij}}(z_{ab}-\bar z_{ij})^2}.
\]

The implementation uses a local mean and mean-square calculation (with negative floating-point variance clamped to zero). Roughness is in metres. A 7-pixel window spans about 7 m at 1 m/pixel and 14 m at 2 m/pixel.

### 3.4 Active continuous risk label

For `physical_v3`, limits are `theta_max = 20°` and `R_max = 2.0 m`:

\[
r_{ij}=\operatorname{clip}\left(\max\left(\frac{\theta_{ij}}{20^\circ},\frac{R_{ij}}{2.0\,\mathrm m}\right),0,1\right).
\]

For numerical consistency, implementation assigns risk exactly 1 to hazardous pixels and clips valid non-hazard pixels just below 1. Invalid pixels receive NaN.

### 3.5 Binary hazard label

The active rule uses inclusive thresholds:

\[
h_{ij}=\begin{cases}
1,&\theta_{ij}\ge20^\circ\;\lor\;R_{ij}\ge2.0\,\mathrm m,\\
0,&\text{otherwise}.
\end{cases}
\]

Invalid pixels are assigned zero in the binary mask but are excluded from valid-pixel denominators. This rule keeps the continuous label and binary mask consistent: for valid pixels, `h_ij = 1` iff `r_ij = 1`.

**Worked example:** if slope `= 10°` and roughness `= 1.2 m`, then `r = max(10/20, 1.2/2) = 0.6`, and the pixel is not hazardous. If slope `= 22°`, then `r = 1` and `h = 1`, regardless of roughness.

## 4. Tile-to-graph conversion

### 4.1 Spatial blocks and superpixels

A 512×512 tile is divided conceptually into 32×32 pixel blocks:

\[
512/32=16\text{ blocks per side},\qquad16^2=256\text{ blocks per tile}.
\]

The graph config uses continuous adaptive allocation with power `gamma = 1.5`, per-block bounds `n_min = 1, n_max = 4`, SLIC compactness 10, and smoothing `sigma = 1`. SLIC produces terrain regions (nodes), with finer allocations in more complex terrain. The graph config describes a target range around 120–650 nodes, though observed graphs may fall outside this target (see actual graph statistics above). Graph construction also uses spatial/physics-weighted KNN settings `K = 5`, spatial weight 0.5, and physics weight 0.5; use the exact graph builder/version to document edge construction and bridge edges.

### 4.2 Node features and labels

Each graph has feature dimension 11. Per-node DEM risk label is the mean continuous risk over that node’s valid pixels. Hazard fraction is the fraction of valid pixels marked hazardous:

\[
y_i=\frac{\sum_{p\in i}v_p r_p}{\sum_{p\in i}v_p},\qquad
f_i=\frac{\sum_{p\in i}v_p h_p}{\sum_{p\in i}v_p}.
\]

Node binary truth for `physical_v3` is:

\[
t_i=\mathbf1[f_i\ge0.5].
\]

Nodes without valid DEM pixels have undefined labels and are masked out of loss/metrics. The CNN/GNN scripts and graph version determine whether continuous-risk or binary-hazard target is trained in a specific run; state the chosen target explicitly.

## 5. Physics-aware GNN

The configured model is a two-layer GATv2: layer 1 has 4 heads × 32 channels (concatenated to 128); layer 2 has 4 heads × 32 channels averaged to 32; dropout is 0.3 and 0.2, respectively. The node output is a sigmoid score. Training config: Adam, learning rate `10^-3`, weight decay `5×10^-4`, batch size 4 graphs, maximum 100 epochs, gradient clipping 1.0. Early stopping is configured on validation AUC (patience 150), so with a 100-epoch maximum this patience cannot trigger before the maximum epoch.

For edge `(i,j)`, implementation forms a standard GATv2 logit `e_ij^(k)` per attention head. Given configured physics feature vector `P_i` (feature indices [2,3], described in config as slope and roughness), the L1 difference is:

\[
d^{phys}_{ij}=\|P_i-P_j\|_1=\sum_q|P_{iq}-P_{jq}|.
\]

The learnable physics boost is added to the attention logit before neighbour softmax:

\[
\tilde e_{ij}^{(k)}=e_{ij}^{(k)}+\lambda\exp(-d^{phys}_{ij}),\qquad
\alpha_{ij}^{(k)}=\operatorname{softmax}_{j\in\mathcal N(i)}(\tilde e_{ij}^{(k)}),
\]

\[
x_i' = \sum_{j\in\mathcal N(i)}\alpha_{ij}^{(k)}W^{(k)}x_j.
\]

The configured initial `lambda` is 0.1 and is learnable. Similar physical feature values yield a larger boost; this term modifies attention, not pixel-derived ground truth.

For regression to continuous risk, configured loss is Smooth L1 (Huber):

\[
\ell_\delta(e)=\begin{cases}\tfrac12e^2,&|e|<\delta,\\
\delta(|e|-\tfrac12\delta),&|e|\ge\delta,\end{cases}\qquad
L=\frac1N\sum_i\ell_\delta(\hat y_i-y_i).
\]

For binary node hazard training, use the binary classification objective and valid-node mask implemented by the selected training script; do not describe Smooth L1 as the binary loss unless that exact run used it.

## 6. A* path-planning cost

For each directed graph edge `(i,j)`, define node risks `q_i,q_j`, node positions `p_i,p_j`, slope feature `s_i,s_j`, and tile diagonal `D`. The implementation computes:

\[
q_{ij}=\tfrac12(q_i+q_j),\quad
 d_{ij}=\frac{\|p_i-p_j\|_2}{D},\quad
\Delta s_{ij}=|s_i-s_j|,
\]

\[
c_{ij}=\exp(\kappa q_{ij})\left(w_rq_{ij}+w_dd_{ij}+w_s\Delta s_{ij}\right).
\]

Configured parameters are `kappa = 3.0`, `w_r = 0.6`, `w_d = 0.25`, and `w_s = 0.15`. The exponential term makes high-risk transitions more costly. Confirm units/scaling of stored slope features and node risks in the selected graph/model artifacts when reproducing a run.

Continuous uncertainty mode optionally multiplies cost by:

\[
1+k_u\frac{\tilde u_i+\tilde u_j}{2},\qquad
\tilde u_i=\operatorname{clip}(u_i/u_{scale},0,1).
\]

Here `u_i` is predictive uncertainty and `u_scale` is a validation-derived scale. The checked-in config sets `k_u = 0`, so this continuous uncertainty multiplier is off by default. The older threshold mode has a separate penalty and should not be conflated with the active continuous setting.

A* uses an admissible heuristic computed from the minimum realized edge cost per normalized distance:

\[
c_{min}=\min_{(i,j)}\frac{c_{ij}}{d_{ij}},\qquad
h(n)=c_{min}\frac{\|p_n-p_g\|_2}{D}.
\]

This heuristic is bounded by edge costs by construction. The configured weighted-A* inflation is 1.0, which is ordinary A*.

## 7. Worked edge-cost calculation

Suppose two adjacent nodes have risks `q_i = 0.2, q_j = 0.6`, normalized separation `d_ij = 0.10`, and slope-feature difference `Delta s = 0.05`. Then:

\[
q_{ij}=0.4,
\]

\[
c_{ij}=e^{3(0.4)}\left(0.6(0.4)+0.25(0.10)+0.15(0.05)\right)
=e^{1.2}(0.24+0.025+0.0075)\approx3.3201(0.2725)\approx0.905.
\]

The planner sums edge costs along a candidate path and returns the lowest-cost route under the graph and cost definition.

## 8. Evaluation and reproducibility checklist

Report at minimum:

1. Exact data source, location IDs, tile/graph manifest paths, and whether standard or native-resolution tiles were used.
2. Actual train/validation/test counts and whether the partition is location-disjoint. Do not substitute nominal config ratios for measured manifest counts.
3. Active hazard rule and thresholds (20°, 2.0 m, 7×7 window, 50% node fraction), plus pixel-spacing handling.
4. Graph construction config, feature schema, graph counts, node/edge distributions, and bridge/connectivity policy.
5. Model architecture, target type (continuous risk or binary hazard), loss, optimizer, checkpoint, seeds, and config snapshot.
6. Planner risk source (ground truth vs model output), cost parameters, uncertainty mode/scale, heuristic, and start-goal sampling procedure.
7. Metrics appropriate to the claim: pixel/node AUROC and AUPRC for hazard classification; calibration/error metrics for risk regression; path success, hazardous path length, total cost, path length, and planning time for navigation. State the exact path-scoring rule.

For each experiment, archive a manifest/config/checkpoint identifier or hash, code revision, random seed, and runtime environment. The repository recommends seeds 42, 123, and 7; report per-seed results and mean ± standard deviation if those are the seeds actually run.

## 9. Repository sources used

- `configs/datasets/dem.yaml` — DEM locations, tile size/stride, filters, nominal split ratios.
- `configs/base.yaml` — active `physical_v3` label parameters and data paths.
- `configs/gnn.yaml` — graph, model, training, planner, and uncertainty settings.
- `src/data/hazard_rule.py`, `src/data/dem_processing.py` — exact label, mask, and node aggregation behavior.
- `src/models/gatv2_physics.py` — physics-adjusted attention equation.
- `src/planning/astar.py` and `src/planning/risk_costs.py` — implemented edge cost and heuristic behavior.
- `data/processed/tile_manifest_physical_v3_{train,val,test}.csv` — observed tile counts.
- `data/processed/graph_stats.csv` — observed graph counts and node/edge statistics.
