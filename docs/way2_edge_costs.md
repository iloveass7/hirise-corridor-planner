# Way 2 — Learning Edge Costs Between Superpixels for Rover Path Planning (Final, v2)

Revised 2026-10-13. Supersedes the first draft (archived at `docs/archive/way2_edge_costs_v1.md`). Changes versus v1 are listed in **Appendix R**; corrections made after checking v2 against the code are listed in **Appendix S** and are already applied in the text.
Part A = idea. Part B = executable plan (phases, STOP points, pre-set decision rules). Part C = prior work, thesis framing, risks, checklists.

> Numbers marked **[owner confirm]** are proposed pre-registered thresholds. Confirm them, then write them to the decision log *before* the experiment they govern.

---

# Part A — The idea

## A1. One-sentence summary
**The CNN sees the terrain; the GNN turns it into a map the rover can plan on** — it predicts, for every pair of *touching* superpixels, how hazardous it is to cross from one to the other, and A* plans on those predicted edge costs.

## A2. Why this (own evidence)

| Finding | Source | Meaning |
|---|---|---|
| Node-level GNN (6 variants × 3 seeds) never beats the superpixel mean of the CNN map (0.9208); an MLP without message passing ties every GNN | E009, E017, E018 | Node risk is already solved by the CNN; the GNN has no new job at node level. |
| Pixel oracle: 0.715 hazard-free success. Superpixel planner on the **true** map: 0.318. CNN baseline: 0.300. GNN: 0.303 | E015, E018 | ≈ 95 % of the gap to the oracle is **not map quality** ((0.318−0.300)/(0.715−0.300) ≈ 4 %). |
| Planner edges are KNN-similarity edges; adjacency edges only bridge components | `src/graph/edges.py` | A step can jump between non-touching superpixels (hypothesis; measured in W0). |
| Edge cost is a function of the two node means | `src/planning/astar.py` | A thin hazard on a border between two safe-looking regions is averaged away. |
| Path is scored along centroid-to-centroid polylines | `path_scoring.py` | Part of the gap may be a **path-realisation artefact**, not graph abstraction (new in v2, tested in W0). |

## A3. Three sources of "abstraction regret" (new in v2)
The 0.715 → 0.318 gap is decomposed, not assumed:

| Source | Meaning | Isolated by |
|---|---|---|
| **(a) Cost aggregation** | node means hide border hazards | (i) → (iii) on touching edges |
| **(b) Topology** | KNN edges skip over regions | (i) → (ii) |
| **(c) Realisation geometry** | centroid polylines cut across borders | centroid vs portal geometry (W0, below) |

**Formal definition.** Abstraction regret `R_abs = S_oracle(true map) − S_planner(true map)`. Map regret at pixel level `R_map = S_oracle(true map) − S_B-pixel(CNN map)`. Both are reported separately, so map error and abstraction error are never mixed.

## A4. Pipeline

```
Before:  image -> CNN map -> adaptive SLIC -> KNN graph -> node risk -> A* on KNN edges
Way 2:   image -> CNN map -> adaptive SLIC (LABEL-FREE) -> graph
           message-passing graph = KNN + touching edges (unchanged)  -> GNN encoder
           planning graph        = touching edges only (RAG)         -> edge head -> edge cost
           A* on touching edges
           (optional) superpixel path = corridor -> pixel A* inside corridor
```

Stays: CNN (`cnn_v3clean_s42_best.pt`), v3 labels, oracle, pixel path scoring, pairs file, admissible A* heuristic.
**Changes in v2:** graphs are verified label-free (W-1; the pipeline has built them label-free since E001); edge models are trained on out-of-fold CNN maps **if** the in-sample-shift rule fires (W1b).

## A5. Hypotheses (each tied to a named experiment)

- **H0 (decomposition):** the gap is split into (a) cost, (b) topology, (c) geometry; at least one component is measurably non-zero. → W0.
- **H1 (topology):** touching-only planning recovers part of the gap with node-mean costs. → W0 (ii) vs (i).
- **H2 (ceiling):** true edge costs recover much more. Ceiling for any learned edge model. → W0 (iii).
- **H3 (learning edge costs):** a learned edge model (or simple rule) beats node-mean costs on paths. → W5.
- **H4 (message passing earns its place):** M-gnn-edge beats **all** of: B-max, M-mlp-edge, **M-mlp-nodes**, **M-pool**, **M-gbdt**. The extra controls (v2) make "GNN won because of more inputs" impossible. → W5.
- **H5 (edge vs node):** edge head beats node head on the same encoder. → W5.

---

# Part B — Executable plan

## B0. Ground rules
1. No commits, no destructive git. New files only; never overwrite checkpoints, graphs, tables, logs. Use run names `way2_*`.
2. **Val only** for development. Test once at the end, on owner instruction (W9).
3. Pre-set rules are written to the decision log **before** the experiment they govern (next free D-number). Registry entries: next free E-number. Known issues: next free K-number.
4. One change at a time; old behaviour stays behind flags.
5. Never edit shared code during a GPU run. Check `nvidia-smi` first.
6. **Statistics (v2).**
   - The unit of inference is the **location**, never the pair or the seed. Pairs are clustered by tile and location; seed std measures optimisation variance only.
   - Learned models: 3 seeds (42, 123, 7); mean ± std, per-location deltas, location bootstrap CIs (2,000 resamples).
   - **Effect sizes with CIs are primary evidence; p-values are secondary.** Wilcoxon over 7 locations has p-floor 0.0156 (K019).
   - **Holm–Bonferroni** across the H3/H4/H5 family.
   - Report Polar_057851 separately; report with and without Canyon Walls_059382 (K016).
   - Development uses **location-grouped K-fold over train+val** (W4c) for power; test stays untouched.
7. Python via `conda run -n research`. Never claim a test passed unless it ran and passed.
8. Verify the val split size on the current branch (plan assumes 7 locations).

**Inputs**
- Graphs: `data/processed/graphs_v3cnn/{train,val}` (built by `scripts/precompute_graphs.py` with `use_target_for_slic=False`; verified in W-1). Each stores `pixel_membership`. If W1b fires, train graphs come from `graphs_v3cnn_oof/train`.
- Pairs: `results/pairs/pairs_val.csv` (20/tile, seed 0). Pairs with start and goal in the same superpixel are dropped for all methods; the count is reported.
- Pixel cost, scoring: `src/evaluation/path_scoring.py`; oracle: `src/planning/grid_astar.py`.

## B1. Definitions (fixed for all of Way 2)

- **Touching edge (i, j):** share ≥ 1 pixel boundary under 4-connectivity in `pixel_membership`. Undirected. (Ablation W6: 8-conn; min boundary length ≥ 3 px.) Because superpixels are connectivity-enforced, the RAG is connected by construction (unit test).
- **Two crossing geometries (new in v2):**
  - **G-C (centroid):** straight line centroid(i) → centroid(j). Same routine as current `score_path`.
  - **G-P (portal):** centroid(i) → portal(i,j) → centroid(j), where portal = medoid pixel of the shared boundary. Forces the path through the actual border.
  Both are computed for labels, costs and scoring. G-C is the legacy comparison; **G-P is the primary geometry if W0 shows the centroid artefact is material.** The choice is made by rule G0b (below), not by inspection of val results.
- **True edge cost c\*_ij:** sum of oracle pixel cost (`pixel_cost_grid`, true v3 map) over the rasterised crossing.
- **Edge labels (true map):**
  - `y_frac`: fraction of valid crossing pixels that are hazardous (training target);
  - `y_any`: any hazardous pixel (AUROC / PR-AUC);
  - `y_any_clean`, `y_frac_clean`: same, after removing hazard components < 3 px (**speckle-robust labels, K017/K023, reported always**);
  - `y_frac_fp`: hazard fraction in a **footprint-dilated** crossing (half rover width: Perseverance is 2.7 m wide → ±1 px at 1 m/px, ±1 px at 2 m/px rounded; **[owner confirm]**);
  - `len_px`, `valid_frac` (edges with `valid_frac` < 0.5 excluded from loss and flagged).
- **Predicted edge cost.** Two forms, both evaluated (W3 picks one per method on train pairs):
  - linear: `c_ij = len_ij · (1 + λ · p̂_ij)`
  - exponential: `c_ij = len_ij · exp(λ · p̂_ij)` (matches the style of the current `astar.py`)
  with `len` normalised by tile diagonal.
- **Heuristic:** `h = c_min · dist / tile_diag`, `c_min` = minimum cost per unit normalised length (= 1 for both forms when p̂ = 0). Unit tests prove admissibility **and consistency for each cost form** (triangle inequality holds because `len` is Euclidean between the geometry's waypoints).
- **Success** = reaches goal with zero true-hazard pixels. **Tolerance success(τ)** = hazard length ≤ τ m, reported as a curve over τ (new in v2; success near 0.3 is a floor-limited metric). **Hazard length** = true hazardous pixels × pixel size. **Regret** = (C(path) − C(oracle)) / C(oracle) on true pixel cost.
- **Gap recovered (two references, new in v2):**
  - on the **true map:** `(S_method − S_(i)) / (S_oracle − S_(i))`;
  - on the **CNN map:** `(S_method − S_(i)) / (S_B-pixel − S_(i))`, because a method cannot fix CNN errors.
  `(i)` = current KNN node-mean planner on the same map.

## W-1 — Label-free graph check (runs first, no training)

**What the code does (verified 2026-10-13).** `src/graph/graph_builder.build_graph` uses the true DEM risk to drive adaptive SLIC **only if** `use_target_for_slic=True`:
`complexity_driver = risk_target if (risk_target is not None and use_target_for_slic) else h_learned`.
`scripts/precompute_graphs.py` passes `use_target_for_slic=False` and writes `graph_stats["use_target_for_slic"] = False` into every graph (E001). The v3 graphs used in E009–E018 are relabelled copies of those leak-free graphs (D005). So the graphs behind the existing results are label-free. **Remaining risk:** the parameter defaults to `True`, and `build_graph_from_npy` uses that default.

Tasks:
1. Change the default of `use_target_for_slic` to `False` in `build_graph` and `build_graph_from_npy` (log a K-number and a D-number; old behaviour still reachable by passing `True`).
2. Add to `scripts/check_graphs.py` an assertion that every graph has `graph_stats["use_target_for_slic"] is False`; run it on `graphs_v3cnn/{train,val}` (and `graphs_physical_v3` for the record).
3. Only if any graph fails the assertion: rebuild those graphs label-free and report which results used them.
4. Optional diagnostic (owner decision, costs a rebuild): build a label-driven val copy and report the success difference for planners (i) and the true-map superpixel planner, to quantify how much label-driven partitions would have inflated results.

**Rule G-1 (pre-set):** all Way 2 results use label-free graphs (verified by the assertion). Label-driven graphs appear only as an optional diagnostic row.

**STOP W-1:** report the assertion result.

## W0 — Ceiling check on the TRUE map (no training) — go/no-go gate

Write G0 and G0b to the decision log first. New script `scripts/way0_ceiling.py` (`scripts/way2_ceiling.py`), val, label-free graphs, all pairs.

| Planner | Edges | Edge cost | Geometry | Map |
|---|---|---|---|---|
| (i) current | KNN (+ bridges) | node-mean | G-C | true |
| (ii) touching, node-mean | touching | node-mean | G-C | true |
| (iii-C) touching, true edge cost | touching | c\*_ij | G-C | true |
| (iii-P) touching, true edge cost | touching | c\*_ij | **G-P** | true |
| (iv) corridor + pixel A* | from (iii-P) path ∪ 1-ring | pixel cost | pixel | true |
| (v) **regular 8-neighbour grid planner**, same node count | grid | node-mean | G-C | true |
| (vi) **Theta\*** (any-angle) on the full-resolution pixel grid | grid | pixel cost | any-angle | true |
| oracle | pixel grid | pixel cost | pixel | true |

Also report:
- share of current-planner edges joining **non-touching** superpixels, and how often steps along them cross true hazards;
- edges per graph: touching vs KNN;
- runtime per pair (build + search);
- **a metric-independence check:** score every superpixel path **both** with its own geometry and with the corridor-refined pixel path, so "optimal for the score by construction" cannot be the explanation.

**Decomposition table (A3):** gain from (i)→(ii) = topology, (ii)→(iii-C) = cost, (iii-C)→(iii-P) = geometry, (iii-P)→(iv) = realisation/refinement.

**G0 (pre-set) [owner confirm]:** Way 2 continues to learned models only if planner (iii-P) recovers **≥ 25 % of the gap** between (i) and the oracle in hazard-free success, with the **lower location-bootstrap CI bound > 10 %**.
- Fail: stop. The thesis result becomes "measured abstraction regret and its decomposition, plus corridor refinement"; the edge-GNN is not trained. Report and wait.
- If (ii) already closes most of what (iii) closes: the KNN-jump issue is the main fix; continue only if (iii-P) − (ii) ≥ 0.03 success **[owner confirm]**.

**G0b (pre-set):** G-P becomes the primary geometry if (iii-P) − (iii-C) ≥ 0.03 success with location CI excluding zero; otherwise G-C stays primary and G-P is an ablation.

**STOP W0:** table, decomposition, gate verdicts, jump statistics.

## W1 — Planning graph and edge labels (no training)

- `src/graph/touching.py`: `touching_edges(pixel_membership, connectivity=4) -> (edge_index, boundary_len)`.
  - **Vectorised:** stack horizontal and vertical neighbour label pairs, drop equal pairs, `np.unique(axis=1, return_counts=True)`. (Do not reuse the pure-Python loop in `build_rag_edges`.)
  - Cast `pixel_membership` (stored int16) to int64 before pair keys.
  - Unit tests: known adjacency, 4 vs 8 conn, isolated superpixels, **connectedness of the RAG**.
- `scripts/way2_edge_labels.py`: for every graph, compute touching edges, crossings (G-C and G-P), all labels of B1. Save as new sidecar files under `data/processed/way2_edges/{train,val}/`, with the **graph file hash and CNN checkpoint hash** stored in each sidecar. Never modify graph files. Assertions: every touching edge has a crossing, no NaN, valid fractions in [0, 1].
- Edge features from the **CNN map only** (never DEM):
  - along crossing: mean, max, p90, std of CNN probability; fraction above the calibrated decision threshold (E013 rule recomputed on the new CNN);
  - along shared boundary: mean, max, p90 on each side;
  - endpoints: node mean of i and j, |difference|, node max/p90;
  - geometry: crossing length, centroid distance, boundary length, angle, portal offset from centroid line;
  - image: |difference| of mean intensity and texture (node features 2, 7).
  - Optional elevation only if a co-registered CTX DTM exists (the `ctx` folder appears to be MAE imagery; report what is found).
- Report: edge counts, `y_any` and `y_any_clean` prevalence per location, `y_frac` distribution, **share of crossings that pass through a third superpixel**, feature ranges.

**STOP W1.**

## W1b — Out-of-fold CNN maps (conditional; avoids train/val feature shift)

**Why.** The CNN is trained on train tiles, so its train-time outputs are in-sample and cleaner than on val. Models trained on features from those maps (edge models here, and the D016 node runs) see a distribution they never meet at test time. This may also contribute to the node-level negative result (E017/E018).

**Step 1 — measure first (minutes, run BEFORE the D016 node runs).** Same pixel rule as E012 (2,048 valid px/tile, seed 0): per-location AUROC, PR-AUC and ECE of `cnn_v3clean_s42_best.pt` on train tiles vs val tiles; distribution of node-mean CNN probability (train vs val, KS statistic); calibration curves.

**Rule (pre-set, log before measuring) [owner confirm]:** OOF maps are required if mean per-location AUROC on train exceeds val by > 0.03, OR train ECE is less than half of val ECE.

**Step 2 — only if the rule fires (ask the owner first; ~4 × 3.5 h GPU + graph rebuild):**
- Split the 26 clean train locations into K = 4 location-grouped folds **[owner confirm K]**. Refit the CNN K times (same recipe as `cnn_v3clean`, seed 42), each on the other folds; predict the held-out fold's tiles. Val/test keep `cnn_v3clean_s42_best.pt`.
- **Rebuild the train graphs from the OOF maps** (`graphs_v3cnn_oof/train`), because the superpixel partition and the node features both come from the CNN map; edge features for training edges then also come from the OOF maps. Val graphs are unchanged.
- Use the OOF train graphs for the D016 node runs as well, so node-level and edge-level results share the same protocol.
- Report train-OOF vs val feature gaps (KS per feature) and CNN calibration OOF vs in-sample.

**If the rule does not fire:** train on in-sample maps; report the measured gap and state it as a limitation.

**STOP W1b.**

## W2 — Non-learned baselines (touching graph, val, CNN map, all pairs)

| Baseline | Edge probability p̂_ij / planner |
|---|---|
| B-node | mean of the two node-mean CNN probabilities (SuReNav-like node view) |
| B-mean | mean CNN probability along the crossing |
| **B-max** | **max** CNN probability along the crossing (main rival) |
| B-p90 | 90th percentile along the crossing |
| B-corridor | B-max path → corridor → pixel A* on CNN map in corridor (HPA*-style refinement; SuReNav-style stage) |
| B-grid8 | regular 8-neighbour grid, same node count, node-mean cost |
| B-theta | Theta\* on the coarse CNN-cost grid |
| B-pixel | pixel A* on the full CNN map (map-limited reference) |

Report success, tolerance curve, hazard length, regret, both gap-recovered forms, runtime.

## W3 — Choosing λ and cost form without touching val

- Train pairs file via the same rule as `make_pairs.py` (seed 1, 5 pairs/tile on a seeded 20 % sample of train tiles, all non-excluded train locations) → `results/pairs/pairs_train_way2.csv`.
- For every method (all W2 baselines, all W4 models): choose **cost form ∈ {linear, exponential}** and **λ ∈ {0.5, 1, 2, 4, 8, 16}** by hazard-free success on train pairs. Ties → smaller λ, linear first. Because success is non-smooth, **also log the tolerance-success AUC** on train pairs and use it as a tie-breaker. Freeze. Log choices.
- Learned models are scored on train pairs with **OOF** predictions (W1b) or a held-out 20 % of train locations (state which).
- **Calibrate p̂** (temperature or isotonic on train OOF) before choosing λ, so λ is comparable across methods.

## W4 — Learned edge models (3 seeds each)

Write G1 to the decision log first.

| Model | Inputs | Message passing | Purpose |
|---|---|---|---|
| M-mlp-edge | W1 edge features | no | edge-local features only |
| **M-mlp-nodes** (new) | [x_i, x_j, \|x_i−x_j\|, e_ij] | no | same inputs as the GNN, **no propagation** |
| **M-pool** (new) | M-mlp-nodes input + non-learned mean of 1- and 2-hop neighbour features | non-learned | message passing without learned attention |
| **M-gbdt** (new) | all of the above features | no | strong tabular baseline (`sklearn.ensemble.HistGradientBoostingRegressor` — no new dependency; LightGBM only if already installed in env `research`) |
| **M-gnn-edge** | node features → GNN encoder; MLP on [h_i, h_j, \|h_i−h_j\|, e_ij] | **yes (learned)** | the proposal |
| M-gnn-node | same encoder, node head; edge cost via B-node rule | yes | edge-vs-node (H5) |

- GNN encoder: anti-oversmoothing GATv2 variant from E017/E018, 2 layers, input skip, LayerNorm, z-scored features (train stats). Message passing on stored edges (KNN + bridges) **plus** touching edges (W6: touching only).
- Loss: soft BCE on `y_frac_clean` (hazard fraction after removing components < 3 px), weighted by crossing length; exclude `valid_frac` < 0.5. Auxiliary BCE on `y_any_clean` (weight 0.5): decide before training and log it. Primary training labels = **speckle-robust**; raw `y_frac` / `y_any` are a robustness row.
- Imbalance: report `y_any` prevalence; focal settings of the CNN only if plain soft BCE collapses (judged on **train** loss).
- Training: train split (OOF features if W1b fired, otherwise in-sample features, flagged), epoch selected by val edge PR-AUC on `y_any_clean`; max 100 epochs, patience 15; seeds 42, 123, 7; run names `way2_{mlpedge,mlpnodes,pool,gbdt,gnnedge,gnnnode}_s{seed}`.
- Guard: log edge AUROC per epoch; if best epoch ≤ 2 for all seeds, report "learned nothing beyond inputs".
- **W4c — grouped CV (power):** repeat the model comparison (not the final numbers) with location-grouped K-fold over train+val locations. Use it to confirm the ranking M-gnn-edge vs controls with more than 7 locations. Test split untouched.

## W5 — Path evaluation and decision (val)

Plan on touching edges with each model's frozen cost form and λ; score on the true map; all val pairs. Report mean ± std over seeds; location CIs; easy vs hard pair split.

| Method | Edge AUROC | PR-AUC | Success | Tol.-success AUC | Gap rec. (true) | Gap rec. (CNN) | Haz. length | Regret med/p90 | Runtime |
|---|---|---|---|---|---|---|---|---|---|
| (i) current | | | | | 0 | 0 | | | |
| B-node, B-mean, **B-max**, B-p90 | | | | | | | | | |
| M-mlp-edge, M-mlp-nodes, M-pool, M-gbdt | | | | | | | | | |
| **M-gnn-edge** | | | | | | | | | |
| M-gnn-node | | | | | | | | | |
| B-corridor, M-gnn-edge + corridor | | | | | | | | | |
| B-grid8, B-theta, B-pixel | | | | | | | | | |
| W0 ceiling (iii-P) / oracle | — | — | | | | | | | |

**G1 (pre-set) [owner confirm thresholds]** — what the thesis may claim (Holm-corrected over H3/H4/H5):
- **H3** holds if the best of {B-max, M-mlp-edge, M-gbdt, M-gnn-edge} beats B-node on success with location CI excluding zero and ≥ 5 of 7 locations improved.
- **H4** holds if M-gnn-edge beats **every** control (B-max, M-mlp-edge, M-mlp-nodes, M-pool, M-gbdt): 3-seed mean difference > seed std, location CI excluding zero, ≥ 5 of 7 locations improved, hazard length not worse, and the ranking confirmed in W4c.
- **H5** holds if M-gnn-edge beats M-gnn-node by the same criteria.
- If H4 fails: report "edge costs recover X % of abstraction regret; message passing adds nothing beyond edge-local/tabular features". No further tuning on val.

**STOP W5.**

## W6 — Ablations (final configuration; 3 seeds where learned)

1. 4- vs 8-connectivity; min boundary length 3 px.
2. Message passing on touching only vs KNN + touching.
3. Without boundary / without crossing features.
4. Hard block (p̂ > τ, τ from train pairs) vs continuous cost.
5. Adaptive SLIC vs uniform SLIC vs regular grid (same node count), on the true map and with the best method.
6. Slope-limit sensitivity 15/20/25/30° (recompute labels; no retraining), as in E014.
7. **Label robustness:** raw vs speckle-cleaned vs footprint-dilated labels; confirm H3/H4/H5 verdicts do not change.
8. Geometry: G-C vs G-P in the final method.
9. **Graph leakage row (optional):** label-driven vs label-free graphs (W-1 task 4) for the final method.
10. In-sample vs OOF training features (W1b) for the final method.

## W7 — Uncertainty on edges (optional, after W5)
- Edge uncertainty = std of p̂_ij over the 3 seeds (seed ensemble beat MC dropout in E010).
- `c_ij = len_ij · (1 + λ(p̂_ij + k·σ_ij))`, k ∈ {0, 0.5, 1, 2}; k, λ on train pairs.
- Report success vs path length per k; edge ECE and sparsification (AUSE).

## W8 — Runtime and memory
Per tile, warm-up excluded, median and p90: CNN inference, SLIC, graph + touching edges, GNN inference, A* on touching edges, corridor pixel A*, full pixel A*, Theta\*. The claim is that the graph's value is **cost, not accuracy**; B-pixel is the accuracy reference.

## W9 — Final test (once, owner instruction only)
After settings are frozen and the owner has committed: run the W5 table (and chosen W6 items) on test, **once**. Record in the registry. No changes after. The thesis states test was viewed during earlier development (E005 and before). (There is currently no separate OOD split: `data/splits/test_ood.txt` was removed and only `test.txt` exists; do not create one after seeing results.)

## B-summary

| Step | Gate / output | Owner action |
|---|---|---|
| W-1 | G-1: label-free graphs, leakage size | OK |
| W0 | G0, G0b, decomposition table | go / stop; geometry choice |
| W1, W1b | edge files, OOF maps, shift report | OK |
| W2–W3 | baseline table, cost form + λ per method | OK |
| W4–W5 | G1: H3, H4, H5 verdicts | decide framing |
| W6–W8 | ablations, uncertainty, runtime | OK |
| W9 | test once | commit first |

Rough cost (estimates, measure as you go): W-1 ≈ minutes (assertion; a rebuild only if it fails); W0 ≈ 2–3 h; W1 ≈ 1–3 h (vectorised); W1b ≈ minutes to measure; if the rule fires, ≈ 4 × 3.5 h CNN + train graph rebuild (GPU, largest new cost); W2–W3 ≈ 3 h; W4 ≈ 18 learned runs, small (MLP/GBDT minutes, GNN ≈ 1.5 h each) plus W4c; W5 ≈ 2–3 h; W6 ≈ 1–2 days; W7 ≈ 2 h; W8 ≈ 1 h.

---

# Part C — Context, framing, risks

## C1. Prior work and difference
Verify every citation's metadata before use (per CLAUDE.md). **I have not verified these entries.**

| Work | What it does | Difference from Way 2 |
|---|---|---|
| **SuReNav** (Koh et al., ICRA 2026, arXiv 2602.06807) | SLIC graph, GraphGPS predicts **node** costs, differentiable graph A*, fine-grid refinement; urban, human-drawn paths | Way 2 predicts **edge** costs; HiRISE Mars imagery; supervised from a pixel true map and oracle; measures and decomposes abstraction regret. Corridor + grid is a **baseline** (B-corridor). |
| GraphMP (Zang et al., NeurIPS 2023); Yu & Gao (NeurIPS 2021) | GNN predicts edge collision status | Configuration-space motion planning |
| Endo, Taniai, Ishigami (Sci. Reports 2026) | per-edge slip on 4-neighbour grid; synthetic | No GNN, no superpixels |
| Lamarre & Kelly (arXiv 2505.13674) | risk-averse Mars routing with uncertain edge traversability | Way 2 can supply learned edge probabilities (future work) |
| Neural A* (Yonetani et al., ICML 2021) | learned per-**cell** cost | Cell costs cannot represent border hazards |
| Classical planners: HPA*, Theta*/Field D*, navigation-mesh portal graphs | hierarchical / any-angle / portal-based planning | Used as baselines and as the origin of the G-P geometry; **also search for Mars-rover onboard planners (e.g., enhanced autonomy navigation) and traversability-learning papers before submission** |

Before submission: citation crawl of papers citing SuReNav, GraphMP, Endo et al.; LPSC abstracts 2016–2026.

## C2. What the thesis can claim

| Outcome | Claim |
|---|---|
| G0 passes, H3 + H4 + H5 hold | "A GNN that predicts edge costs between touching superpixels recovers X % of the abstraction regret on HiRISE terrain, beating node-cost, rule-based and non-message-passing learned edge costs." |
| G0 passes, H3 holds, H4 fails | "Edge-level costs recover X %; a simple rule / gradient-boosted model is as good as the GNN; message passing adds nothing beyond edge-local features." |
| G0 passes only via geometry (G0b) | "Most of the measured regret was path-realisation geometry; portal paths recover it." |
| G0 fails | "We measure and **decompose** the abstraction regret (0.318 vs 0.715 with perfect maps) and show where it lives; corridor refinement recovers Y %." |

Always kept: the admissible-heuristic fix (K007), the oracle/regret analysis (E015), the node-level negative result (E017/E018), the seed-ensemble uncertainty result (E010), the data-quality audit, **and the label-leakage audit (W-1)**.

## C3. Limitations to state in the thesis
- Ground truth is a DEM-derived proxy (slope/roughness thresholds at 1 m); no wheel–terrain interaction (sand sinkage, slip). The same labels train and score the models.
- Only ~7 val locations; inference is at location level; claims are phrased accordingly.
- Label noise near the 20° threshold; speckle robustness is reported, not eliminated.
- 1-pixel crossings approximate a rover footprint; dilated labels are a sensitivity check.

## C4. Risks and handling

| Risk | Handling |
|---|---|
| B-max or GBDT matches the GNN | G1 requires beating all controls; otherwise a reported negative result, no rescue tuning |
| Label-driven superpixels inflate val | W-1 assertion + default change; G-1 |
| Centroid-polyline artefact mistaken for abstraction regret | G-P geometry, decomposition table, G0b |
| Train/val feature shift (in-sample CNN) | W1b OOF maps or declared limitation |
| Metric is the planner's own objective | corridor-refined / own-geometry double scoring; tolerance curves |
| Edge labels and scoring disagree | one crossing geometry per run (B1) |
| Non-convex superpixels, crossings through a third region | accepted; share reported (W1) |
| λ tuned on val | λ and cost form chosen on train pairs (W3) |
| Few val locations | location-level inference, grouped CV (W4c), effect sizes, Holm correction |
| Polar / Canyon Walls dominate | reported separately / with and without |
| Speckle labels | raw vs cleaned vs dilated (W6.7) |
| Corridor + pixel A* makes the graph look unnecessary | W8 runtime; B-pixel is the accuracy reference |
| Scooped by a 2026 paper | citation crawl before submission |

## C5. Thesis writing notes
- Define "abstraction regret" once (A3) and use it consistently.
- In the thesis, replace internal labels ("Way 2", W-numbers, D/E/K IDs) with numbered sections; keep an appendix mapping IDs to registry entries.
- Give negative and positive results equal prominence.

## C6. Thesis checklist
- [ ] G-1, G0, G0b, G1 written before their experiments (D-IDs: G-1 = D017, G0 = D021 (verdict D022 = stop; v2 reconciliation D023), G0b = D023 (applied after W0 was measured; agrees with pre-registered R3 in D021), G1 = not written — W4/W5 not run)
- [ ] Label-free graphs verified by assertion (W-1); default changed
- [ ] Touching-edge definition, both crossing geometries and both cost forms stated in Methods
- [ ] CNN train-vs-val shift measured; OOF maps + OOF train graphs used if the rule fired, otherwise limitation stated (W1b)
- [ ] Decomposition table (cost / topology / geometry / refinement)
- [ ] λ and cost form per method listed, chosen on train pairs
- [ ] Baselines shown with the GNN: B-node, B-max, B-corridor, B-grid8, B-theta, B-pixel, M-mlp-nodes, M-pool, M-gbdt
- [ ] 3 seeds; location-level inference; Holm correction; Polar / Canyon Walls notes
- [ ] Tolerance-success curves; raw / cleaned / dilated label results
- [ ] Runtime table
- [ ] SuReNav comparison paragraph; citations verified
- [ ] Limitations section (C3)
- [ ] Test run once, after commit

---

# Appendix R — What changed from v1 and why

| # | Issue found in review | Fix in v2 |
|---|---|---|
| 1 | Train/val graphs allocate nodes from true DEM labels (`graph_builder.py`) | New **W-1** check (the pipeline was already label-free since E001; default changed, assertion added); rule G-1; optional diagnostic W6.9 |
| 2 | Metric is optimal for the planner by construction; centroid polylines conflate geometry with abstraction | Portal geometry **G-P**, three-way regret decomposition (A3), rule G0b, double scoring, extra baselines (grid8, Theta\*) |
| 3 | CNN is in-sample on train; edge models see unrealistically clean features | New **W1b**: measure the shift first; OOF CNN maps + OOF train graphs only if the pre-set rule fires; explicit fallback |
| 4 | H4 not identified (GNN gets more inputs than the MLP) | New controls: M-mlp-nodes, M-pool, M-gbdt; G1 requires beating all |
| 5 | Inference unit and power (7 locations; seed std ≠ generalisation) | Location-level inference, Holm correction, effect sizes primary, grouped CV (W4c) |
| 6 | 1-px, speckle-sensitive labels; brittle binary success | Speckle-cleaned and footprint labels; tolerance-success curves; robustness ablation |
| 7 | "Gap recovered" ignores CNN map error | Two references (true-map oracle, CNN-map B-pixel) |
| 8 | G0 thresholds unjustified; linear-only cost | Thresholds flagged **[owner confirm]** with CI condition; linear + exponential cost forms, admissibility per form |
| 9 | Missing classical baselines | Theta\*, HPA\*-style corridor, regular 8-grid, navmesh-portal geometry |
| 10 | Slow, fragile edge extraction | Vectorised `touching_edges`, int64 cast, file hashes, connectivity test |
| 11 | Limitations and writing | C3 limitations, C5 writing notes, extended checklist |

# Appendix S — Corrections after checking v2 against the code (2026-10-13)

| # | v2 said | Correction |
|---|---|---|
| S1 | `complexity_driver = risk_target if risk_target is not None else h_final`, so train/val graphs are label-driven; rebuild into `graphs_v3cnn_lf` | The code has a `use_target_for_slic` switch; `precompute_graphs.py` passes `False` and records it (E001), and the E009–E018 graphs are relabelled copies (D005). W-1 is now a check + default change, not a rebuild. Graph directory stays `graphs_v3cnn`. |
| S2 | W1b OOF refits unconditional | Measure the train-vs-val shift first (minutes) with a pre-set rule; refit only if it fires (~14 h GPU). |
| S3 | OOF maps used only for edge features | If OOF fires, the **train graphs are rebuilt from OOF maps** too (partition and node features come from the CNN map), and the D016 node runs use them as well. |
| S4 | M-gbdt = LightGBM | Use scikit-learn `HistGradientBoosting*` (no new dependency; CLAUDE.md). LightGBM only if already installed. |
| S5 | `R_map = S_B-pixel(CNN map) − S_oracle`-style | `R_map = S_oracle(true) − S_B-pixel(CNN)` (sign and definition fixed). |
| S6 | Theta\* "coarse resolution matched" | Theta\* on the full-resolution pixel grid (compares any-angle vs 8-connected oracle on equal terms); the coarse comparison is B-grid8. |
| S7 | Training target `y_frac` but "primary label speckle-robust" | Added `y_frac_clean`; the loss uses it. |
| S8 | "Optionally evaluate on the OOD location" | No OOD split exists now (`test_ood.txt` deleted, only `test.txt`); do not create one after seeing results. |
| S9 | Footprint width unspecified | Perseverance width 2.7 m → ±1 px (owner confirm). |
