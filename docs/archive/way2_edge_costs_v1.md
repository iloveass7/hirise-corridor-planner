# Way 2 — The GNN learns edge costs for rover planning

Written 2026-10-13 for the owner and for Claude Code. Part A explains the idea. Part B is the executable plan (phases with STOP points and pre-set decision rules). Part C covers prior work, thesis framing, risks and checklists.

---

# Part A — The idea

## A1. One-sentence summary
**The CNN sees the terrain; the GNN turns it into a map the rover can plan on** — by predicting, for every pair of *touching* superpixels, how risky it is to cross from one to the other, and A* plans on those predicted edge costs.

## A2. Why this, and why now (our own evidence)

| Finding | Source | What it means |
|---|---|---|
| Node-level GNN (6 variants × 3 seeds) never beats the superpixel mean of the CNN map (0.9208); an MLP with no message passing ties every GNN | E009, E017, E018 | Predicting node risk is a job the CNN already does. The GNN has no new information and no new job. |
| Pixel-level oracle reaches 0.715 hazard-free success; the superpixel planner on the **true** map only 0.318; CNN-baseline 0.300; GNN 0.303 | E015, E018 | About 95 % of the gap to the best path comes from **planning on superpixels**, not from map quality. A better map cannot close it. |
| Planner edges are the GNN's KNN-similarity edges (5 most similar superpixels by position + features), with adjacency edges only added to connect components | `src/graph/edges.py` | A planner step can **jump between superpixels that do not touch**, skipping whatever lies between (hypothesis, measured in W0). |
| Edge cost = function of the two **node means** (`src/planning/astar.py`) | code | A thin hazard on the border between two safe-looking superpixels (a crater rim, a scarp) is averaged away. |

So the information the planner needs lives **between** regions, on edges. That is exactly where message passing can matter: an edge has two sides and a border, and the two neighbours together carry information neither carries alone.

## A3. What changes in the pipeline

```
Before:  HiRISE image -> CNN hazard map -> adaptive SLIC -> KNN graph -> node risk (mean / GNN) -> A* on KNN edges
Way 2:   HiRISE image -> CNN hazard map -> adaptive SLIC -> graph ------------------------------> 
             - message-passing graph (KNN + touching edges, unchanged)       -> GNN node embeddings
             - planning graph = TOUCHING edges only (region adjacency graph) -> GNN edge head -> edge cost
                                                                              -> A* on touching edges
           (optional final stage) superpixel path = corridor -> pixel A* inside the corridor
```

What stays: CNN (`cnn_v3clean_s42_best.pt`, D014/D015), labels (v3: slope ≥ 20° or roughness ≥ 2 m), adaptive SLIC, oracle, pixel path scoring, pairs file, admissible A* heuristic.

## A4. The hypotheses (each tested by a named experiment)

- **H1 (graph structure):** planning only on touching edges recovers part of the gap between the superpixel planner and the oracle, even with node-mean costs. → W0 (ii) vs (i).
- **H2 (edge costs, ceiling):** with *true* edge costs (the hazard actually crossed), the touching-edge planner recovers much more of the gap. This is the ceiling for any learned edge model. → W0 (iii).
- **H3 (learning edge costs):** a model that predicts edge costs from the CNN map beats node-mean costs on paths. → W4/W5, model vs node-mean baseline.
- **H4 (message passing earns its place):** the GNN edge head beats (a) a non-learned rule (worst CNN risk along the crossing) and (b) an MLP edge head with the same features. → W5. If H4 fails, the thesis still has H1–H3 (representation result) and an honest negative result for message passing.
- **H5 (edge vs node):** on the same graph and the same GNN encoder, an edge head gives better paths than a node head. → W5 ablation (answers SuReNav, see C1).

---

# Part B — Executable plan

## B0. Ground rules (apply to every phase)

1. No commits, no destructive git. New files only; never overwrite existing checkpoints, graphs, tables or logs. Use run-specific names (`way2_*`).
2. **Val only** for development. Test is used once, at the end, by owner instruction (W9).
3. Pre-set rules below are written to the decision log **before** the experiment they govern (next free D-number). Record registry entries (next free E-number) and known issues (next free K-number).
4. Change one thing at a time; keep old behaviour available behind flags.
5. Do not edit shared code while a GPU run is active. Check `nvidia-smi` first.
6. Learned models: **3 seeds (42, 123, 7)**. Report mean ± std, per-location deltas, location bootstrap CIs (2,000 resamples) and Wilcoxon over 7 locations (p-value floor 0.0156, K019). Report Polar_057851 separately; report with and without Canyon Walls_059382 (K016).
7. Run Python via `conda run -n research`. Never claim a test passed unless it ran and passed.

**Inputs (from the trimmed Phase 4 of `docs/cnn_retrain.md`):**
- Graphs: `data/processed/graphs_v3cnn/{train,val}` (built from `cnn_v3clean_s42_best.pt`, D010/D011 locations excluded). Each graph stores `pixel_membership` (H×W superpixel label map), so touching edges and edge labels can be computed **without rebuilding graphs**.
- Pairs: `results/pairs/pairs_val.csv` (20 pairs/tile, seed 0). Pairs whose start and goal share a superpixel on the new graphs are dropped for all methods (count reported in Phase 4.4).
- Pixel cost and scoring: `src/evaluation/path_scoring.py` (`pixel_cost_grid`, `score_path`); oracle: `src/planning/grid_astar.py` (MCP_Geometric).

## B1. Definitions (fixed for the whole of Way 2)

- **Touching edge (i, j):** superpixels i and j share at least one pixel boundary under **4-connectivity** in `pixel_membership`. Undirected; both directions added. (Ablation W6: 8-connectivity; minimum boundary length ≥ 3 px.)
- **Crossing of edge (i, j):** the straight pixel line from centroid(i) to centroid(j) — the same geometry used by the existing superpixel path scoring (start pixel → centroids → goal pixel). Rasterise with the same line routine as `score_path`.
- **True edge cost c*_ij:** the sum of the oracle pixel cost (`pixel_cost_grid` on the true v3 map) over the rasterised crossing. Because path scoring integrates the same pixel cost along the same lines, a planner using c*_ij on touching edges optimises exactly what the score measures (up to the start/goal segments).
- **Edge labels (per edge, from the TRUE map):**
  - `y_frac` = fraction of valid crossing pixels that are hazardous (v3 rule) — primary training target, in [0, 1];
  - `y_any` = 1 if any crossing pixel is hazardous — reported as edge AUROC / PR-AUC;
  - `len_px` = crossing length in pixels; `valid_frac` = fraction of valid pixels (edges with `valid_frac` < 0.5 are excluded from training loss and flagged).
- **Predicted edge cost for planning:** `c_ij = len_ij × (1 + λ · p̂_ij)`, with p̂_ij in [0, 1] the model's predicted hazard fraction, and len normalised by tile diagonal exactly as the current planner does. λ is chosen per method on **train pairs** (B2-W3), never on val. (Ablation W6: hard block if p̂ > τ.)
- **Heuristic:** the admissible heuristic from K007, re-derived for this cost: `h = c_min × dist / tile_diag` with `c_min` = the minimum cost per unit normalised length (= 1 when p̂ = 0). Add a unit test proving admissibility and consistency.
- **Success** = path reaches goal with zero true-hazard pixels. **Hazard length** = true hazardous pixels on the path × pixel size (m). **Regret** = (C(path) − C(oracle)) / C(oracle) on the true pixel cost. **Gap recovered** = (S_method − S_(i)) / (S_oracle − S_(i)), where S = success and (i) = current KNN node-mean planner on the same map.

## W0 — Ceiling check on the TRUE map (no training) — the go/no-go gate

Write the gate rule (G0) to the decision log first.

New script `scripts/way2_ceiling.py`, val only, all pairs:

| Planner | Graph edges | Edge cost | Map |
|---|---|---|---|
| (i) current | KNN (+ bridges) as stored | node-mean (current `astar.py`) | true risk |
| (ii) touching, node-mean | touching (4-conn) | node-mean | true risk |
| (iii) touching, true edge cost | touching | c*_ij (true crossing cost) | true |
| (iv) corridor + pixel A* | from (iii)'s superpixel path: union of path superpixels + 1-ring neighbours | pixel A* (oracle cost) restricted to the corridor | true |
| oracle | pixel grid | pixel cost | true |

Also report:
- share of current planner edges that join **non-touching** superpixels, and how often path steps along such edges cross true hazards (tests the "jumping" hypothesis);
- mean number of touching edges per graph vs KNN edges;
- runtime per pair for each planner (build + search), same machine.

**G0 (pre-set):** Way 2 continues to learned models only if planner (iii) recovers **at least 25 % of the gap** between (i) and the oracle in hazard-free success (pooled over val, with location CI reported).
- If (iii) < 25 %: stop. The superpixel abstraction itself is the limit; the thesis result becomes "measured abstraction regret + corridor refinement", and the edge-GNN is not trained. Report and wait for the owner.
- If (ii) alone already closes most of what (iii) closes, record it: the KNN-jump bug is the main fix and learned edge costs have little room (go on only if (iii) − (ii) ≥ 0.03 success).

**STOP W0:** report the table, the gate verdict, and the jump statistics.

## W1 — Planning graph and edge labels (no training)

- New module `src/graph/touching.py`: `touching_edges(pixel_membership, connectivity=4) -> edge_index` (+ shared-boundary length per edge). Unit tests on tiny label maps (known adjacency, 4 vs 8 connectivity, isolated superpixels).
- New script `scripts/way2_edge_labels.py`: for every train and val graph, compute touching edges, crossings, `y_frac`, `y_any`, `len_px`, `valid_frac`, boundary length; save as a NEW sidecar file per graph under `data/processed/way2_edges/{train,val}/` (do not modify graph files). Assert: every touching edge has a crossing; no NaN; valid fractions in [0, 1].
- Edge features computed from the **CNN map** (never from the DEM):
  - along the crossing: mean, max, p90, std of CNN hazard probability; fraction above the calibrated decision threshold (E013 rule recomputed on the new CNN, train/val rules unchanged);
  - along the shared boundary (pixels of i adjacent to j and vice versa): mean, max, p90 of CNN probability;
  - endpoint summaries: node-mean CNN probability of i and j, |difference|, node max/p90;
  - geometry: crossing length, centroid distance, shared boundary length, angle;
  - image: |difference| of mean intensity and texture (existing node features 2, 7, as used before).
  - Optional (only if available): coarse elevation difference/slope between centroids from a CTX DTM. Check `data/raw/` — the existing `ctx` folder appears to be MAE pretraining imagery, not DTMs; do not add elevation unless a co-registered CTX DTM exists. Report what was found.
- Report: number of edges, `y_any` prevalence per location, distribution of `y_frac`, feature ranges.

**STOP W1.**

## W2 — Non-learned baselines (no training)

All on the same touching-edge graph, val, all pairs, predicted (CNN) map:

| Baseline | Edge probability p̂_ij |
|---|---|
| B-node | mean of the two node-mean CNN probabilities (node-cost view, SuReNav-like) |
| B-mean | mean CNN probability along the crossing |
| **B-max** | **max CNN probability along the crossing** (main rival to the GNN) |
| B-p90 | 90th percentile along the crossing |
| B-corridor | B-max superpixel path → corridor → pixel A* on the CNN map inside the corridor |
| B-pixel | pixel A* on the full CNN map (no graph; the map-limited reference) |

Report success, hazard length, regret, gap recovered, runtime. This tells how much of the W0 ceiling simple rules already reach.

## W3 — Choosing λ (and τ for the ablation) without touching val

- Make a pairs file for **train** tiles with the same rule as `make_pairs.py` (seed 1, 5 pairs per tile on a seeded 20 % sample of train tiles, all train locations except the excluded ones) → `results/pairs/pairs_train_way2.csv`.
- For each method (every baseline in W2 and every learned model in W4), choose λ from the grid {0.5, 1, 2, 4, 8, 16} by hazard-free success on these train pairs (ties → smaller λ). Freeze it. Log the chosen λ per method.
- Learned models are scored on train pairs with their **out-of-fold** predictions or with the trained model on train (state which; prefer a held-out 20 % of train locations, as in E016).

## W4 — Learned edge models (3 seeds each)

Write the success criteria (G1, below) to the decision log first.

| Model | Inputs | Message passing | Output |
|---|---|---|---|
| M-mlp | W1 edge features | none | p̂_ij |
| **M-gnn-edge** | node features (11-D + node CNN stats) → GNN encoder; then MLP on [h_i, h_j, \|h_i − h_j\|, e_ij] | yes | p̂_ij |
| M-gnn-node | same GNN encoder, node head (predict node hazard fraction); edge cost from node predictions as in B-node | yes | node p̂ → edge |

- GNN encoder: the anti-oversmoothing GATv2 variant from E017/E018 (the only node-level fix that helped), 2 layers, input skip, LayerNorm, z-scored features (train statistics). Message passing on the stored graph edges (KNN + bridges) **plus** touching edges (ablation W6: touching only).
- Loss: soft BCE on `y_frac`, weighted by crossing length (long crossings matter more for paths); exclude edges with `valid_frac` < 0.5. Optional auxiliary BCE on `y_any` (weight 0.5) — decide before training, log it.
- Class imbalance: report `y_any` prevalence; use the same focal settings as the CNN only if plain soft BCE collapses (check on train loss, not val).
- Training: train split (clean), select epoch by val **edge PR-AUC on `y_any`** (consistent with the CNN selection practice); max 100 epochs, patience 15; seeds 42, 123, 7; run names `way2_{mlp,gnnedge,gnnnode}_s{seed}`.
- Guard against the node-level failure mode: log edge AUROC per epoch; if best epoch ≤ 2 for all seeds, report it (the model learned nothing beyond its inputs).

## W5 — Path evaluation and the decision (val)

For each model and seed: plan on touching edges with its frozen λ; score on the true map; all val pairs.

Report table (mean ± std over seeds; location CIs):

| Method | Edge AUROC (y_any) | Edge PR-AUC | Success | Gap recovered | Hazard length (m) | Regret (median, p90) | Runtime/pair |
|---|---|---|---|---|---|---|---|
| (i) current planner, CNN map | | | | 0 | | | |
| B-node, B-mean, **B-max**, B-p90 | | | | | | | |
| M-mlp | | | | | | | |
| **M-gnn-edge** | | | | | | | |
| M-gnn-node | | | | | | | |
| B-corridor, M-gnn-edge + corridor | | | | | | | |
| B-pixel (no graph) | | | | | | | |
| W0 ceiling (iii) / oracle | — | — | | | | | |

Split every path metric into easy / hard pairs.

**G1 (pre-set) — what the thesis may claim:**
- **H3 holds** if the best edge-cost method (any of B-max, M-mlp, M-gnn-edge) beats B-node on hazard-free success with the location CI excluding zero and ≥ 5 of 7 locations improved.
- **H4 holds (GNN contribution)** if M-gnn-edge beats **both** B-max and M-mlp on hazard-free success: 3-seed mean difference > seed std, location CI excluding zero, ≥ 5 of 7 locations improved, and hazard length not worse.
- **H5 holds** if M-gnn-edge beats M-gnn-node by the same criteria.
- If H4 fails: report "learned edge costs (or a simple max rule) recover X % of abstraction regret; message passing adds nothing beyond edge-local features" — a valid, honest result. Do not tune further on val to rescue it.

**STOP W5.**

## W6 — Ablations (only for the final configuration, 3 seeds where learned)

1. Touching edges 4- vs 8-connectivity; minimum boundary length 3 px.
2. Message passing on touching edges only vs KNN + touching.
3. Without boundary features / without crossing features (which edge features matter).
4. Hard block (p̂ > τ, τ from W3 on train pairs) vs continuous cost.
5. Adaptive SLIC vs uniform SLIC vs regular square grid (same number of nodes), on the true map (W0 design) and with the best method — tests whether *adaptive* superpixels earn their place.
6. Slope-limit sensitivity 15/20/25/30° for the final comparison (recompute true crossing labels; no retraining) — matches E014.

## W7 — Uncertainty on edges (optional, after W5)

- Edge uncertainty = std of p̂_ij over the 3 seeds (seed ensemble — it beat MC dropout in E010).
- Risk-aware cost `c_ij = len_ij × (1 + λ · (p̂_ij + k · σ_ij))`, k ∈ {0, 0.5, 1, 2}; k and λ chosen on train pairs.
- Report success vs path length per k; edge-level reliability (ECE) and sparsification (AUSE).

## W8 — Runtime and memory

Measure on the same machine, warm-up excluded, per tile: CNN inference, SLIC, graph + touching edges, GNN inference, A* on touching edges, corridor pixel A*, full-tile pixel A*. Report median and p90. This supports the claim that planning on superpixels is cheaper than full pixel planning, and shows the price of the corridor stage.

## W9 — Final test (once, owner instruction only)

After all settings are frozen and the owner has committed the code: run W5's table (and the final W6 items the owner chooses) on the test split, once. Record in the registry. No changes after this run. The thesis states that test was viewed during earlier development (E005 and before).

## B-summary: STOP points and gates

| Step | Gate / output | Owner action |
|---|---|---|
| W0 | G0: ceiling ≥ 25 % of gap? jump statistics | go / stop |
| W1 | edge files, feature report | OK |
| W2–W3 | baseline table, λ per method | OK |
| W4–W5 | G1: H3, H4, H5 verdicts | decide framing |
| W6–W8 | ablations, uncertainty, runtime | OK |
| W9 | test once | commit first |

Rough cost (estimates, measure as you go): W0 ≈ 1–2 h; W1 ≈ 2–4 h (CPU); W2–W3 ≈ 2 h; W4 ≈ 9 runs × ~1.5 h ≈ 14 h GPU; W5 ≈ 2 h; W6 ≈ 1–2 days; W7 ≈ 2 h; W8 ≈ 1 h.

---

# Part C — Context, framing and risks

## C1. Prior work and how Way 2 differs
(From the literature report `GNN directions prior work.md`; verify every citation's metadata before using it, per CLAUDE.md.)

| Work | What it does | Difference from Way 2 |
|---|---|---|
| **SuReNav** — Koh, Jung, Lee, Park, ICRA 2026 (arXiv 2602.06807) | SLIC superpixel graph with adjacency edges; GraphGPS predicts **node** costs; differentiable graph A*; fine grid A* refines the path; urban maps, trained on human-drawn paths, Spot robot | Way 2 predicts **edge** costs (hazards on borders); real HiRISE orbital imagery and Mars hazards; supervised from a pixel-level true map and oracle, not human demonstrations; measures abstraction regret. Its corridor + grid stage is a **baseline** here (B-corridor), not a claim. |
| GraphMP — Zang et al., NeurIPS 2023 | GNN predicts edge collision status; differentiable graph A* | Configuration-space motion planning, not terrain cost from imagery |
| Yu & Gao — NeurIPS 2021 | GNN predicts which edges are collision-free on sampled graphs | Same pattern (GNN edges + search), different domain |
| Endo, Taniai, Ishigami — Scientific Reports 2026 | Per-edge slip distribution on a 4-neighbour grid; risk-aware A*; synthetic; HiRISE named as future work | No GNN, no superpixels, synthetic data |
| Lamarre & Kelly — arXiv 2505.13674 | Risk-averse Mars route planning on graphs with uncertain, correlated edge traversability (hand-drawn graphs, model-based probabilities) | Way 2 could supply learned edge probabilities to such a planner (future work) |
| Neural A* — Yonetani et al., ICML 2021 | Learns a cost per grid **cell** | Cell (node) costs cannot represent border hazards |

Before submission: search papers citing SuReNav, GraphMP and Endo et al. 2026, and LPSC abstracts 2016–2026, for anything newer.

## C2. What the thesis can claim (depending on G0/G1)

| Outcome | Claim |
|---|---|
| G0 passes, H3 + H4 + H5 hold | "A GNN that predicts edge costs between touching superpixels recovers X % of the abstraction regret of superpixel planning on HiRISE terrain, beating node-cost and rule-based edge costs." (main contribution) |
| G0 passes, H3 holds, H4 fails | "Edge-level costs recover X % of abstraction regret; a simple max rule is as good as learned models; message passing adds no information beyond edge-local CNN statistics." (representation result + honest negative result for the GNN) |
| G0 fails | "We measure the abstraction regret of superpixel planning on Mars terrain (0.318 vs 0.715 even with perfect maps) and show it is structural; corridor + pixel refinement recovers Y %." (measurement result) |

In every case the thesis also keeps: the admissible-heuristic fix (K007), the oracle/abstraction-regret analysis (E015), the node-level negative result (E017/E018), the seed-ensemble uncertainty result (E010), and the data-quality audit.

## C3. Risks and how the plan handles them

| Risk | Handling |
|---|---|
| The max rule (B-max) matches the GNN, as the node GNN matched the mean | G1 requires beating B-max and M-mlp; if not, report as negative result, no rescue tuning |
| Edge labels and path scoring measure different pixels | B1 fixes one crossing geometry (centroid-to-centroid line) for labels, costs and scoring |
| Non-convex superpixels: centroid outside the region, crossing passes through a third superpixel | Accepted: labels cover the actual crossing pixels; report the share of such crossings |
| λ tuned on val inflates results | λ chosen on train pairs only (W3) |
| Too few val locations (7) | Per-location deltas, p-value floor reported, claims phrased accordingly |
| Polar (very low prevalence) and Canyon Walls (misregistered) dominate | Reported separately / with and without |
| Label noise speckle near 20° (K017, K023) produces "hazard" crossings that are DTM artefacts | Ablation: recompute crossing labels ignoring isolated hazard pixels (< 3 px components) and check conclusions don't change |
| Corridor + pixel A* makes the graph look unnecessary | Report runtime (W8): the graph's value is cost, not accuracy; B-pixel is the accuracy reference |
| Scooped by a 2026 paper | Citation crawl before submission (C1) |

## C4. Thesis checklist for Way 2
- [ ] G0 and G1 written before their experiments (decision-log IDs recorded here: G0 = D___, G1 = D___)
- [ ] Touching-edge definition, crossing geometry and cost formula stated in Methods
- [ ] λ per method, chosen on train pairs, listed in a table
- [ ] Baselines B-node, B-max, B-corridor, B-pixel always shown next to the GNN
- [ ] 3 seeds, per-location deltas, Polar/Canyon Walls notes
- [ ] Runtime table
- [ ] SuReNav comparison paragraph
- [ ] Test run once, after commit

---

# Revision 1 — changes after external review (2026-10-13)

These changes override the sections above where they conflict. Apply them before W0.

## R1. Leak check (review 2.1) — before W0
- Current pipeline is leak-free: `scripts/precompute_graphs.py` passes `use_target_for_slic=False` and stores it in `graph_stats` (E001); `graphs_physical_v3` are relabelled copies of those graphs (D005).
- Remaining risk: `src/graph/graph_builder.build_graph(..., use_target_for_slic=True)` defaults to the leaky mode and `build_graph_from_npy` uses that default. Change the default to `False` (log as a known issue + decision), and add to `scripts/check_graphs.py` an assertion that every graph has `graph_stats["use_target_for_slic"] is False`. Run it on `graphs_v3cnn` before W0. State in Methods: "superpixel partitions are computed from the CNN map only; DEM labels are used only for node/edge labels".

## R2. CNN in-sample shift (review 2.3) — measure BEFORE the D016 node runs and before W4
- Measure on the same pixel sampling rule as E012 (2,048 valid px/tile, seed 0): new CNN (`cnn_v3clean_s42_best.pt`) per-location AUROC, PR-AUC and ECE on **train** tiles vs **val** tiles; plus the distribution of node-mean CNN probability (train vs val) and the calibration curve on each.
- Pre-set rule (log as a decision before measuring): if mean per-location AUROC on train exceeds val by > 0.03, OR train ECE is less than half of val ECE, the CNN features are treated as in-sample-biased → all models trained on CNN-derived features (D016 node runs and Way 2 W4) use **location-grouped out-of-fold (OOF) CNN predictions** on train tiles:
  - 4 folds by train location (26 clean locations → ~6–7 per fold), each fold CNN trained exactly like E019 (same settings, seed 42) on the other folds; predict the held-out fold's tiles; val tiles keep the full CNN (`cnn_v3clean_s42_best.pt`).
  - Rebuild train graphs from the OOF maps (`graphs_v3cnn_oof/train`); val graphs unchanged.
  - Cost ~4 × 3.5 h CNN + graph rebuild; ask the owner before starting.
- If the rule does not fire: proceed with in-sample features and report the measured gap as a limitation.
- Note for the thesis either way: in-sample CNN features on train are a possible contributing cause of the node-level negative result (E017/E018).

## R3. W0 additions (review 2.2, moderate items)
Add to the W0 table:
- **(v) touching edges, true edge cost, portal routing:** the path passes through the midpoint of the shared boundary between consecutive superpixels (navmesh-style portal), instead of centroid-to-centroid. Edge cost c*_ij for portal routing = true pixel cost along centroid(i) → portal(i,j) → centroid(j) (or portal-to-portal for consecutive edges; state which). Scored with the same pixel scorer.
- **(vi) Theta\* (any-angle) on the true pixel cost**, and report the oracle (8-connected MCP) next to it.
- Report every planner with the same scorer, with and without the corridor stage.
Interpretation rule (pre-set): if (v) closes ≥ 50 % of the gap that (iii) leaves to the oracle, the "abstraction regret" is mainly a path-realisation (polyline) effect; the thesis story and Way 2 cost geometry switch to portal routing for all later phases.

## R4. Metrics and statistics (review 2.5, moderate items)
- Inferential unit = location (7 val locations). Primary evidence = **location-level effect size with bootstrap CI**; Wilcoxon p-values secondary, with the 0.0156 floor stated. Apply **Holm–Bonferroni** across H3, H4, H5.
- "≥ 5 of 7 locations improved" stays as a practical criterion, reported next to the effect size.
- Add a **success-vs-tolerance curve** (fraction of paths with true hazard length ≤ x m, x = 0…20 m).
- **Two references for "gap recovered":** (a) true-map oracle (abstraction + map error), (b) **pixel A\* / Theta\* on the CNN map** (map-limited ceiling). Define: gap_ref(m) = (S_m − S_(i)) / (S_ref − S_(i)) and report both.
- G0's 25 % and the 0.03 margin are **pre-declared practical-significance levels**; report the bootstrap CI width of the (i)→oracle gap at 7 locations next to them.
- If R2 fires (OOF features), development may use **location-grouped K-fold over train + val** for the edge models (test untouched); otherwise val-only.

## R5. Labels and robustness (moderate items)
- Main robustness checks (not optional): (1) crossing labels with isolated hazard components < 3 px removed (speckle, K017/K023); (2) crossing dilated by the rover half-width (Perseverance 2.7 m wide → ±1 px at 1 m/px; ±1 px at 2 m/px rounded) — both for edge labels and the scorer, reported as separate columns.
- Cost family: run W5 with both `len·(1 + λp̂)` and `len·exp(β p̂)` (β from W3 on train pairs). Both have multiplier 1 at p̂ = 0, so the admissible heuristic `h = dist/tile_diag` (c_min = 1) holds for both; prove it in a unit test for whichever is final.

## R6. Extra controls for H4 (review 2.4)
Add to W4 (3 seeds each where stochastic):
- **M-mlp-nodes:** MLP on [x_i, x_j, |x_i − x_j|, e_ij] — same inputs as the GNN edge head, no propagation.
- **M-khop:** the same MLP on [x_i, x_j, mean of 1-hop and 2-hop neighbour features of i and j, e_ij] — fixed (non-learned) aggregation.
- **M-gbt:** gradient-boosted trees on the same full feature set (`sklearn.ensemble.HistGradientBoostingRegressor/Classifier`; no new dependency).
H4 now requires M-gnn-edge to beat B-max, M-mlp, **M-mlp-nodes, M-khop and M-gbt**. Losing to M-gbt is reported as a valid result.

## R7. Engineering (review section 4)
- `touching_edges`: vectorised — stack horizontal and vertical neighbour label pairs, drop equal pairs, sort each pair, `np.unique(axis=0, return_counts=True)` → edges + shared-boundary length.
- Cast `pixel_membership` (stored int16) to int64 before any index arithmetic.
- `scripts/train_gnn.py` deletes `pixel_membership` after loading; W1 must read graphs from disk itself.
- Every W1 sidecar stores the source graph file hash (or graph mtime + size) and the CNN checkpoint hash; loaders refuse mismatches.
- Unit test: the touching-edge graph of any full labelling of a 4-connected grid is connected (no bridging needed — a guarantee KNN does not have).

## R8. Limitations to state
- Ground truth is a DEM slope/roughness proxy at 1–2 m; no wheel–terrain interaction (sinkage, slip).
- Results depend on the scorer geometry (centroid vs portal routing; 1-px vs footprint crossing) — R3/R5 report both.
