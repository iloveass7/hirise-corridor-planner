# Idea: GNN-ranked candidate corridors (proposal, 2026-10-29)

Status: **proposal only**. Nothing is logged in `decision_log.md` and nothing has been run. Every success estimate below is a judgement, not a measurement. Step 0 (§6) is the first thing that would produce evidence.

## 1. The idea in one paragraph

A cheap generator proposes several different corridors across a tile for one start–goal pair: a cautious one, a direct one, one from a different CNN of the ensemble, and so on. A GNN acts as the judge. It looks at each candidate on the superpixel graph, together with the CNN risk and its uncertainty, and predicts how good the path inside that candidate will be **on the true terrain**. The planner then runs pixel A* only inside the winning corridor. The GNN is trained on real outcomes: for each training candidate we know whether its path was actually hazard-free on the DEM-derived map. So it can learn patterns where the CNN map is wrong, which is the bottleneck that remains.

## 2. Why this and not the other GNN roles

| Measured fact | Source | Consequence |
|---|---|---|
| On the true map, a 1-ring corridor reaches 0.701–0.707 vs the oracle's 0.715 | E024 | The corridor is not the problem on a perfect map |
| On the CNN map, corridor ≈ full pixel search (−0.001); pixel search 0.358 vs oracle 0.712 | E026, D027 | The remaining gap is **map error** |
| A corridor placed around the true path gains only +0.018 over the 1-ring | D027 Q3a | A GNN that only *places* one corridor (Design A) has a small ceiling |
| One global caution or uncertainty setting changes success by ≤ ~0.02 | E027, D029 | Fixed cost shaping does not fix map error. **Choosing a variant per query has not been measured.** |
| Node GNN ties the CNN; an MLP ties the GNN | E017/E018, D025 | Map refinement at node level has no headroom |

Design B targets the one lever not yet measured: **per-query selection among planning variants, trained on true outcomes.**

## 3. Design

**Candidates (no learning).** For each start–goal pair, build K corridors (K ≈ 5–20) from different coarse routes:
- the cost-shaping variants already implemented in `src/planning/risk_costs.py` (E027): base, caution scale m ∈ {1.5…6}, ensemble mean, UCB with κ, MC-dropout UCB;
- optionally, k-shortest alternative routes (Yen's algorithm) on the touching-superpixel graph.

Each candidate is turned into a 1-ring corridor in the same way as in E026/E027.

**GNN input** (one graph per candidate, or one graph with K mask channels):
- *Node:* CNN risk mean / max / p90 per superpixel; uncertainty (ensemble std or MC-dropout std, see §8 for which is honest on train); brightness statistics; area; start and goal indicators; distance to start and goal.
- *Candidate mask:* 1 if the node belongs to this candidate corridor, and optionally the node's position along the candidate route.
- *Edges:* touching superpixels (shared boundary), **with self-loops** (K032). Edge features: boundary risk max and mean.

**GNN output and label.** One score per candidate, from attention or mean pooling over masked nodes. Two target options; pick one before training:
- (a) P(hazard-free): binary cross-entropy against `success` of the path planned inside the candidate on the CNN map and scored on the TRUE map;
- (b) a listwise ranking loss over the K candidates of a pair (softmax over candidates, target = the truly best one).

**Inference.** Score the K candidates, choose the top one, run pixel A* (MCP) on the CNN cost inside it, and fall back to the next candidate, then the full tile, if no path is found. Report the fallback rate.

**Where uncertainty belongs.** As a **feature for the judge** ("the CNN says safe but its members disagree"), not as a path-cost penalty, because the penalty showed no gain in D029. A second, optional use: if the judge is unsure across all candidates, widen the corridor or fall back. Both are hypotheses.

## 4. Novelty check

About 8 searches in this session, in addition to `docs/research/learned_corridor_prior_work.md` and `GNN_directions_prior_work.md`. This is not a systematic review. Not every item was opened; see §11.

| Prior work | What it does | Overlap |
|---|---|---|
| MLNav, Daftry et al., RA-L 2022 ([arXiv](https://arxiv.org/abs/2203.04563)) | A learned heuristic ranks a rover's candidate paths before the expensive safety check; about 10× fewer checks on Mars terrain | **Closest on Mars:** candidates + learned ranking. Local onboard planning, ranking for efficiency rather than correcting map error. |
| Neural Motion Planner, Zeng et al., CVPR 2019 ([CVF](https://openaccess.thecvf.com/content_CVPR_2019/html/Zeng_End-To-End_Interpretable_Neural_Motion_Planner_CVPR_2019_paper.html)) | Samples diverse trajectories and picks the one with the lowest learned cost | The general "sample candidates, learned score, select" pattern (driving). |
| PathRank, arXiv 1907.04028 ([arXiv](https://arxiv.org/html/1907.04028)) | Learns to rank candidate paths in road networks against ground-truth driver paths | Learned path ranking with outcome-like labels; road networks, no hazards. Venue not checked. |
| Viswanath et al., arXiv 2607.23743 (2026) ([arXiv](https://arxiv.org/abs/2607.23743)) | Traversability learned from overhead data; generates K = 4 Yen candidates but selects by geometric distance to the human path | Candidate generation from overhead data; selection not learned. |
| LEARCH, Silver, Bagnell, Stentz, RSS 2008 ([RSS](https://m.roboticsproceedings.org/rss04/p34.html)); Ratliff et al., Autonomous Robots 2009 | Learns a cost function from overhead data by imitation | Learning from overhead data for long-range planning (costs, not selection). |
| Lamarre & Kelly, arXiv 2505.13674 ([arXiv](https://arxiv.org/html/2505.13674)) | Risk-averse route choice on Mars orbital graphs with correlated, uncertain edge costs | Route selection under uncertainty on Mars; model-based, not learned. |
| SuReNav, arXiv 2602.06807 | GNN on a superpixel graph; graph A* + fine A* | Same representation, different task (node relaxation costs, urban). |
| Patents, e.g. "Route selection using machine-learned safety model" (USPTO 12553727) | A learned safety score per candidate route | The pattern is also claimed in patents (road routing). |

**Not new:** generating candidates and selecting with a learned scorer (NMP, MLNav, PathRank); doing it on Mars (MLNav); learning from overhead imagery for planning (LEARCH); uncertainty-aware route choice on Mars (Lamarre & Kelly); superpixel graph + GNN + A* (SuReNav).

**Not found (absence of evidence, not proof):**
1. A **GNN scorer over region-graph corridor candidates** for planning from **orbital images**.
2. **Supervision from true-terrain outcomes** (a DEM-derived pixel oracle), so the scorer learns to compensate for **errors of the orbital hazard map**.
3. A measured decomposition showing that this regret is map error, not abstraction (E015/E024/E026), together with a **best-of-K ceiling** for per-query selection.

**How to phrase it.** *"We frame orbital-map error as a selection problem: a GNN trained on true-terrain outcomes chooses among planner-generated corridors, related to learned candidate ranking (MLNav, NMP) but applied to region graphs from HiRISE images and supervised by a DEM-derived oracle."* This is an application and combination contribution, not a new learning method. The measured diagnosis stays the strongest part.

## 5. Will it work? Doability and odds (judgements)

| Question | Estimate | Why |
|---|---|---|
| Can it be built with the current code and data? | **High** | Corridors, cost-shaping variants, OOF train graphs and maps, train and val pairs, and scoring on the true map all exist (E026/E027). New: candidate generation on train, the scorer, and the selection loop. |
| Is there headroom (best-of-K well above the 1-ring)? | **Unknown, the deciding question** | D029 measured the *average* effect of one global setting (≤ 0.02). Per-pair variation across settings was never summarised. Step 0 answers this from existing tables. |
| If there is headroom, does the GNN capture a useful part of it? | **Low to moderate, roughly 1 in 4 to 1 in 3** | The scorer sees the same image and CNN outputs as the CNN. Its new ingredients are outcome supervision, path-level aggregation (tail risk along a route) and ensemble disagreement. The node-GNN tie (E017/E018) shows that "same information, new head" often ties. |
| Does the GNN beat an MLP scorer on the same features? | **Uncertain** | Plausible because the score is a pooled, route-level judgement; the MLP-ties-GNN history argues for caution. Must be ablated. |

The overall odds of a clear, positive path result (success gain ≥ 0.02 over the 1-ring and over the non-learned pick, with CIs excluding 0) are low to moderate. **If Step 0 shows a small best-of-K ceiling, the odds are near zero and the idea should stop there**, which is cheap to learn.

## 6. Step 0: the best-of-K ceiling from existing tables (no new planning)

`results/tables/riskaverse_p1_val_shard{0..4}of5_per_pair.csv` (E027) holds, for 38,200 val pairs, `success`, `cost_true`, `hazard_len_m` and `rel_regret` for about 21 variants (base, scale × 5, mean × 5, ucb × 5, ucb_mc × 5), each as full pixel search (`px`) and 1-ring corridor (`k1`). `corridor_p0_val_*_per_pair.csv` (E026) adds the fixed k-ring and oracle-corridor variants.

- **Ceiling S_bestK:** per pair, take the variant whose path is best on the true map (hazard-free first, then lowest `cost_true`). Report pooled success with the location-bootstrap CI, per location, and with and without Canyon Walls_059382.
- **Reference:** `base|1|k1` (the current 1-ring corridor) and `base|1|px`.
- **Diversity:** the share of pairs where at least one variant is hazard-free while the base variant is not.
- **Missing:** the non-learned rival "pick the variant with the lowest *CNN-map* cost" needs each path's predicted-map cost, which these tables do not store. It must be recomputed for any later step, but not for the ceiling.

**Proposed pre-set rule (to be written into the decision log by the owner before Step 0 runs):** continue only if S_bestK − S_base_k1 ≥ 0.05 (pooled) **and** the location-bootstrap CI lower bound is > 0.02; otherwise stop and report the ceiling as a result. The thresholds are suggestions; the owner sets them.

Note: the ceiling uses the truth to choose, so it is an upper bound for any selector over **these** candidates, not for selection in general.

## 7. If Step 0 passes: baselines, ablations, metrics

- **Baselines:** fixed 1-ring (base); every single variant; **lowest-CNN-cost pick** (non-learned rival); full pixel search; best-of-K ceiling; oracle.
- **Ablations:** MLP scorer on pooled features (no message passing); without uncertainty features; without candidate diversity (K = 1–3); target (a) vs (b).
- **Metrics:** hazard-free success, hazard length (m), relative regret (median, p90), fallback rate, runtime including candidate generation and GNN inference. Location-bootstrap CIs, per-location deltas, Wilcoxon with the 0.0156 floor (K019), 3 seeds (42/123/7).
- **Pass rule (pre-set):** for example, success ≥ base 1-ring + 0.02 **and** > the lowest-CNN-cost pick, with the CI lower bound > 0. GNN vs MLP is reported, not used to decide.

## 8. Leakage traps (check before training)

- **Uncertainty on train tiles.** The 5-CNN ensemble includes `cnn_v3clean_s42_best`, which saw every train location, so ensemble std on train tiles is biased. On train, use only the OOF fold CNN (D020) and its MC-dropout std, or a fold-matched ensemble. On val, the 5-CNN ensemble is location-blind, but its members' epochs were chosen on val PR-AUC (D028 caveat).
- **Candidates on train** must be planned on OOF CNN maps only (as in E026), never on the true map.
- **Labels** come from the true map (path scored by `score_path`). Features must be label-free; reuse the K029/D017 assertion idea.
- **Spatial overlap:** tiles overlap (stride 256). Split and report by location, never by tile.
- **Selection on val:** thresholds, K and τ are chosen on train pairs (leave-one-location-out, as `lolo_choose` in E027), never tuned on val.

## 9. Plan and effort (rough)

| Step | Work | Compute |
|---|---|---|
| 0 | Best-of-K ceiling from existing val tables; owner logs the rule first | minutes, CPU |
| 1 | Generate candidates on train pairs (OOF maps), store the CNN-map cost and true outcome per candidate; also recompute the CNN-map cost on val | hours to about a day, CPU (sharded as E026/E027) |
| 2 | Non-learned rival (lowest CNN-map cost) on val | minutes |
| 3 | MLP scorer, then GNN scorer, 3 seeds | hours, GPU |
| 4 | Selection + pixel A* evaluation on val, ablations | hours, CPU |
| 5 | Final test run, once, owner instruction only | — |

## 10. Risks and limitations

- **Low candidate diversity:** all variants come from the same CNN map, so they may make the same mistakes. Step 0's diversity number shows this.
- **No new information:** the scorer may learn only what the CNN already knows; the history of the node GNN (E017/E018) is the warning.
- **Small data at the location level:** 26 train and 7 val locations; per-location effects dominate (Polar, Canyon Walls_059382 misregistration, K016).
- **Runtime:** K candidates plus K GNN passes plus one pixel search may cost more than a single full-tile pixel search, so report it honestly.
- **Labels inherit DEM limits:** hazards below DTM resolution, DTM speckle (K017, K023).

## 11. Sources and holes

Opened or summarised this session: MLNav (abstract), NMP (CVF page and summaries), PathRank (search summary only), Viswanath et al. 2607.23743 (abstract and snippet), LEARCH (RSS page, summaries), Lamarre & Kelly (abstract), plus the items in `docs/research/learned_corridor_prior_work.md`. **Not verified:** PathRank venue, NMP result numbers, USPTO 12553727 content. **Not searched:** the citation graphs of MLNav, NMP and PathRank (the most likely place for a closer match), LPSC abstracts, theses. Verify the metadata of everything before citing it (CLAUDE.md).
