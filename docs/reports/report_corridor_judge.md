# GNN corridor judge (Design B, Step 1): E032, verdict D039

**Question.** For each start–goal pair the planner makes 11 candidate routes from the same CNN map:
- the normal 1-ring superpixel corridor `base|1`;
- 5 more hazard-averse cost scales;
- 5 uncertainty-aware (MC-dropout) costs.

Can a learned judge pick a safer route than the normal one?

**Setup.**
- **Rules:** fixed in advance in D038.
- **Training data:** 81,725 train pairs (26 locations, each location's candidates made with a CNN that did not see that location).
- **Evaluation:** once, on 38,200 val pairs (7 locations). Test was never touched.
- **Success:** the route touches no true-DEM hazard.
- **Statistics:** values are pair-pooled. CIs are 95 % location-bootstrap intervals (2,000 resamples, seed 0).

## Results (val)

| Method | Success [95 % CI] | Gain vs normal route [95 % CI] |
|---|---|---|
| Normal route `base|1|k1` | 0.387 [0.203, 0.645] | — |
| Lowest-CNN-cost pick (rival) | 0.388 | +0.001 |
| **GNN judge** (3 seeds averaged) | **0.395** [0.211, 0.651] | **+0.008 [+0.000, +0.015]** |
| MLP judge (no graph) | 0.398 | +0.010 [−0.000, +0.020] |
| GNN without uncertainty inputs | 0.396 | +0.009 [+0.000, +0.018] |
| GNN choosing among 3 routes | 0.399 | +0.011 [+0.002, +0.020] |
| Fixed setting chosen on train (`scale|4`) | 0.399 | +0.011 [+0.001, +0.021] |
| Best of the 11 (truth pick, bound) | 0.496 | +0.108 [+0.057, +0.155] |
| Oracle (true map) | 0.715 | — |

- **Seed spread:** the GNN's 3 seeds scored 0.394, 0.397 and 0.394 (std 0.0015).
- **Per location** (GNN vs normal route): Volcanic +0.030, Valleys +0.020, Gullies +0.009, Craters +0.007, Polar −0.001, Canyon Walls −0.001, Dunes −0.006. Wilcoxon p = 0.22.
- **Without Canyon Walls** (misregistered, K016): +0.009 [+0.001, +0.018].

**Reading.** The GNN judge improves hazard-free success by +0.008, and its CI lower bound is above zero. It also beats the lowest-cost rival (+0.007, CI lower bound > 0). The gain is below the +0.02 that D038 set in advance as a practical gain, so the D039 label is `judge_fail`.

Neither judge beats simply always using a more cautious fixed setting chosen on train (+0.011). The graph (GNN) does not beat the MLP. The judges recover about a tenth of the room that a perfect pick shows (+0.108).

**Cost.** The judge's routes are longer: median relative regret (path cost above the oracle) is 1.07 for the GNN vs 0.92 for the normal route.

## Timing (350 E026 timing pairs, median of 3 repeats, nothing else running)

| | Per pair | Amortised, 10 pairs per tile |
|---|---|---|
| Normal route `base|1|k1` | 59 ms | 16 ms |
| Full-tile pixel search `base|1|px` | 55 ms | 42 ms |
| GNN judge pipeline | 762 ms (13.0×) | 225 ms |

- **Where the judge's time goes:**
  - 11 cost grids plus coarse graphs: 346 ms;
  - MC-dropout maps: 161 ms;
  - 11 corridor searches: 132 ms;
  - features: 93 ms.
- **The GNN itself** takes 4.9 ms on the GPU and 2.4 ms on one CPU thread.
- **Not timed:** the superpixel graph build, which the judge and the normal route both need.
- No efficiency claim is made.

## Checks
- **Candidates reproduce earlier runs:** all 11 val candidates equal E027 on all 38,200 pairs. Train `base|1|k1` equals E026 `sp_k1` on all 81,725 pairs.
- **No leakage across splits:** no location appears in both train and val. Truth-derived columns are blocked from the features in code (`FORBIDDEN`).
- **Training:** 12/12 fits trained with no failures. Training choices (epoch counts, standardisation, the 3-route subset) were made on train only. Val was scored once per seed.
- **3-route subset:** the same subset (`base|1`, `scale|6`, `ucb_mc|8`) is chosen in all 26 leave-one-location-out runs on train.

## What this does and does not show
- **Measured:** a small positive effect (+0.008) of learned route selection over the normal corridor, on 7 val locations.
- **Hypothesis, not tested here:** the gap to the ceiling is an information limit. Every candidate and every judge feature comes from the same image and CNN, so a hazard the CNN misses looks safe to the judge too. The fact that removing the uncertainty inputs does not hurt is consistent with this, but does not prove it.
- **Alternative explanations:**
  - a too-small or too-simple model (no hyperparameter search was allowed);
  - the listwise target;
  - weaker train candidates (fold CNNs) than the val ones.
- **Limits:**
  - 7 val locations give wide CIs;
  - the val CNN carries the D028 val-epoch-selection caveat;
  - Canyon Walls is misregistered (K016);
  - only the 11 single-CNN variants were used (the ensemble variants were dropped for leakage, D038).
- **Next:** Design B stops. Owner decision, 2026-10-30: study a hazard buffer (margin) on the CNN map instead, as idea A, to be pre-registered as D041 before any run.
