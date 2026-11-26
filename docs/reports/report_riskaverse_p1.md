# Risk-averse planning on the CNN map — does caution or uncertainty make paths safer?

2026-10-16. Design and pre-set rules: D028. Results: E027. Verdict: D029 (wording qualified after the
final review, same day; numbers unchanged).
Data: 38,200 start–goal pairs (first 10 per tile) on the 7 val locations; every path scored on the TRUE
(DEM) hazard map. Same full-tile pixel search as E026. Test split untouched.

## Answer in one paragraph

Not meaningfully. The cost-shaping options tested raise hazard-free success by at most about two
points (0.389 → 0.407, against 0.715 for the oracle). That gain is real (CI excludes 0, 6/7 locations)
but well under the pre-set bar of five points, and it comes almost entirely from a steeper risk penalty,
not from ensemble averaging. Adding pixel-level uncertainty as an additive term (mean + κ·std) does not
help: at the same penalty scale it is level with no uncertainty at small κ (−0.001) and lowers success as
κ grows. Within the options tested, changing how the planner weighs risk recovers little of the gap; the
remaining loss sits in the map.

## Results (full-tile pixel search, knob chosen leave-one-location-out)

| Cost family | What it changes | Success [location CI] | Median length ratio | Median rel. regret (true cost) | Locations better than baseline |
|---|---|---|---|---|---|
| Baseline (E026 cost) | — | 0.389 [0.205, 0.648] | 0.895 | 0.907 | — |
| Cautious scale | steeper penalty on the pipeline CNN's probability | 0.399 [0.214, 0.652] | 1.000 | 1.084 | 5/7 |
| **Ensemble mean, cautious scale** | average of 5 CNNs + steeper penalty | **0.407** [0.215, 0.668] | 0.945 | 0.923 | 6/7 |
| Ensemble UCB (penalty scale fixed at 1) | mean + κ · ensemble std | 0.390 [0.202, 0.653] | 0.885 | 0.876 | 3/7 |
| MC-dropout UCB (penalty scale fixed at 1) | mean + κ · MC-dropout std | 0.390 [0.206, 0.647] | 0.895 | 0.907 | 3/7 |

Relative regret is the path's true-map cost above the oracle's: the cautious-scale family pays about 20 %
more true cost than baseline for its gain; the ensemble-mean family about 2 %. The 1-ring corridor gives
the same results within 0.001–0.004 under every family, so the E026 corridor result holds under these
costs too.

![Success vs path length](../../results/figures/riskaverse_p1_success_vs_length.png)

Each line walks one family through its knob values (pooled over all pairs, not leave-one-out; note the
y-axis spans only 0.33–0.41). The plain scale family is flat from m = 3; the ensemble-mean family is still
rising at the edge of its grid (m = 4, chosen at all 7 locations) by about +0.004 per step, so it is not
shown to be saturated. Each step of uncertainty weight κ lowers success.

## The D028 rules

| Rule | Question | Pre-registered result | Verdict | What it does and does not show |
|---|---|---|---|---|
| R1 (primary) | Does cautious planning help? | best family (ensemble mean, m = 4) − baseline = +0.018 [0.009, 0.027], 6/7, Wilcoxon p 0.031 (effectively n = 6: Canyon Walls differs by exactly 0) | **caution_no_gain** (bar 0.05) | Caution helps a little, consistently, but far below the bar. Without Canyon Walls (17 % of pairs, ≈ 0 success everywhere): +0.022, still below. |
| R2 (primary) | Does uncertainty add beyond caution? | ensemble UCB − max(scale, mean) = −0.018 [−0.030, −0.006], 2/7 | **uncertainty_no_gain** | The −0.018 is mostly the **penalty-scale gap** (UCB was fixed at m = 1, its comparator chose m = 4), not an uncertainty effect. At matched m = 1: UCB (κ 0.5) − mean = −0.0009. UCB at m > 1 and κ = 0 were not tested, so "adds nothing beyond caution" is shown only at m = 1. |
| R3 | Is the ensemble mean a better map? | mean (m = 4) − baseline (m = 1) = +0.018 | — | Mixes averaging with caution. Averaging alone (both at m = 1): +0.0012. Averaging at matched m: +0.0035 / +0.0043 / +0.0041 / +0.0072 at m = 1.5 / 2 / 3 / 4. The averaged map is marginally better; most of R3 is caution. |
| R4 | What does caution cost? | median length ratio ≤ 1.02 everywhere; the 1.30 cap never bound; regret above | — | Paths stay short in length, but the scale family's true cost rises ~20 %. |
| R5 | Is MC dropout a substitute? | MC-dropout UCB − ensemble UCB = −0.0001 | — | Uninformative: both chose κ = 0.5, where the std term is near zero, so this compares two means. At κ = 8 they differ (0.330 vs 0.379) because the MC std is ~4× smaller. |

## Why uncertainty does not help here (hypothesis, not tested)

One possible explanation: if the ensemble disagrees most in places other than where the missed hazards
lie — for example, if the CNNs agree on the hazards they all miss — an uncertainty penalty diverts paths
without making them safer. Other explanations fit too: an additive κ·std term may act mostly as spatially
structured noise on the cost, and the std covaries with the mean probability. E026 showed that most failed
paths cross hazards whose mean CNN probability is below 0.5 (not necessarily "confident" misses). A cheap
check, not run: compare the ensemble std on true-hazard pixels crossed by failed baseline paths with the std
elsewhere on the same tiles.

## What this means for the thesis

- Together with D027: the superpixel graph, learned edge costs, a learned corridor, and the cost-shaping
  options tested here (steeper penalty, ensemble averaging, additive pixel uncertainty at penalty scale 1)
  each move success on the predicted map by ≤ about 0.02. The ~0.33 gap to the oracle is predominantly
  map error.
- This closes the uncertainty-aware-planning chapter as a measured, scoped negative result: for these
  uncertainty sources and this cost form, uncertainty does not make paths safer.
- The lever with headroom is the hazard map itself (more data or locations, better labels, more context per
  pixel). Untested planning-side options remain: UCB at a cautious penalty scale, multiplicative penalties,
  hard thresholds, chance constraints.

## Caveats

- **Ensemble:** a data-subsample ensemble (the pipeline CNN + 4 fold CNNs, each trained without ¼ of the
  train locations), not independent seeds; 4 of 5 members are weaker. None was trained on a val location,
  but every member's checkpoint epoch was selected on val PR-AUC (the same 7 locations), a mild selection
  leak shared by all arms. A seed ensemble could behave differently.
- **Uncertainty size:** mean pixel std per tile is 0.019–0.190 for the ensemble (5–95 %: 0.035–0.113) and
  0.0075–0.035 for MC dropout (5–95 %: 0.011–0.024; one dropout layer in the ASPP head; the same 10 dropout
  masks are reused on every tile).
- **Statistics:** the best family (R1), the R2 comparator and the per-location knobs are chosen outside the
  bootstrap, and a percentile bootstrap over 7 locations tends to give CIs that are too narrow.
- Val only (7 locations; Wilcoxon floor 0.0156); first 10 pairs per tile; Dijkstra engine; probability used
  as risk; Canyon Walls_059382 (misregistered, K016) ≈ 0 throughout.
