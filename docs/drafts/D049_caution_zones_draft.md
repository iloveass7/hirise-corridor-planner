# DRAFT - D049: final test results with CNN A (map scores, caution zones, hazard tolerance)

Status: draft v2, 2026-11-25 (owner: use CNN A, 512x512; zone thresholds 0.20 and 0.25 only; tolerance 0, 5 and
10 m only; run on test and report as the final results). Owner asked on 2026-11-25 to add the entry; section 3 is in
`docs/decision_log.md` as D049. No full val run and no test run had been made at that point.

Planned IDs: **D049** (this rule), **E051** (val run), **E052** (test run). D048 / E048-E050 stay reserved for cnn
native (run on 2026-11-21/22, still missing from the log and the registry).

## 1. What was already seen before this rule (disclosure)

- Post-hoc diagnostic, 2026-11-25, 1,400 of the 76,400 val pairs, full-map search, not in the registry. The two
  zone thresholds were chosen by the owner from its table (0.15 to 0.40 were also looked at):

| A, threshold | route flagged | crossings caught | crossings >= 5 m caught | zones with a real hazard | zones per route |
|---|---|---|---|---|---|
| 0.20 | 0.587 | 0.915 | 0.988 | 0.408 | 1.48 |
| 0.25 | 0.449 | 0.806 | 0.931 | 0.454 | 1.43 |

- The tolerances 0, 5 and 10 m were chosen by the owner from the full-val table of `fp_val_ad_s0p5_base` (2, 20 and
  30 m were also looked at). Val, total hazard on the route <= X m: A sp_k1 0.397 / 0.545 / 0.611, oracle 0.715 /
  0.789 / 0.831 at X = 0 / 5 / 10.
- Val smokes of the D049 code (2026-11-25, outputs in a scratch folder, not in the registry), seen before this entry:
  - `final_map_metrics.py` on all of val: AUROC 0.781 site mean / 0.853 pooled, PR-AUC 0.347 / 0.598 (hazard share
    0.124 / 0.154); per-site AUROC equal to the stored values. These are the E051 map scores.
  - `route_caution_zones.py` on 400, 480 and 6,360 val pairs (7,140 different pairs; every 191st tile, the first 24 tiles, every 12th tile); every checked route
    reproduced the stored run. On the 6,360 pairs the zones were close to the random baseline (site mean):

| t | route flagged | crossings caught | random | zone precision | random |
|---|---|---|---|---|---|
| 0.20 | 0.597 | 0.853 | 0.794 | 0.393 | 0.373 |
| 0.25 | 0.466 | 0.717 | 0.628 | 0.377 | 0.345 |

- The test split was used before: E005 and earlier development, the frozen test E033 (2026-11-07/08, CNN A) and the
  cnn native epoch 8 run (2026-11-22). E033's strict success, its hazard_len_m per route and its AUROC are known,
  so the test tolerance values follow from tables that already exist. None of the settings below was chosen from
  test numbers.

## 2. Owner checks

- [ ] CNN A, budget x0.5 graph, `sp_k1`, setting base: unchanged from D040 / E033.
- [ ] Strict success (X = 0) is the main score. The straight line and the oracle appear in every route table.
- [ ] The random-flag baseline is reported with every zone result.
- [x] Section 3 is in `docs/decision_log.md` (added 2026-11-25 on the owner's instruction).

## 3. Entry text (decision-log format)

D049 - 2026-11-25 - Final results with CNN A: map scores, caution zones and hazard tolerance on val (E051) and test (E052): design and reporting rules, written BEFORE these runs (source docs/drafts/D049_caution_zones_draft.md; the seen-before numbers are in its section 1, including val smokes of this code on 2026-11-25 (map scores on all of val; zones and tolerance on 7,140 of the 76,400 val pairs, where the zones came out close to the random baseline), and will be disclosed). - FIXED, no choice left: CNN checkpoints/cnn_recipe2_s42_best.pt (sha256 f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42), --cnn_set recipe2; graphs data/processed/graphs_A_ad_s0p5; pairs results/pairs/pairs_{val,test}.csv; setting base; zone thresholds t = 0.20 and 0.25; zone widening 5 path pixels on each side; tolerances X = 0, 5, 10 m. Order: val first, then test once. Same code and settings for both. - (1) MAP SCORES (scripts/final_map_metrics.py): AUROC and PR-AUC of the CNN A probability against true hazard on the E012 pixels (up to 2,048 valid pixels per tile, default_rng([0, tile row])): per site, site mean (primary, K018) and pooled, location bootstrap 95 % CI (2,000, seed 0), plus the hazard share of each site and pooled, which is the PR-AUC of a random map. PR-AUC on test was not computed before (E033 has AUROC only). CHECK: per-site AUROC must equal the stored fp_test_bennu (test) or cnn_recipe2_val (val) value within 1e-4. - (2) ROUTES AND ZONES (scripts/route_caution_zones.py): sp_k1 routes are re-planned because E033 did not store them; every pair must reproduce the stored success (exact) and hazard_len_m (1e-9 relative) of results/tables/fp_{val,test}_ad_s0p5_base, otherwise the run stops. CROSSING: maximal run of consecutive route pixels that are valid and true hazard; length = sum of l * (h_p + h_q) / 2 of the steps touching it x pixel size, so lengths add up to hazard_len_m. ZONE: route pixels with probability >= t, widened by 5 path pixels; maximal runs. (On 2 m-DTM sites 5 pixels are 10 m.) The probability is called hazard likelihood, never intensity. METRICS per t: recall of crossings (caught if one pixel lies in a zone) and of crossings >= 5 m; share of route pixels flagged; zones per route and per km; zone precision; share of routes with every crossing flagged; share of hazard metres inside zones. RANDOM BASELINE for recall, zone precision and routes with every crossing flagged: each route's flag mask is shifted circularly by a uniform random offset (200 shifts, default_rng keyed by pair), which keeps the number and length of the flags. AUROC and ECE (15 equal-width bins) of the probability over route pixels. - (3) TOLERANCE: share of pairs whose total hazard on the route is <= X m, X = 0, 5, 10, for the straight segment, px, sp_k1 and oracle; differences sp_k1 - straight and oracle - sp_k1 (paired). X = 0 equals strict success. No X is called safe or traversable (labels mark slope >= 20 deg or roughness >= 2.0 m). - AGGREGATION: site mean primary, pooled over pairs secondary; a site with no crossing is left out of that recall and the count is stated; scopes all and without the misregistered sites (val Canyon Walls_059382, D010; test Canyon Walls_074900 and Valleys_029246, D042); location bootstrap 95 % CI, 2,000, seed 0; per-site table. - RULES: run once on test and report every number, negative ones included; no settings changed after seeing a test number; resuming a stopped run with the same commands is allowed; a needed code change is an amendment before continuing. - CLAIMS NOT MADE: no statement that these AUROC / PR-AUC values are better than published ones (no published work uses these labels, sites and pixels); no novelty claim without a documented literature review. - alternatives: choose t leave-one-site-out (dropped: the owner fixed two values); more t and X (dropped by the owner); cnn native (dropped: higher compute, lower pooled scores, no registered test). - limits: one CNN seed; val and test both used earlier; 7 val / 14 test sites; the zones come from the same map that chose the route; label speckle (K023); desktop timing only.
