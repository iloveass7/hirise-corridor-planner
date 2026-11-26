# Corridor P0 — does corridor planning work on the CNN map, and is a learned corridor worth it?

2026-10-16. Design and pre-set rules: D026. Results: E026. Verdict: D027.
Data: 158,125 start–goal pairs on 33 locations (7 val + 26 train locations planned with OOF CNN maps
that never saw the location). Every path is scored on the TRUE (DEM) hazard map. Test split untouched.

## Answer in one paragraph

On the CNN-predicted map, a simple 1-ring corridor around the superpixel-graph path is non-inferior
to full-tile pixel search within the pre-set margin (0.356 vs 0.358 hazard-free success; −0.13 points,
CI [−0.19, −0.07] — slightly but consistently lower) while searching about 19 % of the tile, with
3.7× lower query time **against full-tile Dijkstra**. Against a goal-directed pixel A* the advantage is
much smaller (reviewer estimate on 40 val pairs: ~1.6× in expansions, not timed), so the efficiency
result is weak until an A* baseline is measured. A corridor built from the superpixels of the true
optimal path (an oracle-path *proxy* for a learned corridor, not a strict upper bound) adds only
+0.018, so a learned GNN corridor did not pass the pre-set bar (0.03) on this proxy: it is not trained.
A plain square grid works as well as the adaptive superpixels. Full-tile pixel search and all corridor
variants on the predicted map land at 0.350–0.376 (all 33 locations) against 0.712 for the oracle; the
remaining gap is **mostly map error** (≈ 78 % of failed paths cross hazards the CNN scores below 0.5),
with about a fifth of failures crossing hazards the map does flag — a cost-model effect.

## The ladder (hazard-free success, all 33 locations, location-bootstrap 95 % CI)

| Planner | Plans with | Success | Area searched (median) | Pixel expansions (median) | Search time (median) |
|---|---|---|---|---|---|
| Oracle: pixel search, full tile | TRUE map | 0.712 [0.588, 0.820] | 100 % | 166k | 56 ms |
| Corridor 1-ring | TRUE map | 0.701 | 19 % | 46k | 14 ms |
| **Pixel search, full tile (P0a)** | CNN map | **0.358** [0.239, 0.481] | 100 % | 171k | 53 ms |
| Graph path only | CNN map | 0.307 | — | — | 0.4 ms |
| Corridor 0 / 1 / 2-ring (P0b) | CNN map | 0.350 / **0.356** / 0.357 | 7 / **19** / 32 % | 17k / **45k** / 72k | 5 / **12** / 21 ms |
| Oracle-path corridor 0 / 1-ring (P0d, proxy for a well-placed learned corridor; not a strict upper bound) | CNN map | **0.376** / 0.361 | 8 / 19 % | 19k / 45k | 5 / 13 ms |
| Uniform grid, 1-ring (P0e; cell count rounded, median +5.6 % cells) | CNN map | 0.357 | 19 % | 45k | 12 ms |

Val (7 locations) alone: oracle 0.716, pixel search 0.388, 1-ring 0.386, oracle corridor 0.402, grid 0.387.
Train locations (26, OOF maps): oracle 0.709, pixel 0.330, 1-ring 0.328, oracle corridor 0.351.

## Timing (P0c; 350 val pairs, 3 repeats, median; machine otherwise idle)

| Stage | Time |
|---|---|
| CNN on one 512 × 512 tile | 14 ms GPU / 721 ms CPU (1 thread) |
| Superpixel graph build (without CNN) | 243 ms (p90 780 ms) |
| Coarse region graph | 27 ms |
| Graph search | 0.13 ms |
| Corridor search, 1-ring | 10 ms |
| Full-tile pixel search | 38 ms |

Query speedup 38 / (0.13 + 10) = **3.7×**; the graph build pays for itself after **≈ 9 queries per tile**.
Both searches use the same Dijkstra engine (skimage MCP, no heuristic). The spec asked for full-tile
pixel **A\***: the final reviewer's expansion estimate on 40 val pairs (admissible octile heuristic,
not timed) gives full-tile 59k vs 1-ring 37k expansions under A\* — about 1.6×, not 3.5×. With A\*
on both, Q4 would very likely fail its 3× bar. Treat Q4 as unconfirmed until an A\* baseline is timed.

## The D026 questions

| Q | Question | Result | Verdict (mechanical, D027) |
|---|---|---|---|
| Q1 | Room left on the CNN map? | oracle − pixel search = 0.354 [0.283, 0.430] | headroom open — mostly map error (see P0g) |
| Q2 | Is a simple corridor enough? | 1-ring − pixel search = −0.0013 [−0.0019, −0.0007]; positive at 9/33 locations | yes — non-inferior within the −0.01 margin, though slightly and consistently lower |
| Q3a | Can a learned corridor gain accuracy? | oracle-path corridor (proxy) − best k-ring = +0.018 [0.013, 0.024] (< 0.03), positive 32/33 | no — did not pass on this proxy |
| Q3b | Can a learned corridor gain efficiency? | the 0-ring already within 0.007 of the 1-ring | no |
| Q4 | Does the graph save time? | 3.7× per query vs **Dijkstra**, break-even ≈ 9 queries/tile | passes as pre-registered (Dijkstra); **unconfirmed vs pixel A\*** (~1.6× in expansions, estimate) |
| Q5 | Do adaptive superpixels beat a grid? | −0.0005, area ratio 1.009 | no — equivalent |

The val-only result agrees in sign with all 33 locations on every question.

## Why paths fail on the predicted map (P0g)

All 33 locations: of 101,551 failed full-tile pixel paths, the median mean CNN probability on the
true-hazard pixels they cross is 0.38; 77.8 % are below 0.5 (val alone: 46,764 paths, median 0.35,
78.9 %). So most failures cross hazards the CNN scores as likely safe — map error. The other 22 %
cross hazards whose mean CNN probability is ≥ 0.5: the map flags them and the probability-as-risk cost
still accepts the crossing, which is a cost-model / planning effect a risk-averse cost could address.
"Mean below 0.5 over the crossed pixels" is a summary, not a per-pixel statement, and the CNN is not
calibrated (val ECE 0.189, E025).

## What this means

- **Corridor refinement works** on predicted maps: it recovers full-tile pixel-search quality within
  0.0013 at about a fifth of the search area. The 3.7× speed-up is against Dijkstra; against pixel A\*
  it is likely much smaller (unmeasured). This is a non-learned, established technique (coarse-to-fine
  search), so it is a supporting result, not a novelty claim.
- **A learned GNN corridor is not trained (pre-set rule).** The oracle-path proxy adds only +0.018.
  This is a proxy, not a strict upper bound, so the statement is "did not pass on this proxy".
  Together with the node-level (E009–E018, E025) and edge-cost (E024) results, the graph has now failed
  three times to add measurable value beyond the CNN map plus simple search.
- **"Adaptive superpixels" cannot be claimed**: a uniform grid with about the same cell count
  (median +5.6 % cells) is equivalent at the same corridor area.
- **The remaining gap is mostly the map.** Improving success needs a change in what the planner
  believes about hazards: a better map, or risk-averse planning under map uncertainty (which also
  targets the ~22 % of failures that cross hazards the map flags) — not a better search.

## Caveats

- The CNN probability is used in place of DEM risk in the cost formula (same convention as E015). A more
  risk-averse cost on the predicted map could change pixel and corridor success.
- Both full-tile and corridor search use the same Dijkstra engine (MCP, no heuristic). The spec asked for
  pixel A\*; an A\* estimate (40 pairs, expansions only) puts the advantage near 1.6×. Not yet timed.
- The oracle-path corridor is a proxy for a learned corridor, not a maximum: a corridor that also avoids
  CNN-missed hazards could do better (narrowing it from 1-ring to 0-ring already helps at 31/33 locations).
- Train-location maps come from fold CNNs trained on ¾ of the train locations (weaker: AUROC 0.683 vs
  0.722), which lowers absolute success there; conclusions are the same on val alone.
- Canyon Walls_059382 is misregistered (~15 px, K016): every predicted-map planner is ≈ 0 there.
- Hazard-free success is strict (a single true-hazard pixel fails the path); labels miss sub-DEM-resolution
  hazards (K017, K023).
- No per-location figure yet; per-location success is in results/tables/corridor_p0_per_location.csv.
