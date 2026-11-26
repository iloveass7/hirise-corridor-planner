# Pixel A* baseline — does the corridor still save search effort against goal-directed search?

2026-10-29. Design and pre-set rule: D034. Numbers: E030. Verdict: D035 (mechanical).
Data: the E026 val set, 76,400 start–goal pairs, 3,820 tiles, 7 locations (test untouched). Planning cost is the
E026 CNN-map cost; corridors are the E026 superpixel corridors (0-ring, 1-ring). All numbers below are measured
unless marked as a model.

## Answer

**`no_astar_efficiency_claim`.** Against full-tile A\*, the 1-ring corridor expands a median **1.66×** fewer
cells (R = A\* expansions full ÷ 1-ring; location-bootstrap 95 % CI 1.48–1.94). The bar was 2.0× on the pooled
median **and** at 6 of 7 locations; the pooled median is below it (the whole CI is below it) and **1/7**
locations reaches it (Canyon Walls 2.36). Against Dijkstra the same corridor saves 3.40× (CI 3.12–3.74), which
is close to E026's 3.7× (time) — 3.40× here is expansions: most of that advantage was the Dijkstra-versus-A\* difference (A\* alone saves
2.41× on the full tile). The corridor stays as the refinement that recovers abstraction loss (D027 Q2), not as a
speed-up.

## Effort (median expansions per query; all 76,400 pairs valid, 0 excluded for NaN/inf/zero)

| Search | Full tile | 0-ring | 1-ring |
|---|---|---|---|
| Dijkstra | 170,624 | 17,285 | 46,541 |
| A\* (hi bound) | 64,888 | 15,605 | 36,109 |

A\* count = exact bracket from one search (`lo` = cells with f < C\*, `hi` = f ≤ C\*); `hi − lo ≤ 2` on every
pair, so the tie rule is immaterial: R from `lo` is also 1.663 and also 1/7. (D034 calls `hi` "conservative" for the
corridor; that is not established, since `hi` sits on both sides of R. The verdict does not depend on it.)

Per-location median R (1-ring): Canyon Walls 2.36, Craters 1.78, Gullies 1.77, Polar 1.60, Valleys 1.51,
Dunes 1.44, Volcanic 1.29. Share of pairs with R ≥ 2.0: 0.33. Reported only (not part of the rule): the 0-ring
gives R = 3.95 (CI 3.30–4.84), but E026 found the 0-ring and 1-ring within 0.007 hazard-free success.

## Same-engine time (pure-Python heap engine, 350 E026 timing pairs, median of 3 repeats)

| Dijkstra full | A\* full | A\* 1-ring incl. mask build (0.38 ms) |
|---|---|---|
| 480.8 ms | 190.2 ms | 108.1 ms |

Ratios: Dijkstra ÷ A\* full 2.53; A\* full ÷ A\* 1-ring **1.76**; Dijkstra ÷ A\* 1-ring 4.45. These cover mask build
plus search only; they exclude the coarse-graph build and the coarse search. Including engine setup:
2.15 and 1.53. Median of per-pair ratios: 2.25 and 1.69. The 350-pair median R is 1.61, close to the pooled 1.66.

## Break-even (A3) — a MODEL, not a measurement

N\*<sub>A</sub> = t<sub>build</sub> ÷ (τ·A\*<sub>full</sub> − t<sub>coarse</sub> − τ·A\*<sub>1-ring</sub> − t<sub>mask</sub>) with
t<sub>build</sub> = 243 ms (E026, no CNN), τ = 38.26 ms ÷ 171k = 0.224 µs per expansion (E026 compiled search),
t<sub>coarse</sub> = 0.128 ms (implementer's choice: E026 `coarse_search` median only, as in E026's ≈ 9; D034 does not define it), t<sub>mask</sub> = 0.38 ms, median hi counts above. The per-query saving is 5.9 ms, so
**N\*<sub>A</sub> ≈ 41 queries per tile** (E026 against Dijkstra: ≈ 9). If the 27 ms coarse-graph build were charged to
every query there would be no break-even. This applies a Dijkstra per-expansion cost to A\* counts and ignores
heap and heuristic overhead.

## Checks and limits

- Counts equal E026's exactly: full-tile Dijkstra expansions match on 76,400/76,400 pairs and 1-ring on 76,400/76,400.
  E026 stored no planning-cost column, so counts, not path costs, were compared. The 1-ring optimum costs more than
  the full-tile optimum on 28 % of pairs and never less.
- The 350 timing pairs' counts equal the shard counts (0 mismatches); engine A\* expansions lay inside the bracket.
- CNN device in the count run was not logged. The ledger assumed CPU; it was probably GPU (CPU maps fail the node-mean
  check on Canyon Walls_059382_r0_c3840, which all shards passed). The matching E026 counts make this immaterial.
- Val only, 7 locations; only Canyon Walls clears the bar (K016 applies). Wall times are one pure-Python engine on
  one machine; the verdict rests on expansions. No learned corridor is involved and no novelty claim is made.
