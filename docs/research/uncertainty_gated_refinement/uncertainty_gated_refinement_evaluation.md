# Refine only where the graph path fails? An evaluation of uncertainty-gated corridor refinement

*2026-10-15. Scope: the owner's idea of 2026-10-15. Status: evaluation and research only; no code, configs, data or registry entries were changed.*

**The idea, in the owner's words, made precise.** The graph planner (CNN map → superpixel graph → GNN → graph A*) produces an approximate path. A trigger then marks the parts of that path that are not trustworthy, and only those parts get the expensive pixel-level corridor search; the rest of the path is kept as it is.

**Bottom line.**

1. **This is not the current plan.** Today the corridor (all superpixels the graph path crosses plus their 1-ring, then pixel A* inside) is applied to the **whole path of every query**, and only on the true map so far (E024, `scripts/way2_ceiling.py: corridor_path`). The existing report (`docs/research/GNN rover planning improvements.md`) recommends a GNN-predicted corridor (R1) and treats uncertainty as a secondary chapter (R4). Nothing in the docs gates refinement per segment or per query.
2. **It can be done, cheaply** (≈ 2–4 days, new script only, no new dependency), by reusing `corridor_path` and `score_path`.
3. **It should not be the paper's main contribution, and GNN uncertainty is the wrong trigger.** Reasons, each detailed below:
   - The project's own numbers show that even a *perfect* trigger cannot meaningfully raise safety above always-refining (0.708 vs 0.707 hazard-free success on the true map). It only saves time, and the saving is small: about 20 ms → 12–14 ms per query (post-hoc analysis, §3).
   - On the queries a trigger would skip, the graph path is hazard-free but still **~20 % longer than optimal and about twice the optimal risk-weighted cost**. Refinement removes both (§3).
   - The failures the corridor repairs happen **on the true map, where map uncertainty is zero**. They are resolution (abstraction) errors, which node-level GNN uncertainty does not measure (§4).
   - "Plan coarse, check, refine only where needed" is long-established: Lazy PRM, LazySP, HPA*, and on Mars ENav/ACE and MLNav. Uncertainty-triggered fallback to the expensive component is established too (§5).
   - The GNN's map does not beat the CNN, and an MLP ties it (E017/E018). Using "GNN uncertainty" therefore gives the GNN no job that a CNN or MLP ensemble could not do.
4. **What is worth doing:** run it as **one cheap, pre-registered experiment** on the CNN map. Compare a plain line check on the CNN map against uncertainty triggers at matched refinement budget (§6). It yields a risk–coverage figure that strengthens the abstraction-regret story, and it directly tests whether uncertainty carries any planning signal. Keep the GNN-corridor (R1) as the novelty bet; the gated idea fits inside it as "corridor width 0 on confident segments" (§7).

*Evidence labels:*
- **measured**: from the experiment registry or decision log, val split, 7 locations.
- **post-hoc**: computed for this report by reading the E024 per-pair tables. These are true-map results under a perfect trigger, so they are an upper bound and not a registered experiment.
- **literature**: from a cited source; marked *not confirmed* where only a search summary was seen.
- **hypothesis** or **recommendation**: this report's own inference.

---

## 1. What exactly would change

Current pipeline, as measured in E024:

```
CNN on every pixel → SLIC superpixels (from the CNN map) → graph (≈197 nodes/tile) → node model → graph A*
→ corridor = superpixels crossed by the path + 1-ring → pixel A* inside the corridor (EVERY query, WHOLE path)
```

Proposed pipeline:

```
… → graph A* → per segment (or per query): trigger? → yes: corridor + pixel A* for that segment → stitch
                                                    → no:  keep the centroid polyline
```

Two variants matter, and the simpler one should be tested first:

- **Query-level gate:** refine the whole path only if the trigger fires anywhere on it. This needs no stitching code.
- **Segment-level gate:** refine only the flagged segments and stitch them to the kept polyline segments. Savings are finer, but it needs stitching and boundary handling.

**One misconception to clear up.** The idea does **not** save CNN computation. The CNN already runs on every pixel of the tile *before* the graph exists, because the superpixel partition is computed from the CNN map (D017: "superpixel partitions are computed from the CNN map only"). Gating saves only the pixel **search** inside corridors. Saving CNN inference would need a graph built from a cheaper map. That is option B of D009, which was rejected because nothing showed that a weaker CNN plus the GNN recovers full-CNN quality.

## 2. Is it the current plan? No

| Document | What it says about refinement |
|---|---|
| `docs/START_HERE.md`, D021–D023 | Way 2 learned edge costs stopped at gate G0 (gap 0.231 < 0.25). Thesis result for this part: "measured abstraction regret of superpixel planning + corridor refinement". |
| `scripts/way2_ceiling.py: corridor_path` | Corridor = every superpixel touched by the rasterised path + its 1-ring of touching neighbours, for every pair. Pixel MCP runs on the bounding box of that mask, with cells outside the mask set to `inf`. |
| E024 caveat | Everything is on the **true** map. The CNN-map rows (pixel A* on the CNN map; corridor on the CNN map) have not been run. |
| `docs/research/GNN rover planning improvements.md` | Core proposal R1: the GNN predicts a start/goal-conditioned corridor. R4: calibrated probabilities for risk-aware search, "a chapter on top of R1". The baseline table lists a related simple rule ("CNN-risk-threshold corridor; widen where the max-rule edge cost is high"), but not a gate that skips refinement. |

So the idea is new **to this project**. Its closest relative inside the project is the "widen where risky" baseline row. Section 5 covers how new it is outside the project.

## 3. What the project's own data already says

### Measured (E024, true map, 76,400 val pairs)

| Planner | Hazard-free success | Note |
|---|---|---|
| Pixel oracle | 0.715 | upper bound |
| (i) KNN edges, node-mean cost | 0.320 | easy 0.781 / hard 0.096 |
| (iii) touching edges, true crossing cost | 0.411 | easy 0.905 / hard 0.172 |
| (i) + corridor | 0.701 | recovers 96 % of the gap |
| (iii) + corridor | 0.707 | recovers 98 % of the gap |

Runtime per pair (median): graph planners 0.5–3.7 ms; corridor stage 18–22 ms including the graph planner. Full-tile pixel search is ≈ 50 ms (D009, Phase 1/2 timing). Graph construction (`precompute_graphs.py`: CNN + SLIC + features + edges) took 1.44 s per graph in the E020 timing run. That run used 50 train tiles with a mean of 456 nodes, against 197 on val, so it is an order of magnitude, not a val measurement. In E024, 37.4 % of path steps along touching edges, and 50.1 % of steps along KNN "jump" edges, cross at least one true hazard pixel.

### Post-hoc: a perfect query-level trigger on the true map

**Setup.** Read-only analysis of `results/tables/way2_w0_plan_shard{0..4}of5_per_pair.csv`. The trigger is "refine only if the coarse path is not hazard-free". On the true map this check is exact, so the numbers are an **upper bound** for any real trigger. The script is in Appendix B.

| Coarse planner | Coarse success | Always refine | Gated (perfect trigger) | Queries refined | Mean time/query: always → gated | Median rel. regret: always → gated |
|---|---|---|---|---|---|---|
| (i) | 0.320 | 0.701 | 0.701 | 68.0 % [CI 40.1–80.9 %] | 20.4 → 14.3 ms (−30 %) | 0.007 → 0.081 |
| (iii) | 0.411 | 0.707 | 0.708 | 58.9 % [CI 29.6–73.9 %] | 20.2 → 12.3 ms (−39 %) | 0.000 → 0.066 |

*CIs are location-bootstrap 95 % intervals (2,000 resamples, 7 locations). Gated (iii) is 0.001 above always-refine because the corridor path fails on 17 pairs where the coarse path was hazard-free: the corridor minimises cost, not hazard count.*

**On the queries a trigger would skip** (coarse path already hazard-free: 24,443 pairs for (i), 31,425 for (iii)):

- **The coarse path is longer.** Median length ratio to the oracle is **1.19–1.22** (p90 1.40–1.56). Refined, the same pairs reach **1.000**.
- **It costs about twice as much.** Median relative regret on the risk-weighted cost is **0.87–1.02**, i.e. about 1.9–2.0× the oracle cost. Refined, it is **0.000**. The cost grid is `exp(3r)·(0.25 + 0.6r)` per unit length, so this regret mixes extra length with time spent on high-risk-but-legal terrain.

**How much needs refining varies widely by location.** For (iii), the share of queries needing refinement is:

| Location | Share needing refinement |
|---|---|
| Polar | 0.146 |
| Dunes | 0.197 |
| Gullies | 0.359 |
| Volcanic | 0.431 |
| Valleys | 0.661 |
| Craters | 0.829 |
| Canyon Walls | 0.989 |

On easy pairs, (iii) needs refinement only 9.5 % of the time; on hard pairs, 82.8 %.

**What this means:**

- **The intuition is partly right.** On easy queries and low-hazard sites the graph path is usually already hazard-free. Skipping refinement there loses no success at all, even with a perfect trigger.
- **The upside is small.**
  - Success: essentially none. At most +0.001, which comes from the 17 pairs where the corridor itself fails.
  - Time: about 6–8 ms of a ~20 ms stage per query, against a ~1.4 s per-tile graph build and a ≈ 50 ms full-tile pixel search.
  - At 20 queries per tile, the saving is about 0.12–0.16 s per tile, or roughly 10 % of the 1.44 s build. This is this report's arithmetic.
- **The price is real.** Skipped queries keep paths ~20 % longer and about twice the risk-weighted cost. A "safe but long" graph segment is still a bad segment.
- **Segment-level gating saves less than it seems.** About **46 %** of planner-(i) steps would still need refinement even with a perfect segment-level trigger: 0.692 × 0.501 + 0.308 × 0.374, using E024's jump statistics. Planner (iii) paths have a median of 10 hops (IQR 8–14), and planner (i) paths 6 hops (IQR 5–9).
- **Path success is all-or-nothing.** If a path has m segments that need refinement and the trigger catches each with recall r, the path survives with probability r^m, assuming independence. With m ≈ 4, r = 0.95 gives 0.81 and r = 0.99 gives 0.96 (illustrative arithmetic). A trigger has to be very conservative, and a conservative trigger refines most segments.

## 4. Why GNN uncertainty is the wrong trigger, and what the right one is

There are two different error sources, and refinement fixes only one of them.

| Error source | Evidence | Fixed by pixel refinement? | Signal that detects it |
|---|---|---|---|
| **Abstraction error.** The centroid polyline crosses hazard pixels inside or between superpixels, because ~197 nodes cannot represent the route. | Graph-only planning fails on 59–68 % of queries **on the true map**, where map uncertainty is zero (E024). | Yes: 96–98 % of the gap recovered. | A deterministic **line check on the map**: rasterise the segment, look at hazard probability along it. |
| **Map error.** The CNN is wrong (mean per-location AUROC 0.722; Polar 0.557; D014). | E015/E018 | **No.** Pixel A* in the corridor still plans on the same CNN map. | Predictive uncertainty, *if* it is informative. |

The current uncertainty signal is a poor fit for the job, for four reasons:

- **Wrong granularity.** GNN or MC-dropout uncertainty is per **node**, and it estimates doubt about a node label ("≥ 50 % of this superpixel is hazardous", D004). A confidently safe node with 10 % hazard pixels can still put hazards under the centroid line.
- **Small and unhelpful so far.**
  - Ensemble uncertainty is small: std mean 0.029, p99 0.099 (E010).
  - It ranks wrong *node* predictions only moderately: AUROC 0.79–0.83 across ensemble and MC dropout (E010/E018).
  - The continuous uncertainty penalty made paths slightly worse at every k: success −0.0003 to −0.0008, n.s. (E015).
- **Not GNN-specific.** The MLP ties every GNN (E018), and a seed ensemble beats MC dropout (E010). A reviewer will ask why *GNN* uncertainty, and the measured answer today is "no reason".
- **The line check is free and catches the dominant error.** The CNN map already exists. Flagging a segment when the maximum CNN hazard probability along its line exceeds τ costs one rasterisation per segment.

**Hypothesis: gating may *lower* true-map success on predicted maps.** Pixel A* on the CNN map minimises `exp(3r)`-weighted risk, so it tends to route through the *lowest*-risk pixels even inside a segment the CNN calls safe. A kept straight polyline does not do that. If this effect is real, the gated pipeline loses safety relative to always-refining on CNN maps. Only the CNN-map experiment (§6) can show this.

**The right shape for the trigger** (recommendation): primary trigger = line check on the CNN map; uncertainty only as an *upper bound* along the same line (mean + k·std ≥ τ). Uncertainty is kept only if it beats the plain line check at matched refinement budget.

## 5. How new is it? Literature

*Narrative scoping search, 2026-10-15: 17 web searches and 15 primary pages read (Appendix A). No citation crawl was done, so absence of evidence is not evidence of absence.*

| Work | What it does | Relation to the idea | Verification |
|---|---|---|---|
| Lazy PRM, Bohlin & Kavraki, ICRA 2000 ([Kavraki Lab](https://kavrakilab.org/publications/bohlin-kavraki2000path-planning-using.html)) | Assumes roadmap edges are free, finds the shortest path, collision-checks only that path's edges, removes failures, repeats | Same "plan coarse, check the path, repair only failures" loop | Search summary of the publication page |
| LazySP, Dellin & Srinivasa, ICAPS 2016 ([arXiv 1603.03490](https://arxiv.org/abs/1603.03490)) | Formalism for shortest paths "where evaluating the edge weight function dominates algorithm running time"; edge selectors decide which edges on candidate paths to evaluate | Gating = an edge selector | arXiv page read (extended version of the ICAPS-16 paper) |
| Bayesian active edge evaluation, Choudhury, Srinivasa & Scherer, IJCAI 2018 ([PDF](https://www.ijcai.org/proceedings/2018/0679.pdf)) | Uses priors over edge validity to pick which edges to check; 20 checks vs 590 for a lazy baseline in a helicopter example | Uncertainty-driven choice of which segments to verify | Search summary; venue via CMU RI record |
| Leveraging Experience in Lazy Search, Bhardwaj, Choudhury, Boots & Srinivasa ([arXiv 1907.07238](https://arxiv.org/abs/1907.07238)) | *Learns* the edge selector by imitation of oracle selectors | A learned trigger, as a GNN trigger would be | arXiv page read (metadata, abstract sentence); method detail from a search summary; **venue not confirmed** |
| HPA*, Botea, Müller & Schaeffer, J. Game Development 2004 ([PDF](https://webdocs.cs.ualberta.ca/~mmueller/ps/2004/hpastar.pdf)) | Abstract path over clusters; "refine parts of the abstract path as the character needs them"; up to 10× faster than A*, within 1 % of optimal after smoothing | On-demand refinement of a coarse path, plus smoothing for path quality | PDF read; volume and pages not printed on it |
| Multi-resolution Field D*, Ferguson & Stentz, IAS 2006 ([CMU RI](https://www.ri.cmu.edu/publications/multi-resolution-field-d)) | Non-uniform-resolution grids; near-uniform-grid path cost at a fraction of the computation | Resolution allocated non-uniformly | Search summary of the RI page |
| ACE, Otsu, Matheron, Ghosh, Toupet & Ono ([arXiv 1808.00031](https://arxiv.org/abs/1808.00031); DOI 10.1002/rob.21892) | Cheap conservative clearance check used by Perseverance's ENav | Mars precedent for cheap-check-then-expensive-check | arXiv metadata read; method from a search summary; journal version not opened |
| ML path ranking for ENav, Abcouwer et al. ([arXiv 2011.06022](https://arxiv.org/abs/2011.06022)) | Heuristics, including a learned one, rank candidate paths so fewer expensive ACE checks run | Learned model decides where the expensive check is spent | arXiv metadata read ("submitted to the IEEE"); method from a search summary; **venue not confirmed** |
| MLNav, Daftry et al., RA-L and ICRA 2022 ([arXiv 2203.04563](https://arxiv.org/abs/2203.04563)) | "The model-based safety checker is only invoked on the top-scoring paths"; ~10× fewer collision checks on real Martian terrain | **Closest planetary precedent**: learned model gates the expensive safety computation | arXiv page read (comments field gives the venue) |
| sRRN, Rana et al., ICRA 2020 ([arXiv 1909.10972](https://arxiv.org/abs/1909.10972)) | "Probabilistically switching to a classical controller in cases of high policy uncertainty" | Uncertainty-gated fallback to the classical component | arXiv page read |
| HARP, Shah & Srivastava ([arXiv 2202.00907](https://arxiv.org/abs/2202.00907)) | A network predicts critical regions that drive hierarchical abstractions | Learned "where the fine level matters" | arXiv page read; **venue not confirmed** |
| SPADE, Viswanathan et al., IROS 2025 ([arXiv 2505.19098](https://arxiv.org/abs/2505.19098)) | Global layer plus iterative refinement in denser local layers; avoids whole-graph replanning on obstruction | Local refinement of a hierarchical path | arXiv page read |
| SuReNav ([arXiv 2602.06807](https://arxiv.org/html/2602.06807v1)) | Superpixel graph + GNN + graph A*, then fine grid search over planned regions **and nearby free space**, every iteration; no use of uncertainty found | Closest region-graph system; refines everywhere, not selectively | HTML read |
| HOPHY ([arXiv 2609.20694](https://arxiv.org/abs/2609.20694)) | Non-learned hierarchy; 100 % success and < 0.01 % median cost deviation from pixel A* on km-scale maps | Sets the bar for any efficiency claim | Abstract read |
| URA*, Moore et al. ([arXiv 2309.08814](https://arxiv.org/abs/2309.08814)) | Ensemble CNN traversability from aerial images, uncertainty-aware A* with replanning | Aerial-image uncertainty in planning; abstract states no selective refinement | Abstract read |
| Endo et al., ICRA 2023 ([arXiv 2303.01169](https://arxiv.org/abs/2303.01169)) | Probabilistic fusion of traversability predictions into risk-aware costs for planetary rovers | Uncertainty used as cost, not as a refinement gate | arXiv page read |
| Selective classification, Geifman & El-Yaniv, NeurIPS 2017 ([PDF](https://papers.NeurIPS.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf)) | Abstain to guarantee a target risk; risk–coverage trade-off | The right *evaluation frame* for a gate: risk vs coverage | Search summary |
| Conformal risk control, Angelopoulos et al., ICLR 2024 ([proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html)) | Controls the expected value of a monotone loss, e.g. false-negative rate | Could calibrate τ to bound the miss rate | Search summary |
| Lindemann et al. ([arXiv 2210.10254](https://arxiv.org/abs/2210.10254)) | Conformal prediction regions for provably safe planning | Shows the guarantee route; validity needs exchangeability | arXiv page read; RA-L 2023 per search summary, **not confirmed on a primary page** |

**Novelty verdict (judgement):**

- Every ingredient is established:
  - lazy, on-demand verification of a coarse path (2000–2019);
  - on-demand hierarchical refinement (HPA*, 2004);
  - a learned or uncertainty-based gate in front of an expensive safety check, including on Mars (MLNav, 2022; sRRN, 2020).
- What this search did **not** find is the narrow combination: gating pixel-level corridor refinement of an *orbital region-graph* path by a hazard or uncertainty trigger, evaluated with a risk–coverage curve against a pixel oracle. That is a real but **incremental** gap.
- In this project it currently has a **small measured upside** (§3) and **no GNN-specific role** (§4). An RA-L reviewer would most likely read it as an engineering variant of lazy evaluation.
- It is not enough for the headline claim. It is good material for one analysis figure.

## 6. The minimal experiment worth running (recommendation)

**Experiment S: selective refinement on the CNN map.** Run it after, or together with, P0a/P0b of the existing report, which needs the same CNN-map planner rows anyway.

- **Setting.** Val split; coarse planner (ii) on the CNN map (touching edges, node-mean CNN cost: the realistic non-learned planner); paths scored on the **true** map with `score_path`; same pairs as E024.
- **Triggers** (same corridor rule as E024 when a trigger fires):

  | ID | Trigger |
  |---|---|
  | T0 | Never refine (graph only) |
  | T1 | Always refine (current method) |
  | T2 | Random segments or queries, at the same refined share as each trigger below (needed to show a trigger beats chance) |
  | T3 | **Line check**: max CNN hazard probability along the rasterised segment ≥ τ, τ swept |
  | T4 | Node uncertainty: seed-ensemble std at either end node ≥ q, q swept |
  | T5 | Upper bound along the line: max(mean + k·std) ≥ τ |

  Each trigger runs at query level first, and at segment level only if query level looks promising.
- **Outputs.**
  - A risk–coverage plot: true-map hazard-free success vs share of segments, queries and corridor pixels refined.
  - Hazard length, relative regret, length ratio.
  - Runtime including stitching, on the same implementation.
  - Per-location dot plots and location-bootstrap CIs.
- **Optional, cheap, classical:** line-of-sight shortcutting of the kept segments on the CNN map, to remove part of the ~20 % length overhead. HPA* relies on smoothing for its 1 % result.
- **Pre-registered decision rule.** Log it in `docs/decision_log.md` *before* running. The thresholds are a suggestion for the owner to confirm:
  - (a) Selective refinement is reported as a **method** only if some trigger matches T1's true-map success within 0.01 (location CI) while refining ≤ 60 % of segments.
  - (b) Uncertainty is claimed **useful** only if T4 or T5 beats T3 at matched refined share at ≥ 6 of 7 locations.
  - Otherwise, report the curve as an efficiency ablation and state that uncertainty adds nothing beyond the line check.
- **Effort.** About 2–4 days CPU. One new script reusing `corridor_path`, `score_path` and the E024 pair list. No new dependencies; no training.

**Do not do yet (over-engineering at this stage):**

- **Train a GNN trigger.** Do this only if T4/T5 beat T3. An edge-level "needs refinement" target is mostly decided by the pixels on the line, so an MLP on line features will likely tie the GNN again (the GLNN pattern noted in the earlier report).
- **Add conformal guarantees.**
  - There are only 7 locations, and calibration is location-dependent (Polar).
  - Exchangeability across sites is doubtful, and Lindemann et al.'s guarantee needs it.
  - At most, fit τ on held-out locations and report its miss rate descriptively.
- **Run multi-tile, km-scale stitching.** This is where gating would really pay off: full pixel search grows with map area, while a gated corridor grows with the refined share. It is only worth building if the paper's claim becomes efficiency at scale, and HOPHY already sets a strong non-learned bar there.

## 7. How it fits the publication goal

| Use | Verdict | Why |
|---|---|---|
| Headline contribution ("uncertainty-gated refinement") | **No** | Established mechanism (§5); no meaningful success gain (+0.001 at best on the true map) and a ~6–8 ms/query time gain (§3); needs no GNN (§4) |
| One analysis figure: risk–coverage of refinement on CNN maps | **Yes** | Cheap; extends the abstraction-regret story with "how much of the route can stay coarse, where, and at what cost"; tests whether uncertainty has any planning value, which is a publishable answer either way |
| Folded into R1 (GNN-predicted corridor) as a per-segment width k ∈ {0, 1, 2} | **Maybe, later** | Gives the GNN a relational, start/goal-conditioned target (the R1 argument). Run S first to learn whether k = 0 is ever safe on CNN maps |
| Efficiency claim at km scale | **Only with a scale experiment** | On 512 × 512 tiles, full pixel search is ≈ 50 ms, so the saving is not a selling point |

The novelty bet stays where the earlier report put it: a learned, start/goal-conditioned corridor, judged against k-ring corridors and a start/goal-aware MLP. The abstraction-regret evaluation protocol is the safe floor. The gated idea strengthens both as an ablation, but it does not replace either.

## 8. Limitations of this evaluation

- **Upper bound, true map only.** All post-hoc numbers are on the **true** map with a **perfect query-level** trigger. No result on the CNN map exists for any refinement variant; E024 says so too.
- **No per-segment data.** The ~46 % segment figure comes from E024's step-level jump statistics, not from a segment-level run.
- **Runtimes are pure Python.** The corridor crops a bounding box and sets cells outside the mask to `inf`, so time does not scale strictly with corridor area. Comparisons are within one implementation only.
- **Small, uneven sample.** Seven val locations: the Wilcoxon floor is p = 0.0156 (K019). Canyon Walls_059382 is misregistered by ~15 px (K016). Polar has very low prevalence. The refined share varies 0.15–0.99 across locations, so pooled numbers hide large site effects.
- **Limited literature coverage.** One day, 17 searches, no citation crawl. Venues marked *not confirmed* must be checked before any thesis citation, per CLAUDE.md.
- **Not registered.** This analysis is not in `docs/experiment_registry.md`. If its numbers are used in the thesis, register it (suggested: next free E-number) or re-run it as part of Experiment S.

---

### Appendix A: search log (2026-10-15, web search)

1. Leveraging experience in lazy search, learning an edge-evaluation policy
2. LazySP lazy shortest path, Dellin & Srinivasa ICAPS 2016
3. MLNav, Daftry RA-L 2022, collision checks, ENav
4. ENav approximate clearance evaluation (ACE), Perseverance, Otsu, Toupet
5. Bayesian active edge evaluation on expensive graphs, Choudhury IJCAI 2018
6. Hierarchical path planning: refine only invalid segments, local repair, multi-resolution, uncertainty-triggered refinement (extended)
7. Uncertainty-aware switching between learned and classical planners, fallback
8. Conformal prediction safe motion planning, Lindemann RA-L 2023
9. Coarse-to-fine selective refinement of uncertain regions, traversability, rover, orbital imagery (extended)
10. SuReNav superpixel graph, grid refinement
11. Geifman & El-Yaniv selective classification, risk–coverage
12. Conformal risk control, ICLR 2024
13. Learning where to refine in hierarchical planning; learned critical regions (extended)
14. Lazy PRM, Bohlin & Kavraki ICRA 2000
15. Multi-resolution Field D*, Ferguson & Stentz 2006
16. "selective refinement" / "uncertainty-gated" coarse path, fine planner (extended)
17. HPA*, Botea, Müller & Schaeffer 2004

**Primary pages read:**

- arXiv abstract pages: 1603.03490, 1907.07238, 1808.00031, 2011.06022, 2203.04563, 2303.01169, 2309.08814, 1909.10972, 2202.00907, 2505.19098, 2210.10254, 2609.20694
- SuReNav HTML (2602.06807v1)
- HPA* PDF, pp. 1–6
- arXiv API record for the skill paper below

Search-summary-only sources are marked in §5.

*Method note:* the search and reporting followed the `literature-review` skill of Scientific Agent Skills (Kassis, Agarwal, He, Patel & Brueckner, "Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents", arXiv:2609.00065, 2026; https://arxiv.org/abs/2609.00065). This is a tool credit, not a thesis reference.

### Appendix B: post-hoc analysis

Read-only; it writes nothing. Reproduce with `conda run -n research python docs/research/uncertainty_gated_refinement/uncertainty_gated_refinement_bound.py "$(pwd)"` from the repo root. Re-running it on 2026-10-15 reproduced every number in this appendix and in §3.

The analysis reads the five E024 tables `results/tables/way2_w0_plan_shard{0..4}of5_per_pair.csv` (76,400 pairs, 7 locations). For each coarse planner k ∈ {i, iii}:

| Quantity | Definition |
|---|---|
| `ok` | `k|success == 1` |
| gated success | `k|success` if `ok`, else `k_c|success` |
| gated runtime | `k|runtime_s` if `ok`, else `k_c|runtime_s` (`k_c|runtime_s` already includes the coarse planner) |
| gated regret | `k|rel_regret` if `ok`, else `k_c|rel_regret` |
| refined share | mean of `not ok`; location-bootstrap CI over the 7 per-location means (2,000 resamples, seed 0) |
| skipped-pair cost | median and p90 of `k|length_ratio` and `k|rel_regret` on `ok` pairs, next to `k_c|…` on the same pairs |
| corridor area | `k_c|corridor_px` relative to 512 × 512 |

Outputs used above: `n_hops` median 6 (IQR 5–9) for (i) and 10 (8–14) for (iii); coarse-ok pairs where the corridor fails: 4 for (i), 17 for (iii); corridor area median 54,915 px (20.9 % of the tile) for (i) and 52,789 px (20.1 %) for (iii).
