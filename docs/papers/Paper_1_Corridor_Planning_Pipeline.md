# Paper 1: the final pipeline

**Working title:** *Superpixel Corridors for Rover Route Planning on Learned Orbital Hazard Maps: Search Effort, Route Safety, and Where the Loss Comes From*

**Scope:** the final pipeline only, against its baselines. No development history (that is Paper 2), with one exception: the comparison of our CNN with the MOMO foundation model (§7.1.2), added at the owner's request on 2026-11-25.
**Evidence cutoff:** 2026-11-25, experiments E001–E055, decisions D001–D051.
**Replaces:** `Paper_1_Path_Planning_Efficiency.md`. What changed and why is in Appendix A.

**How to read the numbers.** Every number is tagged with its source.

| Tag | Meaning |
|---|---|
| `E…`, `D…`, `K…` | Entry in `docs/experiment_registry.md`, `decision_log.md`, `known_issues.md` |
| `[TEST]` / `[VAL]` | 14 held-out sites / 7 development sites |
| `[PH]` | Post-hoc, computed 2026-11-25 from stored route files by `docs/papers/paper_analysis_readonly.py`. Descriptive, not in the registry. Log it there before submission |
| `[D]` | Derived here by arithmetic from tagged numbers |

Intervals are 95 % percentile bootstraps over **sites** (2,000 resamples, seed 0).

---

## 0. The paper on one page

**Question.** Given a hazard map predicted from one orbital image, how much of the pixel search can a rover route planner skip without making its routes worse?

**Answer, in Google XYZ form** (*accomplished X, as measured by Y, by doing Z*).

| # | Accomplished **X** | as measured by **Y** | by doing **Z** |
|---|---|---|---|
| 1 | Kept the route safety of full-map search while searching a quarter of the map | Hazard-free success 0.329 vs 0.331, difference −0.0016 [−0.0030, −0.0005], on 194,820 routes at 14 held-out sites; median corridor area 24.6 % of the tile (E033 `[TEST]`, interval `[PH]`) | Restricting an 8-connected pixel search to the regions under a coarse superpixel route plus one ring of neighbours |
| 2 | Cut per-route search time 3.3× against the same search engine | 11.6 ms vs 38.6 ms median, 700 tiles, 3 repeats (E033 `[TEST]`); median expansions fall 2.84× `[PH]` | The same corridor; both searches use the compiled Dijkstra in scikit-image |
| 3 | Measured the saving against goal-directed search on the final system, and it is smaller | 1.58× fewer A\* expansions [1.50, 1.68] on 194,820 routes and 1.58× less time [1.50, 1.69] on 700 tiles against compiled full-map A\* (E055 `[TEST]`); the earlier E030 `[VAL]` figure was 1.66× against a pre-set 2.0× bar (D035) | Counting exact A\* expansions with an admissible octile heuristic, and timing one compiled C engine that also runs Dijkstra |
| 4 | Located the safety loss | 0.386 of the 0.387 gap to the oracle is on the map side and 0.0016 on the planner side, so 99.6 % is map-side (E033 `[TEST]`, `[D]`) | Scoring every route on DEM truth against a full-map search on the same map and an oracle search on the true map |
| 5 | Showed that risk-guided adaptive superpixels add nothing measurable over a uniform partition here | Uniform − adaptive between −0.0012 and +0.0002 at matched size over a 6× node range (E045 `[VAL]`); square grid − superpixels +0.00003 [−0.0002, +0.0002] (E033 `[TEST]`, `[PH]`) | Plain SLIC sized to within ±10 % of the adaptive node count per tile, and a square-cell grid |
| 6 | Found when the preprocessing pays off | From 4 routes per tile (partition only) or 8 (full graph build) against same-engine full Dijkstra (E033 `[TEST]`, `[D]`), but 29 against compiled full-map A\* (E055 `[TEST]`) | Timing every stage separately, alone on the machine |
| 7 | Traded route length for safety in a controlled way | Success +0.0128 [+0.0036, +0.0228] for 12.5 % longer median routes, 412 m vs 366 m (E033 `[TEST]`) | Multiplying the risk exponent by 4 (setting `safe`) |
| 8 | Showed that the strict zero-pixel score hides short crossings | Success 0.329 → 0.518 → 0.601 when 0, 5, 10 m of hazard is tolerated; oracle 0.716 → 0.780 → 0.817 (E052 `[TEST]`) | Re-planning all 194,820 routes (exact reproduction of E033) and measuring hazard length |
| 9 | Ranked hazards higher on average than a fine-tuned Mars foundation model, with a 7.6× smaller CNN | Site-mean AUROC 0.781 vs 0.736 (−0.046 [−0.117, +0.016] for MOMO) and PR-AUC 0.347 vs 0.321; pooled 0.853 vs 0.800 and 0.598 vs 0.533, both pooled intervals excluding zero, the site-mean ones not (E043 `[VAL]`, one seed, not run on test) | Fine-tuning MOMO ViT-B/16 + UNetFormer on our labels and scoring both on the same 7,823,360 pixels |

**One-sentence claim.** On Mars HiRISE tiles with a learned hazard map, a one-ring superpixel corridor reproduces full-map pixel search to within 0.2 percentage points at about one third of the same-engine Dijkstra time (and 1.6× faster per route than compiled full-map A\*, once the preprocessing is paid), and nearly all of the remaining gap to a true-map oracle comes from the map.

**What this paper does not claim.** It does not claim safe routes (two thirds still cross a DEM hazard), faster planning for a single route, an advantage over optimised A\* for fewer than about 29 routes per tile, a benefit from adaptivity, or onboard readiness.

---

## 1. Abstract (draft)

> Long-range rover routes are planned on orbital maps, and a planner that answers many start–goal queries on one map should not search every pixel each time. We study a coarse-to-fine pipeline for Mars HiRISE tiles. A lightweight CNN (11.7 M parameters) predicts a hazard probability per pixel (site-mean AUROC 0.712 and PR-AUC 0.269 on test; on the development sites it ranks hazards above a fine-tuned 89.6 M-parameter Mars foundation model, 0.781 against 0.736), a superpixel partition of about 111 regions per 512 × 512 tile gives a coarse route, and an 8-connected pixel search runs only inside the regions under that route and their immediate neighbours. We score every route on hazards derived from stereo elevation models (slope ≥ 20° or local roughness ≥ 2.0 m) and compare with full-map pixel search on the same predicted map, a uniform-grid corridor, the straight line, and an oracle that searches the true map. On 194,820 routes at 14 held-out sites, the corridor reaches 0.329 hazard-free success against 0.331 for full-map search (difference −0.0016 [−0.0030, −0.0005]) while covering a median 24.6 % of the tile and cutting search time from 38.6 to 11.6 ms with the same compiled engine. Against goal-directed A\* on the same maps the saving is smaller: 1.58× [1.50, 1.68] in expansions and 1.58× [1.50, 1.69] in time with one compiled engine. Adaptive and uniform partitions are equivalent at matched size. The oracle reaches 0.716, so the map side accounts for 0.386 of the gap and the planning abstraction for 0.0016. The preprocessing pays off from four routes per tile against same-engine Dijkstra and from 29 against compiled A\*. Within this benchmark the corridor is an efficient way to reuse a predicted map; improving the routes requires a better map.

**Keywords:** planetary rovers, path planning, coarse-to-fine search, superpixels, orbital hazard maps, HiRISE, planner-level evaluation.

---

## 2. Motivation

### 2.1 The operational problem

Mars routes are planned at two scales. **Strategic** routes of hundreds of metres to kilometres are drawn on the ground from orbital images and elevation models and sent to the rover. **Local** navigation then runs on board from stereo cameras. In the Perseverance Rapid Traverse campaign the onboard software planned 94.8 % of more than 5 km of driving, but along a strategic route that ground planners had chosen from candidates [R1]. Local navigation sees only tens of metres. It cannot know that a ridge 300 m ahead closes the valley it is about to enter.

Our goal is a planner light enough to sit next to the rover's own navigation. Given one orbital tile and a goal, it should predict large-scale hazards and return a route, and do so again whenever the goal or the state changes. The orbital route handles hazards that a 1–2 m elevation model can resolve. Rocks and other sub-metre hazards stay with the onboard cameras.

### 2.2 Why search effort matters, and how far the argument goes

A 512 × 512 tile has 262,144 pixels. Dijkstra settles a median of 172,343 of them per route on our test tiles `[PH]` and A\* a median of 70,549 (E055), and a planner that compares goals repeats this for every goal on the same map. Perseverance computes on RAD750 processors at up to 200 MHz, powered by a radioisotope source of about 110 W at launch [R2].

State the limits of this argument openly:

- **Compute is not today's bottleneck for local driving.** Rankin et al. report that Perseverance's autonomous driving speed is, for the first time, limited by the wheel drive motors and not by sensing or computing [R1]. Our argument concerns *strategic* planning on orbital maps, which is done on the ground today. Do not write that rovers are slow because their computers are slow.
- **We have no rover-class timing and no energy measurement.** Report operation counts and desktop times. Do not claim energy savings.
- **The corridor does not shorten the drive.** Corridor routes are 0.7 % longer than full-map routes on average (median ratio 1.000, `[PH]`). Searching fewer pixels is a compute saving, not a driving saving.

### 2.3 Why predict the map at all

Where a stereo elevation model exists, hazards can be computed directly. Stereo coverage is sparse: the HiRISE team puts digital terrain models at "less than 1 or 2 percent" of the surface [R3]. A map predicted from a single image is the option where only an image exists. We train and score where stereo exists because that is where truth exists.

### 2.4 Why evaluate at the route level

Pixel scores do not say whether a route is usable. At p ≥ 0.5 our test map has an accuracy of 0.845, which is below the 0.865 of a map that calls everything safe (E033). Planner-centred evaluation is established in driving [R21]. We apply the idea to orbital hazard maps and split the loss into a map part and a planner part.

---

## 3. Research questions

| RQ | Question | Answered in | Short answer |
|---|---|---|---|
| RQ1 | How well does a small CNN rank DEM hazards from one image at unseen sites, and does a Mars foundation model (MOMO) do better? | §7.1 | Test AUROC 0.712, PR-AUC 0.269 (site means). MOMO is lower on validation: AUROC 0.736 vs 0.781, PR-AUC 0.321 vs 0.347 |
| RQ2 | How much search effort does the one-ring corridor save, against Dijkstra and against A\*? | §7.2.1, §7.2.2 | 3.1× time and 2.8× expansions vs Dijkstra; 1.58× time and expansions vs A\* (one C engine) |
| RQ3 | After how many routes per tile does preprocessing pay off? | §7.2.3 | 8 vs compiled Dijkstra, 29 vs compiled A\*; 4 (lean) or 8 (full) in the shipped skimage engine (E033) |
| RQ4 | Does risk-guided adaptive refinement help at a matched partition size? | §7.2.5 | No measurable difference |
| RQ5 | What hazard-free success does the corridor retain against full-map search on the same map? | §7.3.1 | −0.0016 [−0.0030, −0.0005], measurable but small |
| RQ6 | How much of the gap to a true-map oracle is the map, and how much the planning abstraction? | §7.3.2 | 0.386 vs 0.0016 |
| RQ7 | What do the cost settings buy, and how does the score depend on the strictness of "hazard-free"? | §7.3.3, §7.3.4 | `safe` +0.013 for 12.5 % length; 0.329 → 0.601 at 10 m tolerance |

**Contributions (claim only these).**

1. A route-level evaluation of a coarse-to-fine planner on a *learned* orbital hazard map, scored on DEM truth, with the oracle gap split into map and abstraction parts.
2. A measured corridor result: route safety retained at about a quarter of the search area, with the saving reported against both Dijkstra and A\*.
3. A matched-size control which shows that adaptivity does not explain the result.
4. A stage-by-stage timing and break-even analysis against two references, Dijkstra and A\*, with one compiled engine for both, which shows how far the saving depends on the reference.

5. A same-data comparison of our CNN with a fine-tuned Mars foundation model, on ranking and calibration scores, with its limits stated.

None of these is a new search algorithm. Coarse-to-fine search inside a corridor is prior art (§4).

---

## 4. Related work, comparison and gap

### 4.1 Comparison table

"Published" columns quote the cited source. No entry below uses our task, data and metric together, so **no row supports "better than"**.

| Work | What it does | Their result | Ours | Comparable? |
|---|---|---|---|---|
| **HOPHY** [R4], 2026 preprint | Off-road hierarchy of semantic regions and coarse regions, then pixel A\* inside a raster corridor | 100 % success, < 0.01 % median cost deviation, 71×–249× faster than pixel A\* on kilometre-scale maps | 3.3× vs Dijkstra, 1.58× vs A\* (time and expansions) on 512-px tiles | **Closest method.** Same idea, much larger maps, known terrain costs. Must be discussed |
| **NNPP** [R5], 2025 | CNN predicts a promising region that masks A\*; lunar DEM | 4.7×–5.3× faster than A\*, cost +2.9 %, success 99–99.4 % | 1.58× vs A\* (expansions and time); median route length unchanged against full-map search | **Closest learned corridor.** Stronger speed-up than ours; plans on known elevation |
| **SuReNav** [R6], ICRA 2026 | SLIC superpixel graph, GNN node costs, graph A\*, then grid refinement; urban maps, Spot robot | Fréchet distance 0.334 to human paths | not applicable | **Closest system.** Different metric and domain |
| **HPA\*** [R7], 2004 | Hierarchical grid abstraction | near-optimal paths at a fraction of the search | – | Classic ancestor; cite for coarse-to-fine |
| **Hu & Zhang** [R8], 2022 | Hierarchical planner with deep RL for long-range planetary roving | not re-read | – | Planetary coarse-to-fine; read before citing numbers |
| **MarsPlanBench** [R9], 2025 | Classical and learned planners on true HiRISE DTMs | Dijkstra, A\*, Theta\* up to 100 % success | oracle 0.716 strict hazard-free | **No.** True maps at about 10 m per cell; their success is reaching the goal |
| **DB-CNN** [R10], 2018 | Learned planner from 128 × 128 HiRISE patches | 92.3 % safe paths | 0.329 | **No.** Safety defined on their own labels, small patches |
| **URA\*** [R11], 2023 | Ensemble CNN traversability from aerial images, uncertainty-aware planning | off-road data | `unc` setting −0.0004 | Same pattern (predict, then plan) on Earth |
| **Muñoz et al.** [R12], 2023 | Operational path metrics (drive sols, vectors) on HiRISE cost maps | – | – | Complementary metrics; no truth check of safety |
| **Lamarre & Kelly** [R13], 2026 | Risk-averse policies on hand-built orbital graphs with uncertain edges | CVaR-optimal policies | – | Strategic planning; traversability modelled, not predicted from images |
| **Endo et al.** [R14], 2026 | Probabilistic slip prediction and A\*-type planning | – | – | Uncertainty on synthetic terrain |
| **Ono et al.** [R15, R16], 2015/2016 | Terrain classes from HiRISE, slope from stereo, risk-aware planning | 94.9 % terrain-class accuracy | – | JPL practice: slope comes from a DEM, not from the image |
| **MOMO** [R28], 2026 | Foundation model pretrained on Mars orbital images | −0.01 to +0.04 mIoU over ImageNet on its benchmarks (Paper 2) | fine-tuned on our labels: site-mean AUROC 0.736 vs 0.781 ours `[VAL]` | **Yes, on our task and data** (§7.1.2); its published benchmarks are not comparable |
| **Graph-based UAV planning with superpixels** [R17], 2025 | Superpixel risk graph for UAVs | title and record only | – | Read before submission |

### 4.2 What is established

Coarse-to-fine planning is old (HPA\*), and refining inside a corridor is now standard (HOPHY, SuReNav, NNPP). Superpixel graphs for planning exist (SuReNav, [R17]). Image-derived cost maps for planning exist on Earth (URA\*) and are routine in Mars operations.

### 4.3 The gap we address

Two things were missing in the work we found.

1. **Planner studies use true or hand-labelled maps.** MarsPlanBench, NNPP and HOPHY start from known terrain. They show that a corridor preserves path cost on a correct map. They do not show what happens when the map is a noisy prediction, where the "optimal" path is optimal for the wrong costs.
2. **Hazard-mapping studies stop at pixels.** Driver et al. [R18], NOAH-H [R19] and SPOC [R20] report map scores and no routes.

We sit between them: plan on the predicted map, score on measured truth, and separate the two sources of loss.

**Wording.** The searches behind this paper (2026-10-25, 10-30, 11-08 and 11-25) covered arXiv, OpenAlex, Crossref and the open web with one reviewer. They were not systematic, and Scopus and IEEE Xplore were not searched. Write "we did not find" and keep "to our knowledge" until a systematic search is done. Run a forward-citation check on SuReNav, NNPP and HOPHY first.

---

## 5. Problem formulation

### 5.1 Notation

| Symbol | Meaning |
|---|---|
| $\Omega$ | pixel grid of one tile, $512\times512$, pixel size $\Delta\in[0.99,2.02]$ m |
| $I:\Omega\to[0,1]$ | grayscale image warped to the DTM grid, min–max normalised per tile |
| $z$ | DTM elevation (truth only) |
| $V\subseteq\Omega$ | pixels with valid DTM (truth only) |
| $h^*(p)\in\{0,1\}$, $r^*(p)\in[0,1]$ | DEM-derived hazard and risk |
| $q(p)\in(0,1)$ | CNN hazard probability (uncalibrated) |
| $s,g$ | start and goal pixel |
| $\tau$ | route, an 8-connected pixel chain |
| $c(p)$ | cost per unit length inside pixel $p$ |
| $\mathcal S=\{S_1,\dots,S_n\}$ | superpixel partition of $\Omega$ |

### 5.2 Hazard truth (`physical_v3`, D001–D007)

Slope uses central differences on the DTM posts (`src/data/dem_processing.py`):

$$
\theta(p)=\arctan\sqrt{\left(\frac{z_{i,j+1}-z_{i,j-1}}{2\Delta}\right)^2+\left(\frac{z_{i+1,j}-z_{i-1,j}}{2\Delta}\right)^2}
$$

Roughness is the standard deviation of elevation in a $7\times7$ pixel window $W_p$, **not** detrended (K021):

$$
\rho(p)=\sqrt{\max\!\left(\overline{z^2}_{W_p}-\overline{z}_{W_p}^{\,2},\,0\right)}
$$

$$
h^*(p)=\mathbf 1\big[\theta(p)\ge 20^\circ\ \lor\ \rho(p)\ge 2.0\text{ m}\big],\qquad
r^*(p)=\operatorname{clip}\!\left(\max\!\left(\tfrac{\theta}{20^\circ},\tfrac{\rho}{2.0\text{ m}}\right),0,1\right)
$$

$r^*=1$ exactly on hazard pixels. Pixels outside $V$ carry no label. The 20° limit follows JPL's Mars 2020 traversability study for cohesive ground [R16]. The 2.0 m limit is a design choice and not a rover specification (D007). On sand the rover limit is lower (about 10° in the same study), which the rule does not model.

### 5.3 Planning cost

The planner sees only $q$. Cost per unit length (`pixel_cost_grid`, `configs/gnn.yaml`):

$$
\boxed{\,c(p)=\frac{e^{\,3m\,r(p)}\,\big(0.25+0.6\,r(p)\big)}{L}\,},\qquad L=512\sqrt2,\qquad r(p)=\begin{cases}q(p)&\text{finite}\\1&\text{otherwise}\end{cases}
$$

A move of length $\ell\in\{1,\sqrt2\}$ between 8-neighbours costs

$$
w(p,p')=\ell\,\frac{c(p)+c(p')}{2},\qquad C(\tau)=\sum_{(p,p')\in\tau}w(p,p').
$$

- Costs are **soft**. No pixel is impassable, so every query has a route.
- The DEM validity mask is never used for planning.
- A pixel with $q=1$ costs $e^{3}\cdot0.85/0.25\approx68$ times one with $q=0$ under `base`, 15 times under `dist`, and about $5.5\times10^5$ times under `safe` `[D]`.
- $q$ is used in place of the risk $r^*$ that the cost was designed for. It is not calibrated (route-pixel ECE 0.159 pooled, E052).

| Setting | $r(p)$ | $m$ | Reading |
|---|---|---|---|
| `dist` | $q$ | 0.5 | closer to the shortest path |
| `base` | $q$ | 1 | default |
| `safe` | $q$ | 4 | avoids predicted risk strongly |
| `unc` | $\operatorname{clip}(\bar q_{MC}+1.0\,\sigma_{MC},0,1)$, 10 dropout passes | 1 | uncertainty-inflated; mixes the MC mean with the uncertainty term |

### 5.4 Objective, feasibility and score

The planner returns $\tau=\arg\min C(\tau)$ over its allowed pixels $A\subseteq\Omega$. **Feasible** means that an 8-connected chain from $s$ to $g$ exists inside $A$.

The score uses truth. **Hazard-free success:**

$$
S(\tau)=\mathbf 1\{\tau\text{ found}\}\cdot\mathbf 1\{\,h^*(p)=0\ \ \forall p\in\tau\cap V\,\}
$$

NoData pixels on a route do not count as hazards. A strict variant that also requires every pixel to be valid agrees to three decimals on the development sites (E015, E026).

**Tolerance score:** $S_X(\tau)=\mathbf 1\{H(\tau)\le X\}$ with hazard length $H(\tau)=\Delta\sum_{(p,p')}\ell\,\tfrac{h^*(p)+h^*(p')}{2}$ and $X\in\{0,5,10\}$ m. No $X$ is called safe.

**Gap decomposition:**

$$
\underbrace{S_{\text{oracle}}-S_{\text{corr}}}_{\text{total}}=\underbrace{S_{\text{oracle}}-S_{\text{px}}}_{\text{map side}}+\underbrace{S_{\text{px}}-S_{\text{corr}}}_{\text{abstraction}}
$$

This is an operational split under one cost function. The oracle minimises cost on $r^*$ and not hazard count, so it is a reference and not an upper bound on success.

**Effort.** For Dijkstra, expansions $=|\{p\in A: G(p)\le G(g)\}|$, the cells settled no later than the goal. For A\*, expansions are the cells closed (popped for the first time), goal included, with the heuristic of §6.8. The **saving** of the corridor for one route is

$$
R_{\mathrm{alg}}=\frac{E_{\mathrm{alg}}(\Omega)}{E_{\mathrm{alg}}(A)},\qquad \mathrm{alg}\in\{\text{Dijkstra},\text{A}^*\}
$$

and is summarised by its median over routes. A\* and Dijkstra return routes of equal cost on the same cells, so $R$ does not change hazard-free success.

---

## 6. Method

### 6.1 Pipeline

```
HiRISE tile (512², DTM grid)
   │  CNN (DeepLabV3+ / MobileNetV3-Large, 11.72 M params)           13.7 ms GPU | 723 ms 1 CPU thread
   ▼
hazard probability q (512²)
   │  risk-guided SLIC, budget ×0.5  →  ~111 regions (median 100)    84.6 ms
   ▼
partition S ──► region-adjacency graph, crossing costs               21.1 ms
                      │  Dijkstra                                      0.1 ms / route
                      ▼
               coarse route ──► regions under it + 1 ring = corridor
                                        │  pixel Dijkstra            11.6 ms / route
                                        ▼
                                     route τ
```

Times are test medians (E033, RTX 3060 Ti, Ryzen 5 5600X). Figure: `results/figures/paper_test/figures/fig01_pipeline_diagram.pdf`.

**There is no GNN in this system.** The graph is a search structure. If the project name PA-GNN appears, say so.

### 6.2 Hazard CNN (input to the planner, not a contribution)

| Item | Value |
|---|---|
| Architecture | DeepLabV3+ decoder (ASPP rates 6, 12, 18 + 1×1 + global pool; stride-4 skip 24→48 ch) on MobileNetV3-Large, first conv averaged to 1 channel [R22, R23] |
| Parameters | 11,722,225 |
| Initialisation | ImageNet (`IMAGENET1K_V2`) |
| Input / output | 1×512×512, per-tile min–max / sigmoid probability 1×512×512 |
| Target | $h^*$ (binary) on valid pixels |
| Loss | focal on logits ($\alpha=0.75,\gamma=2$) [R24] + 0.01 total variation on the sigmoid map + 0.1 BCE against continuous $r^*$ from an auxiliary 1×1 head (training only) |
| Optimiser | AdamW, encoder LR 1e-4, decoder 1e-3, weight decay 1e-4, 5-epoch warm-up then cosine to 1e-6, batch 8, AMP, gradient clip 1.0 |
| Augmentation | flips p = 0.5, rotation ±15° (reflect), brightness and contrast ±20 %, Gaussian noise σ ≤ 0.02 |
| Selection | best mean per-site validation PR-AUC, patience 15; epoch 23 of 38 |
| Checkpoint | `cnn_recipe2_s42_best.pt`, seed 42, sha256 `f1c732b2…3228b42` (E035, D043) |
| Disclosure | one seed; run interrupted at epoch 12 and resumed without the RNG state |

Map quality on test (E052, 19.9 M sampled pixels): per-site AUROC 0.712 [0.653, 0.766], pooled 0.808; per-site PR-AUC 0.269 [0.177, 0.373] against 0.121 for a random map. At p ≥ 0.5 (E033): mIoU 0.562, hazard precision 0.432, hazard recall 0.466. Full results are in §7.1; the rest of the perception study is Paper 2.

### 6.3 Risk-guided superpixels

Let $\kappa_b$ be the mean of $q$ over block $b$ of a $16\times16$ grid of $32\times32$ blocks. It is a **risk cue**, not a measure of geometric complexity.

$$
n_b=\max\!\Big(1,\ \mathrm{round}\big(\beta\,(1+3\,\kappa_b^{1.5})\big)\Big),\qquad B=\sum_{b=1}^{256}n_b,\qquad K_0=\max\big(80,\lfloor0.4\,B\rfloor\big)
$$

1. **Coarse pass.** Grayscale SLIC [R25] on $I$ with $K_0$ segments, compactness 10, $\sigma=1$. The budget is **global**: it sets how many segments exist, not where they go.
2. **Refinement.** In each block with $\kappa_b>0.60$, every superpixel with more than 200 pixels and its centroid in the block is re-segmented by masked SLIC into $\max(2,\lfloor n_b/|\mathcal S_b|\rfloor)$ parts (compactness 15, $\sigma=0.5$), where $|\mathcal S_b|$ is the number of superpixels that touch the block.
3. **Connectivity.** 4-connected components are enforced and labels made contiguous.

The shipped budget is $\beta=0.5$ (D047). Then $n_b\in\{1,2\}$, $K_0\in[102,204]$, and refinement is always a two-way split `[D]`.

**State this plainly.** On **73.1 %** of test tiles (7,121 of 9,741) no superpixel is refined and the partition is plain SLIC with exactly 100 regions `[PH]`. With intensities in [0, 1] and compactness 10 the spatial term dominates, so those partitions are close to a square grid. This is why "adaptive" is not in the title.

### 6.4 Region graph and coarse route

Nodes are superpixels. Edges join superpixels that share a boundary under **4-connectivity**. With $\mu_i$ the rounded centroid (moved to the region's nearest own pixel if it falls outside), the directed edge weight is the planning cost of the Bresenham line between centroids:

$$
w_{ij}=\sum_{(p,p')\in\mathrm{Bres}(\mu_i,\mu_j)}\ell(p,p')\,\frac{c(p)+c(p')}{2}
$$

The coarse route is the shortest path from the superpixel of $s$ to that of $g$ with **Dijkstra** [R26] (NetworkX, no heuristic). Do not call it A\*. The graph is connected because the regions tile the image.

### 6.5 One-ring corridor

Let $\pi$ be the polyline $s\to\mu_{i_1}\to\dots\to\mu_{i_k}\to g$, rasterised with Bresenham.

$$
R_0=\{i: S_i\cap\mathrm{raster}(\pi)\ne\emptyset\},\qquad R_1=R_0\cup\mathcal N(R_0),\qquad A=\bigcup_{i\in R_1}S_i
$$

The seed is every region **under the polyline**, not only the route's nodes, because a centroid line can cross a third region.

**Proposition (sandwich bound).** With $\tau_A$ the corridor route and $\tau_\Omega$ the full-map route on the same cost,

$$
C(\tau_\Omega)\ \le\ C(\tau_A)\ \le\ C(\mathrm{raster}(\pi)).
$$

*Proof.* $A\subseteq\Omega$ gives the left inequality. $\mathrm{raster}(\pi)\subseteq A$ is an 8-connected chain from $s$ to $g$, so it is a feasible corridor route, which gives the right one. ∎

Two consequences follow. The corridor is **always feasible** with finite costs, which matches found rate 1.000 for every method and setting (E033), so no fallback was needed. And the corridor is **not guaranteed optimal**: on test it costs more than the full-map optimum on 21.9 % of routes, with a median cost ratio of 1.000 and a 90th percentile of 1.022 (E055; validation 21.8 %, E054; the earlier CNN gave 28.2 %, E030).

### 6.6 Pixel refinement

Search runs on the bounding box of $A$ with pixels outside $A$ set to infinity, 8-connected, using `skimage.graph.MCP_Geometric`. This is **Dijkstra that stops at the goal, not A\***. Diagonal moves are allowed wherever both cells are in $A$, and corner cutting is not checked. A route can therefore pass diagonally between two hazard pixels without touching either, and the scorer uses the same 8-connected chain.

### 6.7 Algorithm

```
Input: image I, queries {(s_k, g_k)}                       # one tile, many routes
q  ← CNN(I)                                                # once per tile
c  ← exp(3 m q)(0.25 + 0.6 q)/L                            # once per tile and setting
S  ← RiskGuidedSLIC(I, q, β = 0.5)                         # once per tile
G  ← RegionGraph(S, c)                                     # once per tile and setting
for each (s, g):
    route ← Dijkstra(G, region(s), region(g))
    π     ← raster(s → centroids(route) → g)
    A     ← regions under π, plus their touching neighbours
    τ     ← PixelDijkstra(c restricted to A, s, g)
```

### 6.8 Goal-directed reference: pixel A\*

The shipped refinement is Dijkstra. A\* is the fair reference for search effort, so every route is also searched with A\* on the full tile and inside the corridor, by `src/planning/astar_c.c` (binary heap, lazy deletion, 8 neighbours, double precision, `gcc -O2`). The same code with $h=0$ is Dijkstra, so the A\* and Dijkstra times differ only in the heuristic.

$$
f(p)=g(p)+h(p),\qquad h(p)=c_{lo}\,\mathrm{oct}(p,g),\qquad \mathrm{oct}=\max(d_r,d_c)+(\sqrt2-1)\min(d_r,d_c),\qquad c_{lo}=\min_{p\in A}c(p)
$$

**Admissible and consistent.** A move of length $\ell$ costs $\ell\,(c(p)+c(p'))/2\ge \ell\,c_{lo}$, and $\mathrm{oct}$ changes by at most $\ell$ along a move, so $|h(p)-h(p')|\le \ell\,c_{lo}\le$ the move cost. A\* therefore returns the optimal cost and closes no cell twice. $c_{lo}$ is taken over the searched cells, so the corridor search uses the corridor's own minimum.

**Corridor search.** As for Dijkstra, it runs on the bounding box of $A$ with outside cells impassable. Corridor time counts the coarse route, the mask, the crop and the search.

**Checks (D050, E055).** The corridor area equals the stored one on all 194,820 routes. On the first route of every tile the A\* cost agrees with MCP to $10^{-9}$ and its count lies in the exact A\* bracket. Unit tests cover random, planner-scale and constant costs, masks and unreachable goals.

---

## 7. Experiments and results

### 7.0 Protocol

**Data.** 50 HiRISE stereo DTM sites [R27] in seven terrain groups, split by site. Images are warped to the DTM grid (GDAL, bilinear) and tiled at 512 px with stride 256. Tiles with more than 10 % NoData are dropped.

| Split | Sites | Tiles | Used for |
|---|---|---|---|
| Train | 29, of which 26 used | 19,075, of which 16,345 used | CNN fitting. `Volcanic_006712`, `Canyon Walls_067718`, `Canyon Walls_036307` excluded for failed DTMs (D010, D011) |
| Validation | 7 | 3,820 | CNN epoch and model choice, budget, settings |
| Test | 14 | 9,741 | final numbers |

Pixel size is about 1 m at most sites and about 2 m at 15 of 50 (K003).

**Routes.** 20 start–goal pairs per tile, seed 0, both ends on valid non-hazard pixels, at least 200 px apart, in different regions. 194,820 test pairs, of which 72.6 % are **hard** (the straight line crosses a hazard); 76,400 validation pairs, 67.4 % hard. All methods use the same pairs.

**Methods.**

| Key | Method | Map | Role |
|---|---|---|---|
| straight | start–goal segment | none | geometric reference; its success is the easy-pair share |
| `px` | full-tile pixel Dijkstra | $q$ | main baseline for success |
| `px` A\* | full-tile pixel A\* (C engine, §6.8) | $q$ | reference for search effort and time; same route cost as `px` |
| `sp_k1` A\* | corridor searched with A\* (C engine) | $q$ | best case of our method against A\* |
| **`sp_k1`** | superpixel one-ring corridor | $q$ | **ours** |
| `grid_k1` | same with square cells, matched count | $q$ | is it the corridor or the superpixels? |
| `un` | same with plain SLIC, matched to ±10 % | $q$ | validation control for adaptivity |
| oracle | full-tile pixel Dijkstra | $r^*$ | analysis only, never available to a rover |

**Statistics.** Pooled over pairs and as an equal-weight site mean. Site bootstrap, 2,000 resamples. Paired differences use the same resample. Wilcoxon over sites. Pairs and tiles inside a site are not independent, so there is no pair-level inference.

**Protocol integrity.** Budget and settings were fixed on validation (D047) before the frozen test protocol (D040), and E033 ran once. §9 lists the deviations.

**Organisation.** Results come in three parts: the hazard map (§7.1), the corridor and its effects (§7.2) and route success (§7.3).

### 7.1 Result 1: the hazard map (AUROC and PR-AUC)

The planner sees only this map. Two scores are reported because they answer different questions. **AUROC** is the chance that a hazard pixel ranks above a safe pixel. **PR-AUC** is the precision averaged over recall; a random map scores the hazard share, so PR-AUC must be read next to it. Each score is given as a **site mean** (equal weight per site, the primary number) and **pooled** over pixels. Pooled scores are inflated by differences between sites (K018): a constant per site, with no image, reaches a pooled AUROC of 0.769 on validation (E012).

#### 7.1.1 Our CNN on the test and validation sites (E052, E051)

| | `[TEST]`, 14 sites, 19.9 M pixels | `[VAL]`, 7 sites, 7.8 M pixels |
|---|---|---|
| AUROC, site mean | **0.712 [0.653, 0.766]** | 0.781 [0.713, 0.848] |
| AUROC, pooled | 0.808 [0.713, 0.851] | 0.853 [0.757, 0.914] |
| PR-AUC, site mean | **0.269 [0.177, 0.373]** (random 0.121) | 0.347 [0.157, 0.550] (random 0.124) |
| PR-AUC, pooled | 0.436 [0.202, 0.534] (random 0.135) | 0.598 [0.318, 0.753] (random 0.154) |
| Without misregistered sites: AUROC site mean / pooled | 0.732 / 0.840 | 0.808 / 0.888 |
| Without misregistered sites: PR-AUC site mean / pooled | 0.274 / 0.466 | 0.331 / 0.665 |

Validation chose the epoch and the recipe, so the test column is the honest one. At p ≥ 0.5 on test (E033): mIoU 0.562, hazard precision 0.432, hazard recall 0.466.

**Per test site** (\* = misregistered).

| Site | Hazard share | AUROC | PR-AUC | PR-AUC / hazard share |
|---|---|---|---|---|
| Canyon Walls_074396 | 40.8 % | 0.691 | 0.625 | 1.5 |
| Canyon Walls_074900\* | 12.9 % | 0.540 | 0.159 | 1.2 |
| Craters_010245 | 12.6 % | 0.777 | 0.304 | 2.4 |
| Craters_089104 | 12.4 % | 0.807 | 0.426 | 3.4 |
| Dunes_020135 | 2.9 % | 0.892 | 0.266 | 9.2 |
| Dunes_023106 | 3.0 % | 0.738 | 0.077 | 2.6 |
| Gullies_005943 | 38.2 % | 0.684 | 0.578 | 1.5 |
| Gullies_025322 | 8.4 % | 0.703 | 0.244 | 2.9 |
| Polar_023009 | 6.3 % | 0.556 | 0.074 | 1.2 |
| Polar_049106 | 1.1 % | 0.544 | 0.015 | 1.3 |
| Valleys_002814 | 9.3 % | 0.862 | 0.445 | 4.8 |
| Valleys_029246\* | 17.5 % | 0.651 | 0.324 | 1.9 |
| Volcanic_060706 | 3.2 % | 0.747 | 0.091 | 2.9 |
| Volcanic_064700 | 1.3 % | 0.782 | 0.140 | 11.0 |

The map beats its own hazard share at every site, but by very different amounts. It ranks well at Dunes_020135 and Valleys_002814 (AUROC above 0.86) and is close to chance at Canyon Walls_074900\* and both Polar sites (AUROC 0.54 to 0.56), where hazards are rare or the map is shifted.

#### 7.1.2 Our CNN against MOMO `[VAL]` (E041, E043, rule D045)

MOMO is a foundation model pretrained on Mars orbital images [R28]. We fine-tuned its ViT-B/16 encoder with a UNetFormer decoder [R29] on our training set and labels.

| | Our CNN (A) | MOMO ViT-B/16 + UNetFormer |
|---|---|---|
| Parameters | 11.7 M | 89.6 M (86.4 M encoder + 3.1 M decoder), 7.6× more |
| Pretraining | ImageNet | Mars orbital images (MOMO) |
| Training time, same PC | about 6.9 h | 15.6 h |
| Best epoch, validation PR-AUC | 23 of 38 | 30 of 45 |
| Seed | 42 | 42 |

| `[VAL]`, 7 sites, same 7,823,360 pixels | Our CNN | MOMO | MOMO − ours [95 % CI] | Sites where MOMO is higher |
|---|---|---|---|---|
| **AUROC, site mean** | **0.781** | 0.736 | −0.046 [−0.117, +0.016] | 2 / 7 (Wilcoxon p 0.22) |
| **AUROC, pooled** | **0.853** [0.757, 0.914] | 0.800 [0.684, 0.892] | −0.053 [−0.138, −0.016] | – |
| **PR-AUC, site mean** | **0.347** | 0.321 | −0.026 [−0.085, +0.023] `[PH]` | 3 / 7 (Wilcoxon p 0.69) |
| **PR-AUC, pooled** | **0.598** [0.318, 0.753] | 0.533 [0.211, 0.725] | −0.065 [−0.194, −0.005] | – |
| Recall at 5 % false-positive rate, pooled | **0.458** | 0.392 | −0.066 | – |
| Recall at 10 % false-positive rate, pooled | **0.580** | 0.495 | −0.085 | – |
| Brier score, pooled (lower is better) | 0.1206 | **0.1183** | −0.002 | – |
| ECE, 15 bins, pooled (lower is better) | 0.162 | **0.125** | −0.037 | – |
| Without Canyon Walls_059382\*: AUROC site mean / pooled | **0.808** / **0.888** | 0.756 / 0.826 | −0.052 / −0.062 | 2 / 6 |
| Without Canyon Walls_059382\*: PR-AUC site mean / pooled | **0.331** / **0.665** | 0.299 / 0.584 | −0.032 / −0.081 | – |

**Per site** (bold = higher; \* = misregistered).

| Validation site | Hazard share | AUROC, ours | AUROC, MOMO | PR-AUC, ours | PR-AUC, MOMO |
|---|---|---|---|---|---|
| Canyon Walls_059382\* | 32.7 % | **0.624** | 0.616 | 0.443 | **0.449** |
| Craters_017719 | 25.5 % | **0.887** | 0.873 | **0.807** | 0.789 |
| Dunes_022534 | 0.6 % | 0.724 | **0.813** | 0.012 | **0.047** |
| Gullies_012459 | 21.3 % | **0.725** | 0.593 | **0.540** | 0.341 |
| Polar_057851 | 0.6 % | **0.791** | 0.578 | **0.072** | 0.059 |
| Valleys_042016 | 4.1 % | 0.808 | **0.810** | 0.201 | **0.259** |
| Volcanic_046700 | 2.2 % | **0.909** | 0.866 | **0.355** | 0.302 |
| **Mean of 7 sites** | | **0.781** | 0.736 | **0.347** | 0.321 |

**Fusing the two does not help either** (site-mean AUROC, ours alone 0.781):

| Fusion (fixed rule, nothing fitted) | Ours + MOMO | Ours + a second CNN (control) |
|---|---|---|
| Mean of probabilities | 0.774 | 0.780 |
| Mean of logits | 0.772 | 0.782 |
| Maximum | 0.776 | 0.769 |

Two of the three MOMO fusions are below the same fusion with a second CNN of our own recipe, and none beats our CNN alone. The pre-registered rule kept the CNN (D045).

**Reading.** *Accomplished a higher-ranking hazard map than the fine-tuned Mars foundation model, as measured by +0.046 site-mean AUROC, +0.053 pooled AUROC and +0.065 pooled PR-AUC on the same 7.8 M validation pixels, by training an 11.7 M-parameter CNN that is 7.6× smaller.* (One seed each; validation only.)

- The **pooled** differences exclude zero. The **site-mean** differences do not, with only 7 sites: write "higher on every pooled and site-mean ranking score, not separable from zero per site".
- The ordering depends on the site. MOMO ranks Dunes_022534 clearly better (AUROC +0.089) and Valleys_042016 slightly (+0.002; PR-AUC +0.058). Ours is better at Gullies_012459 (+0.133) and Polar_057851 (+0.213), which carry much of the mean.
- MOMO is better **calibrated** (ECE 0.125 against 0.162), although neither is calibrated well.

**Limits of this comparison (state all).** Validation only: MOMO was not run on the test sites (D051), and no route was planned on its map. One seed each. Validation picked the epoch of both and was shared with every other choice. The recipes differ: ours has an auxiliary risk head and plain AdamW, MOMO has layer-wise learning-rate decay and its own preprocessing, and MOMO got one attempt with a fixed recipe, while our CNN recipe is a second version chosen on the same validation sites (E019, then E035). That favours ours. The MOMO training logs used a different, batch-level validation score. MOMO's pretraining corpus may include images of our sites, which is not checkable. The published MOMO gain over ImageNet is on other benchmarks and is not comparable to this table.

### 7.2 Result 2: the corridor and its effects

#### 7.2.1 Headline: less pixel search than Dijkstra and A\*, the same route quality `[TEST]`

Search cost per route, medians, one compiled C engine for every row (E055; 194,820 routes for counts, 700 tiles × 3 repeats for times).

| | Full map | Corridor, ours | Change |
|---|---|---|---|
| Pixels available to the search | 262,144 (100 %) | 24.6 % of the tile (p10 17.0, p90 33.9) | about 4× fewer |
| Cells closed, Dijkstra | 172,343 | 57,014 | **2.84× fewer [2.81, 2.87]** |
| Cells closed, A\* | 70,549 | 43,717 | **1.58× fewer [1.50, 1.68]** |
| Time, Dijkstra | 20.3 ms | 6.2 ms | **3.12× faster [3.07, 3.17]** |
| Time, A\* | 9.99 ms | 6.1 ms | **1.58× faster [1.50, 1.69]** |
| Hazard-free success | 0.331 | 0.329 | −0.0016 [−0.0030, −0.0005] (§7.3.1) |
| Cost on the predicted map, corridor / full | 1 | median 1.000, p90 1.022 | higher on 21.9 % of routes |
| Route length, corridor / full, mean `[PH]` | 1 | 1.007 (median ratio 1.000) | – |

**Per route, the corridor is faster than full-map Dijkstra (3.1×) and full-map A\* (1.6×).** Two conditions go with that sentence wherever it appears:

1. **It excludes the preprocessing of the tile** (partition and coarse graph, 110 ms). With it, our method is slower for a few routes: the break-even is 8 routes per tile against Dijkstra and 29 against A\* (§7.2.3).
2. **It uses the C engine for both sides.** The search we shipped (scikit-image Dijkstra) takes 12.0 ms in the corridor, which is slower than compiled A\* on the full map (10.0 ms).

#### 7.2.2 Search effort: pixels and expansions

**Same engine (compiled Dijkstra), `[TEST]`.**

| Quantity | Full map | Corridor | Ratio |
|---|---|---|---|
| Median expansions `[PH]` | 172,343 | 57,014 | per-route median 2.84 (p10 2.10, p90 3.80) |
| Median search time (E033) | 38.6 ms | 11.6 ms | 3.32 |
| Searched area | 100 % | 24.6 % (p10 17.0, p90 33.9) | – |

The time ratio exceeds the expansion ratio, so part of the saving comes from the smaller array and not from fewer settled cells.

**Against goal-directed A\*, `[TEST]`** (E055, rules D050, final CNN, shipped partition, every one of the 194,820 routes; validation E054 in brackets in the last column).

One compiled C engine runs both A\* and Dijkstra (binary heap, 8 neighbours, double precision, admissible octile heuristic $h=c_{lo}\cdot\mathrm{octile}$). A route's corridor area is checked against the stored E033 area on every pair; on the first pair of every tile the cost agrees with an exact MCP run to $10^{-9}$ and the expansion count lies in the exact A\* bracket.

| Quantity (median) | Full map | One-ring corridor | Per-route ratio [95 % CI] |
|---|---|---|---|
| A\* expansions | 70,549 | 43,717 | **1.58 [1.50, 1.68]** (p10 1.16, p90 2.49) [val 1.57] |
| Dijkstra expansions | 172,343 | 57,014 | 2.84 [2.81, 2.87] [val 2.82] |
| A\* time, C engine | 9.99 ms | 6.1 ms | **1.58 [1.50, 1.69]** [val 1.53] |
| Dijkstra time, C engine | 20.3 ms | 6.2 ms | 3.12 [3.07, 3.17] [val 3.12] |
| MCP time (skimage Dijkstra, same run) | 39.4 ms | 12.0 ms | 3.10 [3.03, 3.19] [val 3.09] |

Corridor times include the coarse route, the mask, the crop and the search. Per-site A\* ratios run from 1.36 (Polar_049106) to 2.10 (Canyon Walls_074396), all above 1; without the two misregistered sites the pooled ratio is 1.58 [1.49, 1.71]. The corridor A\* closes more cells than full A\* on 0.1 % of routes.

What these rows say, including what is unfavourable to us:

- **The corridor does help goal-directed search, by about 1.6×.** It is about half of the 3.1–3.3× Dijkstra figure, because A\* already saves more on the full map (2.21× fewer expansions than Dijkstra [1.96, 2.52]) than inside the corridor (1.30× `[D]`, ratio of medians).
- **Compiled full-map A\* (10.0 ms) is faster than the corridor search we shipped (12.0 ms with skimage MCP).** The shipped corridor beats the skimage full search, not a compiled A\*. A fair engine change, A\* or Dijkstra in C, brings the corridor to 6.1–6.2 ms.
- **Inside the corridor the heuristic hardly matters.** Corridor A\* and corridor Dijkstra take 6.1 and 6.2 ms because the heuristic saves 23 % of the expansions there (43,717 against 57,014) and evaluating it probably costs about that much per cell (our interpretation, not profiled).
- Times from the C engine are compared with each other only. E033's skimage times are a different engine and stay in §7.2.3.

**Per site, expansions** (E055, median per site; * = misregistered).

| Site | Full A\* | Corridor A\* | A\* ratio | Dijkstra ratio | Full Dijkstra / full A\* |
|---|---|---|---|---|---|
| Canyon Walls_074396 | 104,918 | 47,507 | 2.10 | 2.96 | 1.51 |
| Canyon Walls_074900\* | 71,364 | 46,593 | 1.51 | 2.83 | 2.24 |
| Craters_010245 | 87,292 | 45,798 | 1.84 | 2.93 | 1.78 |
| Craters_089104 | 91,739 | 49,404 | 1.78 | 2.81 | 1.72 |
| Dunes_020135 | 70,418 | 45,210 | 1.52 | 2.79 | 2.19 |
| Dunes_023106 | 74,416 | 45,320 | 1.65 | 2.80 | 2.12 |
| Gullies_005943 | 90,340 | 46,698 | 1.82 | 2.93 | 1.77 |
| Gullies_025322 | 52,800 | 36,002 | 1.44 | 2.83 | 3.05 |
| Polar_023009 | 82,980 | 45,589 | 1.73 | 2.89 | 1.92 |
| Polar_049106 | 49,913 | 36,928 | 1.36 | 2.87 | 3.24 |
| Valleys_002814 | 68,264 | 44,763 | 1.50 | 2.77 | 2.29 |
| Valleys_029246\* | 75,422 | 47,466 | 1.57 | 2.81 | 2.11 |
| Volcanic_060706 | 63,266 | 43,162 | 1.45 | 2.84 | 2.51 |
| Volcanic_064700 | 52,610 | 35,275 | 1.53 | 2.84 | 3.04 |

The saving is smallest where A\* already has an easy run (Polar_049106 and Gullies_025322, where full A\* closes about 50,000 cells) and largest where it closes many (Canyon Walls_074396, 104,918). One reading is that a weak heuristic leaves more sideways search for the corridor to remove; we did not test this.

**Earlier check, `[VAL]`** (E030, rule D034, verdict D035; CNN E019 and budget ×1, not the final CNN).

| Quantity | Full map | One-ring corridor | Ratio |
|---|---|---|---|
| Dijkstra expansions, median | 170,624 | 46,541 | 3.40 [3.12, 3.74] |
| **A\* expansions, median** | 64,889 | 36,109 | **1.66 [1.48, 1.94]** |
| A\* time, same pure-Python engine | 190.2 ms | 108.1 ms | 1.76 |

The pre-set bar was 2.0× pooled and at 6 of 7 sites. The result was 1.66× and 1 of 7 sites, and the label `no_astar_efficiency_claim` stays. E055 used no bar (D050); its 1.58× is consistent with E030. Most of the Dijkstra-relative number is the general Dijkstra-versus-A\* difference, which alone is 2.41×. **Always print both rows together.** Under D035 the Dijkstra figure must not be presented as an advantage over goal-directed search.

#### 7.2.3 Runtime and break-even `[TEST]` (E033, E055)

Medians over 700 tiles × 3 repeats, alone on the machine.

| Stage | ms | Per |
|---|---|---|
| CNN, GPU / one CPU thread | 13.7 / 722.6 | tile |
| Partition only (lean) | 84.6 | tile |
| Full graph build with node features | 190.8 | tile |
| Coarse graph | 21.1 | tile and setting |
| Coarse route | 0.10 | route |
| Corridor mask and pixel search | 11.6 | route |
| Full-tile pixel search, same engine | 38.6 | route |
| Full-tile pixel A\*, pure Python | 195 | not comparable with the compiled rows; compiled A\* is in §7.2.2 |

**One route.** Ours takes 131 ms (lean) or 237 ms (full build) against 52 ms for CNN + full-map search. **For a single route ours is 2.5× to 4.5× slower** `[D]`. With the CNN on one CPU thread the CNN dominates both (840 vs 761 ms, +10 %, `[D]`).

**Break-even.**

$$
N^*=\left\lceil\frac{T_{\text{partition}}+T_{\text{coarse graph}}}{t_{px}-t_{\text{coarse}}-t_{k1}}\right\rceil
=\left\lceil\frac{84.6+21.1}{38.6-0.1-11.6}\right\rceil=4\ \text{(lean)},\qquad
\left\lceil\frac{190.8+21.1}{26.9}\right\rceil=8\ \text{(full)}
$$

| Routes per tile $N$ | Ours, lean (ms/route) | Full map (ms/route) | Speed-up `[D]` |
|---|---|---|---|
| 1 | 131.2 | 52.3 | 0.40 |
| 4 | 41.6 | 42.0 | 1.01 |
| 20 | 17.7 | 39.3 | 2.22 |
| 100 | 12.9 | 38.7 | 3.00 |
| ∞ | 11.7 | 38.6 | 3.29 |

**Against compiled full-map A\***, measured on the same 700 tiles with the C engine (E055; partition + coarse graph 110.2 ms, saving $9.99-6.12=3.87$ ms per route):

$$
N^*_{A^*}=\left\lceil\frac{110.2}{3.87}\right\rceil=29
$$

| Compared against | Break-even, routes per tile |
|---|---|
| Full-map A\*, C (corridor A\* or corridor Dijkstra) | **29** (27 and 28 without the misregistered sites; 32 and 32 on validation) |
| Full-map Dijkstra, C (corridor Dijkstra) | 8 |
| Full-map MCP, skimage (corridor MCP, as shipped) | 5 (E033 gave 4: $105.7/26.9$ there, $110.2/27.4$ here) |

With $N$ routes per tile, and the CNN's 13.7 ms (E033) added to both sides, the C engine gives `[D]`:

| $N$ | Corridor A\* (ms/route) | Full-map A\* (ms/route) | Speed-up |
|---|---|---|---|
| 1 | 130.0 | 23.7 | 0.18 |
| 29 | 10.4 | 10.5 | 1.01 |
| 100 | 7.4 | 10.1 | 1.38 |
| ∞ | 6.1 | 10.0 | 1.63 (ratio of medians; the per-route median is 1.58) |

The refined tiles (a minority) need more routes. On the 134 of 700 timed tiles whose partition took at least 0.2 s, the mean preprocessing is 508 ms and the mean saving 8.1 ms, so about 63 routes `[PH]`. The earlier E030 model estimated 41. E055 replaces it with a measurement. The break-even uses the lean partition; with the full graph build (190.8 + 21.1 ms, E033) the same saving gives about 55 `[D]`, mixing two runs.

**What this means.** The efficiency result is conditional: the corridor is worth its preprocessing for tiles that answer tens of routes, or for a Dijkstra-only engine. For a handful of routes, full-map A\* is faster.

Figures: `fig11_timing_breakdown`, `fig12_replanning`, `fig09_search_effort`.

#### 7.2.4 What the corridor costs in route quality

The corridor is a subset of the tile, so its best route can only cost the same or more (§6.5). On test it does so on 21.9 % of routes, with a median cost ratio of 1.000 and a 90th percentile of 1.022 (E055). The two routes agree on hazard-free success for 97.9 % of pairs; the corridor alone succeeds on 0.96 % and the full map alone on 1.12 % (§7.3.1). A route therefore almost never turns unsafe because the search was restricted. This is the property that makes the saving usable.

#### 7.2.5 Does adaptive refinement help? `[VAL]` (E045, E046)

| Budget | Nodes per tile, mean (median) | Adaptive success | Uniform success | Uniform − adaptive [95 % CI] | Pipeline, ms |
|---|---|---|---|---|---|
| ×0.5 | 116 (100) | 0.3966 | 0.3968 | +0.0002 [−0.0000, +0.0004] | 244 |
| ×1 | 180 (144) | 0.3970 | 0.3965 | −0.0005 [−0.0014, +0.0002] | 283 |
| ×2 | 366 (324) | 0.3959 | 0.3959 | −0.0000 [−0.0006, +0.0006] | 436 |
| ×3 | 537 (441) | 0.3945 | 0.3933 | −0.0012 [−0.0024, −0.0001] | 522 |
| ×4 | 711 (576) | 0.3940 | 0.3939 | −0.0001 [−0.0005, +0.0003] | 646 |

(ms is the adaptive pipeline for one route. Uniform timings include the adaptive pass that sizes them and are not comparable, D046.)

- Across a 6× node range success moves by 0.003 and falls slightly with more regions, because smaller regions make narrower corridors. A bigger graph is not a better one here.
- The comparison is weak by construction at small budgets. On 68.5 % of validation tiles at ×0.5 (66.9 % at ×1) nothing is refined, and at ×0.5 both arms are then the same partition, with a difference of exactly 0 `[PH]`.
- On refined tiles only: uniform − adaptive +0.0007 [−0.0001, +0.0018] at ×0.5 and +0.0001 [−0.0007, +0.0019] at ×1 `[PH]`. On refined **test** tiles superpixel − square grid is −0.0005 [−0.0017, +0.0002] (2,620 tiles, `[PH]`). No sign of a benefit where adaptivity acts.

**Conclusion.** The gain is from the corridor, not from the partition. A square grid is simpler and equivalent.

### 7.3 Result 3: route success

A route is scored on the DEM truth, never on the predicted map. The primary score is **hazard-free success** (§5.4): no hazard pixel on the route.

#### 7.3.1 Safety retained `[TEST]` (E033)

| Method, `base` | Success pooled [95 % CI] | Site mean | Median regret | Median length ratio to oracle | Median route, m |
|---|---|---|---|---|---|
| Straight line | 0.274 [0.134, 0.398] | 0.244 | – | – | – |
| **Corridor, ours** | **0.329 [0.174, 0.460]** | 0.296 | 0.975 | 0.892 | 366 |
| Uniform-grid corridor | 0.329 [0.175, 0.460] | 0.296 | 0.977 | 0.893 | 366 |
| Full-map pixel search | 0.331 [0.175, 0.461] | 0.298 | 0.964 | 0.888 | 364 |
| Oracle (true map) | 0.716 [0.548, 0.866] | 0.748 | 0 | 1 | 420 |

Regret is (cost on the true map / oracle cost) − 1. Found rate is 1.000 throughout.

| Paired difference `[PH]` | Pooled [95 % CI] | Sites > 0 | Wilcoxon p |
|---|---|---|---|
| Corridor − full map | −0.0016 [−0.0030, −0.0005] | 5 / 14 | 0.087 |
| Grid − superpixel corridor | +0.00003 [−0.0002, +0.0002] | 10 / 14 | 0.463 |
| Corridor − straight line | +0.0555 [+0.0280, +0.0833] | 13 / 14 | 0.0002 |
| Full map − straight line | +0.0572 [+0.0288, +0.0861] | 13 / 14 | 0.0002 |

The corridor's loss is small and real: the interval excludes zero. Write "within 0.2 percentage points", not "identical".

**Pair-level agreement.** Corridor and full-map search agree on 97.9 % of routes. The corridor alone succeeds on 0.96 % and full map alone on 1.12 %.

**Easy and hard routes** `[PH]`.

| | Share | Straight | Full map | Corridor | Oracle |
|---|---|---|---|---|---|
| Easy (straight line hazard-free) | 27.4 % | 1.000 | 0.843 | 0.841 | 0.999 |
| Hard | 72.6 % | 0.000 | 0.138 | 0.136 | 0.610 |

Report this. On 15.9 % of easy pairs the planner **leaves** a hazard-free straight line because the map shows risk that is not there. Planning wins 19,310 pairs over the straight line and loses 8,497. Overall it closes 12.5 % of the straight-to-oracle gap `[D]`.

**Without the two misregistered sites** (D042): corridor 0.356 [0.191, 0.499], full map 0.358, oracle 0.737, straight 0.293; corridor − full map −0.0019 [−0.0034, −0.0006] `[PH]`.

**Per site** (E033, `base`; * = misregistered).

| Site | Straight | Corridor | Full map | Oracle |
|---|---|---|---|---|
| Canyon Walls_074396 | 0.000 | 0.000 | 0.000 | 0.107 |
| Canyon Walls_074900* | 0.185 | 0.196 | 0.195 | 0.568 |
| Craters_010245 | 0.699 | 0.705 | 0.706 | 0.805 |
| Craters_089104 | 0.041 | 0.094 | 0.094 | 0.778 |
| Dunes_020135 | 0.544 | 0.648 | 0.651 | 0.941 |
| Dunes_023106 | 0.135 | 0.250 | 0.255 | 0.967 |
| Gullies_005943 | 0.022 | 0.026 | 0.026 | 0.264 |
| Gullies_025322 | 0.525 | 0.548 | 0.547 | 0.768 |
| Polar_023009 | 0.049 | 0.073 | 0.071 | 0.911 |
| Polar_049106 | 0.247 | 0.315 | 0.323 | 1.000 |
| Valleys_002814 | 0.472 | 0.574 | 0.577 | 0.804 |
| Valleys_029246* | 0.130 | 0.137 | 0.138 | 0.606 |
| Volcanic_060706 | 0.098 | 0.192 | 0.193 | 0.991 |
| Volcanic_064700 | 0.271 | 0.392 | 0.396 | 0.970 |

#### 7.3.2 Where the loss comes from `[TEST]`

| Component | Value [95 % CI `[PH]`] | Share `[D]` |
|---|---|---|
| Oracle − full map (map side) | +0.3857 [+0.2785, +0.5184], 14/14 sites | 99.6 % |
| Full map − corridor (abstraction) | +0.0016 [+0.0005, +0.0030] | 0.4 % |
| Oracle − corridor (total) | +0.3873 [+0.2793, +0.5209] | 100 % |

Of the 130,368 full-map routes that fail, **85.5 %** cross hazard pixels whose mean predicted probability is below 0.5 (median 0.301, `[PH]`). The planner is not ignoring warnings; the map does not raise them. The median failed route spends 19 m in hazards (p90 178–179 m).

Figures: `fig03_gap_decomposition`, `fig10_failures_and_length`.

#### 7.3.3 Cost settings `[TEST]` (E033)

| Setting | Success | Δ vs `base` [95 % CI] | Wilcoxon p, 14 sites | Sites higher | Median route, m | Median regret |
|---|---|---|---|---|---|---|
| `dist` | 0.324 | −0.0056 [−0.0091, −0.0023] | 0.011 | 3 | 360 | 0.972 |
| `base` | 0.329 | – | – | – | 366 | 0.975 |
| `safe` | 0.342 | +0.0128 [+0.0036, +0.0228] | 0.049 | 9 | 412 | 1.127 |
| `unc` | 0.329 | −0.0004 [−0.0017, +0.0007] | 0.347 | 5 | 366 | 0.974 |

`safe` is the only setting that raises success, and it pays 12.5 % in length. With Holm correction over the three comparisons its p becomes 0.099 and that of `dist` 0.032 `[D]`. The order matches validation (`safe` +0.0133 [+0.0059, +0.0219], 7/7 sites, E044). MC-dropout uncertainty adds 138 ms per tile and nothing to success.

#### 7.3.4 Tolerance: how strict is "hazard-free"? `[TEST]` (E052)

| Hazard allowed on the route | Straight | Full map | **Corridor** | Oracle | Corridor − straight | Oracle − corridor |
|---|---|---|---|---|---|---|
| 0 m (strict) | 0.274 | 0.331 | **0.329** | 0.716 | +0.056 [0.028, 0.083] | +0.387 [0.283, 0.523] |
| ≤ 5 m | 0.450 | 0.519 | **0.518** | 0.780 | +0.068 [0.036, 0.107] | +0.262 [0.198, 0.335] |
| ≤ 10 m | 0.547 | 0.602 | **0.601** | 0.817 | +0.054 [0.027, 0.092] | +0.216 [0.139, 0.305] |

The oracle gap shrinks by 44 % from 0 to 10 m `[D]`. Much of the strict gap is short contact with hazard pixels, some of which are label speckle (K023).

#### 7.3.5 Caution zones `[TEST]` (E052)

Route pixels with $q\ge t$, widened by 5 pixels, can be shown to an operator.

| $t$ | Route flagged | Crossings caught | Random zones of the same size | Difference (site mean) | Every crossing flagged | Random |
|---|---|---|---|---|---|---|
| 0.20 | 67.7 % | 0.799 | 0.767 | +0.032 [0.017, 0.049], 14/14 sites | 0.808 | 0.773 |
| 0.25 | 52.5 % | 0.686 | 0.638 | +0.048 [0.025, 0.073], 14/14 sites | 0.689 | 0.646 |

Zones beat chance at every site, but by 3–5 points while flagging half to two thirds of the route. Present them as a weak advisory signal.

---

## 8. Discussion

**The corridor works because the abstraction is only used to choose where to search.** The final route is a pixel route with the same cost as the full search. The coarse route only has to land in the right part of the tile, and one ring is wide enough to forgive its errors.

**Why a better partition does not help.** Partition detail matters only if it moves the corridor away from the good route. With about 100 regions, a one-ring corridor covers a quarter of the tile, and most partitions contain the route. This is consistent with success falling slightly at ×4, where the corridor is narrower.

**Why the Dijkstra number is larger than the A\* number.** A heuristic already stops A\* from searching behind the start. The corridor removes sideways search, and what is left to remove after A\* is smaller. Larger maps should favour the corridor more (HOPHY reports 71×–249× on kilometre-scale maps), but we did not test larger tiles. Our tile-scale answer is 1.58×, well below that.

**The search implementation matters more than the corridor.** Replacing the skimage Dijkstra with compiled A\* on the full map saves 3.7× (E055; engine and heuristic together), and the corridor then adds 1.6×. The paper should therefore lead with route safety at a reduced search area and present the time numbers as measured, not as the headline.

**Planning on a wrong map.** Because 85.5 % of failures cross hazards predicted below 0.5, no planner that uses only this map can avoid most of them. The planning side of the problem is close to solved relative to the map side on this benchmark.

**What a user should do.** Use a uniform grid, the one-ring corridor and `safe`, and spend remaining effort on the map. For fewer than about 29 routes per tile, use compiled full-map A\*; with a Dijkstra-only engine the corridor pays off from 4 to 8.

---

## 9. Limitations and disclosures (all must appear)

1. **The test split was not pristine.** It was viewed in E005 (2026-10-11), used for E033 (2026-11-08), for an exploratory native-resolution run E053 (2026-11-22), for E052 (2026-11-25) and for the A\* comparison E055 (2026-11-25). That is five uses. Final settings were fixed on validation, and E055 changed nothing: it adds search counts and times to fixed routes.
2. **Validation was reused** for the CNN recipe, CNN choice, budget, settings and zone thresholds. The `safe` gain was found there first.
3. **One CNN seed**, resumed once without the RNG state. MOMO also has one seed, and its comparison with the CNN is on validation only (§7.1.2).
4. **Two misregistered test sites** (about 10 and 16 px) and one validation site (about 15 px). Rows with and without them are reported (D042).
5. **Labels are proxies.** 1–2 m DTMs, no rocks, speckle near 20° (K023), facets (K017), roughness not detrended (K021), mixed 1 m and 2 m grids (K003).
6. **The compiled A\* is our own C implementation** (binary heap, lazy deletion, octile heuristic), not a tuned library. The heuristic uses the minimum cost over the searched cells, and the cost has a wide dynamic range, so the heuristic is weak; a better one or a bucket queue would lower both sides of the ratio. It is checked against an exact MCP bracket and cost on the first route of every tile, and it is one machine. E030 (validation, earlier CNN, pure Python) is superseded on the final system by E054 and E055.
7. **Desktop timing.** No rover-class processor, no energy, no memory profile.
8. **Tile-scale routes.** Median 366 m, one 512 px tile. No multi-tile or kilometre-scale test.
9. **Soft costs.** Hazards are never forbidden, so "found" is always 1. A hard-constraint planner would trade success against feasibility.
10. **No vehicle model.** No slip, steering, heading, dynamics, localisation error or closed loop.
11. **Overlapping tiles** (50 %) within a site. Site-level resampling addresses inference, but the effective sample is 14 sites.
12. **E033 run deviation.** One of the five `unc` shards ran out of memory and was re-run alone with the same command. No partial output was kept.
13. **Code state.** Runs used commit `6ccd0d7` plus an uncommitted working tree. Commit and tag before submission.
14. **Mars only.**

---

## 10. Conclusion (draft)

> We evaluated a coarse-to-fine route planner on hazard maps predicted from single orbital images, scoring 194,820 routes at 14 held-out Mars sites against stereo-derived hazards. The map ranks hazards with a site-mean AUROC of 0.712 on test, and a fine-tuned Mars foundation model did not rank them better on the development sites (0.736 against 0.781, one seed each). Restricting pixel search to a one-ring superpixel corridor kept hazard-free success within 0.2 percentage points of full-map search at a quarter of the search area. It cut same-engine Dijkstra time 3.3×, and 1.58× in both time and expansions against compiled goal-directed A\*. Preprocessing pays off from four routes per map against Dijkstra and from about 29 against A\*. Adaptive superpixels were indistinguishable from a uniform partition of the same size. A true-map oracle remains 39 percentage points ahead, and the planning abstraction accounts for less than half a percent of that gap. For this class of map, further planner engineering has little left to recover.

---

## 11. Figures and tables

| Paper item | File |
|---|---|
| Fig. 1 pipeline | `results/figures/paper_test/figures/fig01_pipeline_diagram` |
| Fig. 2 corridor example (image, truth, map, corridor, routes; one success and one failure) | `results/figures/paper_panels_val/panel_*` (validation tiles) |
| Fig. 3 headline success | `fig02_main_success` |
| Fig. 4 gap decomposition | `fig03_gap_decomposition` |
| Fig. 5 per site | `fig05_per_site` |
| Fig. 6 search effort | `fig09_search_effort` (made 2026-11-08, before E055: redraw with the compiled A\* rows) |
| Fig. 7 replanning break-even | `fig12_replanning` (full build, made 2026-11-08; add the lean curve and the compiled A\* curve from E055) |
| Fig. 8 size against success, adaptive and uniform | `val_fig1_size_curve`, `val_fig4_matched_delta` |
| Fig. 9 settings | `fig04_settings_tradeoff` |
| Tables | `results/figures/paper_test/tables/tab01…tab09` (CSV and LaTeX) |

To make: a SLIC-and-graph figure that shows one unrefined and one refined tile, and a tolerance curve from E052.

**Interval note.** E033 and E052 quote slightly different intervals for the same success value (corridor [0.174, 0.460] and [0.185, 0.458]). Use the E033 intervals for the headline and E052 for tolerance, and say that they come from separate bootstrap runs.

---

## 12. References

Metadata checked 2026-11-25 against Crossref or arXiv unless marked. "Read" means the project opened the text; the rest need reading before citing beyond existence.

| # | Reference | Status |
|---|---|---|
| R1 | Rankin, Del Sesto, Hwang, Justice, Maimone, Verma, Graser. *Perseverance Rapid Traverse Campaign*, IEEE Aerospace 2023 (JPL PDF) | pp. 1–2 read; DOI to add |
| R2 | NASA, Perseverance rover components page (RAD750 up to 200 MHz; about 110 W at launch) | page read |
| R3 | University of Arizona News, *Digital terrain models zero in on Martian surface* ("less than 1 or 2 percent") | page read; a press quote |
| R4 | Meshram et al. *HOPHY*, arXiv 2609.20694 (2026) | text read |
| R5 | Ji et al. *NNPP*, Robotics and Autonomous Systems 193:105084 (2025), doi:10.1016/j.robot.2025.105084 | arXiv v2 tables read |
| R6 | Koh, Jung, Lee, Park. *SuReNav*, ICRA 2026, 10577–10584, doi:10.1109/icra57385.2026.11697269 | arXiv read |
| R7 | Botea, Müller, Schaeffer. *Near Optimal Hierarchical Path-Finding*, J. Game Development 1 (2004) | **not in Crossref; verify pages** |
| R8 | Hu, Zhang. *Fast Path Planning for Long-Range Planetary Roving…*, Aerospace 9(2):101 (2022), doi:10.3390/aerospace9020101 | metadata only |
| R9 | Chancán, Banerjee, Nikolakopoulos. arXiv 2512.21438 (2025) | read |
| R10 | Zhang, Xia, Shen. arXiv 1811.10437 (2018) | read |
| R11 | Moore et al. *URA\**, arXiv 2309.08814 (2023) | abstract |
| R12 | Muñoz, Bellutta, R-Moreno. Scientific Reports 13:22256 (2023), doi:10.1038/s41598-023-49144-8 | read |
| R13 | Lamarre, Kelly. Autonomous Robots 50(2) (2026), doi:10.1007/s10514-025-10240-5 | abstract |
| R14 | Endo, Taniai, Ishigami. Scientific Reports 16:9499 (2026), doi:10.1038/s41598-026-40109-1 | project notes |
| R15 | Ono, Fuchs, Steffy, Maimone, Yen. IEEE Aerospace 2015, doi:10.1109/AERO.2015.7119022 | metadata only |
| R16 | Ono, Rothrock et al. *Data-driven surface traversability analysis…*, IEEE Aerospace 2016, doi:10.1109/aero.2016.7500597 | JPL PDF read; this resolves the open venue in D007 |
| R17 | De Andrade, Shiguemori, Dos Santos. LAGIRS 2025, doi:10.1109/lagirs68367.2025.11414764 | title only |
| R18 | Driver, Tomita, Ho, Tsiotras. arXiv 2301.13254 (2023) | read |
| R19 | Barrett et al. *NOAH-H*, Icarus 371:114701 (2022), doi:10.1016/j.icarus.2021.114701 | abstract; i-SAIRAS paper read |
| R20 | Rothrock et al. *SPOC*, AIAA SPACE 2016, doi:10.2514/6.2016-5539 | metadata only |
| R21 | Philion, Kar, Fidler. CVPR 2020, 14052–14061, doi:10.1109/cvpr42600.2020.01407 | metadata only |
| R22 | Chen et al. *DeepLabV3+*, ECCV 2018, doi:10.1007/978-3-030-01234-2_49 | metadata |
| R23 | Howard et al. *MobileNetV3*, ICCV 2019, doi:10.1109/ICCV.2019.00140 | metadata |
| R24 | Lin et al. *Focal loss*, ICCV 2017, doi:10.1109/ICCV.2017.324 | metadata |
| R25 | Achanta et al. *SLIC*, TPAMI 34(11):2274–2282 (2012), doi:10.1109/TPAMI.2012.120 | metadata |
| R26 | Hart, Nilsson, Raphael. 1968, doi:10.1109/TSSC.1968.300136 (A\*); Dijkstra. 1959, doi:10.1007/BF01386390 | metadata |
| R27 | McEwen et al. *HiRISE*, JGR 112 (2007), doi:10.1029/2005JE002605; Kirk et al. JGR 113 (2008), doi:10.1029/2007JE003000 | metadata |
| R28 | Purohit et al. *MOMO*, arXiv 2604.02719, CVPR 2026 | read (see Paper 2, P14) |
| R29 | Wang et al. *UNetFormer*, ISPRS J. 190:196–214 (2022), doi:10.1016/j.isprsjprs.2022.06.008 | metadata (Paper 2, P45) |

---

## 13. Before submission

- [x] **Run a compiled A\* on the test routes** (full and corridor). Done 2026-11-25: E054 (val), E055 (test), rules D050.
- [ ] Log the `[PH]` statistics in the registry with the script hash.
- [ ] Commit and tag the working tree.
- [ ] Read R7, R8, R15, R17, R20 and R21 in full; add the DOI of R1.
- [ ] Decide between pooled and site-mean success for the abstract (pooled used here).
- [ ] Redraw `fig09_search_effort` and `fig12_replanning` with the E055 A\* numbers (and the lean curve). Both predate E055.

---

## Appendix A. What was wrong or missing in the first draft

| Draft statement | Problem | Now |
|---|---|---|
| "Pixel-level A\* refines the route" (§2.3, 2.7, 5) | The code uses `MCP_Geometric`, which is Dijkstra. The coarse search is also Dijkstra | §6.4, §6.6 |
| Title "Risk-Aware … Adaptive Superpixel Corridors" | No refinement on 73.1 % of test tiles; matched uniform is equivalent | "Superpixel Corridors" |
| A\* mentioned, never measured | The draft compared with no goal-directed search on the final system | §6.8, §7.2.2, §7.2.3 (E054, E055) |
| Corridor = route nodes + neighbours | Seeds are all regions **under the rasterised polyline** | §6.5 |
| Efficiency as the headline | D035 forbids presenting the Dijkstra ratio as an advantage over A\* | Both ratios always shown; safety retention leads |
| Matched uniform grid as one baseline | There are two controls: square grid (test) and matched SLIC (validation) | §7.0 |
| "What happens if the corridor contains no feasible route" | Cannot happen with finite costs | Proposition in §6.5 |
| Straight-line reference not quantified | It is a strong reference (0.274) and beats planning on easy pairs | §7.3.1 |
| RQ list had no settings, tolerance or zones | These are part of the decided final results (D049) | RQ7, §7.3.3, §7.3.4, §7.3.5 |
| Results in one list | Now three parts: hazard map (with MOMO), corridor, route success | §7.1, §7.2, §7.3 |
| Open facts list (§8) | Now verified in code | §5–6 |
| Compute motivation (weak onboard processors) | Rankin et al. 2023 report that compute no longer limits autonomous drive speed | §2.2 reframed to strategic planning |
| Related work without 2026 papers | HOPHY is close prior art with far larger speed-ups | §4 |
