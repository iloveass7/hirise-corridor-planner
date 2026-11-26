# Pixel A* Baseline for the Corridor Efficiency Claim — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Settle whether the corridor's search-effort advantage on the CNN map survives against a goal-directed pixel A\* (the spec's P0a/P0c baseline). E026 measured it only against Dijkstra.

**Architecture:**
- A new module `src/planning/astar_effort.py` provides two things.
  - **Exact A\* expansion counts from Dijkstra.** With a consistent heuristic, A\* expands every cell with f = g + h < C\* and some cells with f = C\*. g comes from the Dijkstra cost-to-come, which is exact for every cell with g < C\*. This gives a lower and an upper bound on the expansions.
  - **An instrumented pure-Python A\*** used for the tests and for same-engine wall-time ratios.
- A new script `scripts/astar_p0c.py` counts expansions on all val pairs (full tile, 0-ring and 1-ring corridor), times the three searches in one engine on the E026 timing pairs, and applies a pre-set rule.

**Tech Stack:** Python 3.12 (`conda run -n research`), NumPy, scikit-image MCP, existing E026 modules. No new dependency.

**Spec:** `docs/research/GNN rover planning improvements.md` P0a/P0c ("full-tile pixel A\*", expansions and latency). This plan's §"Design and decision rules" fixes the details. Context: D027 (Q4 unconfirmed against A\*) and the E026 final review (estimate of ~1.6× on 40 pairs).

## Owner decisions before Task 1
1. **Optional, not in this plan:** install numba (a new dependency) to time a compiled A\* in absolute wall time. Without it, absolute A\* times are a model estimate; expansions and same-engine ratios are exact.

## Global Constraints
- Run Python with `conda run -n research python …`; use script files, since multi-line `-c` fails under conda run. Tests: `python -m unittest tests.<module> -v`.
- No commits and no destructive git. New files only. E026 code (`scripts/corridor_p0.py`, `src/planning/corridor.py`) is imported, not edited.
- Val only (76,400 pairs, E026's set). Planning cost = E026 `cost_pred` (CNN probability through `pixel_cost_grid`). Corridors are rebuilt exactly as E026 builds them (`build_coarse`, `corridor_mask` around the superpixel path on `cost_pred`).
- Heuristic for every A\* search: h(n) = c_lo · octile(n, goal), where c_lo = min cost over the cells the search may enter (whole tile, or the corridor mask). It is consistent under the MCP step cost l·(c_p + c_q)/2 ≥ l·c_lo.
- D034 (rule) is logged before any full run; E030 and D035 (verdict) afterwards. Run detached (K031). Nothing else runs during the timing mode (K030).

## Design and decision rules

**Effort measures per pair:**
- `dij_full`, `dij_k0`, `dij_k1`: Dijkstra expansions, i.e. settled cells with g ≤ C\* (the E026 definition).
- `astar_full`, `astar_k0`, `astar_k1`: A\* expansions as the pair (`lo` = #{f < C\*}, `hi` = #{f ≤ C\*}). The rule uses `hi`, which is conservative for the corridor's advantage because ties are counted against the full tile.

**Same-engine wall time** on the 350 E026 timing pairs (same `default_rng(0)` choice, one pair per tile), pure-Python heap engine, 3 repeats, median:
- `py_dij_full`: the engine with h ≡ 0.
- `py_astar_full`
- `py_astar_k1`, plus the corridor-mask build time, which is added.

**D034 rule** (val, 76,400 pairs; per-pair ratio R = `astar_full.hi` / `astar_k1.hi`):

| ID | Question | Rule | Label |
|---|---|---|---|
| A1 (primary) | Does the 1-ring corridor still save search effort against pixel A\*? | median R ≥ 2.0 AND per-location median R ≥ 2.0 at ≥ 6/7 locations | `astar_efficiency_claim` / `no_astar_efficiency_claim` |
| A2 (reported) | Same-engine wall-time ratios | py_dij_full : py_astar_full : (py_astar_k1 + mask), medians | — |
| A3 (reported) | Estimated compiled break-even | N\*_A = t_build_noCNN / (τ·astar_full − t_coarse − τ·astar_k1 − t_mask), with τ = E026 MCP seconds per Dijkstra expansion (38.26 ms / 171k). This is a model, not a measurement | — |
| A4 (reported) | How much does A\* itself save over Dijkstra on the full tile? | median `dij_full / astar_full.hi` | — |

**Outcome (D035):**
- `astar_efficiency_claim` → the corridor efficiency result stands against both Dijkstra and A\*. It goes in the analysis paper as a supporting result, with expansions as the headline unit.
- `no_astar_efficiency_claim` → drop the efficiency claim. The corridor stays as the refinement stage that recovers abstraction loss (D027 Q2), not as a speed-up.

## Review Focus
1. **Counts match a real A\*.** The closed-form expansion count must lie between the expansions of an actual A\* run (instrumented engine) on the same grid: `lo ≤ actual ≤ hi`.
2. **Cells outside the corridor are never counted.** A\* in a corridor uses c_lo over the mask, and the count excludes `inf` cells.
3. **The heuristic stays consistent on near-zero cost grids.** c_lo > 0 always, because `pixel_cost_grid` > 0. A uniform-cost grid must give A\* expansions far below Dijkstra's.
4. **The goal is outside the corridor.** Impossible by construction (E026), but the function must return `None`/`inf` rather than crash.
5. **The timing subsample is E026's.** It must be the same 350 pairs, so the ratios are comparable with E026's Q4.

---

### Task 1: Log D034
**Files:** Modify `docs/decision_log.md`.
- [ ] **Step 1:** Done: owner set 2.0× on 2026-10-29.
- [ ] **Step 2:** Append `D034 — <date> — Pixel A* baseline design and rule (BEFORE any run)` with the measures, the heuristic, A1–A4 and the outcomes.
- [ ] **Step 3:** Run `grep -c "^D034" docs/decision_log.md`. Expected: `1`.

### Task 2: Exact A\* effort and an instrumented A\*
**Files:**
- Create: `src/planning/astar_effort.py`
- Test: `tests/test_astar_effort.py`

**Interfaces:**
- Consumes: `skimage.graph.MCP_Geometric`.
- Produces:
  - `octile_h(shape, goal, c_lo) -> np.ndarray`: the heuristic over the whole grid.
  - `effort(cost: np.ndarray, start, goal, mask: np.ndarray | None = None) -> dict` with keys `C` (optimal cost), `dij` (#{g ≤ C}), `astar_lo` (#{g + h < C}), `astar_hi` (#{g + h ≤ C}), `c_lo`, `seconds` (MCP time). Cells outside the mask are `inf`; c_lo is taken over the enterable cells; unreachable → `{"C": inf, …counts 0}`. Ties use a relative tolerance of 1e-12·C.
  - `astar_count(cost, start, goal, mask=None, use_h: bool = True) -> tuple[float, int, float]`: the pure-Python heap A\* (same step cost and neighbours as `src/planning/grid_astar.grid_astar`). Returns `(C, expansions, seconds)`. `use_h=False` gives Dijkstra in the same engine.

- [ ] **Step 1: Write the failing tests:**
  - `test_counts_bracket_real_astar`: on 20 random 40×40 positive grids with random endpoints, `effort(...)["astar_lo"] ≤ astar_count(...)[1] ≤ effort(...)["astar_hi"]`, and both C agree within 1e-9 relative (Review Focus 1).
  - `test_dijkstra_count_matches_engine`: `effort(...)["dij"]` is within ±2 of `astar_count(..., use_h=False)[1]` on the same grids (ties).
  - `test_uniform_grid_astar_much_smaller`: on a 64×64 uniform grid, (0,0)→(63,63): `astar_hi` < 0.2 · `dij` (Review Focus 3).
  - `test_mask_excluded_and_unreachable`: with a mask, counts ≤ `mask.sum()`; with the goal outside the mask, C = inf and the counts are 0 (Review Focus 2, 4).
- [ ] **Step 2:** Run `conda run -n research python -m unittest tests.test_astar_effort -v`. Expected: import error.
- [ ] **Step 3:** Implement `src/planning/astar_effort.py`.
- [ ] **Step 4:** Run the same command. Expected: 4/4 OK.

### Task 3: Expansion counts on all val pairs
**Files:** Create `scripts/astar_p0c.py` (mode `count`), `scripts/run_astar_p0c.sh`, `scripts/start_astar_p0c_window.ps1` (the E026 launcher pattern).

**Interfaces:**
- Consumes: `scripts.corridor_p0.load_tile`, `build_coarse`, `SETS`, `read_set`; `src.planning.corridor` (`coarse_path`, `polyline`, `regions_on_points`, `corridor_mask`); Task 2's `effort`.
- Produces: `results/tables/astar_p0c_val_shard{i}of{n}_per_pair.csv` with columns `pair_id, stem, alias`, then for `X` ∈ {`full`, `k0`, `k1`}: `X|C, X|dij, X|astar_lo, X|astar_hi`.

- [ ] **Step 1:** Implement mode `count`: `--num_shards --shard_index --max_tiles --out_prefix`; smoke runs need `smoke` in the prefix; refuse to overwrite.
- [ ] **Step 2: Smoke run** on 7 tiles. Expected:
  - `full|C` equals `mcp_search(cost_pred, s, g).cost` (planning-map cost; E026 stores only true-map costs) recomputed independently for 20 pairs, within 1e-9 relative.
  - `full|dij` equals E026 `px|expansions` for the same pairs.
  - `k1|dij` equals E026 `sp_k1|expansions`.
  - `astar_hi ≤ dij` on every row.
- [ ] **Step 3: Full run:** 5 shards, detached; record the wall time.

### Task 4: Same-engine timing
**Files:** Modify `scripts/astar_p0c.py` (add mode `timing`).

- [ ] **Step 1:** Implement mode `timing` on E026's 350 timing pairs (reuse `run_timing`'s selection: `default_rng(0)`, 50 per location, first pair of each chosen tile). For each pair, run `astar_count` with h off (full tile), h on (full tile) and h on (1-ring, timing mask build + search). 3 repeats, median. Write `results/tables/astar_p0c_timing.csv/.json` with the environment.
- [ ] **Step 2: Smoke run** with 3 pairs and 1 repeat. Expected: `py_astar_full` < `py_dij_full`; the expansions reported by the engine agree with Task 3's bounds for the same pairs.
- [ ] **Step 3: Full run** with nothing else running.

### Task 5: Aggregate, verdict, report
**Files:** Modify `scripts/astar_p0c.py` (add mode `aggregate`). Modify `docs/experiment_registry.md` (E030) and `docs/decision_log.md` (D035). Create `docs/reports/report_astar_p0c.md`.

- [ ] **Step 1:** Implement `aggregate`:
  - per-pair R = `full|astar_hi / k1|astar_hi`; also R_lo from `astar_lo`, and the Dijkstra ratio R_dij for continuity with E026;
  - pooled median and per-location medians; location-bootstrap CI of the pooled median (2,000, seed 0);
  - A1 label from D034; A2–A4 values;
  - writes `astar_p0c_summary.csv`, `_per_location.csv`, `_verdict.json`.
- [ ] **Step 2:** Run on the smoke output (all fields present), then on the full output; check the label by hand.
- [ ] **Step 3:** Write E030, D035 (mechanical), and a report of at most 1 page:
  - an effort table: Dijkstra vs A\* × full / 0-ring / 1-ring, median expansions;
  - the same-engine time ratios;
  - the A3 estimate, marked as a model;
  - the verdict and what it does to the efficiency claim.

  Stop for the owner.
