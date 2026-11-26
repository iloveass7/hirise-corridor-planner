"""
bestk_ceiling.py — Best-of-K corridor ceiling (design D031, rule D032; Step 0 of
docs/idea_candidate_corridor_ranking.md).

Reads the E027 per-pair tables (no new planning). Per val pair, the ceiling picks, WITH THE TRUTH,
the best of the 21 cost variants of src/planning/risk_costs.FAMILIES planned as 1-ring corridors
("k1"), and compares it with the current pipeline corridor base|1|k1. A path that was not found
counts as a failure in every arm. Location bootstrap as E027 (2,000 resamples, seed 0).

Run from project root:
    python scripts/bestk_ceiling.py --out_prefix results/tables/bestk_ceiling
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.planning.risk_costs import FAMILIES

IN_PREFIX = "results/tables/riskaverse_p1"
BASE = "base|1|k1"
CANYON_MISREG = "Canyon Walls_059382"   # K016
POLAR = "Polar_057851"

# D032 thresholds (supersede D031's 0.05 / 0.02; owner decision 2026-10-29, logged before computation)
DELTA_MIN, CI_LO_MIN = 0.03, 0.0


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _f(v):
    return float(v) if v not in ("", "nan", None) else float("nan")


def candidate_keys(planners=("k1",)) -> list[str]:
    return [f"{f}|{k:g}|{p}" for p in planners for f, ks in FAMILIES.items() for k in ks]


def success_or_fail(row: dict, key: str) -> float:
    """1.0 if the path was found and is hazard-free on the true map, else 0.0 (D031)."""
    s = _f(row.get(f"{key}|success"))
    return 1.0 if (_f(row.get(f"{key}|found")) == 1.0 and s == 1.0) else 0.0


def best_of(rows: list[dict], keys: list[str]) -> np.ndarray:
    return np.array([max(success_or_fail(r, k) for k in keys) for r in rows], dtype=np.float64)


def decide(delta: float, ci_lo: float) -> str:
    """D032: continue to Step 1 iff delta >= DELTA_MIN and the bootstrap CI lower bound > CI_LO_MIN (strict)."""
    return "continue_step1" if (delta >= DELTA_MIN and ci_lo > CI_LO_MIN) else "stop_design_b"


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_prefix", default=IN_PREFIX)
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p

    prefix = str(_abs(args.out_prefix))
    if Path(f"{prefix}_verdict.json").exists() and "smoke" not in prefix:
        sys.exit(f"Refusing to overwrite {prefix}_verdict.json")
    inp = _abs(args.in_prefix)
    files = sorted(inp.parent.glob(f"{inp.name}_val_shard*_per_pair.csv"))
    rows = []
    for f in files:
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    ids = [r["pair_id"] for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate pair_ids across shard files")
    k1, k1px = candidate_keys(("k1",)), candidate_keys(("k1", "px"))
    missing = [k for k in k1px if f"{k}|success" not in rows[0]]
    if missing:
        sys.exit(f"columns missing: {missing}")

    locs = sorted({r["alias"] for r in rows})
    loc_idx = np.array([locs.index(r["alias"]) for r in rows])
    W = boot_weights(len(locs), 2000, np.random.default_rng(0))

    def stats(per_pair, mask=None):
        m = np.ones(len(rows), bool) if mask is None else mask
        s = np.bincount(loc_idx[m], per_pair[m], len(locs))
        c = np.bincount(loc_idx[m], minlength=len(locs)).astype(np.float64)
        return {"mean": float(per_pair[m].mean()), "boot": (W @ s) / np.maximum(W @ c, 1),
                "per_loc": s / np.maximum(c, 1), "n_loc": c}

    def diff(a, b):
        d = a["boot"] - b["boot"]
        lo, hi = ci(d)
        present = a["n_loc"] > 0
        pl = (a["per_loc"] - b["per_loc"])[present]
        return {"value": a["mean"] - b["mean"], "ci_lo": lo, "ci_hi": hi, "k_positive": int((pl > 0).sum()),
                "n_loc": int(present.sum()), "wilcoxon_p": wilcoxon_p(pl)}

    base = np.array([success_or_fail(r, BASE) for r in rows])
    best21, best42 = best_of(rows, k1), best_of(rows, k1px)
    st_base, st21, st42 = stats(base), stats(best21), stats(best42)
    primary = diff(st21, st_base)
    primary["label"] = decide(primary["value"], primary["ci_lo"])

    # reported, not deciding
    no_canyon = np.array([r["alias"] != CANYON_MISREG for r in rows])
    fam_best = {f: stats(best_of(rows, [f"{f}|{k:g}|k1" for k in ks])) for f, ks in FAMILIES.items()}
    oracle_cost = np.array([_f(r["oracle|cost_true"]) for r in rows])
    costs = np.array([[_f(r[f"{k}|cost_true"]) if _f(r.get(f"{k}|found")) == 1.0 else np.nan for k in k1]
                      for r in rows])
    with np.errstate(all="ignore"):
        min_cost = np.nanmin(costs, axis=1)
        base_cost = costs[:, k1.index(BASE)]
        regret_best = (min_cost - oracle_cost) / oracle_cost
        regret_base = (base_cost - oracle_cost) / oracle_cost
    found_base = float(np.mean([_f(r[f"{BASE}|found"]) == 1.0 for r in rows]))
    none_found = float(np.mean(np.all(np.isnan(costs), axis=1)))
    e027 = {}
    summ = inp.parent / f"{inp.name}_summary.csv"
    if summ.exists():
        with open(summ) as fh:
            for r in csv.DictReader(fh):
                if r["family"] == "base":
                    mine = np.nanmean([_f(x[f"base|1|{r['planner']}|success"]) for x in rows])
                    e027[r["planner"]] = {"e027": float(r["success"]), "recomputed": float(mine),
                                          "abs_diff": abs(float(r["success"]) - float(mine))}

    v = {"rule": f"continue iff delta >= {DELTA_MIN} and ci_lo > {CI_LO_MIN} (D032, supersedes D031)",
         "n_pairs": len(rows), "locations": locs, "n_candidates": len(k1),
         "base_success": st_base["mean"], "bestK21_success": st21["mean"], "bestK42_success": st42["mean"],
         "oracle_success": float(np.nanmean([_f(r["oracle|success"]) for r in rows])),
         "PRIMARY_bestK21_minus_base": primary,
         "bestK42_minus_base": diff(st42, st_base),
         "without_canyon_059382": diff(stats(best21, no_canyon), stats(base, no_canyon)),
         "rescued_share": float(np.mean((base == 0) & (best21 == 1))),
         "base_fail_share": float(np.mean(base == 0)),
         "best_of_family_k1": {f: d["mean"] for f, d in fam_best.items()},
         "regret_median": {"base": float(np.nanmedian(regret_base)), "best_by_true_cost": float(np.nanmedian(regret_best))},
         "found_rate_base": found_base, "share_pairs_no_candidate_found": none_found,
         "e027_consistency_not_found_excluded": e027}
    per_loc = [{"location": a, "n_pairs": int(st_base["n_loc"][i]), "base": float(st_base["per_loc"][i]),
                "bestK21": float(st21["per_loc"][i]), "bestK42": float(st42["per_loc"][i]),
                "delta21": float(st21["per_loc"][i] - st_base["per_loc"][i]),
                **{f"bestfam_{f}": float(d["per_loc"][i]) for f, d in fam_best.items()}}
               for i, a in enumerate(locs)]
    summary = [{"arm": name, "success": d["mean"], "ci_lo": ci(d["boot"])[0], "ci_hi": ci(d["boot"])[1]}
               for name, d in [("base_k1", st_base), ("bestK21_k1", st21), ("bestK42_k1_px", st42),
                               *[(f"bestfam_{f}_k1", d) for f, d in fam_best.items()]]]
    Path(f"{prefix}_verdict.json").write_text(json.dumps(v, indent=2, default=float))
    write_csv(f"{prefix}_per_location.csv", per_loc)
    write_csv(f"{prefix}_summary.csv", summary)
    print(json.dumps({"label": primary["label"], "delta": primary["value"], "ci": [primary["ci_lo"], primary["ci_hi"]],
                      "base": st_base["mean"], "bestK21": st21["mean"], "polar_delta":
                      next((p["delta21"] for p in per_loc if p["location"] == POLAR), None)}, indent=2))


if __name__ == "__main__":
    main()
