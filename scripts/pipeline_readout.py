"""
pipeline_readout.py
-------------------
Descriptive, number-first readout of finished corridor runs (final-pipeline plan Task 4).

Reads per-pair csvs written by `scripts/corridor_p0.py --mode plan`
(`<prefix>_<split>_shard<i>of<N>_per_pair.csv`), optional graph-stats csvs (graph builds) and
timing jsons (`corridor_p0.py --mode timing`), and writes tables with location-bootstrap 95% CIs
and paired deltas against one reference run. No thresholds, labels or verdicts are applied:
the numbers are for the owner to read.

Outputs (refuses if any exists; each written via a temp file in the same dir + os.replace):
  <out>_summary.csv       one row per (run, planner key, scope in {all, without_dropped})
  <out>_per_location.csv  the same numbers per location (scope all; dropped locations flagged)
  <out>_cost.csv          one row per run: graph size and timing medians
  <out>_readout.json      all of the above + inputs (sha256), bootstrap settings, definitions

Run from project root:
    python scripts/pipeline_readout.py \
        --runs base=results/tables/fp_val_ad_s1p0_base,unc=results/tables/fp_val_ad_s1p0_unc \
        --reference base \
        --graph_stats base=data/processed/graphs_A_ad_s1p0/graph_stats_val.csv \
        --timing base=results/tables/fp_timing_ad_s1p0_base_timing.json \
        --split val --drop_locations "Canyon Walls_059382" \
        --out_prefix results/tables/fp_readout_val_<name>
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TILE_PX = 512 * 512                       # 262,144 pixels per tile
TIMING_FIELDS = ("cnn_s", "cnn_mc_s", "graph_build_s", "coarse_graph_s", "coarse_search_s", "corridor_k1_s",
                 "px_full_s", "astar_full_s")
PIPELINE_REQUIRED = ("cnn_s", "graph_build_s", "coarse_graph_s", "coarse_search_s", "corridor_k1_s")
# Lean pipeline (owner 2026-11-07): partition only, no GNN node features / KNN edges, which the corridor never reads.
LEAN_REQUIRED = ("cnn_s", "segment_s", "coarse_graph_s", "coarse_search_s", "corridor_k1_s")
PROVENANCE = ("cost_family", "cost_knob", "setting_name", "graph_dir", "cnn_set", "cnn_ckpt_sha256",
              "budget_scale", "allocation")
FORBIDDEN_KEY_PARTS = ("verdict", "pass", "fail", "label")
SCOPES = ("all", "without_dropped")
OUT_SUFFIXES = ("summary.csv", "per_location.csv", "cost.csv", "readout.json")

NOTE = ("Descriptive readout: no thresholds or verdicts are applied; the numbers are for the owner to read. "
        "NaN values are written as null in this json and as 'nan' in the csvs.")

DEFINITIONS = {
    "success": ("per pair: <key>|success from corridor_p0 (path scored on the true map). Averaged only over pairs "
                "where it is finite, i.e. pairs with a found path (same convention as corridor_p0 LocStats); "
                "found_rate is reported next to it"),
    "found_rate": "mean of <key>|found over pairs where it is finite (unfound paths have found 0)",
    "success_pooled": "pair-weighted: sum of success over all locations / number of finite success values",
    "success_location_mean": ("mean over locations of the per-location success mean; locations with no finite "
                              "success for that key (no found path) are left out (n_loc_success_defined)"),
    "bootstrap_pooled": "per resample (W @ sums) / (W @ counts); NaN where the resampled count is 0",
    "bootstrap_location_mean": "per resample (W @ per_loc_mean) / W.sum(axis=1), over locations with a defined mean",
    "delta_success_vs_ref_pooled": ("success_pooled(run, key) - success_pooled(reference run, same key); paired CI "
                                    "from the difference inside each resample (same W)"),
    "delta_success_vs_ref_location_mean": ("mean over locations of d = per-location success(run) - per-location "
                                           "success(reference), over locations where both are defined (equals the "
                                           "difference of location means when all are defined); paired CI from "
                                           "(W @ d) / W.sum(axis=1) per resample"),
    "wilcoxon_p_vs_ref": "scipy.stats.wilcoxon on the per-location differences d (NaN if < 2 or all zero)",
    "n_loc_higher_vs_ref": "number of locations with per-location success strictly higher than the reference",
    "missing_reference_key": "if the reference run lacks the key, all delta/wilcoxon fields are NaN",
    "regret_median": ("median over pairs where finite of <key>|cost_true / oracle|cost_true - 1 when both columns "
                      "exist, else of the <key>|rel_regret column"),
    "length_ratio_median": "median over pairs where finite of <key>|length_ratio",
    "path_len_median_m": "median over pairs where finite of <key>|length_m (NaN if the column is absent)",
    "per_location": ("per_location rows use the summary column names; at one location pooled = location mean, "
                     "and n_loc_higher_vs_ref is 1 if that location is higher than the reference, else 0; "
                     "bootstrap CIs and Wilcoxon are not defined for one location and are not reported"),
    "scopes": ("all = every pair; without_dropped = pairs whose alias is not in --drop_locations "
               "(sensitivity row without misregistered sites)"),
    "n_nodes": ("per-tile node count from the graph-stats csv (n_nodes, else num_nodes); mean / median / p10 / p90 "
                "over tiles"),
    "pixels_per_node_median": "median over tiles of 262144 / n_nodes (per-tile value, then the median)",
    "timing_fields": ("cnn_s, cnn_mc_s, graph_build_s, coarse_graph_s, coarse_search_s, corridor_k1_s, px_full_s, "
                      "astar_full_s copied from the timing json median_s (each already a median over timed tiles); "
                      "NaN if absent"),
    "pipeline_s": ("cnn_s + cnn_mc_s (if present) + graph_build_s + coarse_graph_s + coarse_search_s + "
                   "corridor_k1_s; NaN if any required part is missing, or if the run is ucb_mc and cnn_mc_s is "
                   "missing"),
    "pipeline_lean_s": ("cnn_s + cnn_mc_s (if present) + segment_s + coarse_graph_s + coarse_search_s + "
                        "corridor_k1_s: the pipeline the planner needs. segment_s = the superpixel partition alone "
                        "(the adaptive_slic_segmentation call build_graph makes), without the 11 GNN node features "
                        "and KNN edges that build_graph adds and the corridor never reads; the timing json checks "
                        "that this partition equals build_graph's pixel_membership on every timed tile. NaN if a "
                        "part is missing (timing runs before 2026-11-07 have no segment_s)"),
    "graph_stats_seconds": "medians over tiles of cnn_seconds / slic_seconds / graph_seconds in the graph-stats csv",
    "uniform_matched_timing": ("for allocation uniform_matched, graph-stats slic_seconds / graph_seconds and the timing "
                               "json graph_build_s (hence pipeline_s) include the adaptive segmentation that sets the "
                               "node count n_ad, so they overstate the uniform build cost; graph-stats "
                               "uniform_slic_seconds is the uniform-only part (uniform SLIC + connectivity, all "
                               "attempts)"),
    "graph_stats_uniform_slic_seconds_median": ("median over tiles of graph-stats uniform_slic_seconds (uniform_matched "
                                                "builds only; NaN if the column is absent, e.g. adaptive builds)"),
    "match_ratio": ("per tile n_nodes / n_nodes_adaptive_matched from the graph-stats csv (realized node count over the "
                    "adaptive count it was matched to; 1 for adaptive builds); match_ratio_median / _min / _max over "
                    "tiles; NaN if either column is absent"),
    "wilcoxon_floor": ("with n locations the smallest attainable two-sided exact Wilcoxon signed-rank p is 2 / 2**n: "
                       "0.0156 for 7 locations (scope all on val), 0.0312 for 6 (without_dropped); zero differences "
                       "are dropped first (scipy zero_method 'wilcox'), which lowers n and raises the floor"),
}

SUMMARY_COLS = ["run", "key", "scope", "reference_run", "n_pairs", "n_loc", "n_loc_success_defined", "found_rate",
                "success_pooled", "success_pooled_ci_lo", "success_pooled_ci_hi",
                "success_location_mean", "success_location_mean_ci_lo", "success_location_mean_ci_hi",
                "regret_median", "length_ratio_median", "path_len_median_m",
                "delta_success_vs_ref_pooled", "delta_success_vs_ref_pooled_ci_lo",
                "delta_success_vs_ref_pooled_ci_hi",
                "delta_success_vs_ref_location_mean", "delta_success_vs_ref_location_mean_ci_lo",
                "delta_success_vs_ref_location_mean_ci_hi", "wilcoxon_p_vs_ref", "n_loc_higher_vs_ref"]
PER_LOC_COLS = ["run", "key", "location", "dropped_location", "reference_run", "n_pairs", "found_rate",
                "success_pooled", "success_location_mean", "regret_median", "length_ratio_median",
                "path_len_median_m", "delta_success_vs_ref_pooled", "delta_success_vs_ref_location_mean",
                "n_loc_higher_vs_ref"]
COST_COLS = ["run", "n_tiles", "node_count_column", "n_nodes_mean", "n_nodes_median", "n_nodes_p10", "n_nodes_p90",
             "pixels_per_node_median", "n_edges_median", "graph_stats_budget_scale", "graph_stats_allocation",
             "graph_stats_cnn_seconds_median", "graph_stats_slic_seconds_median", "graph_stats_graph_seconds_median",
             *TIMING_FIELDS, "pipeline_s",
             "graph_stats_uniform_slic_seconds_median", "match_ratio_median", "match_ratio_min", "match_ratio_max",
             "segment_s", "pipeline_lean_s"]

NAN = float("nan")


# --------------------------------------------------------------------------- small helpers
def _f(r, k):
    """Float of a csv cell; empty / missing / 'nan' -> NaN (as corridor_p0._f)."""
    v = r.get(k, "")
    return float(v) if v not in ("", "nan", None) else NAN


def _median(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else NAN


def _mean(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else NAN


def _div(num, den):
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), NAN)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_map(text, flag):
    """'<name>=<value>[,<name>=<value>...]' -> {name: value} (input syntax only)."""
    out = {}
    if not text:
        return out
    for item in text.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            sys.exit(f"{flag}: expected <run>=<value>, got {item!r}")
        name, value = (s.strip() for s in item.split("=", 1))
        if not name or not value:
            sys.exit(f"{flag}: empty run name or value in {item!r}")
        if name in out:
            sys.exit(f"{flag}: run {name!r} given twice")
        out[name] = value
    return out


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- loading
def find_shards(prefix, split):
    """Per-pair csvs of one run prefix; full shard set 0..N-1 of one N, or exit 1."""
    p = _abs(prefix)
    base = p.name
    broad = sorted(p.parent.glob(f"{glob.escape(base)}_{split}_*_per_pair.csv"))
    shard_re = re.compile(re.escape(f"{base}_{split}_shard") + r"(\d+)of(\d+)_per_pair\.csv")
    shards, other = {}, []
    for f in broad:
        m = shard_re.fullmatch(f.name)
        if m:
            shards[f] = (int(m.group(1)), int(m.group(2)))
        else:
            other.append(f)
    warnings = []
    if shards:
        ns = sorted({n for _, n in shards.values()})
        if len(ns) > 1:
            sys.exit(f"{prefix}: shard files with different shard counts {ns}: "
                     f"{[f.name for f in sorted(shards)]}")
        n = ns[0]
        idx = [i for i, _ in shards.values()]
        bad = sorted(i for i in idx if i >= n)
        if bad:
            sys.exit(f"{prefix}: shard index >= shard count {n}: {bad}")
        missing = sorted(set(range(n)) - set(idx))
        if missing:
            sys.exit(f"{prefix}: missing shard(s) {missing} of {n}: expected "
                     f"{[f'{base}_{split}_shard{i}of{n}_per_pair.csv' for i in missing]} in {p.parent}")
        if other:
            warnings.append(f"{prefix}: ignored non-shard files {[f.name for f in other]}")
        files = sorted(shards, key=lambda f: shards[f][0])
    elif other:
        files = other
        warnings.append(f"{prefix}: no shard<i>of<N> files; read {[f.name for f in other]} "
                        "(shard completeness not checkable)")
    else:
        sys.exit(f"{prefix}: no per-pair csv matching {base}_{split}_shard*of*_per_pair.csv "
                 f"or {base}_{split}_*_per_pair.csv in {p.parent}")
    return files, warnings


def load_run(name, prefix, split):
    files, warnings = find_shards(prefix, split)
    rows, file_info, key_lists, columns = [], [], [], set()
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            header = list(rd.fieldnames or [])
            rs = list(rd)
        for col in ("pair_id", "alias", "split"):
            if col not in header:
                sys.exit(f"{f}: missing column {col!r}")
        key_lists.append([c[:-len("|success")] for c in header if c.endswith("|success")])
        columns.update(header)
        file_info.append({"path": str(f), "sha256": sha256(f), "n_rows": len(rs)})
        rows += rs
    if any(k != key_lists[0] for k in key_lists):
        sys.exit(f"run {name}: shards have different planner keys {key_lists}")
    if not key_lists[0]:
        sys.exit(f"run {name}: no '<key>|success' columns in {[str(f) for f in files]}")
    wrong = sorted({r["split"] for r in rows} - {split})
    if wrong:
        sys.exit(f"run {name}: rows with split {wrong} (expected only {split!r})")
    seen, dup = set(), []
    for r in rows:
        if r["pair_id"] in seen:
            dup.append(r["pair_id"])
        seen.add(r["pair_id"])
    if dup:
        sys.exit(f"run {name}: {len(dup)} duplicated pair_id(s), e.g. {sorted(set(dup))[:5]}")
    prov = {c: sorted({r.get(c, "") for r in rows}) for c in PROVENANCE if c in columns}
    return {"name": name, "prefix": prefix, "files": file_info, "rows": {r["pair_id"]: r for r in rows},
            "keys": key_lists[0], "columns": columns, "provenance": prov, "warnings": warnings}


def check_pair_sets(runs, reference):
    ref = runs[reference]
    ref_ids = set(ref["rows"])
    for name, run in runs.items():
        ids = set(run["rows"])
        if ids != ref_ids:
            missing, extra = sorted(ref_ids - ids), sorted(ids - ref_ids)
            sys.exit(f"pair set mismatch: run {name} has {len(ids)} pairs, reference {reference} has "
                     f"{len(ref_ids)}; {len(missing)} missing in {name} (e.g. {missing[:5]}), "
                     f"{len(extra)} extra in {name} (e.g. {extra[:5]})")
        diff = [p for p in ref_ids if run["rows"][p]["alias"] != ref["rows"][p]["alias"]]
        if diff:
            sys.exit(f"run {name}: alias differs from reference {reference} for {len(diff)} pair(s), "
                     f"e.g. {sorted(diff)[:5]}")


# --------------------------------------------------------------------------- statistics
class KeyStats:
    """One (run, key) on one scope: per-location sufficient statistics of success and per-pair medians."""

    def __init__(self, run, key, pids, loc, n_loc):
        rows = [run["rows"][p] for p in pids]
        cols = run["columns"]
        self.loc, self.n_loc = loc, n_loc
        succ = np.array([_f(r, f"{key}|success") for r in rows])
        ok = np.isfinite(succ)
        self.s = np.bincount(loc[ok], succ[ok], n_loc)
        self.c = np.bincount(loc[ok], minlength=n_loc).astype(np.float64)
        self.found = np.array([_f(r, f"{key}|found") for r in rows])
        if f"{key}|cost_true" in cols and "oracle|cost_true" in cols:
            cost = np.array([_f(r, f"{key}|cost_true") for r in rows])
            orc = np.array([_f(r, "oracle|cost_true") for r in rows])
            with np.errstate(invalid="ignore", divide="ignore"):
                self.regret = cost / orc - 1.0
        else:
            self.regret = np.array([_f(r, f"{key}|rel_regret") for r in rows])
        self.length_ratio = np.array([_f(r, f"{key}|length_ratio") for r in rows])
        self.length_m = np.array([_f(r, f"{key}|length_m") for r in rows])

    @property
    def pooled(self):
        return float(_div(self.s.sum(), self.c.sum()))

    @property
    def per_loc(self):
        return _div(self.s, self.c)

    @property
    def location_mean(self):
        return _mean(self.per_loc)

    def boot_pooled(self, W):
        return _div(W @ self.s, W @ self.c)

    def boot_location_mean(self, W):
        return _loc_mean_boot(self.per_loc, W)

    def medians(self, sel=None):
        sel = np.ones(self.loc.size, bool) if sel is None else sel
        return {"found_rate": _mean(self.found[sel]), "regret_median": _median(self.regret[sel]),
                "length_ratio_median": _median(self.length_ratio[sel]),
                "path_len_median_m": _median(self.length_m[sel])}


def _loc_mean_boot(v, W):
    m = np.isfinite(v)
    return _div(W[:, m] @ v[m], W[:, m].sum(axis=1))


def summarise(runs, reference, scope_pids, alias_of, n_boot, boot_seed):
    from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p
    summary, per_location, scopes = [], [], {}
    ref = runs[reference]
    for scope, (pids, dropped) in scope_pids.items():
        locs = sorted({alias_of[p] for p in pids})
        lid = {a: i for i, a in enumerate(locs)}
        loc = np.array([lid[alias_of[p]] for p in pids], dtype=np.int64)
        W = boot_weights(len(locs), n_boot, np.random.default_rng(boot_seed))
        scopes[scope] = {"locations": locs, "n_loc": len(locs), "n_pairs": len(pids),
                         "dropped_locations": sorted(dropped)}
        ref_stats = {k: KeyStats(ref, k, pids, loc, len(locs)) for k in ref["keys"]}
        for name, run in runs.items():
            for key in run["keys"]:
                st = ref_stats[key] if name == reference else KeyStats(run, key, pids, loc, len(locs))
                rs = ref_stats.get(key)
                lo_p, hi_p = ci(st.boot_pooled(W))
                lo_l, hi_l = ci(st.boot_location_mean(W))
                row = {"run": name, "key": key, "scope": scope, "reference_run": reference, "n_pairs": len(pids),
                       "n_loc": len(locs), "n_loc_success_defined": int(np.isfinite(st.per_loc).sum()),
                       "success_pooled": st.pooled, "success_pooled_ci_lo": lo_p, "success_pooled_ci_hi": hi_p,
                       "success_location_mean": st.location_mean, "success_location_mean_ci_lo": lo_l,
                       "success_location_mean_ci_hi": hi_l, **st.medians()}
                d = st.per_loc - rs.per_loc if rs is not None else np.full(len(locs), NAN)
                if rs is not None:
                    dp_lo, dp_hi = ci(st.boot_pooled(W) - rs.boot_pooled(W))
                    dl_lo, dl_hi = ci(_loc_mean_boot(d, W))
                    row.update({"delta_success_vs_ref_pooled": st.pooled - rs.pooled,
                                "delta_success_vs_ref_pooled_ci_lo": dp_lo, "delta_success_vs_ref_pooled_ci_hi": dp_hi,
                                "delta_success_vs_ref_location_mean": _mean(d),
                                "delta_success_vs_ref_location_mean_ci_lo": dl_lo,
                                "delta_success_vs_ref_location_mean_ci_hi": dl_hi,
                                "wilcoxon_p_vs_ref": wilcoxon_p(d),
                                "n_loc_higher_vs_ref": int(np.sum(d[np.isfinite(d)] > 0))})
                else:
                    row.update({c: NAN for c in SUMMARY_COLS if c.startswith("delta_")})
                    row.update({"wilcoxon_p_vs_ref": NAN, "n_loc_higher_vs_ref": NAN})
                summary.append({c: row[c] for c in SUMMARY_COLS})
                if scope != "all":
                    continue
                pl = st.per_loc
                for i, a in enumerate(locs):
                    sel = loc == i
                    di = float(d[i])
                    per_location.append({
                        "run": name, "key": key, "location": a, "dropped_location": a in scope_pids["all"][1],
                        "reference_run": reference, "n_pairs": int(sel.sum()), **st.medians(sel),
                        "success_pooled": float(pl[i]), "success_location_mean": float(pl[i]),
                        "delta_success_vs_ref_pooled": di, "delta_success_vs_ref_location_mean": di,
                        "n_loc_higher_vs_ref": int(di > 0) if math.isfinite(di) else NAN})
    per_location = [{c: r[c] for c in PER_LOC_COLS} for r in per_location]
    return summary, per_location, scopes


# --------------------------------------------------------------------------- cost
def cost_row(name, run, gs_path, timing_path, split, warnings):
    row = {c: NAN for c in COST_COLS}
    row.update(run=name, node_count_column="", graph_stats_budget_scale="", graph_stats_allocation="")
    row["n_tiles"] = NAN
    if gs_path:
        with open(_abs(gs_path), newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            header = list(rd.fieldnames or [])
            rs = list(rd)
        if "split" in header:
            wrong = sorted({r["split"] for r in rs} - {split})
            if wrong:
                sys.exit(f"--graph_stats {name}: rows with split {wrong} (expected only {split!r})")
        col = "n_nodes" if "n_nodes" in header else ("num_nodes" if "num_nodes" in header else None)
        if col is None:
            sys.exit(f"--graph_stats {name}: {gs_path} has neither n_nodes nor num_nodes")
        n = np.array([_f(r, col) for r in rs])
        n = n[np.isfinite(n)]
        row.update(n_tiles=int(n.size), node_count_column=col, n_nodes_mean=_mean(n), n_nodes_median=_median(n),
                   n_nodes_p10=float(np.percentile(n, 10)) if n.size else NAN,
                   n_nodes_p90=float(np.percentile(n, 90)) if n.size else NAN,
                   pixels_per_node_median=_median(TILE_PX / n[n > 0]))
        if "n_edges" in header:
            row["n_edges_median"] = _median([_f(r, "n_edges") for r in rs])
        for c in ("cnn_seconds", "slic_seconds", "graph_seconds", "uniform_slic_seconds"):
            if c in header:
                row[f"graph_stats_{c}_median"] = _median([_f(r, c) for r in rs])
        if "n_nodes" in header and "n_nodes_adaptive_matched" in header:
            ratio = _div([_f(r, "n_nodes") for r in rs], [_f(r, "n_nodes_adaptive_matched") for r in rs])
            ratio = ratio[np.isfinite(ratio)]
            if ratio.size:
                row.update(match_ratio_median=float(np.median(ratio)), match_ratio_min=float(ratio.min()),
                           match_ratio_max=float(ratio.max()))
        for c in ("budget_scale", "allocation"):
            if c in header:
                row[f"graph_stats_{c}"] = ";".join(sorted({r[c] for r in rs}))
    timing_setting = None
    if timing_path:
        tj = json.loads(Path(_abs(timing_path)).read_text(encoding="utf-8"))
        ms = tj.get("median_s", {})
        for c in TIMING_FIELDS:
            v = ms.get(c)
            row[c] = float(v) if v is not None else NAN
        timing_setting = {k: tj.get("setting", {}).get(k) for k in PROVENANCE if k != "cnn_ckpt_sha256"}
        fam = {str(timing_setting.get("cost_family"))} | set(run["provenance"].get("cost_family", []))
        parts = [row[c] for c in PIPELINE_REQUIRED]
        if all(math.isfinite(v) for v in parts):
            total = sum(parts)
            if math.isfinite(row["cnn_mc_s"]):
                total += row["cnn_mc_s"]
            elif "ucb_mc" in fam:
                total = NAN
                warnings.append(f"run {name}: ucb_mc run but timing json has no cnn_mc_s; pipeline_s is NaN")
            row["pipeline_s"] = total
        v = ms.get("segment_s")
        row["segment_s"] = float(v) if v is not None else NAN
        lean = [row[c] for c in LEAN_REQUIRED]
        if all(math.isfinite(v) for v in lean):
            total = sum(lean)
            if math.isfinite(row["cnn_mc_s"]):
                total += row["cnn_mc_s"]
            elif "ucb_mc" in fam:
                total = NAN
            row["pipeline_lean_s"] = total
        for k, v in timing_setting.items():
            pv = run["provenance"].get(k)
            if v is not None and pv is not None and len(pv) == 1 and str(v) != pv[0] \
                    and not _same_number(v, pv[0]):
                warnings.append(f"run {name}: timing json setting {k}={v!r} differs from per-pair csv {pv[0]!r}")
    return {c: row[c] for c in COST_COLS}, timing_setting


def _same_number(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- output
def _clean(o):
    """json-safe copy: NaN/inf -> None, numpy scalars -> python."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def forbidden_keys(o, path=""):
    bad = []
    if isinstance(o, dict):
        for k, v in o.items():
            if any(s in str(k).lower() for s in FORBIDDEN_KEY_PARTS):
                bad.append(f"{path}/{k}")
            bad += forbidden_keys(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            bad += forbidden_keys(v, f"{path}[{i}]")
    return bad


def csv_text(rows, cols):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: ("nan" if isinstance(r[c], float) and not math.isfinite(r[c]) else r[c]) for c in cols})
    return buf.getvalue()


def atomic_write(path, text):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _fmt(v, nd=3):
    return "   nan" if not (isinstance(v, (int, float)) and math.isfinite(v)) else f"{v:.{nd}f}"


# --------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description="Descriptive readout of corridor runs (no thresholds, no verdicts).")
    ap.add_argument("--runs", required=True, help="<run>=<prefix>[,<run>=<prefix>...] (corridor_p0 --out_prefix)")
    ap.add_argument("--reference", required=True, help="run name the paired deltas compare against")
    ap.add_argument("--graph_stats", default="", help="<run>=<graph_stats csv>[,...]")
    ap.add_argument("--timing", default="", help="<run>=<timing json>[,...]")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--drop_locations", default="", help="comma-separated aliases left out of scope without_dropped")
    ap.add_argument("--out_prefix", required=True, help="e.g. results/tables/fp_readout_<split>_<name>")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=0)
    return ap


def main(argv=None):
    import warnings as _w
    _w.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
    args = build_parser().parse_args(argv)
    outs = {s: _abs(f"{args.out_prefix}_{s}") for s in OUT_SUFFIXES}
    existing = [str(p) for p in outs.values() if p.exists()]
    if existing:
        sys.exit(f"Refusing to overwrite existing output(s): {existing}")
    run_prefixes = parse_map(args.runs, "--runs")
    if args.reference not in run_prefixes:
        sys.exit(f"--reference {args.reference!r} is not one of the runs {list(run_prefixes)}")
    gs_map, tm_map = parse_map(args.graph_stats, "--graph_stats"), parse_map(args.timing, "--timing")
    for flag, m in (("--graph_stats", gs_map), ("--timing", tm_map)):
        unknown = sorted(set(m) - set(run_prefixes))
        if unknown:
            sys.exit(f"{flag}: run(s) {unknown} not in --runs {list(run_prefixes)}")
    if args.n_boot < 1:
        sys.exit("--n_boot must be >= 1")
    drop = [a.strip() for a in args.drop_locations.split(",") if a.strip()]

    warnings = []
    runs = {name: load_run(name, prefix, args.split) for name, prefix in run_prefixes.items()}
    for run in runs.values():
        warnings += run["warnings"]
    check_pair_sets(runs, args.reference)
    ref = runs[args.reference]
    pids = sorted(ref["rows"])
    alias_of = {p: ref["rows"][p]["alias"] for p in pids}
    present = set(alias_of.values())
    for a in drop:
        if a not in present:
            warnings.append(f"--drop_locations: alias {a!r} is not in the data")
    if not drop:
        warnings.append("no --drop_locations given: scope without_dropped equals scope all")
    dropped = {a for a in drop if a in present}
    scope_pids = {"all": (pids, dropped)}
    kept = [p for p in pids if alias_of[p] not in dropped]
    if kept:
        scope_pids["without_dropped"] = (kept, dropped)
    else:
        warnings.append("every location is dropped: scope without_dropped is not reported")
    for name, run in runs.items():
        missing = [k for k in run["keys"] if k not in ref["keys"]]
        if missing:
            warnings.append(f"run {name}: key(s) {missing} absent from reference {args.reference}; deltas are NaN")

    summary, per_location, scopes = summarise(runs, args.reference, scope_pids, alias_of, args.n_boot,
                                              args.boot_seed)
    cost, timing_info = [], {}
    for name, run in runs.items():
        row, setting = cost_row(name, run, gs_map.get(name), tm_map.get(name), args.split, warnings)
        cost.append(row)
        if name in tm_map:
            timing_info[name] = {"path": tm_map[name], "sha256": sha256(_abs(tm_map[name])), "setting": setting}

    import scipy
    readout = {
        "note": NOTE,
        "split": args.split,
        "reference_run": args.reference,
        "bootstrap": {"n_boot": args.n_boot, "boot_seed": args.boot_seed, "resample_unit": "location (alias)",
                      "weights": ("scripts.evaluate_dem_v2.boot_weights(n_loc, n_boot, "
                                  "np.random.default_rng(boot_seed)), drawn once per scope over that scope's sorted "
                                  "location list; the same matrix for every run and key in the scope"),
                      "ci": "2.5 / 97.5 percentiles of finite resamples (scripts.evaluate_dem_v2.ci)",
                      "paired": "deltas take the run-minus-reference difference inside each resample"},
        "definitions": DEFINITIONS,
        "runs": {name: {"prefix": run["prefix"], "files": run["files"], "n_pairs": len(run["rows"]),
                        "keys": run["keys"], "provenance": run["provenance"]} for name, run in runs.items()},
        "graph_stats": {name: {"path": p, "sha256": sha256(_abs(p))} for name, p in gs_map.items()},
        "timing": timing_info,
        "drop_locations": drop,
        "scopes": scopes,
        "warnings": warnings,
        "summary": summary,
        "per_location": per_location,
        "cost": cost,
        "argv": sys.argv if argv is None else list(argv),
        "env": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    readout = _clean(readout)
    bad = forbidden_keys(readout)
    if bad:
        sys.exit(f"internal: readout json would contain forbidden key names {bad[:5]}")

    texts = {"summary.csv": csv_text(summary, SUMMARY_COLS),
             "per_location.csv": csv_text(per_location, PER_LOC_COLS),
             "cost.csv": csv_text(cost, COST_COLS),
             "readout.json": json.dumps(readout, indent=2, allow_nan=False) + "\n"}
    outs["summary.csv"].parent.mkdir(parents=True, exist_ok=True)
    existing = [str(p) for p in outs.values() if p.exists()]
    if existing:
        sys.exit(f"Refusing to overwrite existing output(s): {existing}")
    for s, p in outs.items():
        atomic_write(p, texts[s])

    for w in warnings:
        print(f"warning: {w}")
    print(f"{'run':>12s} {'key':>8s} {'scope':>16s} {'n':>5s} {'found':>6s} {'S_pool':>6s} [ci]          "
          f"{'S_locm':>6s} {'dS_pool':>7s} [ci]")
    for r in summary:
        print(f"{r['run']:>12s} {r['key']:>8s} {r['scope']:>16s} {r['n_pairs']:5d} {_fmt(r['found_rate'])} "
              f"{_fmt(r['success_pooled'])} [{_fmt(r['success_pooled_ci_lo'])},{_fmt(r['success_pooled_ci_hi'])}] "
              f"{_fmt(r['success_location_mean'])} {_fmt(r['delta_success_vs_ref_pooled'])} "
              f"[{_fmt(r['delta_success_vs_ref_pooled_ci_lo'])},{_fmt(r['delta_success_vs_ref_pooled_ci_hi'])}]")
    for p in outs.values():
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
