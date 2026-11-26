"""
route_caution_zones.py
----------------------
D049: caution zones on the shipped CNN A routes, and hazard-tolerance shares. Settings are constants in
src/evaluation/caution_zones.py (thresholds 0.20 / 0.25, widening 5 path px, tolerances 0 / 5 / 10 m); there is no
CLI option for them.

  plan       re-plans the sp_k1 route of every pair (CNN A, graphs_A_ad_s0p5, setting base), checks it against the
             stored fp_<split>_ad_s0p5_base table (success exact, hazard_len_m 1e-9 relative), writes per-pair counts,
             one row per zone, and route-pixel likelihood histograms.
  aggregate  merges all shards and writes the summary (site mean, pooled, location bootstrap).

Run from project root (env research), e.g.
    python scripts/route_caution_zones.py --mode plan --split val --num_shards 5 --shard_index 0 --out_prefix results/tables/fp_caution_val
    python scripts/route_caution_zones.py --mode aggregate --split val --num_shards 5 --out_prefix results/tables/fp_caution_val
--split test is refused without --final_test. --max_tiles needs "smoke" in --out_prefix. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import caution_zones as cz  # noqa: E402

CKPT = "checkpoints/cnn_recipe2_s42_best.pt"
CKPT_SHA256 = "f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42"
CNN_SET, GRAPH_DIR = "recipe2", "data/processed/graphs_A_ad_s0p5"
DROP = {"val": ("Canyon Walls_059382",), "test": ("Canyon Walls_074900", "Valleys_029246")}   # D010 / D042
N_BOOT, BOOT_SEED, N_BINS = 2000, 0, 1000
REL_TOL = 1e-9


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def tkey(t: float) -> str:
    return f"t{t:.2f}"


def reference_rows(split: str) -> dict[str, dict]:
    """pair_id -> stored sp_k1 / px / oracle values of the A base run (the five shards of E044 / E033)."""
    files = sorted(glob.glob(str(_abs(f"results/tables/fp_{split}_ad_s0p5_base_{split}_shard*of*_per_pair.csv"))))
    if not files:
        sys.exit(f"no stored A base table for {split}")
    out = {}
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["cnn_ckpt_sha256"] != CKPT_SHA256:
                    sys.exit(f"{f}: stored rows are not from {CKPT}")
                out[r["pair_id"]] = {k: float(r[k]) for k in ("sp_k1|success", "sp_k1|hazard_len_m", "px|hazard_len_m",
                                                              "oracle|hazard_len_m")}
    return out


def check_row(pair_id: str, success: float, hazard_m: float, ref: dict) -> None:
    want = ref["sp_k1|hazard_len_m"]
    if success != ref["sp_k1|success"] or abs(hazard_m - want) > max(REL_TOL * abs(want), REL_TOL):
        sys.exit(f"{pair_id}: re-planned route does not reproduce the stored run (success {success} vs "
                 f"{ref['sp_k1|success']}, hazard {hazard_m} vs {want} m)")


# --------------------------------------------------------------------------- plan
def run_plan(args) -> int:
    prefix = f"{args.out_prefix}_{args.split}_shard{args.shard_index}of{args.num_shards}"
    outs = {k: Path(f"{prefix}_{k}") for k in ("per_pair.csv", "zones.csv", "hist.npz", "meta.json")}
    if any(p.exists() for p in outs.values()):
        sys.exit(f"Refusing to overwrite {prefix}_*")
    outs["meta.json"].parent.mkdir(parents=True, exist_ok=True)

    from scripts import corridor_p0 as cp
    from src.evaluation.path_scoring import rasterize_polyline, score_path
    from src.planning.astar import load_planning_config
    from src.planning.corridor import coarse_path, corridor_mask, mcp_search, polyline, regions_on_points

    sha = hashlib.sha256(_abs(CKPT).read_bytes()).hexdigest()
    if sha != CKPT_SHA256:
        sys.exit(f"{CKPT} sha256 {sha} is not the registered CNN A")
    ref = reference_rows(args.split)
    params = load_planning_config()
    cfg = cp.resolve_cfg(args.split, GRAPH_DIR)
    man, pairs = cp.read_set(cfg)
    stems = cp.plan_stems(pairs, args.num_shards, args.shard_index, args.max_tiles)
    mapper = cp.CnnMapper()
    rows, zones, hist = [], [], {}
    n_checked, t0 = 0, time.time()
    for k, stem in enumerate(stems):
        rec = man[stem]
        T = cp.load_tile(cfg, rec, stem, mapper, params, CNN_SET, allow_test=args.final_test)
        if T["ckpt"] != CKPT:
            sys.exit(f"{stem}: checkpoint {T['ckpt']} is not {CKPT}")
        cg = cp.build_coarse(T, ("sp",))[0][1]
        hz = (np.asarray(T["hazard"]) > 0) & np.asarray(T["valid"], bool)
        for p in pairs[stem]:
            s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            pid = p["pair_id"]
            nodes = coarse_path(cg, s, g)
            if nodes is None:
                sys.exit(f"{pid}: no coarse path (the stored run found one)")
            seed = regions_on_points(cg.pm, polyline(cg, nodes, s, g))
            res = mcp_search(T["cost_pred"], s, g, corridor_mask(cg.pm, cg.nbr, seed, 1))
            if res.path is None:
                sys.exit(f"{pid}: no route (the stored run found one)")
            sc = score_path(res.path, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
            check_row(pid, sc["success"], sc["hazard_len_m"], ref[pid])
            n_checked += 1
            rr, cc = rasterize_polyline(res.path)
            h, prob = hz[rr, cc], np.asarray(T["prob"])[rr, cc]
            rs, ln = cz.crossings(rr, cc, h, T["px_m"])
            if abs(float(ln.sum()) - sc["hazard_len_m"]) > max(REL_TOL * sc["hazard_len_m"], REL_TOL):
                sys.exit(f"{pid}: crossing lengths do not add up to hazard_len_m")
            zs = score_path([s, g], T["cost_true"], T["hazard"], T["valid"], T["px_m"])
            shifts = np.random.default_rng([0, zlib.crc32(pid.encode())]).integers(0, len(rr), cz.N_SHIFTS)
            row = {"pair_id": pid, "alias": rec["alias"], "route_m": sc["length_px"] * T["px_m"],
                   "n_px": len(rr), "n_cross": len(rs), "n_long": int((ln >= cz.LONG_CROSSING_M - cz.EPS_M).sum()),
                   "max_cross_m": float(ln.max()) if len(ln) else 0.0, "straight|hazard_len_m": zs["hazard_len_m"],
                   "sp_k1|hazard_len_m": sc["hazard_len_m"], "px|hazard_len_m": ref[pid]["px|hazard_len_m"],
                   "oracle|hazard_len_m": ref[pid]["oracle|hazard_len_m"]}
            for t in cz.THRESHOLDS:
                f = cz.zone_mask(prob, t)
                z = cz.zone_stats(f, h, rs, ln, shifts)
                z["hazard_px"] = int(h.sum())
                row.update({f"{tkey(t)}|{a}": b for a, b in z.items() if a not in ("n_cross", "n_long", "n_px")})
                for r in cz.zone_table(f, prob, h, rr, cc, T["px_m"]):
                    zones.append({"pair_id": pid, "alias": rec["alias"], "t": t, **r})
            rows.append(row)
            hh = hist.setdefault(rec["alias"], np.zeros((2, N_BINS)))
            b = np.clip((np.clip(prob, 0, 1) * N_BINS).astype(np.int64), 0, N_BINS - 1)
            hh[1] += np.bincount(b[h], minlength=N_BINS)
            hh[0] += np.bincount(b[~h], minlength=N_BINS)
        if (k + 1) % 25 == 0 or k + 1 == len(stems):
            el = (time.time() - t0) / 60
            print(f"{k + 1}/{len(stems)} tiles | {el:.1f} min | ETA {el / (k + 1) * (len(stems) - k - 1):.1f} min",
                  flush=True)
    for path, data in ((outs["per_pair.csv"], rows), (outs["zones.csv"], zones)):
        cols = list(dict.fromkeys(c for r in data for c in r))
        with open(path, "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    np.savez_compressed(outs["hist.npz"], **hist)
    outs["meta.json"].write_text(json.dumps({
        "rule": "D049", "split": args.split, "ckpt": CKPT, "ckpt_sha256": sha, "cnn_set": CNN_SET,
        "graph_dir": GRAPH_DIR, "thresholds": cz.THRESHOLDS, "widen_px": cz.WIDEN_PX,
        "tolerances_m": cz.TOLERANCES_M, "n_shifts": cz.N_SHIFTS, "num_shards": args.num_shards,
        "shard_index": args.shard_index, "max_tiles": args.max_tiles, "n_tiles": len(stems), "n_pairs": len(rows),
        "pairs_reproducing_stored_run": n_checked, "wall_s": time.time() - t0, "argv": sys.argv}, indent=2))
    return 0


# --------------------------------------------------------------------------- aggregate
def auc_from_counts(neg: np.ndarray, pos: np.ndarray) -> float:
    """AUROC from likelihood histograms (ties within a bin count one half)."""
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    below = np.r_[0.0, np.cumsum(neg)[:-1]]
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def ece_from_counts(neg: np.ndarray, pos: np.ndarray, bins: int = 15) -> float:
    idx = np.minimum((np.arange(N_BINS) * bins) // N_BINS, bins - 1)
    mid = (np.arange(N_BINS) + 0.5) / N_BINS
    tot = neg + pos
    e = 0.0
    for b in range(bins):
        m = idx == b
        n = tot[m].sum()
        if n:
            e += n / tot.sum() * abs(pos[m].sum() / n - (tot[m] * mid[m]).sum() / n)
    return float(e)


def ratio_stats(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> dict:
    """num, den: per-location sums. Pooled ratio, site-mean ratio (sites with den > 0) and bootstrap CIs."""
    ok = den > 0
    per = np.divide(num, den, out=np.full(len(num), np.nan), where=ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        pool = (W @ num) / (W @ den)
        site = (W[:, ok] @ per[ok]) / W[:, ok].sum(1)
    q = lambda a: np.percentile(a[np.isfinite(a)], [2.5, 97.5]) if np.isfinite(a).any() else (np.nan, np.nan)
    pl, ph = q(pool)
    sl, sh = q(site)
    return {"pooled": float(num.sum() / den.sum()) if den.sum() else float("nan"), "pooled_lo": float(pl), "pooled_hi": float(ph),
            "site_mean": float(np.nanmean(per)) if ok.any() else float("nan"), "site_lo": float(sl), "site_hi": float(sh),
            "n_sites": int(ok.sum()), "per_site": per}


def run_aggregate(args) -> int:
    import pandas as pd
    outs = [Path(f"{args.out_prefix}_{args.split}_{s}") for s in ("summary.csv", "per_location.csv", "readout.json")]
    if any(p.exists() for p in outs):
        sys.exit(f"Refusing to overwrite {args.out_prefix}_{args.split}_*")
    base = f"{args.out_prefix}_{args.split}_shard"
    metas = [json.loads(Path(f"{base}{i}of{args.num_shards}_meta.json").read_text()) for i in range(args.num_shards)]
    if any(m["max_tiles"] is not None for m in metas) and "smoke" not in args.out_prefix:
        sys.exit("partial shards cannot be aggregated under a non-smoke prefix")
    d = pd.concat([pd.read_csv(f"{base}{i}of{args.num_shards}_per_pair.csv") for i in range(args.num_shards)], ignore_index=True)
    if d.pair_id.duplicated().any():
        sys.exit("duplicate pair_ids across shards")
    if all(m["max_tiles"] is None for m in metas):
        n_ref = len(reference_rows(args.split))
        if len(d) != n_ref:
            sys.exit(f"{len(d)} pairs, the stored A base run has {n_ref}")
    hist = {}
    for i in range(args.num_shards):
        for a, h in np.load(f"{base}{i}of{args.num_shards}_hist.npz").items():
            hist[a] = hist.get(a, 0) + h
    scopes = {"all": d, "without_misregistered": d[~d.alias.isin(DROP[args.split])]}
    summary, per_loc = [], []
    for scope, s in scopes.items():
        locs = sorted(s.alias.unique())
        if not locs:                                      # smoke on the misregistered site only
            continue
        W = np.random.default_rng(BOOT_SEED).multinomial(len(locs), [1 / len(locs)] * len(locs), size=N_BOOT).astype(float)
        sums = s.groupby("alias").sum(numeric_only=True).reindex(locs)
        n = s.groupby("alias").size().reindex(locs).to_numpy(float)

        def add(metric, group, num, den, baseline=None):
            st = ratio_stats(np.asarray(num, float), np.asarray(den, float), W)
            per = st.pop("per_site")
            summary.append({"scope": scope, "group": group, "metric": metric, **st,
                            **({} if baseline is None else {"paired_with": baseline})})
            for a, v in zip(locs, per):
                per_loc.append({"scope": scope, "alias": a, "group": group, "metric": metric, "value": v})

        # tolerance
        acc = {}
        for m in ("straight", "px", "sp_k1", "oracle"):
            for x in cz.TOLERANCES_M:
                ok = cz.within_tolerance(s[f"{m}|hazard_len_m"].to_numpy(), x)
                cnt = s.assign(v=ok).groupby("alias")["v"].sum().reindex(locs).to_numpy(float)
                acc[m, x] = cnt
                add(f"within_{x:g}m", m, cnt, n)
        for x in cz.TOLERANCES_M:
            for name, a, b in (("sp_k1_minus_straight", "sp_k1", "straight"), ("oracle_minus_sp_k1", "oracle", "sp_k1")):
                diff = acc[a, x] - acc[b, x]
                st = ratio_stats(diff, n, W)
                st.pop("per_site")
                summary.append({"scope": scope, "group": name, "metric": f"within_{x:g}m", **st})
        add("crossing_rate_per_route", "sp_k1", sums["n_cross"], n)
        # zones
        for t in cz.THRESHOLDS:
            k = tkey(t)
            g = f"zones_{k}"
            add("recall_crossings", g, sums[f"{k}|caught"], sums["n_cross"])
            add("recall_crossings_random", g, sums[f"{k}|rand_caught"], sums["n_cross"])
            add("recall_crossings_ge5m", g, sums[f"{k}|long_caught"], sums["n_long"])
            add("recall_crossings_ge5m_random", g, sums[f"{k}|rand_long_caught"], sums["n_long"])
            add("share_route_px_flagged", g, sums[f"{k}|flag_px"], sums["n_px"])
            add("zones_per_route", g, sums[f"{k}|zones"], n)
            add("zones_per_km", g, sums[f"{k}|zones"] * 1000.0, sums["route_m"])
            add("zone_precision", g, sums[f"{k}|zones_true"], sums[f"{k}|zones"])
            add("zone_precision_random", g, sums[f"{k}|rand_zones_true"], sums[f"{k}|zones"])
            add("routes_every_crossing_flagged", g, sums[f"{k}|all_flagged"], n)
            add("routes_every_crossing_flagged_random", g, sums[f"{k}|rand_all_flagged"], n)
            add("hazard_px_share_in_zones", g, sums[f"{k}|hazard_px_in_zone"], sums[f"{k}|hazard_px"])
        # likelihood vs hazard on route pixels
        H = [np.asarray(hist[a]) for a in locs]
        auc = [auc_from_counts(h[0], h[1]) for h in H]
        neg, pos = sum(h[0] for h in H), sum(h[1] for h in H)
        summary.append({"scope": scope, "group": "route_pixels", "metric": "auroc_likelihood", "pooled": auc_from_counts(neg, pos),
                        "site_mean": float(np.nanmean(auc)), "n_sites": int(np.isfinite(auc).sum())})
        summary.append({"scope": scope, "group": "route_pixels", "metric": "ece15_likelihood", "pooled": ece_from_counts(neg, pos),
                        "site_mean": float(np.nanmean([ece_from_counts(h[0], h[1]) for h in H])), "n_sites": len(H)})
        for a, v in zip(locs, auc):
            per_loc.append({"scope": scope, "alias": a, "group": "route_pixels", "metric": "auroc_likelihood", "value": v})
    for path, data in zip(outs[:2], (summary, per_loc)):
        cols = list(dict.fromkeys(c for r in data for c in r))
        with open(path, "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    outs[2].write_text(json.dumps({"rule": "D049", "split": args.split, "n_pairs": len(d), "metas": metas,
                                   "note": "descriptive: no thresholds, no verdicts", "n_boot": N_BOOT,
                                   "boot_seed": BOOT_SEED, "dropped_in_without_misregistered": DROP[args.split]}, indent=2))
    print(pd.DataFrame(summary)[["scope", "group", "metric", "pooled", "site_mean"]].to_string())
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["plan", "aggregate"])
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--final_test", action="store_true", help="allow --split test (the single D049 test run)")
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke only")
    ap.add_argument("--out_prefix", required=True)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.split == "test" and not args.final_test:
        sys.exit("--split test is the final test split: refused without --final_test")
    if args.max_tiles is not None and "smoke" not in args.out_prefix:
        sys.exit("--max_tiles needs 'smoke' in --out_prefix")
    if args.max_tiles is not None and args.split == "test":
        sys.exit("no smoke on the test split")
    args.out_prefix = str(_abs(args.out_prefix))
    return run_plan(args) if args.mode == "plan" else run_aggregate(args)


if __name__ == "__main__":
    sys.exit(main())
