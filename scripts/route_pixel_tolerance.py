"""
route_pixel_tolerance.py
------------------------
D052 (post-hoc, descriptive): hazard tolerance in route pixels for the straight segment, px (full-map search), sp_k1
(shipped corridor) and the oracle, CNN A, graphs_A_ad_s0p5, setting base. Limits are constants in
src/evaluation/pixel_tolerance.py (10 / 20 / 30 px; 10 / 20 / 50 % of the route's pixels).

  plan       re-plans px, sp_k1 and oracle for every pair; each must reproduce the stored success (exact) and
             hazard_len_m (1e-9 relative) of fp_<split>_ad_s0p5_base, otherwise the run stops. Writes per-pair pixel counts.
  aggregate  merges all shards: share within each limit (site mean, pooled, location bootstrap), paired differences,
             and route / hazard pixel statistics.

Run from project root (env research), e.g.
    python scripts/route_pixel_tolerance.py --mode plan --split val --num_shards 5 --shard_index 0 --out_prefix results/tables/fp_pixtol
    python scripts/route_pixel_tolerance.py --mode aggregate --split val --num_shards 5 --out_prefix results/tables/fp_pixtol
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
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import pixel_tolerance as pt  # noqa: E402
from scripts.route_caution_zones import (BOOT_SEED, CKPT, CKPT_SHA256, CNN_SET, DROP, GRAPH_DIR, N_BOOT,  # noqa: E402
                                         REL_TOL, _abs, ratio_stats)

PLANNED = ("px", "sp_k1", "oracle")


def reference_rows(split: str) -> dict[str, dict]:
    files = sorted(glob.glob(str(_abs(f"results/tables/fp_{split}_ad_s0p5_base_{split}_shard*of*_per_pair.csv"))))
    if not files:
        sys.exit(f"no stored A base table for {split}")
    out = {}
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["cnn_ckpt_sha256"] != CKPT_SHA256:
                    sys.exit(f"{f}: stored rows are not from {CKPT}")
                out[r["pair_id"]] = {f"{m}|{k}": float(r[f"{m}|{k}"]) for m in PLANNED for k in ("success", "hazard_len_m")}
    return out


def check(pid: str, method: str, sc: dict, ref: dict) -> None:
    want = ref[f"{method}|hazard_len_m"]
    if sc["success"] != ref[f"{method}|success"] or abs(sc["hazard_len_m"] - want) > max(REL_TOL * abs(want), REL_TOL):
        sys.exit(f"{pid} {method}: re-planned route does not reproduce the stored run (success {sc['success']} vs "
                 f"{ref[f'{method}|success']}, hazard {sc['hazard_len_m']} vs {want} m)")


def run_plan(args) -> int:
    prefix = f"{args.out_prefix}_{args.split}_shard{args.shard_index}of{args.num_shards}"
    outs = {k: Path(f"{prefix}_{k}") for k in ("per_pair.csv", "meta.json")}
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
    rows, t0 = [], time.time()
    for k, stem in enumerate(stems):
        rec = man[stem]
        T = cp.load_tile(cfg, rec, stem, mapper, params, CNN_SET, allow_test=args.final_test)
        if T["ckpt"] != CKPT:
            sys.exit(f"{stem}: checkpoint {T['ckpt']} is not {CKPT}")
        cg = cp.build_coarse(T, ("sp",))[0][1]
        for p in pairs[stem]:
            s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
            pid = p["pair_id"]
            nodes = coarse_path(cg, s, g)
            if nodes is None:
                sys.exit(f"{pid}: no coarse path (the stored run found one)")
            seed = regions_on_points(cg.pm, polyline(cg, nodes, s, g))
            paths = {"straight": [s, g],
                     "px": mcp_search(T["cost_pred"], s, g).path,
                     "sp_k1": mcp_search(T["cost_pred"], s, g, corridor_mask(cg.pm, cg.nbr, seed, 1)).path,
                     "oracle": mcp_search(T["cost_true"], s, g).path}
            row = {"pair_id": pid, "alias": rec["alias"], "px_m": T["px_m"], "straight_hazard_px_pairs_file": int(p["straight_hazard_px"])}
            for m, path in paths.items():
                if path is None:
                    sys.exit(f"{pid} {m}: no route (the stored run found one)")
                sc = score_path(path, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
                if m in PLANNED:
                    check(pid, m, sc, ref[pid])
                rr, cc = rasterize_polyline(path)
                row.update({f"{m}|route_px": pt.route_pixels(rr, cc), f"{m}|hazard_px": sc["hazard_px"],
                            f"{m}|hazard_len_m": sc["hazard_len_m"]})
            rows.append(row)
        if (k + 1) % 25 == 0 or k + 1 == len(stems):
            el = (time.time() - t0) / 60
            print(f"{k + 1}/{len(stems)} tiles | {el:.1f} min | ETA {el / (k + 1) * (len(stems) - k - 1):.1f} min", flush=True)
    with open(outs["per_pair.csv"], "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    outs["meta.json"].write_text(json.dumps({
        "rule": "D052", "split": args.split, "ckpt": CKPT, "ckpt_sha256": sha, "graph_dir": GRAPH_DIR,
        "pixel_limits": pt.PIXEL_LIMITS, "share_limits": pt.SHARE_LIMITS, "num_shards": args.num_shards,
        "shard_index": args.shard_index, "max_tiles": args.max_tiles, "n_tiles": len(stems), "n_pairs": len(rows),
        "pairs_reproducing_stored_run": len(rows), "wall_s": time.time() - t0, "argv": sys.argv}, indent=2))
    return 0


def run_aggregate(args) -> int:
    import pandas as pd
    outs = [Path(f"{args.out_prefix}_{args.split}_{s}") for s in ("summary.csv", "pixels.csv", "per_location.csv", "readout.json")]
    if any(p.exists() for p in outs):
        sys.exit(f"Refusing to overwrite {args.out_prefix}_{args.split}_*")
    base = f"{args.out_prefix}_{args.split}_shard"
    metas = [json.loads(Path(f"{base}{i}of{args.num_shards}_meta.json").read_text()) for i in range(args.num_shards)]
    partial = any(m["max_tiles"] is not None for m in metas)
    if partial and "smoke" not in args.out_prefix:
        sys.exit("partial shards cannot be aggregated under a non-smoke prefix")
    d = pd.concat([pd.read_csv(f"{base}{i}of{args.num_shards}_per_pair.csv") for i in range(args.num_shards)], ignore_index=True)
    if d.pair_id.duplicated().any():
        sys.exit("duplicate pair_ids across shards")
    if not partial and len(d) != len(reference_rows(args.split)):
        sys.exit("pair count differs from the stored A base run")
    summary, pixels, per_loc = [], [], []
    for scope, s in (("all", d), ("without_misregistered", d[~d.alias.isin(DROP[args.split])])):
        locs = sorted(s.alias.unique())
        if not locs:
            continue
        W = np.random.default_rng(BOOT_SEED).multinomial(len(locs), [1 / len(locs)] * len(locs), size=N_BOOT).astype(float)
        n = s.groupby("alias").size().reindex(locs).to_numpy(float)
        cnt = {}
        for m in pt.METHODS:
            ok = pt.within(s[f"{m}|hazard_px"], s[f"{m}|route_px"])
            for lim, v in ok.items():
                c = s.assign(v=v).groupby("alias")["v"].sum().reindex(locs).to_numpy(float)
                cnt[m, lim] = c
                st = ratio_stats(c, n, W)
                per = st.pop("per_site")
                summary.append({"scope": scope, "method": m, "limit": lim, **st})
                per_loc += [{"scope": scope, "alias": a, "method": m, "limit": lim, "value": x} for a, x in zip(locs, per)]
            g = s.groupby("alias")
            hp, rp = s[f"{m}|hazard_px"], s[f"{m}|route_px"]
            for name, num in (("route_px_mean", g[f"{m}|route_px"].sum()), ("hazard_px_mean", g[f"{m}|hazard_px"].sum())):
                st = ratio_stats(num.reindex(locs).to_numpy(float), n, W)
                st.pop("per_site")
                pixels.append({"scope": scope, "method": m, "statistic": name, **st})
            sh = ratio_stats(g[f"{m}|hazard_px"].sum().reindex(locs).to_numpy(float), g[f"{m}|route_px"].sum().reindex(locs).to_numpy(float), W)
            sh.pop("per_site")
            pixels.append({"scope": scope, "method": m, "statistic": "hazard_px_per_route_px", **sh})
            q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")
            hit = hp[hp > 0]
            pixels.append({"scope": scope, "method": m, "statistic": "percentiles", "route_px_p10": q(rp, 10),
                           "route_px_median": q(rp, 50), "route_px_p90": q(rp, 90), "hazard_px_p10": q(hp, 10),
                           "hazard_px_median": q(hp, 50), "hazard_px_p90": q(hp, 90),
                           "hazard_px_median_if_any": q(hit, 50), "routes_with_any_hazard": float((hp > 0).mean()),
                           "site_mean_of_median_route_px": float(g[f"{m}|route_px"].median().mean()),
                           "site_mean_of_median_hazard_px": float(g[f"{m}|hazard_px"].median().mean())})
        for lim in pt.limit_names():
            for name, a, b in (("sp_k1_minus_straight", "sp_k1", "straight"), ("oracle_minus_sp_k1", "oracle", "sp_k1")):
                st = ratio_stats(cnt[a, lim] - cnt[b, lim], n, W)
                st.pop("per_site")
                summary.append({"scope": scope, "method": name, "limit": lim, **st})
    for path, data in zip(outs[:3], (summary, pixels, per_loc)):
        cols = list(dict.fromkeys(c for r in data for c in r))
        with open(path, "x", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    agree = float((d["straight|hazard_px"] == d["straight_hazard_px_pairs_file"]).mean())
    outs[3].write_text(json.dumps({"rule": "D052", "split": args.split, "n_pairs": len(d), "metas": metas,
                                   "straight_hazard_px_equal_to_pairs_file": agree,
                                   "note": "post-hoc, descriptive: no limit is called safe", "n_boot": N_BOOT,
                                   "boot_seed": BOOT_SEED, "dropped_in_without_misregistered": DROP[args.split]}, indent=2))
    print(pd.DataFrame(summary)[["scope", "method", "limit", "pooled", "site_mean"]].round(3).to_string())
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["plan", "aggregate"])
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--final_test", action="store_true", help="allow --split test (the single D052 test run)")
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke only")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args(argv)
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
