"""Results summary for the supervisor: test + val result tables and published numbers, as one PDF.

Reads finished tables only (no model code). Writes docs/reports/results_summary_<date>.html, then prints it to
PDF with headless Edge (no new Python dependency). Published numbers are copied from docs/published_comparison.md
(each re-read from its source on 2026-10-25); nothing new is cited here.

  python scripts/make_results_pdf.py
"""
from __future__ import annotations

import datetime as dt
import html
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.paper_figures import loc_boot  # noqa: E402  (same location bootstrap as the readouts)

T = ROOT / "results/tables"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
DROP_TEST = ["Canyon Walls_074900", "Valleys_029246"]
DROP_VAL = ["Canyon Walls_059382"]
KEYS = [("straight", "Straight line (no planning)"), ("grid_k1", "Uniform-grid corridor"),
        ("sp_k1", "<b>Ours: superpixel corridor</b>"), ("px", "Full-map pixel search (same CNN map)"),
        ("oracle", "Oracle: pixel search on the true map")]


# ----------------------------------------------------------------------------- helpers
def f3(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.3f}"


def ci(v, lo, hi):
    return f"{v:.3f} <span class=ci>[{lo:.3f}, {hi:.3f}]</span>"


def dci(v, lo, hi):
    return f"{v:+.4f} <span class=ci>[{lo:+.4f}, {hi:+.4f}]</span>"


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table class='{cls}'><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def straight(pairs_csv, drops, pair_ids=None):
    p = pd.read_csv(ROOT / pairs_csv, usecols=["pair_id", "alias", "straight_hazard_px"])
    if pair_ids is not None:
        p = p[p.pair_id.isin(set(pair_ids))]
    s = (p.straight_hazard_px == 0).astype(float).to_numpy()
    a = p.alias.to_numpy()
    keep = ~np.isin(a, drops)
    return dict(all=loc_boot(s, a), without_dropped=loc_boot(s[keep], a[keep]),
                per_site=p.assign(s=s).groupby("alias").s.mean())


def row(s, run, key, scope):
    r = s[(s.run == run) & (s.key == key) & (s.scope == scope)]
    return None if r.empty else r.iloc[0]


def safety_table(s, run, sl):
    rows = []
    for k, name in KEYS:
        cells = [name]
        for scope in ("all", "without_dropped"):
            if k == "straight":
                r = sl[scope]
                cells.append(ci(r["success_pooled"], r["success_pooled_ci_lo"], r["success_pooled_ci_hi"]))
                if scope == "all":
                    cells.append(f3(r["success_location_mean"]))
            else:
                r = row(s, run, k, scope)
                cells.append(ci(r.success_pooled, r.success_pooled_ci_lo, r.success_pooled_ci_hi))
                if scope == "all":
                    cells.append(f3(r.success_location_mean))
        r = row(s, run, k, "all") if k != "straight" else None
        cells += ["–" if r is None else f3(r.length_ratio_median),
                  "–" if r is None else f"{r.path_len_median_m:.0f}"]
        rows.append(cells)
    return table(["Method", "Success, all sites (pooled) [95 % CI]", "Success, mean over sites",
                  "Success without misregistered sites [95 % CI]", "Median length ÷ oracle length",
                  "Median length (m)"], rows)


def settings_table(s):
    rows = []
    for st in ("dist", "base", "safe", "unc"):
        o, p = row(s, st, "sp_k1", "all"), row(s, st, "px", "all")
        ow = row(s, st, "sp_k1", "without_dropped")
        delta = "reference" if st == "base" else dci(o.delta_success_vs_ref_pooled, o.delta_success_vs_ref_pooled_ci_lo,
                                                      o.delta_success_vs_ref_pooled_ci_hi)
        pw = "–" if st == "base" else f"{o.wilcoxon_p_vs_ref:.3f}"
        rows.append([SETTING[st], f3(o.success_pooled), delta, pw, f3(ow.success_pooled), f3(p.success_pooled),
                     f3(o.length_ratio_median), f"{o.path_len_median_m:.0f}"])
    return table(["Cost setting", "Ours: success", "Ours: change vs base [paired 95 % CI]", "Wilcoxon p (sites)",
                  "Ours: success without misregistered sites", "Full-map search: success",
                  "Ours: median length ÷ oracle", "Ours: median length (m)"], rows)


SETTING = {"dist": "dist (risk weight ×0.5)", "base": "base", "safe": "safe (risk weight ×4)",
           "unc": "unc (MC-dropout mean + 1σ)"}


def per_site_table(p, run, sl_site, drops):
    rows = []
    for loc in sorted(set(p.location)):
        e = p[(p.run == run) & (p.location == loc)].set_index("key")
        rows.append([loc + (" *" if loc in drops else ""), f"{int(e.n_pairs.iloc[0]):,}", f3(sl_site.get(loc)),
                     f3(e.success_pooled.get("sp_k1")), f3(e.success_pooled.get("px")),
                     f3(e.success_pooled.get("oracle"))])
    return table(["Site (* = misregistered, D042)", "Pairs", "Straight line", "Ours", "Full-map search", "Oracle"],
                 rows, "narrow")


def timing_table(tj, cost_row, area_pct):
    m = {k: 1000 * v for k, v in tj["median_s"].items() if isinstance(v, (int, float))}
    lean_once = m["cnn_s"] + m["segment_s"] + m["coarse_graph_s"]
    full_once = m["cnn_s"] + m["graph_build_s"] + m["coarse_graph_s"]
    per_route = m["coarse_search_s"] + m["corridor_k1_s"]

    def breakeven(once):
        n = np.arange(1, 1000)
        ok = n[(once / n + per_route) <= (m["cnn_s"] / n + m["px_full_s"])]
        return str(ok[0]) if ok.size else "> 1000"
    rows = [
        ["CNN hazard map, GPU", f"{m['cnn_s']:.1f}"],
        ["CNN hazard map, CPU (1 thread)", f"{m['cnn_cpu']:.0f}"],
        ["Superpixels only (lean graph, what the planner needs)", f"{m['segment_s']:.1f}"],
        ["Full graph build incl. node features (not needed without a GNN)", f"{m['graph_build_s']:.1f}"],
        ["Coarse graph", f"{m['coarse_graph_s']:.1f}"],
        ["Coarse route search", f"{m['coarse_search_s']:.2f}"],
        ["<b>Pixel search inside the corridor</b>", f"<b>{m['corridor_k1_s']:.1f}</b>"],
        ["<b>Full-map pixel search (same engine)</b>", f"<b>{m['px_full_s']:.1f}</b>"],
        ["Search speed-up, corridor vs full map", f"{m['px_full_s'] / m['corridor_k1_s']:.2f}×"],
        ["One route from a new tile: ours, lean (GPU CNN)", f"{lean_once + per_route:.0f}"],
        ["One route from a new tile: full-map search (GPU CNN)", f"{m['cnn_s'] + m['px_full_s']:.0f}"],
        ["Routes per tile from which ours (lean) is cheaper in total", breakeven(lean_once)],
        ["Routes per tile from which ours (full graph) is cheaper in total", breakeven(full_once)],
        ["Pixel A*, full map (separate pure-Python engine; not comparable)", f"{m['astar_full_s']:.0f}"],
        ["Superpixels per tile, mean / median", f"{cost_row.n_nodes_mean:.0f} / {cost_row.n_nodes_median:.0f}"],
        ["Corridor area, median (% of tile)", f"{area_pct:.1f} %"],
    ]
    return table(["Quantity (median per tile; ms unless stated)", "Value"], rows, "narrow")


def map_counts(d):
    ts, fs, tu, fu = (float(d[k]) for k in ("ts", "fs", "tu", "fu"))
    n = ts + fs + tu + fu
    return dict(precision_safe=ts / (ts + fs), sensitivity_safe=ts / (ts + fu), accuracy=(ts + tu) / n,
                miou=0.5 * (ts / (n - tu) + tu / (n - ts)), recall_hazard=tu / (tu + fs),
                precision_hazard=tu / (tu + fu), prevalence=(tu + fs) / n)


# ----------------------------------------------------------------------------- build
def build() -> str:
    parts = []
    add = parts.append
    # ---- test
    s = pd.read_csv(T / "fp_readout_test_settings_summary.csv")
    p = pd.read_csv(T / "fp_readout_test_settings_per_location.csv")
    c = pd.read_csv(T / "fp_readout_test_settings_cost.csv").set_index("run")
    pp_ids = None
    sl = straight("results/pairs/pairs_test.csv", DROP_TEST, pp_ids)
    base = {k: row(s, "base", k, "all").success_pooled for k in ("sp_k1", "px", "oracle")}
    import glob
    area = np.median(pd.concat([pd.read_csv(f, usecols=["sp_k1|area_px"]) for f in
                                sorted(glob.glob(str(T / "fp_test_ad_s0p5_base_test_shard*of5_per_pair.csv")))])
                     ["sp_k1|area_px"]) / (512 * 512) * 100
    tj = json.loads((T / "fp_timing_test_ad_s0p5_base_timing.json").read_text())

    add("<h2>1. Test split (final result, run once under the frozen protocol)</h2>")
    add(f"<p class=meta>9,741 tiles, 14 sites, 194,820 start–goal pairs (20 per tile). Final pipeline: CNN A → "
        f"adaptive SLIC (budget ×0.5) → coarse route → 1-ring corridor → pixel search. Every method found a route "
        f"for every pair (found rate 1.000).</p>")
    add("<h3>Table 1. Route safety, base cost setting</h3>")
    add(safety_table(s, "base", sl))
    add(f"<p class=note>Gap to the oracle: map error (oracle − full-map search) = {base['oracle'] - base['px']:+.3f}; "
        f"planning-abstraction loss (full-map search − ours) = {base['px'] - base['sp_k1']:+.4f}.</p>")
    add("<h3>Table 2. The four cost settings (fixed on val before the test)</h3>")
    add(settings_table(s))
    add("<h3>Table 3. Per site, base cost setting (pooled success)</h3>")
    add(per_site_table(p, "base", sl["per_site"], DROP_TEST))
    add("<h3>Table 4. Timing and search size (700 test tiles × 3 repeats, base setting)</h3>")
    add(timing_table(tj, c.loc["base"], area))
    add(f"<p class=note>Desktop hardware: {html.escape(tj['env'].get('gpu', ''))}, AMD Ryzen 5 5600X; search runs "
        f"on the CPU. unc needs {1000 * c.loc['unc', 'cnn_mc_s']:.0f} ms for the MC-dropout CNN passes on the GPU "
        f"instead of {1000 * c.loc['unc', 'cnn_s']:.0f} ms. Not timed on rover-class hardware.</p>")

    # map quality test
    bs = pd.read_csv(T / "fp_test_bennu_summary.csv")
    bp = pd.read_csv(T / "fp_test_bennu_per_location.csv")
    pooled = bs[bs["aggregate"] == "pooled"].iloc[0]
    mean = bs[bs["aggregate"] == "mean_over_locations"].iloc[0]
    wd = map_counts(bp[~bp.alias.isin(DROP_TEST)][["ts", "fs", "tu", "fu"]].sum())
    add("<h3>Table 5. CNN hazard map on test pixels (hazard if p ≥ 0.5, threshold fixed in advance)</h3>")
    mrows = []
    for name, r in (("Pooled over all pixels", pooled), ("Mean over 14 sites", mean),
                    ("Pooled without misregistered sites", wd)):
        g = (lambda k: r[k])
        mrows.append([name, f3(g("precision_safe")), f3(g("sensitivity_safe")), f3(g("accuracy")), f3(g("miou")),
                      f3(g("precision_hazard")), f3(g("recall_hazard")), f3(g("prevalence"))])
    prev = float(pooled.prevalence)
    mrows.append(["Trivial map 'everything safe' (pooled)", f3(1 - prev), "1.000", f3(1 - prev),
                  f3(0.5 * (1 - prev)), "–", "0.000", f3(prev)])
    add(table(["", "Precision (safe)", "Sensitivity (safe)", "Accuracy", "mIoU", "Hazard precision",
               "Hazard recall", "True hazard share"], mrows))
    add("<h3>Table 6. CNN map per test site</h3>")
    add(table(["Site (* = misregistered)", "Tiles", "AUROC", "mIoU", "Hazard recall", "Hazard precision",
               "True hazard share"],
              [[r.alias + (" *" if r.alias in DROP_TEST else ""), f"{r.n_tiles:,}", f3(r.auroc_e012), f3(r.miou),
                f3(r.recall_hazard), f3(r.precision_hazard), f3(r.prevalence)] for r in bp.itertuples()]
              + [["Mean over sites", "", f3(bp.auroc_e012.mean()), f3(mean.miou), f3(mean.recall_hazard),
                  f3(mean.precision_hazard), f3(mean.prevalence)]], "narrow"))

    # ---- val
    add("<h2 class=pb>2. Validation split (used for every design choice)</h2>")
    add("<p class=meta>3,820 tiles, 7 sites, 76,400 pairs. The misregistered site is Canyon Walls_059382.</p>")
    sw = pd.read_csv(T / "fp_readout_val_sweep_summary.csv")
    slv = straight("results/pairs/pairs_val.csv", DROP_VAL)
    add("<h3>Table 7. Route safety, shipped graph (adaptive ×0.5), base cost</h3>")
    add(safety_table(sw, "ad_s0p5", slv))
    add("<h3>Table 8. Graph size: adaptive vs uniform SLIC at the same node count (base cost)</h3>")
    cost = pd.read_csv(T / "fp_readout_val_sweep_cost.csv").set_index("run")
    grows = []
    for t in ("0p5", "1p0", "2p0", "3p0", "4p0"):
        a, u = row(sw, f"ad_s{t}", "sp_k1", "all"), row(sw, f"un_s{t}", "sp_k1", "all")
        m = pd.read_csv(T / f"fp_readout_val_match_s{t}_summary.csv")
        d = row(m, f"un_s{t}", "sp_k1", "all")
        grows.append([f"×{t.replace('p', '.')}" + (" (shipped)" if t == "0p5" else ""),
                      f"{cost.loc[f'ad_s{t}', 'n_nodes_mean']:.0f}", f3(a.success_pooled), f3(u.success_pooled),
                      dci(-d.delta_success_vs_ref_pooled, -d.delta_success_vs_ref_pooled_ci_hi,
                          -d.delta_success_vs_ref_pooled_ci_lo),
                      f"{1000 * cost.loc[f'ad_s{t}', 'pipeline_s']:.0f}", f"{1000 * cost.loc[f'un_s{t}', 'pipeline_s']:.0f}"])
    add(table(["Budget scale", "Superpixels per tile (mean)", "Adaptive: success", "Uniform: success",
               "Adaptive − uniform [paired 95 % CI]", "Adaptive: ms per route", "Uniform: ms per route"], grows))
    add("<p class=note>Uniform time includes the adaptive pass used to match its node count.</p>")
    add("<h3>Table 9. The four cost settings on val (graph ×1.0, where the settings were chosen)</h3>")
    add(settings_table(pd.read_csv(T / "fp_readout_val_settings_summary.csv")))
    add("<h3>Table 10. Per val site, shipped graph, base cost</h3>")
    pv = pd.read_csv(T / "fp_readout_val_sweep_per_location.csv")
    add(per_site_table(pv, "ad_s0p5", slv["per_site"], DROP_VAL))
    add("<h3>Table 11. CNN A on val pixels (ranking quality, E035)</h3>")
    cl = pd.read_csv(T / "cnn_recipe2_val_per_location.csv")
    cl = cl[cl.model == "new"]
    cpo = pd.read_csv(T / "cnn_recipe2_val_pooled.csv")
    cpo = cpo[(cpo.model == "new") & (cpo.scope == "all_locations")].iloc[0]
    add(table(["Site", "AUROC", "PR-AUC", "True hazard share"],
              [[r.alias + (" *" if r.alias in DROP_VAL else ""), f3(r.auroc), f3(r.prauc), f3(r.prevalence)]
               for r in cl.itertuples()]
              + [["Mean over sites", f3(cl.auroc.mean()), f3(cl.prauc.mean()), ""],
                 ["Pooled [95 % CI]", ci(cpo.auroc, cpo.auroc_ci_lo, cpo.auroc_ci_hi),
                  ci(cpo.prauc, cpo.prauc_ci_lo, cpo.prauc_ci_hi), f3(cpo.prevalence)]], "narrow"))

    # ---- published
    tb = map_counts(pooled)
    add("<h2 class=pb>3. Published results next to ours</h2>")
    add("<p class=meta>No paper found uses the same task, data and metric, so these are context, not a ranking. "
        "Published numbers are as reported by each paper (re-read from the source on 2026-10-25). "
        "Ours are the test numbers above.</p>")
    add("<h3>Table 12. Hazard maps from images</h3>")
    add(table(["Paper", "Setting", "Their result", "Ours (test, CNN A)", "Comparable?"], [
        ["Driver, Tomita, Ho, Tsiotras 2023 (AAS 23-294, arXiv 2301.13254)",
         "Single image → hazard map, labels from DTM slope + roughness, held-out site; asteroid Bennu, 5 cm DTM",
         "Precision / sensitivity / accuracy / mIoU (safe positive): 60.66 / 67.21 / 69.53 / 52.05; "
         "with uncertainty screening 76.98 / 20.09 / 82.29 / 65.76 (%)",
         f"{100 * tb['precision_safe']:.2f} / {100 * tb['sensitivity_safe']:.2f} / {100 * tb['accuracy']:.2f} / "
         f"{100 * tb['miou']:.2f} (%). All-safe map: accuracy {100 * (1 - prev):.2f} %",
         "Partly: same label idea and site hold-out; different body, sensor, resolution and hazard share "
         f"(ours {100 * prev:.1f} % hazard, theirs about 60 %)"],
        ["Ono et al. (JPL, Mars 2020 traversability; venue not verified)",
         "11 terrain classes, HiRISE, sparse expert labels", "Accuracy 94.9 %",
         f"Mean per-site AUROC {bp.auroc_e012.mean():.3f}", "No: terrain classes vs geometric hazard"],
        ["Woods et al., NOAH-H, i-SAIRAS 2020", "14 terrain classes, HiRISE 25 cm, expert labels",
         "mIoU > 70 % (granular), > 90 % (combined)", f"mIoU {100 * tb['miou']:.1f} % (2 classes)",
         "No: different classes and labels"],
    ]))
    add("<h3>Table 13. Planning from orbital maps</h3>")
    mt = {k: 1000 * v for k, v in tj["median_s"].items() if isinstance(v, (int, float))}
    add(table(["Paper", "Setting", "Their result", "Ours (test)", "Comparable?"], [
        ["Ji et al., NNPP (arXiv 2308.04792v2, 2024)",
         "CNN predicts the path region and masks A*; lunar DEM 20 m",
         "4.7× (256²) and 5.3× (512²) faster than A*; path cost +2.9 %; success 100 → 99 / 99.4 %",
         f"Corridor search {mt['px_full_s'] / mt['corridor_k1_s']:.1f}× faster than full-map search (same compiled "
         f"engine); success {base['sp_k1']:.3f} vs {base['px']:.3f}; median {area:.0f} % of the tile searched",
         "Closest idea. Their baseline is A*, ours is a full-map Dijkstra-type search; ours not timed against a "
         "compiled A*"],
        ["Zhang, Xia, Shen, DB-CNN (arXiv 1811.10437)", "Learned planner on 128 × 128 HiRISE patches",
         "Success 92.3 % (safe paths on their labels)",
         f"Hazard-free success {base['sp_k1']:.3f}; oracle on the true map {base['oracle']:.3f}",
         "No: their success is on their own labels; ours fails on any true-hazard pixel crossed"],
        ["Chancán, Banerjee, Nikolakopoulos, MarsPlanBench (arXiv 2512.21438)",
         "Classical planners on true occupancy maps from HiRISE DTMs, about 10 m/px",
         "Dijkstra / A* / Theta* success 100 %", f"Oracle (pixel search, true map) {base['oracle']:.3f}",
         "No: their success = reaching the goal on a map with a free path"],
        ["Koh et al., SuReNav (arXiv 2602.06807v2)", "SLIC superpixel graph + GNN node costs; urban maps, Spot robot",
         "Fréchet 0.334 (D* Lite 0.429); success 100 %", "Superpixel graph + corridor, no GNN",
         "No: different metric and domain; closest system"],
    ]))
    add("<p class=src>Sources: arxiv.org/abs/2301.13254; www-robotics.jpl.nasa.gov (Ono et al. PDF); "
        "hou.usra.edu/meetings/isairas2020fullpapers/pdf/5080.pdf; arxiv.org/html/2308.04792v2; "
        "ar5iv.labs.arxiv.org/html/1811.10437; arxiv.org/html/2512.21438; arxiv.org/html/2602.06807.</p>")
    return "\n".join(parts)


CSS = """
@page { size: A4; margin: 14mm 12mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 9pt; color: #1f1f1e; }
h1 { font-size: 16pt; margin: 0 0 2pt; } h2 { font-size: 12.5pt; margin: 14pt 0 4pt; border-bottom: 1.5px solid #2a78d6; }
h3 { font-size: 10pt; margin: 10pt 0 3pt; } .pb { page-break-before: always; }
table { border-collapse: collapse; width: 100%; margin: 2pt 0 4pt; page-break-inside: avoid; }
table.narrow { width: auto; min-width: 60%; }
th { background: #eef4fc; text-align: left; font-weight: 600; padding: 3pt 5pt; border-bottom: 1px solid #9ec5f4; }
td { padding: 2.5pt 5pt; border-bottom: 0.5px solid #e6e5e0; vertical-align: top; }
td:not(:first-child) { font-variant-numeric: tabular-nums; }
.ci { color: #6b6a64; font-size: 8pt; } .meta { color: #52514c; margin: 0 0 4pt; }
.note { color: #52514c; font-size: 8.3pt; margin: 0 0 6pt; } .src { color: #6b6a64; font-size: 7.6pt; }
.box { background: #f6f6f3; border-left: 3px solid #2a78d6; padding: 5pt 8pt; margin: 6pt 0; font-size: 8.5pt; }
.box ul { margin: 2pt 0 0 12pt; padding: 0; }
.keep { break-inside: avoid; page-break-inside: avoid; }
"""


def main():
    today = dt.date.today().isoformat()
    # keep each table heading (and its note) on the same page as its table
    body = re.sub(r"(<h3>.*?</h3>\s*<table.*?</table>(?:\s*<p class=note>.*?</p>)?)", r"<div class=keep>\1</div>",
                  build(), flags=re.S)
    head = f"""<h1>Onboard long-range planning from orbital HiRISE tiles: results</h1>
<p class=meta>{today}. HiRISE tile → hazard CNN (DeepLabV3+ / MobileNetV3) → adaptive SLIC superpixels → coarse route →
1-ring corridor → pixel search. <b>Hazard-free success</b> = the route crosses no hazard pixel of the DEM-derived truth
map (slope ≥ 20° or roughness ≥ 2.0 m). CIs: 95 % location bootstrap (2,000 resamples). <b>Oracle</b> = pixel search
on the true map (upper bound).</p>
<div class=box><b>Read with these numbers:</b><ul>
<li>Design and settings were chosen on val (val reused for every choice); one CNN seed.</li>
<li>The test split was seen during early development (E005); the final run used a frozen protocol (D040) and ran once.</li>
<li>Two test sites are misregistered between image and DEM (D042); every headline has a row without them.</li>
<li>One unc corridor shard stopped on an out-of-memory error and was resumed with the same frozen command.</li>
</ul></div>"""
    out_dir = ROOT / "docs/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    h = out_dir / f"results_summary_{today}.html"
    pdf = out_dir / f"results_summary_{today}.pdf"
    for p in (h, pdf):
        if p.exists():
            sys.exit(f"Refusing to overwrite {p}")
    h.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>Results</title><style>{CSS}</style>"
                 f"</head><body>{head}{body}</body></html>", encoding="utf-8")
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    h.as_uri()], check=True, timeout=120)
    print(f"wrote {h}\nwrote {pdf}")


if __name__ == "__main__":
    main()
