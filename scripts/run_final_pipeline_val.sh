#!/usr/bin/env bash
# Final-pipeline val runs (D046; plan docs/superpowers/plans/2026-11-02-final-pipeline-and-test.md Task 5).
# Launch detached (K031):  powershell -ExecutionPolicy Bypass -File scripts/start_final_pipeline_val_window.ps1
#
# Stages, in order (each prints start / end time and duration):
#   1. graphs  data/processed/graphs_A_ad_s1p0/val (CNN A, budget 1.0, adaptive)
#   2. corridor fp_val_ad_s1p0_{dist,base,safe,unc} (5 shards in parallel per run, keys oracle,px,sp_k1,grid_k1)
#   3. for AD_SCALES: graphs graphs_A_ad_s<x>/val, then corridor fp_val_ad_s<x>_base
#   4. for UN_SCALES: graphs graphs_A_un_s<x>/val (--allocation uniform_matched), then corridor fp_val_un_s<x>_base
#   5. timing (corridor_p0 --mode timing, alone) for every graph dir with base, plus ad_s1p0 dist/safe/unc
#   6. readouts fp_readout_val_settings (reference base) and fp_readout_val_sweep (reference ad_s1p0), then
#      fp_readout_val_match_s<x> (ad_s<x> vs un_s<x>, reference ad_s<x>) for every scale x in both the
#      adaptive set (1p0 + AD_SCALES) and UN_SCALES (D046 AMENDMENT 1); a scale in only one set is skipped
#
# Concurrency: graph builds strictly sequential (GPU); the shards of ONE corridor run in parallel, then wait;
# runs sequential; timing runs sequential with nothing else of this runner alive. A second runner instance
# refuses to start (lock file with PID), and the runner refuses to start while another pipeline python job runs.
#
# Restart: just launch again. Finished work is skipped:
#   graph dir   <dir>/fp_build_val.done exists (written only after precompute finished, check_graphs reported
#               0 bad / 0 leaky, and fp_merge_graph_stats found one graph per manifest row); an unfinished
#               build resumes (precompute skips existing .pt files; its stats go to graph_stats_val_resume<n>.csv
#               and are merged into <dir>/graph_stats_val_combined.csv);
#   corridor    shard whose <prefix>_val_shard<i>of<N>_per_pair.csv AND _meta.json exist (meta is written last;
#               per_pair without meta, or meta without per_pair, stops the runner: inspect and remove by hand);
#   timing      <prefix>_timing.json exists;
#   readout     all four <out>_{summary.csv,per_location.csv,cost.csv,readout.json} exist (a partial set stops).
# The runner stops at the first failing step and names the step and its log.
#
# Env overrides:
#   AD_SCALES  adaptive scales after 1p0 (default "0p5 2p0 3p0 4p0"); 1p0 is always stage 1
#   UN_SCALES  uniform_matched scales (default "0p5 1p0 2p0 3p0 4p0")
#              (a dropped point is recorded as a D046 amendment BEFORE the stage would run)
#   SMOKE=1    smoke mode: smoke_* names everywhere, 7 corridor tiles in one shard, 7 timing tiles x 1 repeat,
#              graphs built only for those tiles (data/processed/smoke_runner_manifest_val.csv);
#   SMOKE_CLEAN=1 (with SMOKE=1 only) first deletes this runner's own smoke outputs (listed before removal):
#              data/processed/smoke_runner_graphs_A_*, data/processed/smoke_runner_manifest_val.csv,
#              results/tables/smoke_fp_{val,timing_val,readout_val}_*, results/logs/smoke_fp_val_*.log
set -u
set -o pipefail
cd "$(dirname "$0")/.."

SMOKE=${SMOKE:-0}
SMOKE_CLEAN=${SMOKE_CLEAN:-0}
AD_SCALES=${AD_SCALES:-"0p5 2p0 3p0 4p0"}
UN_SCALES=${UN_SCALES:-"0p5 1p0 2p0 3p0 4p0"}

CKPT=checkpoints/cnn_recipe2_s42_best.pt
CKPT_SHA256=f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42
VAL_MANIFEST=data/processed/tile_manifest_physical_v3_val.csv
KEYS=oracle,px,sp_k1,grid_k1
DROP="Canyon Walls_059382"
PY=(conda run --no-capture-output -n research python)
TABLES=results/tables
LOGS=results/logs

if [ "$SMOKE" = "1" ]; then
  S=smoke_
  GRAPH_ROOT=data/processed/smoke_runner_graphs_A_
  MANIFEST=data/processed/smoke_runner_manifest_val.csv
  N=1
  PLAN_EXTRA=(--max_tiles 7)
  TIMING_EXTRA=(--max_tiles 7 --repeats 1 --timing_per_location 1)
else
  S=
  GRAPH_ROOT=data/processed/graphs_A_
  MANIFEST=$VAL_MANIFEST
  N=5
  PLAN_EXTRA=()
  TIMING_EXTRA=(--timing_per_location 50 --repeats 3)
fi
if [ "$SMOKE_CLEAN" = "1" ] && [ "$SMOKE" != "1" ]; then
  echo "SMOKE_CLEAN=1 needs SMOKE=1 (it only removes smoke outputs)"; exit 1
fi

# ------------------------------------------------------------------ helpers
STAGE_LOG="$LOGS/${S}fp_val_stage_times.log"
RUN_T0=$(date +%s)
declare -a STAGE_SUMMARY=()

ts () { date '+%Y-%m-%d %H:%M:%S'; }
hms () { local s=$1; printf '%dh%02dm%02ds' $((s / 3600)) $((s % 3600 / 60)) $((s % 60)); }

stage_start () {          # stage_start <name>
  STAGE_NAME=$1; STAGE_T0=$(date +%s)
  echo "=== [$(ts)] START $STAGE_NAME"
}
stage_end () {            # stage_end [note]
  local d=$(( $(date +%s) - STAGE_T0 ))
  local line="$STAGE_NAME | $(hms $d) | ${d} s | ${1:-done}"
  echo "=== [$(ts)] END   $line"
  echo "$(ts) | $line" >> "$STAGE_LOG"
  STAGE_SUMMARY+=("$line")
}
fail () {                 # fail <step> <log> <message>
  echo "!!! [$(ts)] STOPPED at step '$1': $3"
  echo "!!! log: $2"
  echo "$(ts) | STOPPED | $1 | $3 | log $2" >> "$STAGE_LOG"
  exit 1
}
run_logged () {           # run_logged <step> <log> <cmd...>  (appends; never truncates a log)
  local step=$1 log=$2; shift 2
  echo "----- [$(ts)] $step: $*" >> "$log"
  "$@" >> "$log" 2>&1
  local rc=$?
  echo "----- [$(ts)] $step: exit $rc" >> "$log"
  [ $rc -eq 0 ] || fail "$step" "$log" "exit code $rc"
}
scale_of () {             # 0p5 -> 0.5
  [[ $1 =~ ^[0-9]+p[0-9]+$ ]] || { echo "bad scale tag '$1' (expected e.g. 0p5, 2p0)" >&2; exit 1; }
  echo "${1/p/.}"
}
setting_args () {         # D046 / plan §0.3.3
  case $1 in
    dist) echo "--cost_family scale --cost_knob 0.5" ;;
    base) echo "--cost_family base --cost_knob 1.0" ;;
    safe) echo "--cost_family scale --cost_knob 4.0" ;;
    unc)  echo "--cost_family ucb_mc --cost_knob 1.0" ;;
    *) echo "unknown setting $1" >&2; exit 1 ;;
  esac
}
gdir_of () { echo "${GRAPH_ROOT}$1"; }
corr_prefix () { echo "$TABLES/${S}fp_val_$1_$2"; }
timing_prefix () { echo "$TABLES/${S}fp_timing_val_$1_$2"; }
stats_of () { echo "$(gdir_of "$1")/graph_stats_val_combined.csv"; }

# ------------------------------------------------------------------ stage bodies
build_graphs () {         # build_graphs <ad|un> <scale tag>
  local alloc_tag=$1 stag=$2 tag="$1_s$2" scale allocation
  scale=$(scale_of "$stag") || exit 1
  case $alloc_tag in ad) allocation=adaptive ;; un) allocation=uniform_matched ;; *) exit 1 ;; esac
  local gdir; gdir=$(gdir_of "$tag")
  local marker="$gdir/fp_build_val.done"
  stage_start "graphs $tag"
  if [ -f "$marker" ]; then stage_end "skipped (marker $marker)"; return; fi
  local log="$LOGS/${S}fp_val_graphs_${tag}.log"
  run_logged "graphs $tag" "$log" "${PY[@]}" scripts/precompute_graphs.py --cnn_ckpt "$CKPT" \
    --manifest "$MANIFEST" --split val --out_dir "$gdir" --stats_csv "$gdir/graph_stats_val.csv" \
    --budget_scale "$scale" --allocation "$allocation" --device cuda
  local clog="$LOGS/${S}fp_val_check_graphs_${tag}.log"
  run_logged "check_graphs $tag" "$clog" "${PY[@]}" scripts/check_graphs.py "$gdir"
  local summary
  summary=$(tr -d '\r' < "$clog" | grep -E "^(counts:|bad:|use_target_for_slic not False:)" | tail -n 3)
  echo "$summary" | grep -qx "bad: 0" && echo "$summary" | grep -qx "use_target_for_slic not False: 0" \
    || fail "check_graphs $tag" "$clog" "check_graphs did not report 0 bad / 0 leaky"
  run_logged "merge stats $tag" "$LOGS/${S}fp_val_merge_stats_${tag}.log" "${PY[@]}" \
    scripts/fp_merge_graph_stats.py --graph_dir "$gdir" --split val --manifest "$MANIFEST" --out "$(stats_of "$tag")"
  { echo "finished $(ts)"; echo "cnn_ckpt $CKPT sha256 $CKPT_SHA256"; echo "manifest $MANIFEST";
    echo "budget_scale $scale allocation $allocation"; echo "$summary"; } > "$marker"
  echo "check_graphs $tag: $(echo "$summary" | tr '\n' ' ')"
  stage_end "built; $(echo "$summary" | tr '\n' ' ')"
}

corridor () {             # corridor <tag> <setting>
  local tag=$1 setting=$2 prefix gdir
  prefix=$(corr_prefix "$tag" "$setting"); gdir=$(gdir_of "$tag")
  stage_start "corridor ${tag}_${setting}"
  [ -f "$gdir/fp_build_val.done" ] || fail "corridor ${tag}_${setting}" "-" "graph dir $gdir has no fp_build_val.done"
  local -a pids=() idx=() logs=()
  local i todo=0 f m
  # a shard is done only if per_pair AND meta.json exist (corridor_p0 writes meta last); a per_pair without
  # meta (or a meta without per_pair) may be an interrupted write: stop before launching anything
  for i in $(seq 0 $((N - 1))); do
    f="${prefix}_val_shard${i}of${N}_per_pair.csv"; m="${prefix}_val_shard${i}of${N}_meta.json"
    if [ -f "$f" ] && [ ! -f "$m" ]; then
      fail "corridor ${tag}_${setting}" "$LOGS/${S}fp_val_corridor_${tag}_${setting}_shard${i}.log" \
        "shard $i: $f exists without $m (per_pair without meta.json, possibly an interrupted write); inspect and remove by hand"
    fi
    if [ ! -f "$f" ] && [ -f "$m" ]; then
      fail "corridor ${tag}_${setting}" "$LOGS/${S}fp_val_corridor_${tag}_${setting}_shard${i}.log" \
        "shard $i: $m exists without $f; inspect and remove by hand"
    fi
  done
  for i in $(seq 0 $((N - 1))); do
    f="${prefix}_val_shard${i}of${N}_per_pair.csv"; m="${prefix}_val_shard${i}of${N}_meta.json"
    if [ -f "$f" ] && [ -f "$m" ]; then
      echo "skip ${tag}_${setting} shard $i (done: per_pair + meta.json)"
      continue
    fi
    local log="$LOGS/${S}fp_val_corridor_${tag}_${setting}_shard${i}.log"
    # shellcheck disable=SC2046
    ( echo "----- [$(ts)] corridor ${tag}_${setting} shard $i"
      "${PY[@]}" scripts/corridor_p0.py --mode plan --set val --cnn_set recipe2 --graph_dir "$gdir" \
        --num_shards $N --shard_index "$i" --keys $KEYS $(setting_args "$setting") --setting_name "$setting" \
        --out_prefix "$prefix" "${PLAN_EXTRA[@]}"
      rc=$?; echo "----- [$(ts)] exit $rc"; exit $rc ) >> "$log" 2>&1 &
    pids+=($!); idx+=("$i"); logs+=("$log"); todo=$((todo + 1))
  done
  local k failed="" flog=""
  for k in "${!pids[@]}"; do
    wait "${pids[$k]}" || { failed="$failed shard ${idx[$k]} (${logs[$k]})"; flog=${flog:-${logs[$k]}}; }
  done
  [ -z "$failed" ] || fail "corridor ${tag}_${setting}" "$flog" "failed:$failed"
  for i in $(seq 0 $((N - 1))); do
    [ -f "${prefix}_val_shard${i}of${N}_per_pair.csv" ] && [ -f "${prefix}_val_shard${i}of${N}_meta.json" ] \
      || fail "corridor ${tag}_${setting}" "-" "shard $i per_pair csv or meta.json missing after the run"
  done
  stage_end "$todo shard(s) run, $((N - todo)) skipped"
}

timing () {               # timing <tag> <setting>
  local tag=$1 setting=$2 prefix gdir
  prefix=$(timing_prefix "$tag" "$setting"); gdir=$(gdir_of "$tag")
  stage_start "timing ${tag}_${setting}"
  if [ -f "${prefix}_timing.json" ]; then stage_end "skipped (${prefix}_timing.json exists)"; return; fi
  [ -f "$gdir/fp_build_val.done" ] || fail "timing ${tag}_${setting}" "-" "graph dir $gdir has no fp_build_val.done"
  # shellcheck disable=SC2046
  run_logged "timing ${tag}_${setting}" "$LOGS/${S}fp_val_timing_${tag}_${setting}.log" "${PY[@]}" \
    scripts/corridor_p0.py --mode timing --set val --cnn_set recipe2 --graph_dir "$gdir" \
    $(setting_args "$setting") --setting_name "$setting" --out_prefix "$prefix" "${TIMING_EXTRA[@]}"
  stage_end "written ${prefix}_timing.json"
}

readout () {              # readout <name> <reference> <runs> <graph_stats> <timing>
  local name=$1 ref=$2 runs=$3 gs=$4 tm=$5
  local out="$TABLES/${S}fp_readout_val_${name}" n=0 s
  stage_start "readout $name"
  for s in summary.csv per_location.csv cost.csv readout.json; do [ -f "${out}_$s" ] && n=$((n + 1)); done
  if [ $n -eq 4 ]; then stage_end "skipped (outputs exist)"; return; fi
  [ $n -eq 0 ] || fail "readout $name" "-" "partial outputs ${out}_* exist ($n of 4); inspect and remove them by hand"
  run_logged "readout $name" "$LOGS/${S}fp_val_readout_${name}.log" "${PY[@]}" scripts/pipeline_readout.py \
    --runs "$runs" --reference "$ref" --graph_stats "$gs" --timing "$tm" --split val \
    --drop_locations "$DROP" --out_prefix "$out" --n_boot 2000 --boot_seed 0
  stage_end "written ${out}_{summary,per_location,cost}.csv + _readout.json"
}

# ------------------------------------------------------------------ pre-flight
mkdir -p "$LOGS" "$TABLES"
LOCK="$LOGS/${S}fp_val_runner.lock"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  echo "another runner is alive (pid $(cat "$LOCK"), lock $LOCK); not starting"; exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

if [ "$SMOKE_CLEAN" = "1" ]; then
  echo "SMOKE_CLEAN: removing this runner's previous smoke outputs:"
  for p in data/processed/smoke_runner_graphs_A_* data/processed/smoke_runner_manifest_val.csv \
           "$TABLES"/smoke_fp_val_* "$TABLES"/smoke_fp_timing_val_* "$TABLES"/smoke_fp_readout_val_* \
           "$LOGS"/smoke_fp_val_*.log; do
    [ -e "$p" ] || continue
    case "$p" in *smoke_runner_*|*smoke_fp_val_*|*smoke_fp_timing_val_*|*smoke_fp_readout_val_*) ;;
      *) echo "refusing to remove $p"; exit 1 ;; esac
    echo "  rm -r $p"; rm -r -- "$p" || { echo "could not remove $p"; exit 1; }
  done
fi

echo "final-pipeline val runner start $(ts)  SMOKE=$SMOKE  AD_SCALES='$AD_SCALES'  UN_SCALES='$UN_SCALES'  shards=$N"
echo "$(ts) | runner start | SMOKE=$SMOKE AD_SCALES='$AD_SCALES' UN_SCALES='$UN_SCALES'" >> "$STAGE_LOG"

PRE_LOG="$LOGS/${S}fp_val_preflight.log"
stage_start "preflight"
[ -f "$CKPT" ] || fail "preflight" "-" "missing $CKPT"
got=$(sha256sum "$CKPT" | cut -d' ' -f1)
[ "$got" = "$CKPT_SHA256" ] || fail "preflight" "-" "$CKPT sha256 $got != $CKPT_SHA256"
run_logged "busy check" "$PRE_LOG" "${PY[@]}" scripts/fp_busy_check.py
if [ "$SMOKE" = "1" ]; then
  run_logged "smoke manifest" "$PRE_LOG" "${PY[@]}" scripts/fp_smoke_manifest.py --set val --out "$MANIFEST" \
    --corridor_max_tiles 7 --num_shards 1 --shard_index 0 --timing_per_location 1 --timing_max_tiles 7
fi
[ -f "$MANIFEST" ] || fail "preflight" "-" "missing manifest $MANIFEST"
stage_end "ckpt sha256 ok; machine not busy"

AD_LIST=()
for s in $AD_SCALES; do
  scale_of "$s" > /dev/null || exit 1
  if [ "$s" = "1p0" ]; then echo "AD_SCALES: 1p0 is stage 1 already; ignored here"; continue; fi
  AD_LIST+=("$s")
done
UN_LIST=()
for s in $UN_SCALES; do scale_of "$s" > /dev/null || exit 1; UN_LIST+=("$s"); done

# ------------------------------------------------------------------ stages
build_graphs ad 1p0                                           # 1
for st in dist base safe unc; do corridor ad_s1p0 "$st"; done # 2
for s in "${AD_LIST[@]}"; do build_graphs ad "$s"; corridor "ad_s$s" base; done   # 3
for s in "${UN_LIST[@]}"; do build_graphs un "$s"; corridor "un_s$s" base; done   # 4

SWEEP_TAGS=(ad_s1p0)                                          # 5
for s in "${AD_LIST[@]}"; do SWEEP_TAGS+=("ad_s$s"); done
for s in "${UN_LIST[@]}"; do SWEEP_TAGS+=("un_s$s"); done
for t in "${SWEEP_TAGS[@]}"; do timing "$t" base; done
for st in dist safe unc; do timing ad_s1p0 "$st"; done

RUNS= GS= TM=                                                 # 6
for st in dist base safe unc; do
  RUNS+="${RUNS:+,}$st=$(corr_prefix ad_s1p0 "$st")"
  GS+="${GS:+,}$st=$(stats_of ad_s1p0)"
  TM+="${TM:+,}$st=$(timing_prefix ad_s1p0 "$st")_timing.json"
done
readout settings base "$RUNS" "$GS" "$TM"
RUNS= GS= TM=
for t in "${SWEEP_TAGS[@]}"; do
  RUNS+="${RUNS:+,}$t=$(corr_prefix "$t" base)"
  GS+="${GS:+,}$t=$(stats_of "$t")"
  TM+="${TM:+,}$t=$(timing_prefix "$t" base)_timing.json"
done
readout sweep ad_s1p0 "$RUNS" "$GS" "$TM"

# matched-scale readouts (D046 AMENDMENT 1): un_s<x> vs ad_s<x> at the same scale, reference ad_s<x>,
# one per scale tag in both the adaptive set (1p0 + AD_SCALES) and UN_SCALES; other tags are skipped
in_list () { local x=$1 e; shift; for e in "$@"; do [ "$e" = "$x" ] && return 0; done; return 1; }
AD_ALL=(1p0 "${AD_LIST[@]}")
mapfile -t MATCH_TAGS < <(printf '%s\n' "${AD_ALL[@]}" "${UN_LIST[@]}" | sort -t p -k1,1n -k2,2n | uniq)
for s in "${MATCH_TAGS[@]}"; do
  if in_list "$s" "${AD_ALL[@]}" && in_list "$s" "${UN_LIST[@]}"; then
    readout "match_s$s" "ad_s$s" "ad_s$s=$(corr_prefix "ad_s$s" base),un_s$s=$(corr_prefix "un_s$s" base)" \
      "ad_s$s=$(stats_of "ad_s$s"),un_s$s=$(stats_of "un_s$s")" \
      "ad_s$s=$(timing_prefix "ad_s$s" base)_timing.json,un_s$s=$(timing_prefix "un_s$s" base)_timing.json"
  else
    stage_start "readout match_s$s"
    stage_end "skipped (scale $s not in both the adaptive set '${AD_ALL[*]}' and UN_SCALES '${UN_LIST[*]}')"
  fi
done

TOTAL=$(( $(date +%s) - RUN_T0 ))
echo "final-pipeline val runner done $(ts), total $(hms $TOTAL)"
echo "stage | duration | seconds | note"
for l in "${STAGE_SUMMARY[@]}"; do echo "$l"; done
echo "$(ts) | runner done | total $(hms $TOTAL) ($TOTAL s)" >> "$STAGE_LOG"
