#!/usr/bin/env bash
# Final test, run ONCE under the frozen protocol D040 (docs/decision_log.md; readable docs/drafts/D040_draft.md).
# Result: E033. Plan docs/superpowers/plans/2026-11-02-final-pipeline-and-test.md Task 7 (+ controller additions,
# .superpowers/sdd/2026-11-02-final-pipeline-and-test/task-7-brief.md).
# Launch detached (K031):  powershell -ExecutionPolicy Bypass -File scripts/start_final_test_window.ps1
# Check first (runs nothing, writes nothing):  DRY_RUN=1 bash scripts/run_final_test.sh
#
# Before launch (D040 rules 3 and Graph/Pairs rows): RAM copy test 0 flips / 12 min; the owner has built
# data/processed/graphs_A_ad_s0p5/test (precompute_graphs.py --final_test) and results/pairs/pairs_test.csv
# (make_pairs.py --split test --final_test ...) by hand. This runner only VERIFIES them.
#
# Stages, in order (each prints start / end time and duration):
#   0. val lean timing   corridor_p0 --mode timing --set val, base setting, graphs_A_ad_s0p5
#                        -> fp_timing_val_ad_s0p5_base_lean_timing.json (owner request; not part of D040)
#   1. preflight         ckpt sha256 + busy check (before stage 0); then test inputs: check_graphs on
#                        graphs_A_ad_s0p5 (bad 0, leaky 0, test 9741), fp_merge_graph_stats coverage ->
#                        graph_stats_test_combined.csv, pairs_test.csv exists; then the started marker
#   2. corridor          fp_test_ad_s0p5_{dist,base,safe,unc} (5 shards in parallel per run, runs sequential,
#                        keys oracle,px,sp_k1,grid_k1)
#   3. timing            fp_timing_test_ad_s0p5_{dist,base,safe,unc} (sequential, nothing else of this runner alive)
#   4. map metrics       bennu_threshold_metrics -> fp_test_bennu
#   5. readout           pipeline_readout -> fp_readout_test_settings (reference base, D042 drops)
# Every call that touches test data carries --final_test (corridor plan, timing, bennu); pipeline_readout has
# no such flag (it reads only the finished tables).
#
# Run once / resume (D040 rules 1-2):
#   - no started marker ($LOGS/fp_test_runner.started) and any $TABLES/fp_test_*, fp_timing_test_* or
#     fp_readout_test_* exists -> refuse (test outputs made outside this runner);
#   - no marker and none of them -> fresh start; the marker (timestamp, D040, ckpt sha256) is written once the
#     preflight has passed, right before the first test output;
#   - marker exists -> resume: finished work is skipped (same frozen commands):
#       corridor  shard whose <prefix>_test_shard<i>of5_per_pair.csv AND _meta.json exist (meta is written last;
#                 per_pair without meta, or meta without per_pair, stops the runner: inspect and remove by hand);
#       timing    <prefix>_timing.json exists;
#       bennu     all three <prefix>_{per_location.csv,summary.csv,meta.json} exist (a partial set stops);
#       readout   all four <out>_{summary.csv,per_location.csv,cost.csv,readout.json} exist (a partial set stops);
#       stats     graph_stats_test_combined.csv exists (fp_merge_graph_stats skipped);
#     check_graphs, the ckpt sha256 and the busy check run on every start.
# The val lean timing output (fp_timing_val_*) is not a test output and does not count for the guard.
# The runner stops at the first failing step and names the step and its log. A fix that needs a code change is
# a D040 amendment before the run continues.
#
# Env:
#   DRY_RUN=1  print every command in order with its run/skip decision and the guard / preflight state; run
#              nothing (no python, no lock, no marker, no log or table written). DRY_RUN must be 0 or 1.
#   FP_TEST_TABLES / FP_TEST_LOGS  table / log roots (defaults results/tables, results/logs). For tests only:
#              a real run (DRY_RUN=0) refuses non-default roots, so the D040 output names stay fixed.
set -u
set -o pipefail
cd "$(dirname "$0")/.." || exit 1

DRY_RUN=${DRY_RUN:-0}
case $DRY_RUN in 0|1) ;; *) echo "DRY_RUN must be 0 or 1 (got '$DRY_RUN'); not starting"; exit 1 ;; esac
TABLES_DEFAULT=results/tables
LOGS_DEFAULT=results/logs
TABLES=${FP_TEST_TABLES:-$TABLES_DEFAULT}
LOGS=${FP_TEST_LOGS:-$LOGS_DEFAULT}

# ------------------------------------------------------------------ frozen values (D040)
CKPT=checkpoints/cnn_recipe2_s42_best.pt
CKPT_SHA256=f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42
TEST_MANIFEST=data/processed/tile_manifest_physical_v3_test.csv
PAIRS=results/pairs/pairs_test.csv
GDIR=data/processed/graphs_A_ad_s0p5
GTAG=ad_s0p5
TEST_COUNT=9741
GSTATS="$GDIR/graph_stats_test_combined.csv"
KEYS=oracle,px,sp_k1,grid_k1
N=5
DROP="Canyon Walls_074900,Valleys_029246"
SETTINGS=(dist base safe unc)
TIMING_ARGS=(--timing_per_location 50 --repeats 3)
PY=(conda run --no-capture-output -n research python)

# ------------------------------------------------------------------ helpers (as scripts/run_final_pipeline_val.sh)
STAGE_LOG="$LOGS/fp_test_stage_times.log"
MARKER="$LOGS/fp_test_runner.started"
LOCK="$LOGS/fp_test_runner.lock"
RUN_T0=$(date +%s)
declare -a STAGE_SUMMARY=()
declare -a DRY_STOPS=()

ts () { date '+%Y-%m-%d %H:%M:%S'; }
hms () { local s=$1; printf '%dh%02dm%02ds' $((s / 3600)) $((s % 3600 / 60)) $((s % 60)); }
qcmd () {                 # print a command line, quoting args that need it
  local a out="" re='^[A-Za-z0-9_./=,:+@%-]+$'
  for a in "$@"; do
    if [[ $a =~ $re ]]; then out+="$a "; else out+="'${a//\'/\'\\\'\'}' "; fi
  done
  echo "${out% }"
}

stage_start () {          # stage_start <name>
  STAGE_NAME=$1; STAGE_T0=$(date +%s)
  echo "=== [$(ts)] START $STAGE_NAME"
}
stage_end () {            # stage_end [note]
  local d=$(( $(date +%s) - STAGE_T0 ))
  local line="$STAGE_NAME | $(hms $d) | ${d} s | ${1:-done}"
  echo "=== [$(ts)] END   $line"
  [ "$DRY_RUN" = "1" ] || echo "$(ts) | $line" >> "$STAGE_LOG"
  STAGE_SUMMARY+=("$line")
}
fail () {                 # fail <step> <log> <message>; DRY_RUN: record, print, return 1 (callers then return)
  if [ "$DRY_RUN" = "1" ]; then
    echo "!!! DRY_RUN: the real run would STOP here at step '$1': $3 (log $2)"
    DRY_STOPS+=("$1: $3")
    return 1
  fi
  echo "!!! [$(ts)] STOPPED at step '$1': $3"
  echo "!!! log: $2"
  echo "$(ts) | STOPPED | $1 | $3 | log $2" >> "$STAGE_LOG"
  exit 1
}
run_logged () {           # run_logged <step> <log> <cmd...>  (appends; never truncates a log)
  local step=$1 log=$2; shift 2
  if [ "$DRY_RUN" = "1" ]; then
    echo "    RUN  [$step] >> $log"
    echo "         $(qcmd "$@")"
    return 0
  fi
  echo "----- [$(ts)] $step: $*" >> "$log"
  "$@" >> "$log" 2>&1
  local rc=$?
  echo "----- [$(ts)] $step: exit $rc" >> "$log"
  [ $rc -eq 0 ] || fail "$step" "$log" "exit code $rc"
}
setting_args () {         # D046 / plan §0.3.3 (same mapping as the val runner)
  case $1 in
    dist) echo "--cost_family scale --cost_knob 0.5" ;;
    base) echo "--cost_family base --cost_knob 1.0" ;;
    safe) echo "--cost_family scale --cost_knob 4.0" ;;
    unc)  echo "--cost_family ucb_mc --cost_knob 1.0" ;;
    *) echo "unknown setting $1" >&2; exit 1 ;;
  esac
}
corr_prefix () { echo "$TABLES/fp_test_${GTAG}_$1"; }
timing_prefix () { echo "$TABLES/fp_timing_test_${GTAG}_$1"; }
VAL_LEAN_PREFIX="$TABLES/fp_timing_val_${GTAG}_base_lean"
BENNU_PREFIX="$TABLES/fp_test_bennu"
READOUT_PREFIX="$TABLES/fp_readout_test_settings"
test_outputs () {         # every existing test output under $TABLES (one path per line)
  local p
  for p in "$TABLES"/fp_test_* "$TABLES"/fp_timing_test_* "$TABLES"/fp_readout_test_*; do
    [ -e "$p" ] && echo "$p"
  done
  return 0
}
need_outputs () {         # need_outputs <step> <log> <file...>: after a 0 exit, every expected output must exist
  local step=$1 log=$2 f; shift 2
  [ "$DRY_RUN" = "1" ] && return 0
  for f in "$@"; do
    [ -f "$f" ] || fail "$step" "$log" "exit 0 but expected output $f is missing"
  done
}
partition_note () {       # partition_note <timing json>: corridor_p0's segment_only_check, shown, never judged
  local j=$1 flat re='"segment_only_check":\{"tiles":([0-9]+),"partition_equal_to_build_graph":([0-9]+)\}'
  [ -f "$j" ] || { echo "partition check: $j not found"; return 0; }
  flat=$(tr -d '\r\n\t ' < "$j")
  if [[ $flat =~ $re ]]; then echo "partition equal ${BASH_REMATCH[2]}/${BASH_REMATCH[1]}"
  else echo "partition check: segment_only_check not found in $j"; fi
}

# ------------------------------------------------------------------ stage bodies
val_lean_timing () {      # stage 0: owner request, not part of D040
  local prefix=$VAL_LEAN_PREFIX
  stage_start "val lean timing ${GTAG}_base"
  if [ -f "${prefix}_timing.json" ]; then
    echo "    SKIP ${prefix}_timing.json exists"
    stage_end "skipped (${prefix}_timing.json exists); $(partition_note "${prefix}_timing.json")"; return
  fi
  [ -f "$GDIR/fp_build_val.done" ] \
    || { fail "val lean timing" "-" "graph dir $GDIR has no fp_build_val.done (val graphs)"; stage_end "DRY_RUN: would stop"; return; }
  local log="$LOGS/fp_test_timing_val_${GTAG}_base_lean.log"
  # shellcheck disable=SC2046
  run_logged "val lean timing" "$log" "${PY[@]}" \
    scripts/corridor_p0.py --mode timing --set val --cnn_set recipe2 --graph_dir "$GDIR" \
    $(setting_args base) --setting_name base --out_prefix "$prefix" "${TIMING_ARGS[@]}"
  if [ "$DRY_RUN" = "1" ]; then
    echo "         then require ${prefix}_timing.{csv,json}; report segment_only_check (partition equal n/N) in the note"
    stage_end "DRY_RUN: would run"; return
  fi
  need_outputs "val lean timing" "$log" "${prefix}_timing.csv" "${prefix}_timing.json"
  stage_end "written ${prefix}_timing.json; $(partition_note "${prefix}_timing.json")"
}

corridor () {             # corridor <setting>
  local setting=$1 prefix
  prefix=$(corr_prefix "$setting")
  stage_start "corridor ${GTAG}_${setting}"
  local -a pids=() idx=() logs=()
  local i todo=0 f m half=0
  # a shard is done only if per_pair AND meta.json exist (corridor_p0 writes meta last); a per_pair without
  # meta (or a meta without per_pair) may be an interrupted write: stop before launching anything
  for i in $(seq 0 $((N - 1))); do
    f="${prefix}_test_shard${i}of${N}_per_pair.csv"; m="${prefix}_test_shard${i}of${N}_meta.json"
    if [ -f "$f" ] && [ ! -f "$m" ]; then
      fail "corridor ${GTAG}_${setting}" "$LOGS/fp_test_corridor_${GTAG}_${setting}_shard${i}.log" \
        "shard $i: $f exists without $m (per_pair without meta.json, possibly an interrupted write); inspect and remove by hand"
      half=1
    fi
    if [ ! -f "$f" ] && [ -f "$m" ]; then
      fail "corridor ${GTAG}_${setting}" "$LOGS/fp_test_corridor_${GTAG}_${setting}_shard${i}.log" \
        "shard $i: $m exists without $f; inspect and remove by hand"
      half=1
    fi
  done
  [ $half -eq 0 ] || { stage_end "DRY_RUN: would stop (half-written shard)"; return; }
  for i in $(seq 0 $((N - 1))); do
    f="${prefix}_test_shard${i}of${N}_per_pair.csv"; m="${prefix}_test_shard${i}of${N}_meta.json"
    if [ -f "$f" ] && [ -f "$m" ]; then
      echo "    SKIP ${GTAG}_${setting} shard $i (done: per_pair + meta.json)"
      continue
    fi
    local log="$LOGS/fp_test_corridor_${GTAG}_${setting}_shard${i}.log"
    # shellcheck disable=SC2046
    local -a cmd=("${PY[@]}" scripts/corridor_p0.py --mode plan --set test --final_test --cnn_set recipe2 \
      --graph_dir "$GDIR" --num_shards "$N" --shard_index "$i" --keys "$KEYS" $(setting_args "$setting") \
      --setting_name "$setting" --out_prefix "$prefix")
    todo=$((todo + 1))
    if [ "$DRY_RUN" = "1" ]; then
      echo "    RUN  [corridor ${GTAG}_${setting} shard $i, in parallel] >> $log"
      echo "         $(qcmd "${cmd[@]}")"
      continue
    fi
    ( echo "----- [$(ts)] corridor ${GTAG}_${setting} shard $i: ${cmd[*]}"
      "${cmd[@]}"
      rc=$?; echo "----- [$(ts)] exit $rc"; exit $rc ) >> "$log" 2>&1 &
    pids+=($!); idx+=("$i"); logs+=("$log")
  done
  if [ "$DRY_RUN" = "1" ]; then
    [ $todo -gt 0 ] && echo "    (then wait for all $todo shard(s); each must leave per_pair csv + meta.json)"
    stage_end "DRY_RUN: $todo shard(s) would run, $((N - todo)) skipped"; return
  fi
  local k failed="" flog=""
  for k in "${!pids[@]}"; do
    wait "${pids[$k]}" || { failed="$failed shard ${idx[$k]} (${logs[$k]})"; flog=${flog:-${logs[$k]}}; }
  done
  [ -z "$failed" ] || fail "corridor ${GTAG}_${setting}" "$flog" "failed:$failed"
  for i in $(seq 0 $((N - 1))); do
    [ -f "${prefix}_test_shard${i}of${N}_per_pair.csv" ] && [ -f "${prefix}_test_shard${i}of${N}_meta.json" ] \
      || fail "corridor ${GTAG}_${setting}" "-" "shard $i per_pair csv or meta.json missing after the run"
  done
  stage_end "$todo shard(s) run, $((N - todo)) skipped"
}

timing () {               # timing <setting>
  local setting=$1 prefix
  prefix=$(timing_prefix "$setting")
  stage_start "timing ${GTAG}_${setting}"
  if [ -f "${prefix}_timing.json" ]; then
    echo "    SKIP ${prefix}_timing.json exists"
    stage_end "skipped (${prefix}_timing.json exists); $(partition_note "${prefix}_timing.json")"; return
  fi
  local log="$LOGS/fp_test_timing_${GTAG}_${setting}.log"
  # shellcheck disable=SC2046
  run_logged "timing ${GTAG}_${setting}" "$log" "${PY[@]}" \
    scripts/corridor_p0.py --mode timing --set test --final_test --cnn_set recipe2 --graph_dir "$GDIR" \
    $(setting_args "$setting") --setting_name "$setting" --out_prefix "$prefix" "${TIMING_ARGS[@]}"
  if [ "$DRY_RUN" = "1" ]; then
    echo "         then require ${prefix}_timing.{csv,json}; report segment_only_check (partition equal n/N) in the note"
    stage_end "DRY_RUN: would run"; return
  fi
  need_outputs "timing ${GTAG}_${setting}" "$log" "${prefix}_timing.csv" "${prefix}_timing.json"
  stage_end "written ${prefix}_timing.json; $(partition_note "${prefix}_timing.json")"
}

bennu () {                # map metrics (D030 threshold metrics + per-location AUROC)
  local prefix=$BENNU_PREFIX n=0 s
  stage_start "map metrics bennu"
  for s in per_location.csv summary.csv meta.json; do [ -f "${prefix}_$s" ] && n=$((n + 1)); done
  if [ $n -eq 3 ]; then echo "    SKIP ${prefix}_* exist (3 of 3)"; stage_end "skipped (outputs exist)"; return; fi
  [ $n -eq 0 ] || { fail "map metrics bennu" "-" "partial outputs ${prefix}_* exist ($n of 3); inspect and remove them by hand"; stage_end "DRY_RUN: would stop"; return; }
  run_logged "map metrics bennu" "$LOGS/fp_test_bennu.log" "${PY[@]}" scripts/bennu_threshold_metrics.py \
    --final_test --ckpt "$CKPT" --manifest "$TEST_MANIFEST" --out_prefix "$prefix"
  if [ "$DRY_RUN" = "1" ]; then
    echo "         then require ${prefix}_{per_location.csv,summary.csv,meta.json}"
    stage_end "DRY_RUN: would run"; return
  fi
  need_outputs "map metrics bennu" "$LOGS/fp_test_bennu.log" \
    "${prefix}_per_location.csv" "${prefix}_summary.csv" "${prefix}_meta.json"
  stage_end "written ${prefix}_{per_location,summary}.csv + _meta.json"
}

readout () {              # readout <name> <reference> <runs> <graph_stats> <timing>
  local name=$1 ref=$2 runs=$3 gs=$4 tm=$5
  local out="$TABLES/fp_readout_test_${name}" n=0 s
  stage_start "readout $name"
  for s in summary.csv per_location.csv cost.csv readout.json; do [ -f "${out}_$s" ] && n=$((n + 1)); done
  if [ $n -eq 4 ]; then echo "    SKIP ${out}_* exist (4 of 4)"; stage_end "skipped (outputs exist)"; return; fi
  [ $n -eq 0 ] || { fail "readout $name" "-" "partial outputs ${out}_* exist ($n of 4); inspect and remove them by hand"; stage_end "DRY_RUN: would stop"; return; }
  run_logged "readout $name" "$LOGS/fp_test_readout_${name}.log" "${PY[@]}" scripts/pipeline_readout.py \
    --runs "$runs" --reference "$ref" --graph_stats "$gs" --timing "$tm" --split test \
    --drop_locations "$DROP" --out_prefix "$out" --n_boot 2000 --boot_seed 0
  if [ "$DRY_RUN" = "1" ]; then
    echo "         then require ${out}_{summary.csv,per_location.csv,cost.csv,readout.json}"
    stage_end "DRY_RUN: would run"; return
  fi
  need_outputs "readout $name" "$LOGS/fp_test_readout_${name}.log" \
    "${out}_summary.csv" "${out}_per_location.csv" "${out}_cost.csv" "${out}_readout.json"
  stage_end "written ${out}_{summary,per_location,cost}.csv + _readout.json"
}

# ------------------------------------------------------------------ run-once guard (before anything else)
[ "$DRY_RUN" = "1" ] && echo "DRY_RUN=1: printing the plan only; nothing is run or written"
echo "tables $TABLES  logs $LOGS"
mapfile -t EXISTING < <(test_outputs)
if [ -f "$MARKER" ]; then
  MODE=resume
  echo "run-once guard: started marker $MARKER exists -> RESUME (finished work is skipped). Marker:"
  sed 's/^/    | /' "$MARKER"
  if ! grep -q "sha256 $CKPT_SHA256" "$MARKER"; then
    echo "run-once guard: marker does not record ckpt sha256 $CKPT_SHA256; not the same frozen run"
    [ "$DRY_RUN" = "1" ] && DRY_STOPS+=("guard: marker without the frozen ckpt sha256") || exit 1
  fi
  echo "run-once guard: ${#EXISTING[@]} test output(s) already present"
elif [ ${#EXISTING[@]} -gt 0 ]; then
  MODE=refuse
  echo "run-once guard: no started marker ($MARKER) but ${#EXISTING[@]} test output(s) exist (made outside this runner):"
  printf '    %s\n' "${EXISTING[@]:0:10}"
  [ ${#EXISTING[@]} -gt 10 ] && echo "    ... and $(( ${#EXISTING[@]} - 10 )) more"
  if [ "$DRY_RUN" = "1" ]; then
    echo "!!! DRY_RUN: the real run would REFUSE to start here (listing the remaining plan anyway)"
    DRY_STOPS+=("guard: test outputs exist without a started marker")
  else
    echo "refusing to start (D040: run once). Inspect these files; see the run-once rules at the top of this script."
    exit 1
  fi
else
  MODE=fresh
  echo "run-once guard: no started marker, no test outputs -> FRESH start (marker written after the preflight)"
fi

if [ "$DRY_RUN" != "1" ] && { [ "$TABLES" != "$TABLES_DEFAULT" ] || [ "$LOGS" != "$LOGS_DEFAULT" ]; }; then
  echo "FP_TEST_TABLES / FP_TEST_LOGS are for tests only; a real run writes to $TABLES_DEFAULT and $LOGS_DEFAULT"
  echo "(got tables '$TABLES', logs '$LOGS'); not starting"
  exit 1
fi

if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  if [ "$DRY_RUN" = "1" ]; then
    echo "!!! DRY_RUN: another runner is alive (pid $(cat "$LOCK"), lock $LOCK); the real run would not start"
    DRY_STOPS+=("lock: another runner alive (pid $(cat "$LOCK"))")
  else
    echo "another runner is alive (pid $(cat "$LOCK"), lock $LOCK); not starting"; exit 1
  fi
fi
if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$LOGS" "$TABLES"
  echo $$ > "$LOCK"
  trap 'rm -f "$LOCK"' EXIT
fi

echo "final-test runner (D040 / E033) start $(ts)  mode=$MODE  shards=$N  DRY_RUN=$DRY_RUN"
[ "$DRY_RUN" = "1" ] || echo "$(ts) | runner start | mode=$MODE" >> "$STAGE_LOG"

# ------------------------------------------------------------------ preflight: checkpoint + busy (before stage 0)
PRE_LOG="$LOGS/fp_test_preflight.log"
stage_start "preflight ckpt + busy"
if [ -f "$CKPT" ]; then
  got=$(sha256sum "$CKPT" | cut -d' ' -f1)
  if [ "$got" = "$CKPT_SHA256" ]; then echo "    ok   $CKPT sha256 $got"
  else fail "preflight" "-" "$CKPT sha256 $got != $CKPT_SHA256"; fi
else
  fail "preflight" "-" "missing $CKPT"
fi
run_logged "busy check" "$PRE_LOG" "${PY[@]}" scripts/fp_busy_check.py
stage_end "$([ "$DRY_RUN" = "1" ] && echo "DRY_RUN: sha256 checked, busy check would run" || echo "ckpt sha256 ok; machine not busy")"

# ------------------------------------------------------------------ 0. val lean timing (owner request)
val_lean_timing

# ------------------------------------------------------------------ 1. preflight: test inputs (verify only)
stage_start "preflight test inputs"
[ -f "$TEST_MANIFEST" ] && echo "    ok   $TEST_MANIFEST exists" || fail "preflight test inputs" "-" "missing $TEST_MANIFEST"
if [ -d "$GDIR/test" ]; then
  if [ "$DRY_RUN" = "1" ]; then       # file listing only (no graph is read); the real run relies on check_graphs
    npt=$(find "$GDIR/test" -maxdepth 1 -name '*.pt' | wc -l | tr -d ' ')
    echo "    info $GDIR/test exists ($npt .pt files now; check_graphs needs $TEST_COUNT)"
    [ "$npt" = "$TEST_COUNT" ] \
      || fail "check_graphs $GTAG" "-" "$GDIR/test has $npt .pt files now, not $TEST_COUNT (build still running or incomplete?)"
  fi
else
  fail "preflight test inputs" "-" "missing test graph dir $GDIR/test (built by the owner, D040 Graph row)"
fi
CLOG="$LOGS/fp_test_check_graphs.log"
run_logged "check_graphs $GTAG" "$CLOG" "${PY[@]}" scripts/check_graphs.py "$GDIR"
if [ "$DRY_RUN" = "1" ]; then
  echo "         then require in $CLOG: 'bad: 0', 'use_target_for_slic not False: 0', counts with 'test': $TEST_COUNT"
else
  summary=$(tr -d '\r' < "$CLOG" | grep -E "^(counts:|bad:|use_target_for_slic not False:)" | tail -n 3)
  echo "$summary" | grep -qx "bad: 0" && echo "$summary" | grep -qx "use_target_for_slic not False: 0" \
    || fail "check_graphs $GTAG" "$CLOG" "check_graphs did not report 0 bad / 0 leaky"
  echo "$summary" | grep -E "^counts:" | grep -qE "'test': $TEST_COUNT[,}]" \
    || fail "check_graphs $GTAG" "$CLOG" "check_graphs test count is not $TEST_COUNT"
  echo "    ok   check_graphs: $(echo "$summary" | tr '\n' ' ')"
fi
# always run (every start): the one-graph-per-manifest-tile coverage check; fp_merge_graph_stats leaves an
# identical existing csv unchanged and refuses (exit != 0) when the existing csv has different content
[ -f "$GSTATS" ] && echo "    info $GSTATS exists; fp_merge_graph_stats still runs (coverage check; identical csv left unchanged, different csv refused)"
run_logged "merge stats $GTAG test" "$LOGS/fp_test_merge_stats.log" "${PY[@]}" scripts/fp_merge_graph_stats.py \
  --graph_dir "$GDIR" --split test --manifest "$TEST_MANIFEST" --out "$GSTATS"
need_outputs "merge stats $GTAG test" "$LOGS/fp_test_merge_stats.log" "$GSTATS"
[ -f "$PAIRS" ] && echo "    ok   $PAIRS exists" \
  || fail "preflight test inputs" "-" "missing $PAIRS (built by the owner, D040 Pairs row)"
stage_end "$([ "$DRY_RUN" = "1" ] && echo "DRY_RUN: listed" || echo "graphs ok; graph stats cover the manifest; pairs exist")"

# ------------------------------------------------------------------ started marker (first start only)
if [ "$MODE" = "fresh" ]; then
  mapfile -t EXISTING < <(test_outputs)
  if [ ${#EXISTING[@]} -gt 0 ]; then
    if [ "$DRY_RUN" = "1" ]; then DRY_STOPS+=("guard: test outputs appeared before the marker")
    else echo "test outputs appeared during the preflight (e.g. ${EXISTING[0]}); not writing the marker, stopping"; exit 1; fi
  fi
  if [ "$DRY_RUN" = "1" ]; then
    echo "    WRITE started marker $MARKER (timestamp, D040, ckpt sha256) -- DRY_RUN: not written"
  else
    { echo "started $(ts)"; echo "protocol D040 (frozen 2026-11-07), result E033"
      echo "cnn_ckpt $CKPT sha256 $CKPT_SHA256"; echo "pid $$ host $(hostname 2>/dev/null)"; } > "$MARKER" \
      || fail "marker" "-" "could not write $MARKER"
    grep -q "sha256 $CKPT_SHA256" "$MARKER" || fail "marker" "-" "$MARKER written but does not record the ckpt sha256"
    echo "wrote started marker $MARKER"
  fi
fi

# ------------------------------------------------------------------ 2. corridor  3. timing  4. map metrics
for st in "${SETTINGS[@]}"; do corridor "$st"; done
for st in "${SETTINGS[@]}"; do timing "$st"; done
bennu

# ------------------------------------------------------------------ 5. readout
RUNS= GS= TM=
for st in "${SETTINGS[@]}"; do
  RUNS+="${RUNS:+,}$st=$(corr_prefix "$st")"
  GS+="${GS:+,}$st=$GSTATS"
  TM+="${TM:+,}$st=$(timing_prefix "$st")_timing.json"
done
readout settings base "$RUNS" "$GS" "$TM"

TOTAL=$(( $(date +%s) - RUN_T0 ))
echo "final-test runner done $(ts), total $(hms $TOTAL)"
echo "stage | duration | seconds | note"
for l in "${STAGE_SUMMARY[@]}"; do echo "$l"; done
if [ "$DRY_RUN" = "1" ]; then
  if [ ${#DRY_STOPS[@]} -eq 0 ]; then echo "DRY_RUN: no stop found; nothing was run or written"
  else echo "DRY_RUN: the real run would stop/refuse at:"; printf '    %s\n' "${DRY_STOPS[@]}"
       echo "DRY_RUN: nothing was run or written"; fi
  exit 0
fi
echo "$(ts) | runner done | total $(hms $TOTAL) ($TOTAL s)" >> "$STAGE_LOG"
