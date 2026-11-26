#!/usr/bin/env bash
# cnn native val pipeline (plan 2026-11-08-cnn-native, Task 6; result id E050).
# Launch detached (K031):  powershell -ExecutionPolicy Bypass -File scripts/start_native_val_window.ps1
# Check first (runs nothing, writes nothing):  DRY_RUN=1 bash scripts/run_native_val.sh
#
# GATE (stage 0), checked before anything else, exit 3 if not met:
#   results/tables/cnn_native_val_decision.json must say "verdict": "accept_new_cnn" and "smoke": false
#   (written by scripts/eval_cnn_compare.py --tie_margin 0 --new_image_manifest ...; its "smoke" is true
#   for a partial / --smoke run). Then: busy check + lock, then checkpoints/cnn_native_s42_best.pt must exist
#   (its sha256 is recorded in the stage log), then every input of A and of the native run must exist.
#
# Stages, in order (each prints start / end time and duration; each is skipped if its outputs exist):
#   1. graphs      data/processed/graphs_N_ad_s0p5/val (cnn native, adaptive, budget 0.5), check_graphs (0 bad /
#                  0 leaky), fp_merge_graph_stats -> graph_stats_val_combined.csv, then marker fp_build_val.done
#   2. corridor    corridor_p0 --mode plan --set val --cnn_set native, 5 shards in parallel, base cost, keys
#                  oracle,px,sp_k1,grid_k1 -> results/tables/fp_val_native_ad_s0p5_base_*
#   3. timing      corridor_p0 --mode timing (alone) -> results/tables/fp_timing_val_native_ad_s0p5_base_timing.json
#   4. threshold   bennu_threshold_metrics.py for A and for cnn native (p >= 0.5, val)
#   5. readout     pipeline_readout.py native vs A (A = existing fp_val_ad_s0p5_base + lean timing),
#                  dropping Canyon Walls_059382
# Test split: never. This runner has no test path; no test flag appears anywhere in it.
#
# Restart: launch again. Finished work is skipped:
#   graphs      <dir>/fp_build_val.done exists (an unfinished build resumes: precompute skips existing .pt)
#   corridor    shard done = <prefix>_val_shard<i>of<N>_per_pair.csv AND _meta.json (meta last); one without the
#               other stops the runner (inspect and remove by hand)
#   timing      <prefix>_timing.json exists
#   threshold   <prefix>_{per_location.csv,summary.csv,meta.json} all exist (a partial set stops)
#   readout     <out>_{summary.csv,per_location.csv,cost.csv,readout.json} all exist (a partial set stops)
# The runner stops at the first failing step and names the step and its log.
#
# Env:
#   DRY_RUN=1  print every command with its run/skip decision and the gate state; run nothing (no python,
#              no lock, no marker, no log or table written). Must be 0 or 1.
#   SMOKE=1    7 tiles; every output name (graph dir, tables, logs, lock, manifest) carries a smoke_ prefix, so
#              nothing collides with a real output; corridor --max_tiles 7 --num_shards 1, timing
#              --timing_per_location 1 --repeats 1 --max_tiles 7. Still needs the gate.
#   (SMOKE=1 also skips stage 5, the readout: 7 tiles cannot be paired with A's full run.)
#   FN_DECISION=<path>  overrides the decision path. For tests only: a real run (DRY_RUN=0, SMOKE=0) refuses
#              a non-default path.
# Logs: results/logs/native_val_*.log, results/logs/native_val_stage_times.log (console copy by the launcher:
# results/logs/native_val_runner.console.log).
set -u
set -o pipefail
cd "$(dirname "$0")/.."

DRY_RUN=${DRY_RUN:-0}
SMOKE=${SMOKE:-0}
case $DRY_RUN in 0|1) ;; *) echo "DRY_RUN must be 0 or 1 (got '$DRY_RUN'); not starting"; exit 1 ;; esac
case $SMOKE in 0|1) ;; *) echo "SMOKE must be 0 or 1 (got '$SMOKE'); not starting"; exit 1 ;; esac

DECISION_DEFAULT=results/tables/cnn_native_val_decision.json
DECISION=${FN_DECISION:-$DECISION_DEFAULT}
if [ "$DRY_RUN" != "1" ] && [ "$SMOKE" != "1" ] && [ "$DECISION" != "$DECISION_DEFAULT" ]; then
  echo "FN_DECISION is for tests only; a real run reads $DECISION_DEFAULT (got '$DECISION'); not starting"; exit 1
fi

if [ -n "${FN_OUT_ROOT:-}" ] && [ "$DRY_RUN" != "1" ]; then
  echo "FN_OUT_ROOT is for DRY_RUN tests only; not starting"; exit 1
fi

NCKPT=checkpoints/cnn_native_s42_best.pt
ACKPT=checkpoints/cnn_recipe2_s42_best.pt
VAL_MANIFEST=data/processed/tile_manifest_physical_v3_val.csv
NATIVE_MANIFEST=data/processed/tile_manifest_physical_v3_val_native2.csv
A_PER_LOC=results/tables/cnn_recipe2_val_per_location.csv
N_PER_LOC=results/tables/cnn_native_val_per_location.csv
A_RUN=results/tables/fp_val_ad_s0p5_base
A_STATS=data/processed/graphs_A_ad_s0p5/graph_stats_val_combined.csv
A_TIMING=results/tables/fp_timing_val_ad_s0p5_base_lean_timing.json
KEYS=oracle,px,sp_k1,grid_k1
DROP="Canyon Walls_059382"
PY=(conda run --no-capture-output -n research python)
TABLES=${FN_OUT_ROOT:+$FN_OUT_ROOT/}results/tables
LOGS=results/logs

if [ "$SMOKE" = "1" ]; then
  S=smoke_
  MANIFEST=data/processed/smoke_native_manifest_val.csv
  N=1
  PLAN_EXTRA=(--max_tiles 7)
  TIMING_EXTRA=(--max_tiles 7 --repeats 1 --timing_per_location 1)
  BENNU_EXTRA=(--max_tiles 7)
else
  S=
  MANIFEST=$VAL_MANIFEST
  N=5
  PLAN_EXTRA=()
  TIMING_EXTRA=(--timing_per_location 50 --repeats 3)
  BENNU_EXTRA=()
fi
GDIR=${FN_OUT_ROOT:+$FN_OUT_ROOT/}data/processed/${S}graphs_N_ad_s0p5
GSTATS=$GDIR/graph_stats_val_combined.csv
CORR_PREFIX=$TABLES/${S}fp_val_native_ad_s0p5_base
TIMING_PREFIX=$TABLES/${S}fp_timing_val_native_ad_s0p5_base
BENNU_A=$TABLES/${S}bennu_threshold_val_A
BENNU_N=$TABLES/${S}bennu_threshold_val_native
READOUT=$TABLES/${S}fp_readout_val_native_vs_A
STAGE_LOG="$LOGS/${S}native_val_stage_times.log"
LOCK="$LOGS/${S}native_val_runner.lock"
RUN_T0=$(date +%s)
declare -a STAGE_SUMMARY=()
declare -a DRY_STOPS=()

# ------------------------------------------------------------------ helpers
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
  if [ "$DRY_RUN" = "1" ]; then echo "    RUN  $(qcmd "$@")"; return 0; fi
  echo "----- [$(ts)] $step: $*" >> "$log"
  "$@" >> "$log" 2>&1
  local rc=$?
  echo "----- [$(ts)] $step: exit $rc" >> "$log"
  [ $rc -eq 0 ] || fail "$step" "$log" "exit code $rc"
}
need_file () {            # need_file <step> <path>; refuses up front (DRY_RUN: warns)
  [ -f "$2" ] && return 0
  if [ "$DRY_RUN" = "1" ]; then
    echo "!!! DRY_RUN: missing input $2 (the real run would refuse to start)"
    DRY_STOPS+=("preflight: missing $2")
    return 0
  fi
  fail "$1" "-" "missing input $2"
}
need_outputs () {         # need_outputs <step> <log> <paths...>  (after a real run)
  local step=$1 log=$2 f; shift 2
  for f in "$@"; do [ -f "$f" ] || fail "$step" "$log" "expected output $f missing after the run"; done
}
count_files () {          # count_files <paths...> -> how many exist
  local n=0 f
  for f in "$@"; do [ -f "$f" ] && n=$((n + 1)); done
  echo $n
}

# ------------------------------------------------------------------ stage 0: gate
[ "$DRY_RUN" = "1" ] && echo "DRY_RUN=1: printing the plan only; nothing is run or written"
echo "cnn native val runner  SMOKE=$SMOKE  decision $DECISION"
if [ ! -f "$DECISION" ]; then
  echo "GATE: no decision file $DECISION; the native val pipeline runs only after the cnn native comparison said accept_new_cnn"
  exit 3
fi
# top-level keys of the eval_cnn_compare decision json (indent=2, one key per line); no python needed
dec_text=$(tr -d '\r' < "$DECISION")
VERDICT=$(echo "$dec_text" | sed -n 's/^  "verdict": *"\([^"]*\)".*$/\1/p' | head -n 1)
SMOKE_FLAG=$(echo "$dec_text" | sed -n 's/^  "smoke": *\(true\|false\).*$/\1/p' | head -n 1)
if [ -z "$VERDICT" ]; then
  # compact / unindented json: fall back to a single-line scan
  one=$(echo "$dec_text" | tr -d '\n')
  VERDICT=$(echo "$one" | sed -n 's/.*"verdict": *"\([^"]*\)".*/\1/p')
  SMOKE_FLAG=$(echo "$one" | sed -n 's/.*"smoke": *\(true\|false\).*/\1/p')
fi
VERDICT=${VERDICT:-"<missing>"}
SMOKE_FLAG=${SMOKE_FLAG:-"<missing>"}
echo "GATE: decision file $DECISION  verdict=$VERDICT  smoke=$SMOKE_FLAG"
if [ "$VERDICT" != "accept_new_cnn" ] || [ "$SMOKE_FLAG" != "false" ]; then
  echo "GATE: refused (needs verdict accept_new_cnn and smoke false); got verdict=$VERDICT smoke=$SMOKE_FLAG"
  exit 3
fi
# D048: the decision must be the real native-vs-A comparison: new_ckpt is the native best checkpoint,
# tie_margin 0 (both top-level keys of the decision json), and the sibling _meta.json exists.
NATIVE_BEST=checkpoints/cnn_native_s42_best.pt
if [ -z "${one:-}" ]; then one=$(echo "$dec_text" | tr -d '\n'); fi
NEW_CKPT=$(echo "$one" | sed -n 's/.*"new_ckpt": *"\([^"]*\)".*/\1/p')
TIE_MARGIN=$(echo "$one" | sed -n 's/.*"tie_margin": *\([-0-9.eE+]*\).*/\1/p')
NEW_CKPT_N=$(echo "$NEW_CKPT" | tr '\\' '/' | tr -s '/')     # JSON-escaped or plain backslashes -> /
META_FILE=${DECISION%_decision.json}_meta.json
GATE_ERR=""
case "/$NEW_CKPT_N" in
  */"$NATIVE_BEST") ;;
  *) GATE_ERR="new_ckpt is '${NEW_CKPT:-<missing>}', needs $NATIVE_BEST" ;;
esac
case "$TIE_MARGIN" in
  0|0.0|0.00) ;;
  *) GATE_ERR="${GATE_ERR:+$GATE_ERR; }tie_margin is '${TIE_MARGIN:-<missing>}', needs 0" ;;
esac
if [ "$META_FILE" = "$DECISION" ] || [ ! -f "$META_FILE" ]; then
  GATE_ERR="${GATE_ERR:+$GATE_ERR; }comparison meta file missing ($META_FILE; decision file must be named *_decision.json)"
fi
if [ -n "$GATE_ERR" ]; then
  echo "GATE: refused ($GATE_ERR)"
  exit 3
fi
echo "GATE: open"

if [ "$DRY_RUN" = "1" ]; then
  echo "busy check: not run in DRY_RUN (the real run executes scripts/fp_busy_check.py)"
  if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "!!! DRY_RUN: another runner is alive (pid $(cat "$LOCK"), lock $LOCK); the real run would not start"
    DRY_STOPS+=("lock: another runner alive (pid $(cat "$LOCK"))")
  else
    echo "lock: free ($LOCK)"
  fi
else
  mkdir -p "$LOGS" "$TABLES"
  if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "another runner is alive (pid $(cat "$LOCK"), lock $LOCK); not starting"; exit 1
  fi
  PRE_LOG="$LOGS/${S}native_val_preflight.log"
  run_logged "busy check" "$PRE_LOG" "${PY[@]}" scripts/fp_busy_check.py || exit 1
  echo $$ > "$LOCK"
  trap 'rm -f "$LOCK"' EXIT
  echo "$(ts) | runner start | SMOKE=$SMOKE decision $DECISION verdict $VERDICT" >> "$STAGE_LOG"
fi

CKPT_SHA=missing
if [ -f "$NCKPT" ]; then
  CKPT_SHA=$(sha256sum "$NCKPT" | cut -d' ' -f1)
  echo "ckpt $NCKPT sha256 $CKPT_SHA"
  [ "$DRY_RUN" = "1" ] || echo "$(ts) | ckpt $NCKPT sha256 $CKPT_SHA" >> "$STAGE_LOG"
else
  need_file "gate" "$NCKPT"
fi
# every input of A and of the native run (a real run refuses up front when one is missing)
for f in "$ACKPT" "$VAL_MANIFEST" "$NATIVE_MANIFEST" "$A_PER_LOC" "$N_PER_LOC" "$A_STATS" "$A_TIMING"; do
  need_file "preflight" "$f"
done
for i in 0 1 2 3 4; do
  need_file "preflight" "${A_RUN}_val_shard${i}of5_per_pair.csv"
  need_file "preflight" "${A_RUN}_val_shard${i}of5_meta.json"
done

# ------------------------------------------------------------------ stage bodies
build_graphs () {
  local marker="$GDIR/fp_build_val.done"
  stage_start "graphs native_ad_s0p5"
  if [ -f "$marker" ]; then
    echo "    SKIP marker $marker exists"; stage_end "skipped (marker $marker)"; return
  fi
  if [ "$SMOKE" = "1" ]; then
    run_logged "smoke manifest" "$LOGS/${S}native_val_graphs.log" "${PY[@]}" scripts/fp_smoke_manifest.py --set val \
      --out "$MANIFEST" --corridor_max_tiles 7 --num_shards 1 --shard_index 0 --timing_per_location 1 \
      --timing_max_tiles 7 || return 0
  fi
  local log="$LOGS/${S}native_val_graphs.log"
  run_logged "graphs" "$log" "${PY[@]}" scripts/precompute_graphs.py --cnn_ckpt "$NCKPT" \
    --cnn_image_manifest "$NATIVE_MANIFEST" --manifest "$MANIFEST" --split val --out_dir "$GDIR" \
    --stats_csv "$GDIR/graph_stats_val.csv" --budget_scale 0.5 --allocation adaptive --device cuda || return 0
  local clog="$LOGS/${S}native_val_check_graphs.log"
  run_logged "check_graphs" "$clog" "${PY[@]}" scripts/check_graphs.py "$GDIR" || return 0
  local summary=""
  if [ "$DRY_RUN" = "1" ]; then
    echo "         then require check_graphs: 'bad: 0' and 'use_target_for_slic not False: 0'"
  else
    summary=$(tr -d '\r' < "$clog" | grep -E "^(counts:|bad:|use_target_for_slic not False:)" | tail -n 3)
    echo "$summary" | grep -qx "bad: 0" && echo "$summary" | grep -qx "use_target_for_slic not False: 0" \
      || fail "check_graphs" "$clog" "check_graphs did not report 0 bad / 0 leaky"
  fi
  run_logged "merge stats" "$LOGS/${S}native_val_merge_stats.log" "${PY[@]}" scripts/fp_merge_graph_stats.py \
    --graph_dir "$GDIR" --split val --manifest "$MANIFEST" --out "$GSTATS" || return 0
  if [ "$DRY_RUN" = "1" ]; then
    echo "         then write marker $marker"; stage_end "DRY_RUN: would run"; return
  fi
  { echo "finished $(ts)"; echo "cnn_ckpt $NCKPT sha256 $CKPT_SHA"; echo "manifest $MANIFEST";
    echo "cnn_image_manifest $NATIVE_MANIFEST"; echo "budget_scale 0.5 allocation adaptive"; echo "$summary"; } > "$marker"
  echo "check_graphs: $(echo "$summary" | tr '\n' ' ')"
  stage_end "built; $(echo "$summary" | tr '\n' ' ')"
}

corridor () {
  stage_start "corridor native_ad_s0p5_base"
  local i f m half=0 todo=0
  for i in $(seq 0 $((N - 1))); do
    f="${CORR_PREFIX}_val_shard${i}of${N}_per_pair.csv"; m="${CORR_PREFIX}_val_shard${i}of${N}_meta.json"
    if [ -f "$f" ] && [ ! -f "$m" ]; then
      fail "corridor" "$LOGS/${S}native_val_corridor_shard${i}.log" \
        "shard $i: $f exists without $m (possibly an interrupted write); inspect and remove by hand" || half=1
    fi
    if [ ! -f "$f" ] && [ -f "$m" ]; then
      fail "corridor" "$LOGS/${S}native_val_corridor_shard${i}.log" \
        "shard $i: $m exists without $f; inspect and remove by hand" || half=1
    fi
  done
  [ $half -eq 0 ] || { stage_end "DRY_RUN: would stop (half-written shard)"; return; }
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$GDIR/fp_build_val.done" ]; then
    fail "corridor" "-" "graph dir $GDIR has no fp_build_val.done"
  fi
  local -a pids=() idx=() logs=()
  for i in $(seq 0 $((N - 1))); do
    f="${CORR_PREFIX}_val_shard${i}of${N}_per_pair.csv"; m="${CORR_PREFIX}_val_shard${i}of${N}_meta.json"
    if [ -f "$f" ] && [ -f "$m" ]; then
      echo "    SKIP shard $i (done: per_pair + meta.json)"; continue
    fi
    local log="$LOGS/${S}native_val_corridor_shard${i}.log"
    local -a cmd=("${PY[@]}" scripts/corridor_p0.py --mode plan --set val --cnn_set native --graph_dir "$GDIR"
      --num_shards "$N" --shard_index "$i" --keys "$KEYS" --cost_family base --cost_knob 1.0 --setting_name base
      --out_prefix "$CORR_PREFIX" ${PLAN_EXTRA[@]+"${PLAN_EXTRA[@]}"})
    todo=$((todo + 1))
    if [ "$DRY_RUN" = "1" ]; then echo "    RUN  (shard $i, parallel) $(qcmd "${cmd[@]}")"; continue; fi
    ( echo "----- [$(ts)] corridor shard $i"
      "${cmd[@]}"
      rc=$?; echo "----- [$(ts)] exit $rc"; exit $rc ) >> "$log" 2>&1 &
    pids+=($!); idx+=("$i"); logs+=("$log")
  done
  if [ "$DRY_RUN" = "1" ]; then stage_end "DRY_RUN: $todo shard(s) would run, $((N - todo)) skipped"; return; fi
  local k failed="" flog=""
  for k in "${!pids[@]}"; do
    wait "${pids[$k]}" || { failed="$failed shard ${idx[$k]} (${logs[$k]})"; flog=${flog:-${logs[$k]}}; }
  done
  [ -z "$failed" ] || fail "corridor" "$flog" "failed:$failed"
  for i in $(seq 0 $((N - 1))); do
    [ -f "${CORR_PREFIX}_val_shard${i}of${N}_per_pair.csv" ] && [ -f "${CORR_PREFIX}_val_shard${i}of${N}_meta.json" ] \
      || fail "corridor" "-" "shard $i per_pair csv or meta.json missing after the run"
  done
  stage_end "$todo shard(s) run, $((N - todo)) skipped"
}

timing () {
  stage_start "timing native_ad_s0p5_base"
  if [ -f "${TIMING_PREFIX}_timing.json" ]; then
    echo "    SKIP ${TIMING_PREFIX}_timing.json exists"; stage_end "skipped (${TIMING_PREFIX}_timing.json exists)"; return
  fi
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$GDIR/fp_build_val.done" ]; then
    fail "timing" "-" "graph dir $GDIR has no fp_build_val.done"
  fi
  local log="$LOGS/${S}native_val_timing.log"
  run_logged "timing" "$log" "${PY[@]}" scripts/corridor_p0.py --mode timing --set val --cnn_set native \
    --graph_dir "$GDIR" --cost_family base --cost_knob 1.0 --setting_name base \
    --out_prefix "$TIMING_PREFIX" ${TIMING_EXTRA[@]+"${TIMING_EXTRA[@]}"} || return 0
  if [ "$DRY_RUN" = "1" ]; then stage_end "DRY_RUN: would run"; return; fi
  need_outputs "timing" "$log" "${TIMING_PREFIX}_timing.json"
  stage_end "written ${TIMING_PREFIX}_timing.json"
}

bennu () {                # bennu <name> <prefix> <logname> <bennu args...>
  local name=$1 prefix=$2 logn=$3; shift 3
  stage_start "threshold metrics $name"
  local n; n=$(count_files "${prefix}_per_location.csv" "${prefix}_summary.csv" "${prefix}_meta.json")
  if [ "$n" -eq 3 ]; then echo "    SKIP ${prefix}_* exist (3 of 3)"; stage_end "skipped (outputs exist)"; return; fi
  if [ "$n" -ne 0 ]; then
    fail "threshold $name" "-" "partial outputs ${prefix}_* exist ($n of 3); inspect and remove them by hand" || true
    stage_end "DRY_RUN: would stop"; return
  fi
  local log="$LOGS/${S}native_val_${logn}.log"
  run_logged "threshold $name" "$log" "${PY[@]}" scripts/bennu_threshold_metrics.py "$@" \
    --out_prefix "$prefix" ${BENNU_EXTRA[@]+"${BENNU_EXTRA[@]}"} || return 0
  if [ "$DRY_RUN" = "1" ]; then stage_end "DRY_RUN: would run"; return; fi
  need_outputs "threshold $name" "$log" "${prefix}_per_location.csv" "${prefix}_summary.csv" "${prefix}_meta.json"
  stage_end "written ${prefix}_{per_location,summary}.csv + _meta.json"
}

readout () {
  stage_start "readout native_vs_A"
  if [ "$SMOKE" = "1" ]; then
    echo "    SMOKE: readout skipped (7-tile run cannot be paired with A's full run)"
    stage_end "skipped (SMOKE)"; return
  fi
  local n; n=$(count_files "${READOUT}_summary.csv" "${READOUT}_per_location.csv" "${READOUT}_cost.csv" "${READOUT}_readout.json")
  if [ "$n" -eq 4 ]; then echo "    SKIP ${READOUT}_* exist (4 of 4)"; stage_end "skipped (outputs exist)"; return; fi
  if [ "$n" -ne 0 ]; then
    fail "readout" "-" "partial outputs ${READOUT}_* exist ($n of 4); inspect and remove them by hand" || true
    stage_end "DRY_RUN: would stop"; return
  fi
  local log="$LOGS/${S}native_val_readout.log"
  run_logged "readout" "$log" "${PY[@]}" scripts/pipeline_readout.py \
    --runs "A=${A_RUN},native=${CORR_PREFIX}" --reference A \
    --graph_stats "A=${A_STATS},native=${GSTATS}" \
    --timing "A=${A_TIMING},native=${TIMING_PREFIX}_timing.json" \
    --split val --drop_locations "$DROP" --n_boot 2000 --boot_seed 0 --out_prefix "$READOUT" || return 0
  if [ "$DRY_RUN" = "1" ]; then stage_end "DRY_RUN: would run"; return; fi
  need_outputs "readout" "$log" "${READOUT}_summary.csv" "${READOUT}_per_location.csv" "${READOUT}_cost.csv" "${READOUT}_readout.json"
  stage_end "written ${READOUT}_{summary,per_location,cost}.csv + _readout.json"
}

# ------------------------------------------------------------------ stages
build_graphs                                                                            # 1
corridor                                                                                # 2
timing                                                                                  # 3
bennu A "$BENNU_A" bennu_A --ckpt "$ACKPT" --reference_csv "$A_PER_LOC" --reference_model new   # 4a
bennu native "$BENNU_N" bennu_native --ckpt "$NCKPT" --manifest "$NATIVE_MANIFEST" \
  --reference_csv "$N_PER_LOC" --reference_model new                                    # 4b
readout                                                                                 # 5

TOTAL=$(( $(date +%s) - RUN_T0 ))
if [ "$DRY_RUN" = "1" ]; then
  echo "DRY_RUN done; the real run would stop or refuse at ${#DRY_STOPS[@]} point(s):"
  for l in ${DRY_STOPS[@]+"${DRY_STOPS[@]}"}; do echo "  - $l"; done
  exit 0
fi
echo "cnn native val runner done $(ts), total $(hms $TOTAL)"
echo "stage | duration | seconds | note"
for l in "${STAGE_SUMMARY[@]}"; do echo "$l"; done
echo "$(ts) | runner done | total $(hms $TOTAL) ($TOTAL s)" >> "$STAGE_LOG"
