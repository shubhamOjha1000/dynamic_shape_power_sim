#!/bin/bash
# Submit the power-trace jobs on Torch. Run from the login node, inside this repo's checkout.
#
#   bash hpc/run.sh stage              once: environment, EnergAIzer + tables, weights, tests (CPU)
#   bash hpc/run.sh smoke              a few minutes on one A100: checks before the real runs
#   bash hpc/run.sh gpt2               measure on the A100, then simulate on CPU (chained)
#   bash hpc/run.sh qwen3              the same for Qwen3-14B
#   bash hpc/run.sh qwen3-32b          ... Qwen/Qwen3-32B          (65 GB of weights)
#   bash hpc/run.sh olmo2-7b           ... allenai/OLMo-2-1124-7B
#   bash hpc/run.sh olmo2-13b          ... allenai/OLMo-2-1124-13B
#   bash hpc/run.sh phi4               ... microsoft/phi-4
#   bash hpc/run.sh qwen3-8b           ... Qwen/Qwen3-8B (not staged: fetch it first; energy does)
#   bash hpc/run.sh fetch              weights only: FETCH_MODELS=<ids> into HF_HOME (CPU, internet)
#   bash hpc/run.sh simulate RUN_DIR   redo only the CPU half of an earlier run
#     (REAL_KERNEL_TIMES=1 in front: LLM runs only, the simulator with the profiler's kernel times;
#      KERNEL_TIME_FACTORS=<csv> in front: kernel times corrected with a fit from calibrate;
#      ENERGY_MODEL=<csv> in front: kernel energies from the card model of energy_fit)
#   bash hpc/run.sh calibrate [RUN_DIR ...]   fit a kernel-time correction, held-out checks (CPU)
#   bash hpc/run.sh tiling             is EnergAIzer's kernel choice the GEMM energy error? A100 bench,
#                                      then the CPU check with the error budget (chained)
#   bash hpc/run.sh tiling-check [BENCH_DIR]  the CPU check alone (stage 3 only with a BENCH_DIR)
#   bash hpc/run.sh energy             the card's own energy model, all chained: A100 bench (+ CARDS=3
#                                      short ones on other cards), Qwen3-8B measured, fit, every LLM
#                                      re-simulated, report with a verdict (CAL_DIR: a calibration)
#   bash hpc/run.sh energy-cold        the same test again with softmax and elementwise measured
#                                      cold (~15 min A100); the newest energy bench's GEMMs, gap and
#                                      heat are reused (BASE_BENCH), then fit, re-simulate, report
#   bash hpc/run.sh energy-refit       CPU only: refit the newest energy-cold bench with softmax and
#                                      elementwise priced by size (curves), re-simulate, report
#   bash hpc/run.sh heldout            models nothing was fitted on (HELDOUT_MODELS, a comma list;
#                                      default five ungated LLMs over 10 B), each: fetch, A100
#                                      measure, simulate with the frozen card model (and with
#                                      EnergAIzer's energies; OLD_SIM=0 skips it); then one report
# Needs SBATCH_ACCOUNT exported (my_slurm_accounts lists yours). Optional knobs:
#   CONDITIONS=light        only these conditions (comma list) in the measure job
#   NO_CLOCK_CHECK=1        measure even if the clock under load is not 900 MHz
#   GPU_GRES / EXTRA_SBATCH_ARGS   GPU request (default --gres=gpu:1 --constraint=a100)
#   MEAS_TIME / SIM_TIME    time limits (defaults below; GPU jobs kept short on purpose)
# Submit from a torch-login prompt, never from inside a compute-node session.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_DIR="$(cd "$HERE/.." && pwd)"
source "$HERE/config.sh"

what="${1:-}"
case "$what" in stage|smoke|gpt2|qwen3|qwen3-32b|olmo2-7b|olmo2-13b|phi4|qwen3-8b|fetch|simulate|calibrate|tiling|tiling-check|energy|energy-cold|energy-refit|heldout) ;; *)
  sed -n '2,39p' "$0"; exit 1 ;;
esac
case "$(hostname)" in ga*|gr*|gl*|gh*|cs*)
  echo "This looks like a compute node ($(hostname)). Submit from a torch-login prompt."; exit 1 ;;
esac

if [ -z "${SBATCH_ACCOUNT:-}" ]; then
  echo "Set your Slurm account first:  export SBATCH_ACCOUNT=<account>   (my_slurm_accounts lists them)"
  exit 1
fi
[ -n "$SING" ] || { echo "neither singularity nor apptainer is on PATH here"; exit 1; }
mkdir -p "$LOG_DIR" "$RUNS_DIR"

if [ "$what" != stage ]; then
  [ -f "$OVERLAY" ] || { echo "no environment at $OVERLAY: run  bash hpc/run.sh stage  first"; exit 1; }
  [ -d "$ART_DIR" ] || { echo "no EnergAIzer at $ART_DIR: run  bash hpc/run.sh stage  first"; exit 1; }
fi

jobid() { echo "${1%%;*}"; }                  # sbatch --parsable may print "id;cluster"
stamp="$(date +%Y%m%d_%H%M%S)"
common="ALL,REPO_DIR=$REPO_DIR"

# ---- shared by energy and energy-cold
pick_cal_dir() {                               # CAL_DIR, else the newest calibration with card factors
  local d
  if [ -z "${CAL_DIR:-}" ]; then
    for d in "$RUNS_DIR"/calibration_*; do
      if [ -f "$d/card_factors.csv" ]; then CAL_DIR="$d"; fi
    done
  fi
  if [ -z "${CAL_DIR:-}" ] || [ ! -f "$CAL_DIR/card_factors.csv" ]; then
    echo "no calibration folder with card_factors.csv: run  bash hpc/run.sh calibrate  or set CAL_DIR"
    exit 1
  fi
  CAL_DIR="$(cd "$CAL_DIR" && pwd)"
}
newest_run() {                                 # newest folder of one mode with a measure.pkl
  local d best=""
  for d in "$RUNS_DIR/${1}_"*_*; do
    if [ -f "$d/measure.pkl" ]; then best="$d"; fi
  done
  echo "$best"
}
collect_llm_runs() {                           # run_dirs, names: each LLM's newest finished run
  local pair mode n d
  run_dirs=(); names=()
  for pair in qwen3:qwen3-14b qwen3-32b:qwen3-32b olmo2-7b:olmo-2-1124-7b \
              olmo2-13b:olmo-2-1124-13b phi4:phi-4; do
    mode="${pair%%:*}"; n="${pair#*:}"
    d="$(newest_run "$mode")"
    if [ -z "$d" ]; then echo "no finished $mode run in $RUNS_DIR: left out"; continue; fi
    if [ ! -f "$CAL_DIR/loo_factors_$n.csv" ]; then
      echo "no $CAL_DIR/loo_factors_$n.csv: $mode left out"; continue
    fi
    run_dirs+=("$d"); names+=("$n")
  done
  if [ "${#run_dirs[@]}" -lt 2 ]; then echo "need at least two finished LLM runs"; exit 1; fi
}
sim() {   # sim NAME RUN_DIR TIME DEPENDENCY FACTORS [ENERGY_CSV] -> the job id
  local exp="$common,MODEL=qwen3,RUN_DIR=$2,KERNEL_TIME_FACTORS=$5"
  local extra=()
  if [ -n "${6:-}" ]; then exp="$exp,ENERGY_MODEL=$6"; fi
  if [ -n "$4" ]; then extra=(--dependency="$4" --kill-on-invalid-dep=yes); fi
  jobid "$(sbatch --parsable --job-name="$1" --time="$3" ${extra[@]+"${extra[@]}"} \
           --output="$2/%x-%j.out" --export="$exp" "$HERE/simulate.SBATCH")"
}
# fit_sim_report TAG SIMTAG BENCH_DIR PREFIX OLD_PREFIX OLD_LABEL [BENCH_JOB]
#   The energy fit of BENCH_DIR into $RUN_DIR/fit (files PREFIX_*), one simulate job per LLM run
#   and the newest Qwen3-8B run, and the report in $RUN_DIR/report against OLD_PREFIX's traces.
#   Uses RUN_DIR, CAL_DIR, run_dirs, names, NEW_DIR; sets fit, sids, rid.
fit_sim_report() {
  local tag="$1" simtag="$2" bdir="$3" p="$4" oldp="$5" label="$6" bjob="${7:-}"
  local fdir="$RUN_DIR/fit" k d n t base old base8 old8 x deps
  local dep=() pairs=()
  if [ -n "$bjob" ]; then dep=(--dependency="afterok:$bjob" --kill-on-invalid-dep=yes); fi
  fit=$(jobid "$(sbatch --parsable --job-name="ps-$tag-fit" ${dep[@]+"${dep[@]}"} \
         --output="$RUN_DIR/%x-%j.out" \
         --export="$common,BENCH_DIR=$bdir,FIT_DIR=$fdir,CAL_DIR=$CAL_DIR,FIT_PREFIX=$p" \
         "$HERE/energy_fit.SBATCH" "${run_dirs[@]}")")
  sids=()
  for k in "${!run_dirs[@]}"; do
    d="${run_dirs[$k]}"; n="${names[$k]}"; t=04:00:00
    if [ "$n" = qwen3-32b ]; then t=06:00:00; fi
    base="$d/compare_out_factors_loo_factors_$n"; old="${base}_energy_${oldp}_loo_$n"
    if [ ! -f "$old/summary.csv" ]; then
      echo "$n: no $oldp traces in $old; compared with EnergAIzer's instead"; old="$base"
    fi
    sids+=("$(sim "ps-$n-$simtag-simulate" "$d" "$t" "afterok:$fit" \
              "$CAL_DIR/loo_factors_$n.csv" "$fdir/${p}_loo_$n.csv")")
    pairs+=(--pair "$old" "${base}_energy_${p}_loo_$n" "$n")
  done
  if [ -n "$NEW_DIR" ]; then
    base8="$NEW_DIR/compare_out_factors_card_factors"; old8="${base8}_energy_${oldp}_card"
    if [ ! -f "$old8/summary.csv" ]; then
      echo "qwen3-8b: no $oldp traces in $old8; compared with EnergAIzer's instead"; old8="$base8"
    fi
    sids+=("$(sim "ps-qwen3-8b-$simtag-simulate" "$NEW_DIR" 04:00:00 "afterok:$fit" \
              "$CAL_DIR/card_factors.csv" "$fdir/${p}_card.csv")")
    pairs+=(--pair "$old8" "${base8}_energy_${p}_card" qwen3-8b)
  else
    echo "no finished Qwen3-8B run (runs/qwen3-8b_*): the unseen-model check is left out"
  fi
  deps="${bjob:+$bjob:}$fit"
  for x in "${sids[@]}"; do deps="$deps:$x"; done
  rid=$(jobid "$(sbatch --parsable --job-name="ps-$tag-report" --dependency="afterany:$deps" \
         --output="$RUN_DIR/%x-%j.out" \
         --export="$common,BENCH_DIR=$bdir,FIT_DIR=$fdir,REPORT_DIR=$RUN_DIR/report,FIT_PREFIX=$p" \
         "$HERE/energy_report.SBATCH" "${pairs[@]}" --new-model qwen3-8b --old-label "$label")")
}

case "$what" in
stage)
  id=$(jobid "$(sbatch --parsable --output="$LOG_DIR/%x-%j.out" \
        --export=ALL,REPO_DIR="$REPO_DIR" "$HERE/stage.SBATCH")")
  echo "stage job $id"
  echo "  log: $LOG_DIR/ps-stage-$id.out   (ends with STAGE DONE or STAGE FAILED)"
  ;;

smoke)
  RUN_DIR="$RUNS_DIR/smoke_$stamp"; mkdir -p "$RUN_DIR"
  # shellcheck disable=SC2086
  id=$(jobid "$(sbatch --parsable --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS \
        --output="$RUN_DIR/%x-%j.out" \
        --export=ALL,REPO_DIR="$REPO_DIR",RUN_DIR="$RUN_DIR" "$HERE/smoke.SBATCH")")
  echo "smoke job $id"
  echo "  log: $RUN_DIR/ps-smoke-$id.out   (ends with SMOKE PASSED or SMOKE FAILED)"
  ;;

gpt2|qwen3|qwen3-32b|olmo2-7b|olmo2-13b|phi4|qwen3-8b)
  # MODEL is the script (hpc/<MODEL>_run.py); MODEL_ID the checkpoint it loads.
  MODEL=qwen3; meas_t=00:45:00; sim_t=04:00:00
  case "$what" in
    gpt2)      MODEL=gpt2; MODEL_ID=gpt2; meas_t=00:30:00; sim_t=02:00:00 ;;
    qwen3)     MODEL_ID=Qwen/Qwen3-14B ;;
    qwen3-32b) MODEL_ID=Qwen/Qwen3-32B; meas_t=01:00:00; sim_t=06:00:00 ;;
    olmo2-7b)  MODEL_ID=allenai/OLMo-2-1124-7B ;;
    olmo2-13b) MODEL_ID=allenai/OLMo-2-1124-13B ;;
    phi4)      MODEL_ID=microsoft/phi-4 ;;
    qwen3-8b)  MODEL_ID=Qwen/Qwen3-8B ;;
  esac
  meas_t="${MEAS_TIME:-$meas_t}"; sim_t="${SIM_TIME:-$sim_t}"
  RUN_DIR="$RUNS_DIR/${what}_$stamp"; mkdir -p "$RUN_DIR"
  exports="ALL,REPO_DIR=$REPO_DIR,MODEL=$MODEL,MODEL_ID=$MODEL_ID,RUN_DIR=$RUN_DIR"
  # shellcheck disable=SC2086
  mid=$(jobid "$(sbatch --parsable --job-name="ps-$what-measure" --time="$meas_t" \
         --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS --output="$RUN_DIR/%x-%j.out" \
         --export="$exports" "$HERE/measure.SBATCH")")
  sid=$(jobid "$(sbatch --parsable --job-name="ps-$what-simulate" --time="$sim_t" \
         --dependency="afterok:$mid" --kill-on-invalid-dep=yes \
         --output="$RUN_DIR/%x-%j.out" --export="$exports" "$HERE/simulate.SBATCH")")
  echo "$MODEL_ID: measure job $mid (A100), then simulate job $sid (CPU, starts if measure succeeds)"
  echo "  run dir : $RUN_DIR"
  echo "  logs    : $RUN_DIR/ps-$what-measure-$mid.out, $RUN_DIR/ps-$what-simulate-$sid.out"
  echo "  results : $RUN_DIR/compare_out/  and the zip in $RUN_DIR"
  ;;

simulate)
  RUN_DIR="$(cd "${2:?usage: bash hpc/run.sh simulate RUN_DIR}" && pwd)"
  [ -f "$RUN_DIR/measure.pkl" ] || { echo "no measure.pkl in $RUN_DIR"; exit 1; }
  base="$(basename "$RUN_DIR")"; name="${base%_*_*}"   # run folders are <mode>_<date>_<time>
  sim_t=04:00:00
  case "$base" in
    gpt2_*)                                        MODEL=gpt2; sim_t=02:00:00 ;;
    qwen3-32b_*)                                   MODEL=qwen3; sim_t=06:00:00 ;;
    qwen3_*|qwen3-8b_*|olmo2-7b_*|olmo2-13b_*|phi4_*)  MODEL=qwen3 ;;
    heldout-*)                                     MODEL=qwen3; sim_t=06:00:00 ;;
    *) MODEL="${MODEL:?set MODEL=gpt2 or MODEL=qwen3 for this folder}"; name="$MODEL" ;;
  esac
  sim_t="${SIM_TIME:-$sim_t}"
  if [ "${REAL_KERNEL_TIMES:-0}" = 1 ] && [ -n "${KERNEL_TIME_FACTORS:-}" ]; then
    echo "set REAL_KERNEL_TIMES=1 or KERNEL_TIME_FACTORS=..., not both"; exit 1
  fi
  if [ "${REAL_KERNEL_TIMES:-0}" = 1 ]; then
    [ "$MODEL" = qwen3 ] || { echo "REAL_KERNEL_TIMES=1 is for the LLM runs, not $MODEL"; exit 1; }
    name="$name-realtimes"
    echo "diagnostic: profiler kernel times; results in $RUN_DIR/compare_out_real_kernel_times/"
  fi
  if [ -n "${KERNEL_TIME_FACTORS:-}" ]; then
    [ "$MODEL" = qwen3 ] || { echo "KERNEL_TIME_FACTORS is for the LLM runs, not $MODEL"; exit 1; }
    [ -f "$KERNEL_TIME_FACTORS" ] || { echo "no file $KERNEL_TIME_FACTORS"; exit 1; }
    KERNEL_TIME_FACTORS="$(cd "$(dirname "$KERNEL_TIME_FACTORS")" && pwd)/$(basename "$KERNEL_TIME_FACTORS")"
    export KERNEL_TIME_FACTORS
    stem="$(basename "$KERNEL_TIME_FACTORS" .csv)"
    name="$name-factors"
    echo "kernel times corrected with $KERNEL_TIME_FACTORS; results in $RUN_DIR/compare_out_factors_$stem/"
  fi
  if [ -n "${ENERGY_MODEL:-}" ]; then
    [ "$MODEL" = qwen3 ] || { echo "ENERGY_MODEL is for the LLM runs, not $MODEL"; exit 1; }
    [ -f "$ENERGY_MODEL" ] || { echo "no file $ENERGY_MODEL"; exit 1; }
    ENERGY_MODEL="$(cd "$(dirname "$ENERGY_MODEL")" && pwd)/$(basename "$ENERGY_MODEL")"
    export ENERGY_MODEL
    name="$name-energy"
    echo "kernel energies from the card model $ENERGY_MODEL; the results folder name ends with" \
         "_energy_$(basename "$ENERGY_MODEL" .csv)"
  fi
  sid=$(jobid "$(sbatch --parsable --job-name="ps-$name-simulate" --time="$sim_t" \
         --output="$RUN_DIR/%x-%j.out" \
         --export="ALL,REPO_DIR=$REPO_DIR,MODEL=$MODEL,RUN_DIR=$RUN_DIR" "$HERE/simulate.SBATCH")")
  echo "$name simulate job $sid on $RUN_DIR"
  echo "  log: $RUN_DIR/ps-$name-simulate-$sid.out"
  ;;

calibrate)
  shift
  dirs=()
  for d in "$@"; do
    [ -f "$d/measure.pkl" ] || { echo "no measure.pkl in $d"; exit 1; }
    dirs+=("$(cd "$d" && pwd)")
  done
  CAL_DIR="$RUNS_DIR/calibration_$stamp"; mkdir -p "$CAL_DIR"
  id=$(jobid "$(sbatch --parsable --output="$CAL_DIR/%x-%j.out" \
        --export=ALL,REPO_DIR="$REPO_DIR",CAL_DIR="$CAL_DIR" "$HERE/calibrate.SBATCH" \
        ${dirs[@]+"${dirs[@]}"})")
  echo "calibrate job $id (CPU) on ${#dirs[@]} run folders (0 = the newest of each LLM mode)"
  echo "  log: $CAL_DIR/ps-calibrate-$id.out   (ends with RESULT, then the next commands)"
  ;;

tiling)
  RUN_DIR="$RUNS_DIR/tiling_$stamp"; mkdir -p "$RUN_DIR"
  BENCH_DIR="$RUN_DIR/bench"; OUT_DIR="$RUN_DIR/check"
  # shellcheck disable=SC2086
  bid=$(jobid "$(sbatch --parsable --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS \
         --time="${MEAS_TIME:-01:00:00}" --output="$RUN_DIR/%x-%j.out" \
         --export=ALL,REPO_DIR="$REPO_DIR",BENCH_DIR="$BENCH_DIR" "$HERE/tiling_bench.SBATCH")")
  cid=$(jobid "$(sbatch --parsable --dependency="afterok:$bid" --kill-on-invalid-dep=yes \
         --output="$RUN_DIR/%x-%j.out" \
         --export=ALL,REPO_DIR="$REPO_DIR",BENCH_DIR="$BENCH_DIR",OUT_DIR="$OUT_DIR" \
         "$HERE/tiling_check.SBATCH")")
  echo "tiling test: GEMM bench job $bid (A100, ~35 min), then check job $cid (CPU, starts if the bench succeeds)"
  echo "  run dir : $RUN_DIR"
  echo "  logs    : $RUN_DIR/ps-tiling-bench-$bid.out (ends with GEMM BENCH DONE),"
  echo "            $RUN_DIR/ps-tiling-check-$cid.out (ends with RESULT)"
  ;;

tiling-check)
  BENCH_DIR=""
  if [ -n "${2:-}" ]; then
    BENCH_DIR="$(cd "$2" && pwd)"
    [ -f "$BENCH_DIR/bench.csv" ] || { echo "no bench.csv in $BENCH_DIR"; exit 1; }
  fi
  OUT_DIR="$RUNS_DIR/tiling_check_$stamp"; mkdir -p "$OUT_DIR"
  id=$(jobid "$(sbatch --parsable --output="$OUT_DIR/%x-%j.out" \
        --export=ALL,REPO_DIR="$REPO_DIR",BENCH_DIR="$BENCH_DIR",OUT_DIR="$OUT_DIR" \
        "$HERE/tiling_check.SBATCH")")
  echo "tiling check job $id (CPU), stage 3 ${BENCH_DIR:+with $BENCH_DIR}${BENCH_DIR:-skipped (no BENCH_DIR)}"
  echo "  log: $OUT_DIR/ps-tiling-check-$id.out   (ends with RESULT)"
  ;;

fetch)
  : "${FETCH_MODELS:?set FETCH_MODELS=<comma list>, e.g.  FETCH_MODELS=Qwen/Qwen3-8B bash hpc/run.sh fetch}"
  export FETCH_MODELS                          # through ALL: a comma list cannot go in --export
  id=$(jobid "$(sbatch --parsable --output="$LOG_DIR/%x-%j.out" \
        --export=ALL,REPO_DIR="$REPO_DIR" "$HERE/fetch.SBATCH")")
  echo "fetch job $id (CPU): $FETCH_MODELS"
  echo "  log: $LOG_DIR/ps-fetch-$id.out   (ends with FETCH DONE or FETCH FAILED)"
  ;;

energy)
  # The card's energy model (hpc/energy_bench.py, energy_fit.py, energy_report.py), in one chain:
  #   fetch     Qwen3-8B's weights (CPU; quick if they are already in HF_HOME)
  #   bench     every kernel kind on one A100 (~50 min)
  #   cards     CARDS (3) short benches, ideally on other A100s; dropped if not started in 8 h
  #   measure   Qwen3-8B on an A100, after fetch: the model nothing is fitted on
  #   fit       the model, after the bench (CPU): energy_card.csv, energy_loo_<model>.csv, split
  #   simulate  each LLM run again with its leave-one-out time factors (CAL_DIR) and energies;
  #             Qwen3-8B with the card factors, with and without the new energies
  #   report    after all of them, whatever their result: the verdict
  unset ENERGY_MODEL KERNEL_TIME_FACTORS REAL_KERNEL_TIMES BENCH_ARGS FIT_PREFIX
  RUN_DIR="$RUNS_DIR/energy_$stamp"; mkdir -p "$RUN_DIR"
  BENCH_DIR="$RUN_DIR/bench"; FIT_DIR="$RUN_DIR/fit"; CARDS_DIR="$RUN_DIR/cards"
  REPORT_DIR="$RUN_DIR/report"; NEW_DIR="$RUNS_DIR/qwen3-8b_$stamp"
  pick_cal_dir
  collect_llm_runs
  deadline="$(date -d '+8 hours' +%Y-%m-%dT%H:%M:%S)"

  fid=$(jobid "$(FETCH_MODELS=Qwen/Qwen3-8B sbatch --parsable --output="$RUN_DIR/%x-%j.out" \
         --export="$common" "$HERE/fetch.SBATCH")")
  # shellcheck disable=SC2086
  bid=$(jobid "$(BENCH_ARGS="--max-min ${BENCH_MAX_MIN:-75}" sbatch --parsable \
         --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS --time="${BENCH_TIME:-01:30:00}" \
         --output="$RUN_DIR/%x-%j.out" --export="$common,BENCH_DIR=$BENCH_DIR" \
         "$HERE/energy_bench.SBATCH")")
  cids=()
  for i in $(seq 1 "${CARDS:-3}"); do
    # shellcheck disable=SC2086
    cids+=("$(jobid "$(BENCH_ARGS="--quick --max-min 20" sbatch --parsable \
             --job-name="ps-energy-card$i" --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS --time=00:30:00 \
             --deadline="$deadline" --output="$RUN_DIR/%x-%j.out" \
             --export="$common,BENCH_DIR=$CARDS_DIR/card$i" "$HERE/energy_bench.SBATCH")")")
  done
  mkdir -p "$NEW_DIR"
  # shellcheck disable=SC2086
  mid=$(jobid "$(sbatch --parsable --job-name=ps-qwen3-8b-measure --time="${MEAS_TIME:-00:45:00}" \
         --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS --dependency="afterok:$fid" --kill-on-invalid-dep=yes \
         --output="$NEW_DIR/%x-%j.out" \
         --export="$common,MODEL=qwen3,MODEL_ID=Qwen/Qwen3-8B,RUN_DIR=$NEW_DIR" \
         "$HERE/measure.SBATCH")")
  fit=$(jobid "$(sbatch --parsable --dependency="afterok:$bid" --kill-on-invalid-dep=yes \
         --output="$RUN_DIR/%x-%j.out" \
         --export="$common,BENCH_DIR=$BENCH_DIR,FIT_DIR=$FIT_DIR,CAL_DIR=$CAL_DIR" \
         "$HERE/energy_fit.SBATCH" "${run_dirs[@]}")")

  # One model's jobs run one after another: each writes the model's templates/ files.
  sids=(); pairs=()
  for k in "${!run_dirs[@]}"; do
    d="${run_dirs[$k]}"; n="${names[$k]}"; t=04:00:00
    if [ "$n" = qwen3-32b ]; then t=06:00:00; fi
    f="$CAL_DIR/loo_factors_$n.csv"
    old="$d/compare_out_factors_loo_factors_$n"; new="${old}_energy_energy_loo_$n"
    dep="afterok:$fit"
    if [ ! -f "$old/summary.csv" ]; then         # the old trace is missing: redo it first
      oid="$(sim "ps-$n-old-simulate" "$d" "$t" "afterany:$fit" "$f")"
      sids+=("$oid"); dep="$dep,afterany:$oid"
    fi
    sids+=("$(sim "ps-$n-energy-simulate" "$d" "$t" "$dep" "$f" "$FIT_DIR/energy_loo_$n.csv")")
    pairs+=(--pair "$old" "$new" "$n")
  done
  cf="$CAL_DIR/card_factors.csv"
  old8="$NEW_DIR/compare_out_factors_card_factors"; new8="${old8}_energy_energy_card"
  o8="$(sim ps-qwen3-8b-old-simulate "$NEW_DIR" 04:00:00 "afterok:$mid" "$cf")"
  n8="$(sim ps-qwen3-8b-energy-simulate "$NEW_DIR" 04:00:00 "afterok:$mid:$fit,afterany:$o8" \
         "$cf" "$FIT_DIR/energy_card.csv")"
  sids+=("$o8" "$n8"); pairs+=(--pair "$old8" "$new8" qwen3-8b)

  deps="$fid:$bid:$mid:$fit"
  for x in "${sids[@]}" ${cids[@]+"${cids[@]}"}; do deps="$deps:$x"; done
  rid=$(jobid "$(sbatch --parsable --dependency="afterany:$deps" --output="$RUN_DIR/%x-%j.out" \
         --export="$common,BENCH_DIR=$BENCH_DIR,FIT_DIR=$FIT_DIR,CARDS_DIR=$CARDS_DIR,REPORT_DIR=$REPORT_DIR" \
         "$HERE/energy_report.SBATCH" "${pairs[@]}" --new-model qwen3-8b)")

  echo "energy test: $RUN_DIR   (calibration: $CAL_DIR)"
  echo "  LLM runs : ${run_dirs[*]}"
  echo "  fetch    $fid (CPU)                 $RUN_DIR/ps-fetch-$fid.out            ends FETCH DONE"
  echo "  bench    $bid (A100, ~50 min)       $RUN_DIR/ps-energy-bench-$bid.out     ends ENERGY BENCH DONE"
  echo "  cards    ${cids[*]:-none} (A100, ~10 min each)  $RUN_DIR/ps-energy-card<i>-<id>.out"
  echo "  measure  $mid (A100, Qwen3-8B)      $NEW_DIR/ps-qwen3-8b-measure-$mid.out  ends MEASURE DONE"
  echo "  fit      $fit (CPU)                 $RUN_DIR/ps-energy-fit-$fit.out       ends ENERGY FIT DONE"
  echo "  simulate ${sids[*]} (CPU; logs in each run folder)"
  echo "  report   $rid (CPU, after all)      $RUN_DIR/ps-energy-report-$rid.out    ends ENERGY REPORT DONE"
  ;;

energy-cold)
  # The energy test again, softmax and elementwise measured cold. The first bench reused one
  # tensor per point: up to ~40 MB it stayed in L2 (~30 mJ/GB against ~85-120 from HBM), so prefill's
  # non-GEMM kernels came out at about half of what the card spends (split.csv, rest -42..-52%).
  #   bench     softmax + elementwise only, inputs cycled (~15 min A100); the GEMM points, gap and
  #             heat tests of the newest energy_*/bench (or BASE_BENCH) are copied in
  #   fit       energycold_card.csv, energycold_loo_<model>.csv (the first fit's files stay)
  #   simulate  every LLM run and the newest Qwen3-8B run with the new energies (CPU)
  #   report    against the first card model's traces: the verdict
  unset ENERGY_MODEL KERNEL_TIME_FACTORS REAL_KERNEL_TIMES BENCH_ARGS
  pick_cal_dir
  if [ -z "${BASE_BENCH:-}" ]; then
    for d in "$RUNS_DIR"/energy_*/bench; do
      if [ -f "$d/points.csv" ] && [ -f "$d/gap.csv" ]; then BASE_BENCH="$d"; fi
    done
  fi
  if [ -z "${BASE_BENCH:-}" ] || [ ! -f "$BASE_BENCH/points.csv" ]; then
    echo "no finished energy bench (runs/energy_*/bench/points.csv): run the energy mode first, or set BASE_BENCH"
    exit 1
  fi
  BASE_BENCH="$(cd "$BASE_BENCH" && pwd)"
  collect_llm_runs
  NEW_DIR="$(newest_run qwen3-8b)"
  P=energycold
  RUN_DIR="$RUNS_DIR/energy-cold_$stamp"; mkdir -p "$RUN_DIR"
  BENCH_DIR="$RUN_DIR/bench"; FIT_DIR="$RUN_DIR/fit"; REPORT_DIR="$RUN_DIR/report"

  # shellcheck disable=SC2086
  bid=$(jobid "$(BENCH_ARGS="--only softmax,elementwise --base $BASE_BENCH --max-min ${BENCH_MAX_MIN:-40}" \
         sbatch --parsable --job-name=ps-energy-cold-bench --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS \
         --time="${BENCH_TIME:-01:00:00}" --output="$RUN_DIR/%x-%j.out" \
         --export="$common,BENCH_DIR=$BENCH_DIR" "$HERE/energy_bench.SBATCH")")
  fit_sim_report energy-cold cold "$BENCH_DIR" "$P" energy \
    "first card model, softmax and elementwise measured warm" "$bid"

  echo "energy-cold test: $RUN_DIR   (base bench: $BASE_BENCH; calibration: $CAL_DIR)"
  echo "  LLM runs : ${run_dirs[*]} ${NEW_DIR}"
  echo "  bench    $bid (A100, ~15 min)       $RUN_DIR/ps-energy-cold-bench-$bid.out    ends ENERGY BENCH DONE"
  echo "  fit      $fit (CPU)                 $RUN_DIR/ps-energy-cold-fit-$fit.out      ends ENERGY FIT DONE"
  echo "  simulate ${sids[*]} (CPU; logs ps-<model>-cold-simulate-<id>.out in each run folder)"
  echo "  report   $rid (CPU, after all)      $RUN_DIR/ps-energy-cold-report-$rid.out   ends ENERGY REPORT DONE"
  ;;

energy-refit)
  # CPU only, no bench: refit a finished bench and redo every simulation and the report.
  # Default: the newest energy-cold_*/bench (BASE_BENCH), softmax and elementwise priced by the
  # bench's own points by size (energy_fit.py --small-form curve; SMALL_FORM=line for the old
  # line), files named FIT_PREFIX (default energycurve), compared with OLD_PREFIX's traces
  # (default energycold).
  unset ENERGY_MODEL KERNEL_TIME_FACTORS REAL_KERNEL_TIMES BENCH_ARGS
  P="${FIT_PREFIX:-energycurve}"; OLD_P="${OLD_PREFIX:-energycold}"
  pick_cal_dir
  if [ -z "${BASE_BENCH:-}" ]; then
    for d in "$RUNS_DIR"/energy-cold_*/bench; do
      if [ -f "$d/points.csv" ]; then BASE_BENCH="$d"; fi
    done
  fi
  if [ -z "${BASE_BENCH:-}" ] || [ ! -f "$BASE_BENCH/points.csv" ]; then
    echo "no finished bench (runs/energy-cold_*/bench/points.csv): set BASE_BENCH"
    exit 1
  fi
  BASE_BENCH="$(cd "$BASE_BENCH" && pwd)"
  collect_llm_runs
  NEW_DIR="$(newest_run qwen3-8b)"
  RUN_DIR="$RUNS_DIR/energy-refit_$stamp"; mkdir -p "$RUN_DIR"
  export SMALL_FORM="${SMALL_FORM:-curve}"       # through ALL to the fit job

  fit_sim_report energy-refit refit "$BASE_BENCH" "$P" "$OLD_P" \
    "$OLD_P: softmax and elementwise priced by one line per op"

  echo "energy-refit: $RUN_DIR   (bench: $BASE_BENCH; files: ${P}_*; vs ${OLD_P}; calibration: $CAL_DIR)"
  echo "  LLM runs : ${run_dirs[*]} ${NEW_DIR}"
  echo "  fit      $fit (CPU, SMALL_FORM=$SMALL_FORM)  $RUN_DIR/ps-energy-refit-fit-$fit.out     ends ENERGY FIT DONE"
  echo "  simulate ${sids[*]} (CPU; logs ps-<model>-refit-simulate-<id>.out in each run folder)"
  echo "  report   $rid (CPU, after all)      $RUN_DIR/ps-energy-refit-report-$rid.out  ends ENERGY REPORT DONE"
  ;;

heldout)
  # Generalisation test: models nothing was fitted on, priced by the frozen card model. Each model
  # gets its own folder runs/heldout-<model>_<time>/ and its own chain:
  #   fetch     weights into HF_HOME, then the offline check that llama.py has its template (CPU)
  #   measure   on an A100, as every other LLM run (kernel check, pass loops, the three conditions)
  #   simulate  time factors CAL_DIR/card_factors.csv (all five LLMs) + energies ENERGY_CARD
  #             (default: the newest energy-refit_*/fit/energycurve_card.csv, with its curves)
  #   simulate  the same time factors with EnergAIzer's energies, for comparison (OLD_SIM=0: none)
  # then one report over all of them (runs/heldout_<time>/report): kernel check, sim vs real per
  # condition and phase, and the +-5% verdict. The CPU time per step is still fitted from each
  # run's own real data, as for every LLM run.
  unset ENERGY_MODEL KERNEL_TIME_FACTORS REAL_KERNEL_TIMES BENCH_ARGS FIT_PREFIX
  HELDOUT_MODELS="${HELDOUT_MODELS:-01-ai/Yi-1.5-34B,allenai/OLMo-2-0325-32B,deepseek-ai/deepseek-coder-33b-base,tiiuae/Falcon3-10B-Base,upstage/SOLAR-10.7B-v1.0}"
  pick_cal_dir
  if [ -z "${ENERGY_CARD:-}" ]; then
    for f in "$RUNS_DIR"/energy-refit_*/fit/energycurve_card.csv; do
      if [ -f "$f" ]; then ENERGY_CARD="$f"; fi
    done
  fi
  if [ -z "${ENERGY_CARD:-}" ] || [ ! -f "$ENERGY_CARD" ]; then
    echo "no frozen card model (runs/energy-refit_*/fit/energycurve_card.csv): run energy-refit, or set ENERGY_CARD"
    exit 1
  fi
  ENERGY_CARD="$(cd "$(dirname "$ENERGY_CARD")" && pwd)/$(basename "$ENERGY_CARD")"
  ename="$(basename "$ENERGY_CARD" .csv)"
  if [ ! -f "${ENERGY_CARD%.csv}_curve.csv" ]; then
    echo "note: no ${ENERGY_CARD%.csv}_curve.csv: softmax and elementwise are priced by lines"
  fi
  cf="$CAL_DIR/card_factors.csv"
  REPORT_RUN="$RUNS_DIR/heldout_$stamp"; mkdir -p "$REPORT_RUN"
  sim_t="${SIM_TIME:-06:00:00}"
  all=(); pairs=(); labels=()
  echo "held-out test: frozen card model $ENERGY_CARD, time factors $cf"
  IFS=',' read -ra ids <<< "$HELDOUT_MODELS"
  for id in "${ids[@]}"; do
    id="$(echo "$id" | tr -d '[:space:]')"
    if [ -z "$id" ]; then continue; fi
    slug="$(basename "$id" | tr '[:upper:]' '[:lower:]')"
    d="$RUNS_DIR/heldout-${slug}_$stamp"; mkdir -p "$d"
    fid=$(jobid "$(FETCH_MODELS="$id" sbatch --parsable --job-name="ps-$slug-fetch" \
           --time="${FETCH_TIME:-04:00:00}" --output="$d/%x-%j.out" --export="$common" \
           "$HERE/fetch.SBATCH")")
    # shellcheck disable=SC2086
    mid=$(jobid "$(sbatch --parsable --job-name="ps-$slug-measure" --time="${MEAS_TIME:-01:00:00}" \
           --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS --dependency="afterok:$fid" --kill-on-invalid-dep=yes \
           --output="$d/%x-%j.out" --export="$common,MODEL=qwen3,MODEL_ID=$id,RUN_DIR=$d" \
           "$HERE/measure.SBATCH")")
    # One model's simulate jobs run one after the other: each writes the model's templates/ files.
    nid="$(sim "ps-$slug-heldout-simulate" "$d" "$sim_t" "afterok:$mid" "$cf" "$ENERGY_CARD")"
    all+=("$fid" "$mid" "$nid"); oid=""
    if [ "${OLD_SIM:-1}" = 1 ]; then
      oid="$(sim "ps-$slug-energaizer-simulate" "$d" "$sim_t" "afterok:$mid,afterany:$nid" "$cf")"
      all+=("$oid")
    fi
    pairs+=(--pair "$d/compare_out_factors_card_factors" \
                   "$d/compare_out_factors_card_factors_energy_$ename" "$slug")
    labels+=("$slug")
    echo "  $id: fetch $fid (CPU), measure $mid (A100), simulate $nid${oid:+, EnergAIzer simulate $oid} (CPU)"
    echo "      folder $d"
  done
  if [ "${#labels[@]}" -eq 0 ]; then echo "HELDOUT_MODELS has no model ids"; exit 1; fi
  deps="$(IFS=:; echo "${all[*]}")"
  rid=$(jobid "$(sbatch --parsable --job-name=ps-heldout-report --dependency="afterany:$deps" \
         --output="$REPORT_RUN/%x-%j.out" --export="$common,REPORT_DIR=$REPORT_RUN/report" \
         "$HERE/energy_report.SBATCH" --models-only "${pairs[@]}" \
         --new-model "$(IFS=,; echo "${labels[*]}")" \
         --old-label "EnergAIzer energies with the GEMM patch, same time factors")")
  echo "  report   $rid (CPU, after all)  $REPORT_RUN/ps-heldout-report-$rid.out  ends ENERGY REPORT DONE"
  echo "  logs in each folder: ps-<model>-fetch (ends FETCH DONE), -measure (MEASURE DONE),"
  echo "  -heldout-simulate and -energaizer-simulate; plots and the zip in each folder's compare_out_*"
  ;;
esac
echo "watch: squeue -u \$USER     follow a log: tail -f <log>"
