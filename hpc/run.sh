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
#   bash hpc/run.sh simulate RUN_DIR   redo only the CPU half of an earlier run
#     (REAL_KERNEL_TIMES=1 in front: LLM runs only, the simulator with the profiler's kernel times;
#      KERNEL_TIME_FACTORS=<csv> in front: kernel times corrected with a fit from calibrate)
#   bash hpc/run.sh calibrate [RUN_DIR ...]   fit a kernel-time correction, held-out checks (CPU)
#   bash hpc/run.sh tiling             is EnergAIzer's kernel choice the GEMM energy error? A100 bench,
#                                      then the CPU check with the error budget (chained)
#   bash hpc/run.sh tiling-check [BENCH_DIR]  the CPU check alone (stage 3 only with a BENCH_DIR)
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
case "$what" in stage|smoke|gpt2|qwen3|qwen3-32b|olmo2-7b|olmo2-13b|phi4|simulate|calibrate|tiling|tiling-check) ;; *)
  sed -n '2,24p' "$0"; exit 1 ;;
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

gpt2|qwen3|qwen3-32b|olmo2-7b|olmo2-13b|phi4)
  # MODEL is the script (hpc/<MODEL>_run.py); MODEL_ID the checkpoint it loads.
  MODEL=qwen3; meas_t=00:45:00; sim_t=04:00:00
  case "$what" in
    gpt2)      MODEL=gpt2; MODEL_ID=gpt2; meas_t=00:30:00; sim_t=02:00:00 ;;
    qwen3)     MODEL_ID=Qwen/Qwen3-14B ;;
    qwen3-32b) MODEL_ID=Qwen/Qwen3-32B; meas_t=01:00:00; sim_t=06:00:00 ;;
    olmo2-7b)  MODEL_ID=allenai/OLMo-2-1124-7B ;;
    olmo2-13b) MODEL_ID=allenai/OLMo-2-1124-13B ;;
    phi4)      MODEL_ID=microsoft/phi-4 ;;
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
    qwen3_*|olmo2-7b_*|olmo2-13b_*|phi4_*)         MODEL=qwen3 ;;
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
esac
echo "watch: squeue -u \$USER     follow a log: tail -f <log>"
