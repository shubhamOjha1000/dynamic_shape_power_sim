#!/bin/bash
# Submit the power-trace jobs on Torch. Run from the login node, inside this repo's checkout.
#
#   bash hpc/run.sh stage              once: environment, EnergAIzer + tables, weights, tests (CPU)
#   bash hpc/run.sh smoke              a few minutes on one A100: checks before the real runs
#   bash hpc/run.sh gpt2               measure on the A100, then simulate on CPU (chained)
#   bash hpc/run.sh qwen3              the same for Qwen3-14B
#   bash hpc/run.sh simulate RUN_DIR   redo only the CPU half of an earlier run
#
# Needs SBATCH_ACCOUNT exported (my_slurm_accounts lists yours). Optional knobs:
#   CONDITIONS=light        only these conditions (comma list) in the measure job
#   NO_CLOCK_CHECK=1        measure even if the clock under load is not 900 MHz
#   GPU_GRES / EXTRA_SBATCH_ARGS   GPU request (default --gres=gpu:1 --constraint=a100)
#   MEAS_TIME / SIM_TIME    time limits (defaults below; GPU jobs kept short on purpose)
# Submit from a torch-login prompt, never from inside a compute-node session.
# Written by hand and not run before its first use on Torch.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_DIR="$(cd "$HERE/.." && pwd)"
source "$HERE/config.sh"

what="${1:-}"
case "$what" in stage|smoke|gpt2|qwen3|simulate) ;; *)
  sed -n '2,17p' "$0"; exit 1 ;;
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

gpt2|qwen3)
  MODEL="$what"
  if [ "$MODEL" = gpt2 ]; then meas_t="${MEAS_TIME:-00:30:00}"; sim_t="${SIM_TIME:-02:00:00}"
  else                         meas_t="${MEAS_TIME:-00:45:00}"; sim_t="${SIM_TIME:-04:00:00}"; fi
  RUN_DIR="$RUNS_DIR/${MODEL}_$stamp"; mkdir -p "$RUN_DIR"
  exports="ALL,REPO_DIR=$REPO_DIR,MODEL=$MODEL,RUN_DIR=$RUN_DIR"
  # shellcheck disable=SC2086
  mid=$(jobid "$(sbatch --parsable --job-name="ps-$MODEL-measure" --time="$meas_t" \
         --gres="$GPU_GRES" $EXTRA_SBATCH_ARGS --output="$RUN_DIR/%x-%j.out" \
         --export="$exports" "$HERE/measure.SBATCH")")
  sid=$(jobid "$(sbatch --parsable --job-name="ps-$MODEL-simulate" --time="$sim_t" \
         --dependency="afterok:$mid" --kill-on-invalid-dep=yes \
         --output="$RUN_DIR/%x-%j.out" --export="$exports" "$HERE/simulate.SBATCH")")
  echo "$MODEL: measure job $mid (A100), then simulate job $sid (CPU, starts if measure succeeds)"
  echo "  run dir : $RUN_DIR"
  echo "  logs    : $RUN_DIR/ps-$MODEL-measure-$mid.out, $RUN_DIR/ps-$MODEL-simulate-$sid.out"
  echo "  results : $RUN_DIR/compare_out/  and the zip in $RUN_DIR"
  ;;

simulate)
  RUN_DIR="$(cd "${2:?usage: bash hpc/run.sh simulate RUN_DIR}" && pwd)"
  [ -f "$RUN_DIR/measure.pkl" ] || { echo "no measure.pkl in $RUN_DIR"; exit 1; }
  case "$(basename "$RUN_DIR")" in            # run folders are named <model>_<time>
    qwen3_*) MODEL=qwen3 ;;
    gpt2_*)  MODEL=gpt2 ;;
    *)       MODEL="${MODEL:?set MODEL=gpt2 or MODEL=qwen3 for this folder}" ;;
  esac
  if [ "$MODEL" = gpt2 ]; then sim_t="${SIM_TIME:-02:00:00}"; else sim_t="${SIM_TIME:-04:00:00}"; fi
  sid=$(jobid "$(sbatch --parsable --job-name="ps-$MODEL-simulate" --time="$sim_t" \
         --output="$RUN_DIR/%x-%j.out" \
         --export="ALL,REPO_DIR=$REPO_DIR,MODEL=$MODEL,RUN_DIR=$RUN_DIR" "$HERE/simulate.SBATCH")")
  echo "$MODEL simulate job $sid on $RUN_DIR"
  echo "  log: $RUN_DIR/ps-$MODEL-simulate-$sid.out"
  ;;
esac
echo "watch: squeue -u \$USER     follow a log: tail -f <log>"
