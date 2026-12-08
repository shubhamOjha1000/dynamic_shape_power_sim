#!/bin/bash
#SBATCH --job-name=ps-simulate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# The CPU half of one model's run: reads $RUN_DIR/measure.pkl, builds EnergAIzer, runs
# the simulator, writes compare_out/ and the zip. No GPU, so Torch's low-GPU-use rule
# does not apply. run.sh starts it after the measure job succeeds (afterok).
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh gpt2|qwen3|simulate}"
: "${MODEL:?submit with: bash hpc/run.sh gpt2|qwen3|simulate}"
: "${RUN_DIR:?submit with: bash hpc/run.sh gpt2|qwen3|simulate}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | model $MODEL | $(date)"
echo "run dir $RUN_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
       OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

ARGS=(simulate --run-dir "$RUN_DIR" --art-dir "$ART_DIR")
# REAL_KERNEL_TIMES=1: the diagnostic with the profiler's kernel times (compare_out_real_kernel_times/)
if [ "${REAL_KERNEL_TIMES:-0}" = 1 ]; then ARGS+=(--real-kernel-times); fi
# KERNEL_TIME_FACTORS=<csv>: the same correction with factors from hpc/calibrate.py
if [ -n "${KERNEL_TIME_FACTORS:-}" ]; then ARGS+=(--kernel-time-factors "$KERNEL_TIME_FACTORS"); fi
# ENERGY_MODEL=<csv>: every kernel's energy from the card model of hpc/energy_fit.py
if [ -n "${ENERGY_MODEL:-}" ]; then ARGS+=(--energy-model "$ENERGY_MODEL"); fi

"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  exec python -u "hpc/${MODEL}_run.py" "$@"' _ "${ARGS[@]}"
