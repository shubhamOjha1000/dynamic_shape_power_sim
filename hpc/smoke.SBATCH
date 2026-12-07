#!/bin/bash
#SBATCH --job-name=ps-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
# A few minutes on one A100: NVML, the 900 MHz clock, the profiler, offline models,
# EnergAIzer's tables, a 3-request real run. Submit with:  bash hpc/run.sh smoke
# (run.sh adds --gres and any EXTRA_SBATCH_ARGS)
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh smoke}"
: "${RUN_DIR:?submit with: bash hpc/run.sh smoke}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date) | GPU_FREQ $GPU_FREQ"
nvidia-smi --query-gpu=index,name,uuid,clocks.sm,clocks.max.sm,clocks.mem,power.draw \
           --format=csv || true

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" --gpu-freq="${GPU_FREQ},verbose" \
  "$SING" exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
    source /ext3/env.sh
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
    cd "$REPO_DIR"
    exec python -u hpc/smoke.py --run-dir "$RUN_DIR" --art-dir "$ART_DIR"'
