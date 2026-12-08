#!/bin/bash
#SBATCH --job-name=ps-tiling-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# Stage 2 of the tiling test: every decode GEMM shape of the five LLMs, alone on one A100 at
# 900 MHz, in EnergAIzer's way and the model's way (hpc/gemm_bench.py). Writes $BENCH_DIR.
# Submit with:  bash hpc/run.sh tiling
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh tiling}"
: "${BENCH_DIR:?submit with: bash hpc/run.sh tiling}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date) | GPU_FREQ $GPU_FREQ"
echo "output $BENCH_DIR"
nvidia-smi --query-gpu=index,name,uuid,clocks.sm,clocks.max.sm,clocks.mem,power.draw \
           --format=csv || true

# --gpu-freq applies to this srun step: Torch refuses nvidia-smi -lgc, Slurm can set it.
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" --gpu-freq="${GPU_FREQ},verbose" \
  "$SING" exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
    source /ext3/env.sh
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
    cd "$REPO_DIR"
    exec python -u hpc/gemm_bench.py --out "$BENCH_DIR"'
