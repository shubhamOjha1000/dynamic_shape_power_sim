#!/bin/bash
#SBATCH --job-name=ps-energy-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
# The card's energy per kernel: every kind of kernel the LLM simulator prices, alone on one A100
# at 900 MHz (hpc/energy_bench.py). Writes $BENCH_DIR. BENCH_ARGS="--quick --max-min 20" is the
# short subset run on other cards to compare them. Submit with:  bash hpc/run.sh energy
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh energy}"
: "${BENCH_DIR:?submit with: bash hpc/run.sh energy}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date) | GPU_FREQ $GPU_FREQ | args ${BENCH_ARGS:-}"
echo "output $BENCH_DIR"
nvidia-smi --query-gpu=index,name,uuid,clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu \
           --format=csv || true

# --gpu-freq applies to this srun step: Torch refuses nvidia-smi -lgc, Slurm can set it.
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" --gpu-freq="${GPU_FREQ},verbose" \
  "$SING" exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
    source /ext3/env.sh
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
    cd "$REPO_DIR"
    exec python -u hpc/energy_bench.py --out "$BENCH_DIR" ${BENCH_ARGS:-}'
