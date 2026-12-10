#!/bin/bash
#SBATCH --job-name=ps-measure
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# The GPU half of one model's run: idle floor and clock check, kernel profiles, the real
# traffic runs, and (GPT-2) the measured prices. Writes $RUN_DIR/measure.pkl.
# Submit with:  bash hpc/run.sh gpt2   (or qwen3, qwen3-32b, olmo2-7b, olmo2-13b, phi4).
# run.sh adds --gres and --time, and sets MODEL (the script) and MODEL_ID (the checkpoint).
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh gpt2|qwen3}"
: "${MODEL:?submit with: bash hpc/run.sh gpt2|qwen3}"
: "${RUN_DIR:?submit with: bash hpc/run.sh gpt2|qwen3}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | model $MODEL ${MODEL_ID:-} | $(date) | GPU_FREQ $GPU_FREQ"
echo "run dir $RUN_DIR"
nvidia-smi --query-gpu=index,name,uuid,clocks.sm,clocks.max.sm,clocks.mem,power.draw \
           --format=csv || true

ARGS=(measure --run-dir "$RUN_DIR")
if [ "${NO_CLOCK_CHECK:-0}" = 1 ]; then ARGS+=(--no-clock-check); fi
if [ -n "${CONDITIONS:-}" ]; then ARGS+=(--conditions "$CONDITIONS"); fi

# --gpu-freq applies to this srun step: Torch refuses nvidia-smi -lgc, Slurm can set it.
# GPU_FREQ=none (run.sh freq, "boost"): no lock, the card's own clocks under its power cap.
FREQ_ARGS=(--gpu-freq="${GPU_FREQ},verbose")
if [ "$GPU_FREQ" = none ]; then FREQ_ARGS=(); fi
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-8}" ${FREQ_ARGS[@]+"${FREQ_ARGS[@]}"} \
  "$SING" exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
    source /ext3/env.sh
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
    cd "$REPO_DIR"
    exec python -u "hpc/${MODEL}_run.py" "$@"' _ "${ARGS[@]}"
