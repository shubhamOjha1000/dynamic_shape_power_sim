#!/bin/bash
#SBATCH --job-name=ps-calibrate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Held-out checks of the kernel-time correction over finished LLM runs (CPU only, no GPU):
# hpc/calibrate.py. Arguments: run folders (default: the newest of each LLM mode).
# Submit with:  bash hpc/run.sh calibrate [RUN_DIR ...]
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh calibrate}"
: "${CAL_DIR:?submit with: bash hpc/run.sh calibrate}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date)"
echo "output $CAL_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
       OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  exec python -u hpc/calibrate.py --out "$CAL_DIR" --runs-dir "$RUNS_DIR" --art-dir "$ART_DIR" "$@"' \
  _ "$@"
