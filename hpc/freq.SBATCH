#!/bin/bash
#SBATCH --job-name=ps-freq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# The CPU steps of the clock sweep (bash hpc/run.sh freq): the first argument is the script,
# hpc/freq_rule.py (each clock predicted from the others) or hpc/freq_report.py (the report);
# the rest are its arguments. SWEEP_DIR is the sweep's folder.
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh freq}"
: "${SWEEP_DIR:?submit with: bash hpc/run.sh freq}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date) | $1 | sweep $SWEEP_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
       OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  script="$1"; shift
  exec python -u "hpc/$script" --sweep-dir "$SWEEP_DIR" "$@"' _ "$@"
