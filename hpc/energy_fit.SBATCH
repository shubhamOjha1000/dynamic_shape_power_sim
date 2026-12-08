#!/bin/bash
#SBATCH --job-name=ps-energy-fit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# The card's energy model from the bench's points, held-out checks, and the split of the LLM
# passes' error by kernel class (hpc/energy_fit.py, CPU only). Arguments: LLM run folders.
# Writes $FIT_DIR/energy_card.csv first, then energy_loo_<model>.csv, then the split.
# Submit with:  bash hpc/run.sh energy
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh energy}"
: "${BENCH_DIR:?submit with: bash hpc/run.sh energy}"
: "${FIT_DIR:?submit with: bash hpc/run.sh energy}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date)"
echo "bench $BENCH_DIR | output $FIT_DIR | calibration ${CAL_DIR:-none}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
       OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  exec python -u hpc/energy_fit.py --bench-dir "$BENCH_DIR" --out "$FIT_DIR" \
       --cal-dir "${CAL_DIR:-}" --art-dir "$ART_DIR" --runs-dir "$RUNS_DIR" \
       --prefix "${FIT_PREFIX:-energy}" "$@"' _ "$@"
