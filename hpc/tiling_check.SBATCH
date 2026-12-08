#!/bin/bash
#SBATCH --job-name=ps-tiling-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# Stages 1 and 3 of the tiling test (CPU only): EnergAIzer's kernel choice for every decode GEMM,
# a forced-kernel sweep, a hold-out test on its own table, and, with BENCH_DIR, the error budget
# against the GPU measurements (hpc/tiling_check.py). Arguments: LLM run folders (default: the
# newest of each mode). Submit with:  bash hpc/run.sh tiling   or   bash hpc/run.sh tiling-check
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh tiling-check}"
: "${OUT_DIR:?submit with: bash hpc/run.sh tiling-check}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date)"
echo "output $OUT_DIR   bench ${BENCH_DIR:-none}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
       OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" BENCH_DIR="${BENCH_DIR:-}"

"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  exec python -u hpc/tiling_check.py --out "$OUT_DIR" --runs-dir "$RUNS_DIR" --art-dir "$ART_DIR" \
    ${BENCH_DIR:+--bench "$BENCH_DIR"} "$@"' \
  _ "$@"
