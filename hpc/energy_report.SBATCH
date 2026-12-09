#!/bin/bash
#SBATCH --job-name=ps-energy-report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
# The energy test's report (hpc/energy_report.py, CPU only, reads files): starts when every other
# job of `bash hpc/run.sh energy` has ended, whatever their result (afterany), and says what is
# missing. Arguments: --pair OLD_DIR NEW_DIR LABEL ... --new-model LABEL (run.sh passes them).
# BENCH_DIR and FIT_DIR are needed unless the arguments include --models-only (run.sh heldout).
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh energy}"
: "${REPORT_DIR:?submit with: bash hpc/run.sh energy}"
BENCH_DIR="${BENCH_DIR:-}"; FIT_DIR="${FIT_DIR:-}"; export BENCH_DIR FIT_DIR
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date)"

"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  exec python -u hpc/energy_report.py --bench-dir "$BENCH_DIR" --fit-dir "$FIT_DIR" \
       --cards-dir "${CARDS_DIR:-}" --out "$REPORT_DIR" --prefix "${FIT_PREFIX:-energy}" "$@"' _ "$@"
