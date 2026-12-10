#!/bin/bash
#SBATCH --job-name=ps-card-report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
# A100 against another card (hpc/card_report.py, CPU only, reads files): starts when every other
# job of `bash hpc/run.sh newcard` has ended, whatever their result (afterany). NEWCARD_DIR is the
# newcard folder; the report goes to $NEWCARD_DIR/card_report.
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh newcard}"
: "${NEWCARD_DIR:?submit with: bash hpc/run.sh newcard}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date) | $NEWCARD_DIR"

"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  exec python -u hpc/card_report.py --manifest "$NEWCARD_DIR/manifest.csv" \
       --out "$NEWCARD_DIR/card_report"'
