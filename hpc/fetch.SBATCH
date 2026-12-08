#!/bin/bash
#SBATCH --job-name=ps-fetch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Download model weights into HF_HOME on a CPU node with internet, without touching the
# environment or EnergAIzer (stage.py --weights-only; the overlay is opened read-only, so other
# jobs may run meanwhile). Models already in the cache are kept.
# Submit with:  FETCH_MODELS=Qwen/Qwen3-8B bash hpc/run.sh fetch   (bash hpc/run.sh energy does it)
set -euo pipefail
: "${REPO_DIR:?submit with: bash hpc/run.sh fetch}"
: "${FETCH_MODELS:?set FETCH_MODELS=<comma list of Hugging Face ids>}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date) | models $FETCH_MODELS | HF_HOME $HF_HOME"

"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  exec python -u hpc/stage.py --art-dir "$ART_DIR" --models "$FETCH_MODELS" --weights-only'
