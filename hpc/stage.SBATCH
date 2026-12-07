#!/bin/bash
#SBATCH --job-name=ps-stage
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
# One-time setup on a CPU node (needs internet): the Python overlay, EnergAIzer and its
# tables, the model weights, the unit tests. Submit with:  bash hpc/run.sh stage
# Safe to resubmit: finished parts are kept.
set -euo pipefail
: "${REPO_DIR:?REPO_DIR is not set -- submit with: bash hpc/run.sh stage}"
source "$REPO_DIR/hpc/config.sh"
echo "host $(hostname) | job ${SLURM_JOB_ID:-?} | $(date)"
echo "repo $REPO_DIR | overlay $OVERLAY | EnergAIzer $ART_DIR | HF_HOME $HF_HOME"

for url in https://github.com https://huggingface.co https://pypi.org; do
  code=$(curl -s -o /dev/null -m 20 -w '%{http_code}' "$url" || true)
  echo "internet: $url -> ${code:-none}"
done

# 1. the Python environment: adds the missing packages to $OVERLAY (needs it closed:
#    no other power-trace job may be running), or builds a new overlay if there is none
bash "$REPO_DIR/hpc/setup_env.sh"

# 2. EnergAIzer's code (its tables come in step 3)
if [ ! -d "$ART_DIR" ]; then
  git clone --depth 1 "$ART_REPO" "$ART_DIR"
fi

# 3. tables, weights, unit tests, offline check
"$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
  source /ext3/env.sh
  export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONNOUSERSITE=1
  cd "$REPO_DIR"
  exec python -u hpc/stage.py --art-dir "$ART_DIR" --models "${STAGE_MODELS:-gpt2,Qwen/Qwen3-14B}"'
