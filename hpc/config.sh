# hpc/config.sh -- paths and knobs for the Torch jobs, sourced by run.sh and every .SBATCH.
# Every value can be overridden by exporting it before `bash hpc/run.sh ...`.
# No NetIDs or account names here: $USER and SBATCH_ACCOUNT come from your login.

: "${POWERSIM_ROOT:=/scratch/$USER/powersim}"                     # everything for this project
: "${REPO_DIR:=$POWERSIM_ROOT/dynamic_shape_power_sim}"            # this repo's checkout
: "${ART_DIR:=$POWERSIM_ROOT/energaizer}"                          # EnergAIzer checkout + tables
: "${ART_REPO:=https://github.com/shubhamOjha1000/single_kernel_GPU_model.git}"
# The power-measurement overlay already set up on Torch (Python 3.12, torch 2.15, transformers
# 4.57.6, nvidia-ml-py). The stage job adds what EnergAIzer and the simulator still need.
: "${OVERLAY:=/scratch/$USER/power/power.ext3}"
: "${SIF:=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}"
# Set in every job on purpose: the login shell's HF_HOME carries into the container and may
# point somewhere else. POWERSIM_HF_HOME overrides it.
HF_HOME="${POWERSIM_HF_HOME:-/scratch/$USER/hf_cache}"
: "${LOG_DIR:=$POWERSIM_ROOT/logs}"                                # stage logs
: "${RUNS_DIR:=$POWERSIM_ROOT/runs}"                               # one folder per run

# GPU jobs. 900 MHz is the clock EnergAIzer's tables were measured at; 1593 MHz is the
# A100-80GB's memory clock. Torch: no partition, --gres=gpu:1 --constraint=a100 lands on
# a100_tandon (ga* nodes). Set EXTRA_SBATCH_ARGS="" to drop the constraint.
: "${GPU_FREQ:=900,memory=1593}"
: "${GPU_GRES:=gpu:1}"
: "${EXTRA_SBATCH_ARGS=--constraint=a100}"

# Singularity or Apptainer, whichever this node has.
if [ -z "${SING:-}" ]; then
  SING="$(command -v singularity || command -v apptainer || true)"
fi

export POWERSIM_ROOT REPO_DIR ART_DIR ART_REPO OVERLAY SIF HF_HOME LOG_DIR RUNS_DIR \
       GPU_FREQ GPU_GRES EXTRA_SBATCH_ARGS SING
