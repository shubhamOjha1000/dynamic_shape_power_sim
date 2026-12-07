# hpc/config.sh -- paths and knobs for the Torch jobs, sourced by run.sh and every .SBATCH.
# Every value can be overridden by exporting it before `bash hpc/run.sh ...`.
# No NetIDs or account names here: $USER and SBATCH_ACCOUNT come from your login.

: "${POWERSIM_ROOT:=/scratch/$USER/powersim}"                     # everything for this project
: "${REPO_DIR:=$POWERSIM_ROOT/dynamic_shape_power_sim}"            # this repo's checkout
: "${ART_DIR:=$POWERSIM_ROOT/energaizer}"                          # EnergAIzer checkout + tables
: "${ART_REPO:=https://github.com/shubhamOjha1000/single_kernel_GPU_model.git}"
: "${OVERLAY:=$POWERSIM_ROOT/powersim_env.ext3}"                   # the Python environment
: "${SIF:=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}"
: "${HF_HOME:=/scratch/$USER/.huggingface}"     # only used if the cluster profile did not set it
: "${LOG_DIR:=$POWERSIM_ROOT/logs}"                                # stage / smoke logs
: "${RUNS_DIR:=$POWERSIM_ROOT/runs}"                               # one folder per run

# GPU jobs. 900 MHz is the clock EnergAIzer's tables were measured at; 1593 MHz is the
# A100-80GB's memory clock (a 40 GB card would want 1215).
: "${GPU_FREQ:=900,memory=1593}"
: "${GPU_GRES:=gpu:a100:1}"
: "${EXTRA_SBATCH_ARGS:=}"       # e.g. "--constraint=a100" or "--partition=..." for the GPU jobs

# Singularity or Apptainer, whichever this node has.
if [ -z "${SING:-}" ]; then
  SING="$(command -v singularity || command -v apptainer || true)"
fi

export POWERSIM_ROOT REPO_DIR ART_DIR ART_REPO OVERLAY SIF HF_HOME LOG_DIR RUNS_DIR \
       GPU_FREQ GPU_GRES EXTRA_SBATCH_ARGS SING
