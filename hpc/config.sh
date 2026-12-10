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

# The card: CARD=a100 (default, the validated baseline), h100 or h200. It sets the Slurm
# constraint, the locked clocks and the runs folder. Another card's runs live in their own folder
# (runs_h100/, ...) because calibrate, energy and heldout pick "the newest run" and must never mix
# cards. a100: 900 MHz is the clock EnergAIzer's tables were measured at, 1593 MHz the A100-80GB's
# memory clock; --constraint=a100 lands on a100_tandon (ga* nodes). h100 / h200: 1185 MHz, 60% of
# their 1980 MHz as 900 is of the A100's 1410, with their only memory clock (probed on Torch
# 2026-12-10: the lock holds under load, no throttle). Each value can still be overridden; set
# EXTRA_SBATCH_ARGS="" to drop the constraint.
: "${CARD:=a100}"
case "$CARD" in
  a100) _ps_c=a100; _ps_f=900,memory=1593;  _ps_t=900;  _ps_r=runs ;;
  h100) _ps_c=h100; _ps_f=1185,memory=2619; _ps_t=1185; _ps_r=runs_h100 ;;
  h200) _ps_c=h200; _ps_f=1185,memory=3201; _ps_t=1185; _ps_r=runs_h200 ;;
  *) echo "config.sh: unknown CARD=$CARD (a100, h100 or h200)" >&2; return 1 2>/dev/null || exit 1 ;;
esac
: "${RUNS_DIR:=$POWERSIM_ROOT/$_ps_r}"                             # one folder per run
: "${GPU_FREQ:=$_ps_f}"
: "${TARGET_MHZ:=$_ps_t}"                                          # the clock checks expect this
: "${GPU_GRES:=gpu:1}"
: "${EXTRA_SBATCH_ARGS=--constraint=$_ps_c}"
unset _ps_c _ps_f _ps_t _ps_r

# Singularity or Apptainer, whichever this node has.
if [ -z "${SING:-}" ]; then
  SING="$(command -v singularity || command -v apptainer || true)"
fi

export POWERSIM_ROOT REPO_DIR ART_DIR ART_REPO OVERLAY SIF HF_HOME LOG_DIR RUNS_DIR \
       CARD GPU_FREQ TARGET_MHZ GPU_GRES EXTRA_SBATCH_ARGS SING
