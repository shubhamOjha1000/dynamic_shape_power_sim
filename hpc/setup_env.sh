#!/bin/bash
# Build the Python environment for the power-trace jobs inside a Singularity overlay
# ($OVERLAY, mounted at /ext3). stage.SBATCH runs this when the overlay does not exist yet.
#
#   python 3.12, torch $TORCH_SPEC, transformers $TRANSFORMERS_SPEC (the version the extra
#   kernel lists were matched to on Colab), nvidia-ml-py, EnergAIzer's dependencies.
#
# An existing overlay is never deleted: REBUILD_ENV=1 renames it to *.old.<time> first.
# Written by hand and not run before its first use on Torch.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${REPO_DIR:=$(cd "$HERE/.." && pwd)}"
source "$HERE/config.sh"

: "${PYTHON_VERSION:=3.12}"
: "${TORCH_SPEC:=torch==2.11.*}"               # Colab had torch 2.11 when the extras were matched
: "${TRANSFORMERS_SPEC:=transformers==4.57.6}"
: "${OVERLAY_SIZE_MB:=15360}"
MINIFORGE="$POWERSIM_ROOT/Miniforge3-Linux-x86_64.sh"

# ---------------------------------------------------------------- inside the container
if [ "${1:-}" = "--inside" ]; then
  export TMPDIR="$POWERSIM_ROOT/tmp"; mkdir -p "$TMPDIR"
  if [ ! -x /ext3/miniforge3/bin/conda ]; then
    bash "$MINIFORGE" -b -p /ext3/miniforge3
  fi
  if [ ! -x /ext3/env/bin/python ]; then
    /ext3/miniforge3/bin/conda create -y -p /ext3/env "python=$PYTHON_VERSION" pip git
  fi
  cat > /ext3/env.sh <<'EOF'
#!/bin/bash
# The power-trace environment: python, pip and git from /ext3/env.
export PATH=/ext3/env/bin:$PATH
export PYTHONNOUSERSITE=1          # ignore ~/.local, which may hold transformers 5
EOF
  source /ext3/env.sh
  python -m pip install --no-cache-dir --upgrade pip
  if ! python -m pip install --no-cache-dir "$TORCH_SPEC"; then
    echo "!!! could not install $TORCH_SPEC; installing the newest torch instead."
    echo "!!! Kernel counts may differ from Colab's; the version is recorded in every run."
    python -m pip install --no-cache-dir torch
  fi
  python -m pip install --no-cache-dir "$TRANSFORMERS_SPEC" accelerate huggingface_hub \
      safetensors nvidia-ml-py numpy pandas matplotlib scipy scikit-learn cvxpy opt-einsum \
      pyyaml tqdm gdown pytest
  python - <<'EOF'
import torch, transformers, pynvml, cvxpy
print(f'torch {torch.__version__} (CUDA {torch.version.cuda}) | transformers '
      f'{transformers.__version__} | cvxpy {cvxpy.__version__}')
EOF
  echo "environment ready in the overlay"
  exit 0
fi

# ---------------------------------------------------------------- on the host
[ -n "$SING" ] || { echo "neither singularity nor apptainer found on $(hostname)"; exit 1; }
[ -f "$SIF" ] || { echo "image not found: $SIF (set SIF=... to another .sif)"; exit 1; }
mkdir -p "$POWERSIM_ROOT"

if [ -f "$OVERLAY" ] && [ "${REBUILD_ENV:-0}" = 1 ]; then
  old="$OVERLAY.old.$(date +%Y%m%d_%H%M%S)"
  echo "REBUILD_ENV=1: keeping the old overlay as $old"
  mv "$OVERLAY" "$old"
fi

if [ ! -f "$OVERLAY" ]; then
  made=0
  for tpl in ${OVERLAY_TEMPLATE:-} \
             /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz \
             /scratch/work/public/overlay-fs-ext3/overlay-15GB-500K.ext3.gz; do
    if [ -n "$tpl" ] && [ -f "$tpl" ]; then
      echo "overlay from template $tpl"
      case "$tpl" in
        *.gz) gunzip -c "$tpl" > "$OVERLAY" ;;
        *)    cp "$tpl" "$OVERLAY" ;;
      esac
      made=1; break
    fi
  done
  if [ "$made" = 0 ]; then
    echo "no overlay template found; creating a ${OVERLAY_SIZE_MB} MB overlay with $SING"
    "$SING" overlay create --size "$OVERLAY_SIZE_MB" "$OVERLAY"
  fi
fi

if [ ! -f "$MINIFORGE" ]; then
  url=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  if command -v curl >/dev/null; then curl -fsSL -o "$MINIFORGE" "$url"
  else wget -q -O "$MINIFORGE" "$url"; fi
fi

"$SING" exec --overlay "$OVERLAY:rw" "$SIF" /bin/bash "$HERE/setup_env.sh" --inside
