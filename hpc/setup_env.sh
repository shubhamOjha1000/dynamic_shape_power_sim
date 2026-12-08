#!/bin/bash
# The Python environment for the power-trace jobs, in a Singularity overlay ($OVERLAY,
# mounted at /ext3). Run by stage.SBATCH on a CPU compute node (not the login node).
#
#   overlay exists  -> add only the packages it is missing (hpc/check_env.py lists them);
#                      its torch is kept
#   no overlay      -> build a new one: python 3.12, $TORCH_SPEC, transformers 4.57.6, ...
#
# Writing to an overlay on Torch needs --fakeroot, and nothing else may have the overlay
# open at the time: do not run this while a measure/simulate/smoke job is running.
# An existing overlay is never deleted: REBUILD_ENV=1 renames it to *.old.<time> first.
# Written by hand and not run before its first use on Torch.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${REPO_DIR:=$(cd "$HERE/.." && pwd)}"
source "$HERE/config.sh"

: "${PYTHON_VERSION:=3.12}"
: "${TORCH_SPEC:=torch==2.11.*}"               # only for a new overlay (Colab had torch 2.11)
: "${TRANSFORMERS_SPEC:=transformers==4.57.6}"
: "${OVERLAY_SIZE_MB:=15360}"
MINIFORGE="$POWERSIM_ROOT/Miniforge3-Linux-x86_64.sh"
export TMPDIR="$POWERSIM_ROOT/tmp"; mkdir -p "$TMPDIR"

# ---------------------------------------------------------------- inside: build a new env
if [ "${1:-}" = "--inside" ]; then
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
    python -m pip install --no-cache-dir torch
  fi
  python -m pip install --no-cache-dir "$TRANSFORMERS_SPEC" accelerate huggingface_hub \
      safetensors nvidia-ml-py numpy 'pandas<3' matplotlib scipy scikit-learn cvxpy opt-einsum \
      pyyaml tqdm gdown pytest
  echo "new environment ready in the overlay"
  exit 0
fi

# ---------------------------------------------------------------- on the host
[ -n "$SING" ] || { echo "neither singularity nor apptainer found on $(hostname)"; exit 1; }
[ -f "$SIF" ] || { echo "image not found: $SIF (set SIF=... to another .sif)"; exit 1; }

if [ -f "$OVERLAY" ] && [ "${REBUILD_ENV:-0}" = 1 ]; then
  old="$OVERLAY.old.$(date +%Y%m%d_%H%M%S)"
  echo "REBUILD_ENV=1: keeping the old overlay as $old"
  mv "$OVERLAY" "$old"
fi

if [ -f "$OVERLAY" ]; then
  echo "environment: $OVERLAY exists; checking what it is missing"
  missing=$("$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c \
            'source /ext3/env.sh; export PYTHONNOUSERSITE=1; python "$REPO_DIR/hpc/check_env.py"')
  if [ -z "$missing" ]; then
    echo "environment: nothing missing"
    exit 0
  fi
  echo "environment: installing $missing (torch is kept)"
  "$SING" exec --fakeroot --overlay "$OVERLAY:rw" "$SIF" /bin/bash -c \
      "source /ext3/env.sh; export PYTHONNOUSERSITE=1 TMPDIR='$TMPDIR'; python -m pip install --no-cache-dir $missing"
  left=$("$SING" exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c \
         'source /ext3/env.sh; export PYTHONNOUSERSITE=1; python "$REPO_DIR/hpc/check_env.py"')
  [ -z "$left" ] || { echo "still missing after pip: $left"; exit 1; }
  echo "environment: complete"
  exit 0
fi

# no overlay: build one
mkdir -p "$(dirname "$OVERLAY")"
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
if [ ! -f "$MINIFORGE" ]; then
  url=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  if command -v curl >/dev/null; then curl -fsSL -o "$MINIFORGE" "$url"
  else wget -q -O "$MINIFORGE" "$url"; fi
fi
"$SING" exec --fakeroot --overlay "$OVERLAY:rw" "$SIF" /bin/bash "$HERE/setup_env.sh" --inside
