"""
Prints (on stdout, one line) the pip packages the overlay still needs for these jobs, or
nothing if it has them all. Diagnostics go to stderr. Used by hpc/setup_env.sh.
torch is never installed here: the overlay's own torch is kept.
"""

import importlib
import shlex
import sys

NEED = {                      # import name -> pip spec
    'transformers': 'transformers==4.57.6',
    'accelerate': 'accelerate',
    'huggingface_hub': 'huggingface_hub',
    'safetensors': 'safetensors',
    'pynvml': 'nvidia-ml-py',
    'numpy': 'numpy',
    'pandas': 'pandas<3',     # pandas 3 breaks EnergAIzer's parser (GemmLikeParser.py:158)
    'matplotlib': 'matplotlib',
    'scipy': 'scipy',
    'sklearn': 'scikit-learn',
    'cvxpy': 'cvxpy',
    'opt_einsum': 'opt-einsum',
    'yaml': 'pyyaml',
    'tqdm': 'tqdm',
    'gdown': 'gdown',
    'pytest': 'pytest',
}

missing = []
for mod, spec in NEED.items():
    try:
        m = importlib.import_module(mod)
        version = getattr(m, '__version__', '?')
        if mod == 'transformers' and version != '4.57.6':
            print(f'transformers is {version}; these jobs want 4.57.6', file=sys.stderr)
            missing.append(spec)
        elif mod == 'pandas' and int(version.split('.')[0]) >= 3:
            print(f'pandas is {version}; EnergAIzer needs pandas<3', file=sys.stderr)
            missing.append(spec)
        else:
            print(f'  ok  {mod} {version}', file=sys.stderr)
    except Exception as exc:
        print(f'  --  {mod}: {type(exc).__name__}', file=sys.stderr)
        missing.append(spec)
try:
    import torch
    print(f'  ok  torch {torch.__version__} (kept as is)', file=sys.stderr)
except Exception as exc:
    print(f'  !!  torch is not importable ({exc}); this overlay cannot run the jobs',
          file=sys.stderr)
    sys.exit(2)
print(' '.join(shlex.quote(s) for s in missing))   # setup_env.sh pastes this into a shell line
