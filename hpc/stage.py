"""
One-time staging on /scratch, run by hpc/stage.SBATCH on a CPU node with internet:

  1. EnergAIzer's checkout and its measured tables (~GB, from Google Drive)
  2. the model weights into HF_HOME. gpt2 0.5 GB, Qwen/Qwen3-14B 29.5 GB, Qwen/Qwen3-32B
     ~66 GB, microsoft/phi-4 ~29 GB; allenai/OLMo-2-1124-7B ~29 GB and -13B ~55 GB, because
     OLMo-2 is stored in fp32 (loaded as bf16). About 210 GB in all.
     STAGE_MODELS=<comma list> stages only those.
  3. the dynshape unit tests that the notebooks ran first
  4. an offline check: every model config loads with HF_HUB_OFFLINE=1, and each LLM has a
     kernel template (dynshape/llama.py)

Safe to rerun: whatever is already there is kept. Written by hand and not run before
its first use on Torch.

--weights-only (hpc/fetch.SBATCH): steps 2 and 4 only, for a model added later.
"""

import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402

# Only what from_pretrained needs: configs and safetensors (no tokenizer: prompts are random ids).
ALLOW = ['*.json', '*.safetensors', '*.txt']
MODELS = ('gpt2,Qwen/Qwen3-14B,Qwen/Qwen3-32B,allenai/OLMo-2-1124-7B,allenai/OLMo-2-1124-13B,'
          'microsoft/phi-4')

# Run offline in a fresh python: each config loads from the cache, and each LLM's config is
# one dynshape/llama.py has a template for (from_hf_config raises otherwise).
OFFLINE_CHECK = r'''
import sys
from transformers import AutoConfig
from dynshape.llama import LlamaShape, n_template_entries
bad = 0
for m in sys.argv[1:]:
    c = AutoConfig.from_pretrained(m)
    line = f"  {m}: {c.model_type}, {c.num_hidden_layers} layers"
    if c.model_type != "gpt2":
        try:
            s = LlamaShape.from_hf_config(c, name=m.split("/")[-1].lower())
            line += (f", {s.family} template with {n_template_entries(s)} entries, "
                     f"{s.parameters() / 1e9:.1f} B parameters")
        except ValueError as exc:
            line += f", NO TEMPLATE: {exc}"
            bad += 1
    print(line)
sys.exit(1 if bad else 0)
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--art-dir', required=True)
    p.add_argument('--models', default=MODELS)
    p.add_argument('--weights-only', action='store_true',
                   help='download and check weights only: no EnergAIzer, no unit tests')
    a = p.parse_args()
    pc.enter_repo()
    failed = []

    pc.banner('Versions')
    for mod in ('torch', 'transformers', 'accelerate', 'huggingface_hub', 'pynvml', 'numpy',
                'pandas', 'scipy', 'sklearn', 'cvxpy', 'matplotlib', 'dynshape'):
        try:
            m = __import__(mod)
            print(f'  {mod:16s} {getattr(m, "__version__", "?")}')
        except Exception as exc:
            print(f'  {mod:16s} NOT IMPORTABLE: {type(exc).__name__}: {exc}')
            failed.append(f'import {mod}')
    print(f"  git commit       {pc.git_commit(pc.REPO_DIR)}")
    print(f"  HF_HOME          {os.environ.get('HF_HOME')}")

    if not a.weights_only:
        pc.banner("EnergAIzer's checkout and tables")
        try:
            from dynshape.energaizer import (clone_artifact, download_lut, lut_status,
                                             locate_artifact)
            root = clone_artifact(a.art_dir)
            download_lut(root)
            st = lut_status(locate_artifact(root))
            if not st['complete']:
                raise RuntimeError(f"missing {len(st['missing'])} tables: {st['missing'][:4]}")
            print(f"tables complete: {len(st['present'])} files, {st['total_mb']:.0f} MB in "
                  f"{st['lut_dir']}")
        except Exception as exc:
            print(f'FAILED: {type(exc).__name__}: {exc}')
            failed.append('EnergAIzer tables')

    pc.banner('Model weights')
    from huggingface_hub import snapshot_download
    models = [m.strip() for m in a.models.split(',') if m.strip()]
    for mid in models:
        t0 = time.time()
        try:
            path = snapshot_download(mid, allow_patterns=ALLOW)
            files = [os.path.join(d, f) for d, _s, fs in os.walk(path) for f in fs]
            gb = sum(os.path.getsize(f) for f in files) / 1e9
            n_st = sum(f.endswith('.safetensors') for f in files)
            print(f'{mid}: {gb:.1f} GB, {n_st} safetensors files in {path}   '
                  f'[{time.time() - t0:.0f} s]', flush=True)
            if not n_st:
                print(f'{mid}: FAILED -- no .safetensors weights in this repo')
                failed.append(f'download {mid}')
        except Exception as exc:
            print(f'{mid}: FAILED {type(exc).__name__}: {exc}')
            failed.append(f'download {mid}')

    if not a.weights_only:
        pc.banner('Unit tests (CPU)')
        if not pc.run_unit_tests(['tests/test_extras.py', 'tests/test_llama.py']):
            failed.append('unit tests')

    pc.banner('Offline check')
    r = subprocess.run([sys.executable, '-c', OFFLINE_CHECK, *models],
                       env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
                       capture_output=True, text=True, cwd=pc.REPO_DIR)
    print((r.stdout + r.stderr).strip()[-3000:])
    if r.returncode != 0:
        failed.append('offline config load / template check')

    what = 'FETCH' if a.weights_only else 'STAGE'
    pc.banner(f'{what} DONE' if not failed else f'{what} FAILED: ' + '; '.join(failed))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
