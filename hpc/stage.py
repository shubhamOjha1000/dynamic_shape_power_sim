"""
One-time staging on /scratch, run by hpc/stage.SBATCH on a CPU node with internet:

  1. EnergAIzer's checkout and its measured tables (~GB, from Google Drive)
  2. the model weights into HF_HOME (gpt2: 0.5 GB; Qwen/Qwen3-14B: 29.5 GB)
  3. the dynshape unit tests that the notebooks ran first
  4. an offline check: both model configs load with HF_HUB_OFFLINE=1

Safe to rerun: whatever is already there is kept. Written by hand and not run before
its first use on Torch.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--art-dir', required=True)
    p.add_argument('--models', default='gpt2,Qwen/Qwen3-14B')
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

    pc.banner("EnergAIzer's checkout and tables")
    try:
        from dynshape.energaizer import clone_artifact, download_lut, lut_status, locate_artifact
        root = clone_artifact(a.art_dir)
        download_lut(root)
        st = lut_status(locate_artifact(root))
        if not st['complete']:
            raise RuntimeError(f"missing {len(st['missing'])} tables: {st['missing'][:4]}")
        print(f"tables complete: {len(st['present'])} files, {st['total_mb']:.0f} MB in {st['lut_dir']}")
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
            gb = sum(os.path.getsize(os.path.join(d, f)) for d, _s, fs in os.walk(path)
                     for f in fs) / 1e9
            print(f'{mid}: {gb:.1f} GB in {path}   [{time.time() - t0:.0f} s]', flush=True)
        except Exception as exc:
            print(f'{mid}: FAILED {type(exc).__name__}: {exc}')
            failed.append(f'download {mid}')

    pc.banner('Unit tests (CPU)')
    if not pc.run_unit_tests(['tests/test_extras.py', 'tests/test_llama.py']):
        failed.append('unit tests')

    pc.banner('Offline check')
    r = subprocess.run([sys.executable, '-c',
                        'import sys; from transformers import AutoConfig\n'
                        'for m in sys.argv[1:]:\n'
                        '    c = AutoConfig.from_pretrained(m)\n'
                        '    print(f"  {m}: {c.model_type}, {c.num_hidden_layers} layers")',
                        *models],
                       env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
                       capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-2000:])
    if r.returncode != 0:
        failed.append('offline config load')

    pc.banner('STAGE DONE' if not failed else 'STAGE FAILED: ' + '; '.join(failed))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
