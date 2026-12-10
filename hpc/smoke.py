"""
A short GPU job that checks everything the real runs depend on (a few minutes):

  1. NVML opens the GPU this job was given (matched by UUID), with an energy counter
  2. the SM clock holds TARGET_MHZ under load (Slurm --gpu-freq), and what idle looks like
  3. torch.profiler sees CUDA kernels inside the container
  4. GPT-2 loads from the local cache with HF_HUB_OFFLINE=1, and Qwen3-14B's files are complete
  5. EnergAIzer's checkout and tables are complete
  6. a 3-request real run works end to end, and its result survives pickling

    python hpc/smoke.py --run-dir DIR

Prints SMOKE PASSED, or SMOKE FAILED with the list of what failed. Written by hand and
not run before its first use on Torch.
"""

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402

TARGET_MHZ = int(os.environ.get('TARGET_MHZ') or 900)   # hpc/config.sh sets it per CARD
RESULTS = []


def check(name, fn):
    t0 = time.time()
    try:
        msg = fn()
        RESULTS.append((name, True, msg))
        print(f'PASS  {name}: {msg}   [{time.time() - t0:.0f} s]', flush=True)
        return True
    except BaseException as exc:                   # SystemExit from the clock check too
        RESULTS.append((name, False, f'{type(exc).__name__}: {exc}'))
        print(f'FAIL  {name}: {type(exc).__name__}: {exc}', flush=True)
        traceback.print_exc()
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--art-dir', default=os.environ.get('ART_DIR', ''))
    a = p.parse_args()
    run_dir = os.path.abspath(a.run_dir)
    os.makedirs(os.path.join(run_dir, 'tmp'), exist_ok=True)
    pc.enter_repo()
    import torch
    pc.record_environment(run_dir, 'smoke')
    state = {}

    def gpu():
        if not torch.cuda.is_available():
            raise RuntimeError('torch sees no GPU')
        nv = pc.Nvml()
        state['nvml'] = nv
        if not nv.have_energy:
            raise RuntimeError(f'{nv.card}: no energy counter (energy would come from '
                               'integrating power)')
        return f'{nv.card} {nv.uuid}, {nv.how}, energy counter yes'

    def clock():
        clk = pc.idle_and_clock(state['nvml'], TARGET_MHZ, require=True, idle_s=10.0,
                                decay_s=5.0)
        state['idle_w'] = clk['idle_w']
        return (f"{clk['load_mhz']:.0f} MHz under load; idle {clk['idle_w']:.1f} W, idle at "
                f"{TARGET_MHZ} MHz {clk['warm_idle_w']:.1f} W")

    def profiler():
        x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
        n, ms, _names = pc.profile_pass(lambda: x @ x, os.path.join(run_dir, 'tmp', 'smoke.json'))
        if n < 1:
            raise RuntimeError('the profiler recorded no CUDA kernels')
        return f'{n:.0f} kernel(s) per matmul, {ms:.3f} GPU ms'

    def gpt2():
        from transformers import GPT2LMHeadModel
        m = GPT2LMHeadModel.from_pretrained('gpt2', torch_dtype=torch.bfloat16,
                                            attn_implementation='eager').to('cuda').eval()
        torch.set_grad_enabled(False)
        state['gpt2'] = m
        out = m(input_ids=torch.zeros(1, 16, dtype=torch.long, device='cuda'))
        return f"offline load OK, logits {tuple(out.logits.shape)}, HF_HOME={os.environ.get('HF_HOME')}"

    def qwen3_files():
        from huggingface_hub import snapshot_download
        path = snapshot_download('Qwen/Qwen3-14B', local_files_only=True)
        with open(os.path.join(path, 'model.safetensors.index.json')) as f:
            want = set(json.load(f)['weight_map'].values())
        missing = [w for w in sorted(want) if not os.path.isfile(os.path.join(path, w))]
        if missing:
            raise RuntimeError(f'{len(missing)} of {len(want)} weight files missing: {missing[:3]}')
        gb = sum(os.path.getsize(os.path.join(path, w)) for w in want) / 1e9
        return f'{len(want)} weight files, {gb:.1f} GB, in {path}'

    def energaizer():
        from dynshape.energaizer import find_artifact_root, locate_artifact, lut_status
        root = find_artifact_root(a.art_dir) if a.art_dir and os.path.isdir(a.art_dir) else None
        if root is None:
            raise RuntimeError(f'no EnergAIzer checkout under {a.art_dir!r}')
        st = lut_status(locate_artifact(root))
        if not st['complete']:
            raise RuntimeError(f"tables missing: {st['missing'][:4]}")
        return f"{len(st['present'])} tables, {st['total_mb']:.0f} MB at {st['lut_dir']}"

    def tiny_run():
        from transformers import DynamicCache
        from dynshape import ModelConfig, prompt_token_ids, GPT2_MAX_POSITIONS
        model = state['gpt2']

        class Executor:
            def __init__(self):
                self.cache, self.prompt, self.next_token = {}, {}, {}

            def admit(self, rid, n_prompt):
                self.prompt[rid] = torch.tensor(prompt_token_ids(n_prompt, seed=rid),
                                                dtype=torch.long, device='cuda')

            def release(self, rid):
                for d in (self.cache, self.prompt, self.next_token):
                    d.pop(rid, None)

            def run_piece(self, piece):
                rid = piece.request_id
                if piece.kind == 'prefill':
                    if piece.context == 0:
                        self.cache[rid] = DynamicCache()
                    ids = self.prompt[rid][piece.context: piece.context + piece.tokens][None, :]
                else:
                    ids = self.next_token[rid].view(1, 1)
                out = model(input_ids=ids, past_key_values=self.cache[rid], use_cache=True)
                self.cache[rid] = out.past_key_values
                self.next_token[rid] = out.logits[0, -1].argmax()

        cond = dict(kind='gamma', n=3, qps=5.0, cv=1.0)
        reqs = pc.make_traffic(cond, 0, GPT2_MAX_POSITIONS)
        run = pc.run_real(reqs, pc.sched_config(cond, max_tokens=1024), Executor(), ModelConfig(),
                          state['nvml'], max_run_s=60)
        if not run['steps']:
            raise RuntimeError('no steps ran')
        sub = os.path.join(run_dir, 'pickle_test')
        os.makedirs(sub, exist_ok=True)
        pc.save_measurements(sub, dict(real_runs={'tiny': [run]}))
        back = pc.load_measurements(sub)['real_runs']['tiny'][0]
        if len(back['steps']) != len(run['steps']) or len(back['nvml']) != len(run['nvml']):
            raise RuntimeError('the pickled run does not match')
        nv = run['nvml']
        busy = nv[(nv.t_work_s >= 0) & (nv.t_work_s <= run['work_end_s'])]
        return (f"{len(run['steps'])} steps in {run['work_end_s']:.2f} s, {len(nv)} NVML samples, "
                f"clock {busy.sm_mhz.median():.0f} MHz while busy; pickle round trip OK")

    pc.banner('Smoke test')
    ok_gpu = check('GPU and NVML', gpu)
    if ok_gpu:
        check(f'clock {TARGET_MHZ} MHz under load', clock)
        check('profiler sees kernels', profiler)
    ok_gpt2 = check('GPT-2 from the local cache (offline)', gpt2)
    check('Qwen3-14B files complete (offline)', qwen3_files)
    check('EnergAIzer checkout and tables', energaizer)
    if ok_gpu and ok_gpt2:
        check('3-request real run + pickle', tiny_run)

    failed = [r for r in RESULTS if not r[1]]
    pc.banner('SMOKE PASSED' if not failed else 'SMOKE FAILED: ' + '; '.join(r[0] for r in failed))
    with open(os.path.join(run_dir, 'smoke_results.json'), 'w') as f:
        json.dump([dict(check=n, ok=o, detail=d) for n, o, d in RESULTS], f, indent=2)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
