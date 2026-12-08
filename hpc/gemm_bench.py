"""
Stage 2 of the tiling test (GPU): every decode matrix multiply of the five LLMs, measured alone on
this A100 at 900 MHz, run in ways that separate EnergAIzer's table method from the model's call.

    python hpc/gemm_bench.py --out DIR        # via: bash hpc/run.sh tiling  (~35 min on one A100)

Question: EnergAIzer prices the decode GEMMs at 64-136 mJ per GB of weights depending on the shape,
while every model really spends ~122 mJ/GB per decode pass. Is that scatter EnergAIzer picking
the wrong kernel (tiling), or how its table was measured (same weights every call, so a small
matrix can stay in the 40 MB L2; a sync after every call), or the card?

Shapes: every 2-D weight of layer 0, and the LM head, of Qwen3-14B, Qwen3-32B, OLMo-2-7B,
OLMo-2-13B and Phi-4, read from the checkpoints in HF_HOME (real weights: energy depends on the
data), one per distinct (N, K): 19 shapes at one token. Plus three prefill controls at 1000 tokens
(5120x5120, 17408x5120, 5120x17408), steps A-D only.

Steps, each changing one thing:
  A     EnergAIzer's benchmark (database/code/cublas): cublasGemmEx called directly with its
        arguments (no transposes; cuBLAS m = tokens, n = output size, k = input size; bf16 in and
        out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), the same weights on every call,
        a sync after every call; time and energy per call = the NVML window / calls
  B     A, cycling through weight copies (>= 512 MB together) so no weight stays in the L2
  C     B, back to back in a CUDA graph (no waits)
  D     the model's own call, torch.nn.functional.linear(x, W) (cuBLAS then gets m = output size),
        copies cycled, back to back: the ground truth for the simulator
  Dw    D with the same weights on every call (cache reuse on the model's own kernel)
  E_lt  D through cuBLASLt (torch.backends.cuda.preferred_blas_library)
  E_m2  D with 2 tokens: another kernel family for nearly the same bytes
Each step records the kernels it launches (profiler: name, grid, block, time), the energy above
this card's idle per call (NVML energy counter) and mJ per GB of weights. ROUNDS rounds (default
3), shapes and steps in shuffled order, idle re-measured before every shape.

Writes into --out (checkpointed after every shape): bench.csv (one row per round, shape and step),
kernels.csv (every kernel of every step), env_bench.json. hpc/tiling_check.py reads bench.csv.
"""

import argparse
import contextlib
import ctypes
import json
import math
import os
import re
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

MODELS = (('qwen3-14b', 'Qwen/Qwen3-14B'), ('qwen3-32b', 'Qwen/Qwen3-32B'),
          ('olmo-2-1124-7b', 'allenai/OLMo-2-1124-7B'),
          ('olmo-2-1124-13b', 'allenai/OLMo-2-1124-13B'), ('phi-4', 'microsoft/phi-4'))
PREFILL_SHAPES = ((5120, 5120), (17408, 5120), (5120, 17408))
PREFILL_TOKENS = 1000
TARGET_MHZ = 900
COLD_BYTES = 512e6        # weight copies cycled in the cold steps: >12x the 40 MB L2
GRAPH_US = 2000.0         # one graph replay lasts at least this long
IDLE_S = 4.0
# name, how it is called, sync after each call or back to back, weight copies, tokens x
STEPS = (('A', 'harness', 'sync', 'warm', 1), ('B', 'harness', 'sync', 'cold', 1),
         ('C', 'harness', 'graph', 'cold', 1), ('D', 'linear', 'graph', 'cold', 1),
         ('Dw', 'linear', 'graph', 'warm', 1), ('E_lt', 'linear_lt', 'graph', 'cold', 1),
         ('E_m2', 'linear', 'graph', 'cold', 2))
PREFILL_STEPS = ('A', 'B', 'C', 'D')

# cuBLAS enums (cublas_api.h, library_types.h)
CUBLAS_OP_N, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 0, 14, 68, 99


# ============================================================================ the weights

def load_shapes(models):
    """{(N, K): dict(w=bf16 CPU tensor, models=[...], roles=[...])} from the checkpoints."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    layer0 = re.compile(r'^model\.layers\.0\.(self_attn|mlp)\.(\w+)\.weight$')
    shapes = {}
    for name, repo in models:
        try:
            snap = snapshot_download(repo, local_files_only=True)
        except Exception as exc:
            print(f'  {repo}: not in the cache ({type(exc).__name__}); skipped')
            continue
        idx = os.path.join(snap, 'model.safetensors.index.json')
        if os.path.isfile(idx):
            with open(idx) as f:
                wmap = json.load(f)['weight_map']
        else:
            with safe_open(os.path.join(snap, 'model.safetensors'), framework='pt') as f:
                wmap = {k: 'model.safetensors' for k in f.keys()}
        names = sorted(n for n in wmap if layer0.match(n))
        head = 'lm_head.weight' if 'lm_head.weight' in wmap else 'model.embed_tokens.weight'
        found = []
        for n in names + [head]:
            with safe_open(os.path.join(snap, wmap[n]), framework='pt', device='cpu') as f:
                t = f.get_tensor(n)
            if t.dim() != 2:
                continue
            role = 'lm_head' if n == head else layer0.match(n).group(2)
            key = (int(t.shape[0]), int(t.shape[1]))
            s = shapes.setdefault(key, dict(w=t.to(torch.bfloat16).contiguous(), models=[],
                                            roles=[]))
            s['models'].append(name)
            s['roles'].append(role)
            found.append(f'{role} {key[0]}x{key[1]}')
        print(f'  {name}: {", ".join(found)}')
    return shapes


# ============================================================================ calling cuBLAS directly

class Cublas:
    """cublasGemmEx through ctypes, on torch's own cuBLAS handle, stream and workspace. PyTorch
    always hands cuBLAS m = output size for a one-token linear, so EnergAIzer's call (m = tokens)
    cannot be made through torch.mm."""

    def __init__(self):
        import torch
        a = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
        (a @ a).sum().item()                           # loads libcublas
        path = None
        with open('/proc/self/maps') as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and re.search(r'/libcublas\.so', parts[-1]):
                    path = parts[-1]
                    break
        if path is None:
            raise RuntimeError('libcublas is not loaded in this process')
        lib = ctypes.CDLL(path)
        vp, ci = ctypes.c_void_p, ctypes.c_int
        self.gemm = lib.cublasGemmEx
        self.gemm.restype = ci
        self.gemm.argtypes = [vp, ci, ci, ci, ci, ci, vp, vp, ci, ci, vp, ci, ci, vp, vp, ci, ci,
                              ci, ci]
        self.set_stream = lib.cublasSetStream_v2
        self.set_stream.restype = ci
        self.set_stream.argtypes = [vp, vp]
        self.alpha, self.beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
        self.path = path

    def __call__(self, m, n, k, a, lda, b, ldb, c, ldc):
        import torch
        h = torch.cuda.current_blas_handle()           # binds the current stream and workspace
        self.set_stream(h, torch.cuda.current_stream().cuda_stream)
        st = self.gemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, ctypes.byref(self.alpha),
                       a, CUDA_R_16BF, lda, b, CUDA_R_16BF, ldb, ctypes.byref(self.beta),
                       c, CUDA_R_16BF, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)
        if st:
            raise RuntimeError(f'cublasGemmEx returned status {st}')

    def check(self):
        """The direct call against torch on a small case: same numbers?"""
        import torch
        M, N, K = 3, 256, 512
        x = torch.randn(K, M, device='cuda', dtype=torch.bfloat16)   # column-major M x K
        w = torch.randn(N, K, device='cuda', dtype=torch.bfloat16)   # column-major K x N
        c = torch.empty(N, M, device='cuda', dtype=torch.bfloat16)   # column-major M x N
        self(M, N, K, x.data_ptr(), M, w.data_ptr(), K, c.data_ptr(), M)
        ref = x.t().float() @ w.t().float()
        err = float((c.t().float() - ref).abs().max() / ref.abs().max())
        return err


def build(how, cb, Ws, M, N, K):
    """A callable that runs one GEMM per call, cycling through the weight copies Ws."""
    import torch
    i = [0]
    if how == 'harness':
        x = torch.randn(K, M, device='cuda', dtype=torch.bfloat16)   # A: column-major M x K
        c = torch.empty(N, M, device='cuda', dtype=torch.bfloat16)   # C: column-major M x N
        ptrs = [w.data_ptr() for w in Ws]                            # B = W [N, K]: K x N, ld K

        def fn():
            p = ptrs[i[0] % len(ptrs)]
            i[0] += 1
            cb(M, N, K, x.data_ptr(), M, p, K, c.data_ptr(), M)
        return fn
    x = torch.randn(1, M, K, device='cuda', dtype=torch.bfloat16)

    def fn():
        w = Ws[i[0] % len(Ws)]
        i[0] += 1
        torch.nn.functional.linear(x, w)
    return fn


@contextlib.contextmanager
def blas_library(lib):
    import torch
    if lib is None:
        yield
        return
    prev = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library(lib)
    try:
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(prev)


# ============================================================================ measuring

def kernels_of(fn, calls, trace):
    """Every kernel fn launches: name, grid, block, launches and GPU us per call."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(trace)
    with open(trace) as f:
        ev = json.load(f)['traceEvents']
    by = {}
    for e in ev:
        if e.get('cat') != 'kernel':
            continue
        args = e.get('args') or {}
        d = by.setdefault(e['name'], dict(n=0, us=0.0, grid=args.get('grid'),
                                          block=args.get('block')))
        d['n'] += 1
        d['us'] += float(e.get('dur', 0.0))
    rows = [dict(name=k, per_call=v['n'] / calls, us_per_call=v['us'] / calls,
                 grid=str(v['grid']), block=str(v['block'])) for k, v in by.items()]
    return sorted(rows, key=lambda r: -r['us_per_call'])


def graphed(fn, n):
    """(run, calls per run, captured?): n calls of fn in one CUDA graph, else plain calls."""
    import torch
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                fn()
        torch.cuda.synchronize()
        return g.replay, n, True
    except Exception as exc:
        torch.cuda.synchronize()
        print(f'    graph capture failed ({type(exc).__name__}: {str(exc)[:120]}); '
              'plain back-to-back calls instead')
        return fn, 1, False


def window(run, per_run, sync_each, run_us, nvml, idle_w, bench_s):
    """Run back to back (or with a sync after each call) for bench_s; NVML energy counter."""
    import torch
    t_warm = time.perf_counter() + 0.3
    while time.perf_counter() < t_warm:
        run()
        if sync_each:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    sync_every = 1 if sync_each else max(1, int(1e5 / max(run_us, 1.0)))   # <= ~0.1 s queued
    smp = pc.NvmlSampler(nvml, 0.01).start()
    time.sleep(0.3)
    start, runs = time.perf_counter(), 0
    while time.perf_counter() - start < bench_s:
        run()
        runs += 1
        if runs % sync_every == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    stop = time.perf_counter()
    time.sleep(0.3)
    nv = smp.stop()
    a, b = start - smp.t0, stop - smp.t0
    t, e = pc.samples_cum(nv, nvml.have_energy)
    joules = float(np.interp(b, t, e) - np.interp(a, t, e))
    mid = nv[(nv.t_s >= a) & (nv.t_s <= b)]
    calls = runs * per_run
    return dict(calls=calls, wall_us=1e6 * (b - a) / calls,
                dyn_mj=1000.0 * (joules - idle_w * (b - a)) / calls,
                board_w=joules / (b - a), sm_mhz=float(mid.sm_mhz.median()))


def idle_now(nvml):
    import torch
    torch.cuda.synchronize()
    time.sleep(1.0)
    smp = pc.NvmlSampler(nvml, 0.02).start()
    time.sleep(IDLE_S)
    df = smp.stop()
    return float(df.power_w.median()), float(df.sm_mhz.median())


# ============================================================================ main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--rounds', type=int, default=int(os.environ.get('ROUNDS', 3)))
    p.add_argument('--bench-s', type=float, default=float(os.environ.get('BENCH_S', 2.0)),
                   help='seconds of energy window per step')
    p.add_argument('--no-prefill', action='store_true')
    p.add_argument('--no-clock-check', action='store_true',
                   default=os.environ.get('NO_CLOCK_CHECK', '0') == '1')
    a = p.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    pc.enter_repo()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('no GPU visible: was this started by hpc/tiling_bench.SBATCH?')
    pc.record_environment(a.out, 'bench')
    torch.set_grad_enabled(False)
    t_start = time.time()
    nvml = pc.Nvml()
    clk = pc.idle_and_clock(nvml, TARGET_MHZ, require=not a.no_clock_check)
    trace = os.path.join(a.out, 'tmp_trace.json')

    pc.banner('The weight matrices, from the checkpoints (layer 0 and the LM head)')
    shapes = load_shapes(MODELS)
    if not shapes:
        raise SystemExit('no checkpoint found in the cache: run  bash hpc/run.sh stage  first')
    work = [('decode', n, k) for (n, k) in sorted(shapes, key=lambda s: s[0] * s[1])]
    if not a.no_prefill:
        work += [('prefill', n, k) for (n, k) in PREFILL_SHAPES if (n, k) in shapes]
    print(f'{sum(w[0] == "decode" for w in work)} decode shapes (expected 19), '
          f'{sum(w[0] == "prefill" for w in work)} prefill controls at {PREFILL_TOKENS} tokens')
    for kind, n, k in work:
        s = shapes[(n, k)]
        print(f'  {kind:7s} {n:6d} x {k:5d}  {2 * n * k / 1e6:7.1f} MB  '
              f'{", ".join(f"{m} {r}" for m, r in zip(s["models"], s["roles"]))}')

    pc.banner('EnergAIzer\'s call: cublasGemmEx through ctypes')
    try:
        cb = Cublas()
        err = cb.check()
        print(f'{cb.path}: direct call vs torch, max relative difference {err:.1e}')
        if not err < 2e-2:
            print('the direct call does not match torch: steps A-C are skipped')
            cb = None
    except Exception as exc:
        traceback.print_exc()
        print(f'cannot call cuBLAS directly ({type(exc).__name__}): steps A-C are skipped')
        cb = None

    n_steps = sum(len(STEPS) if w[0] == 'decode' else len(PREFILL_STEPS) for w in work)
    est_min = a.rounds * (n_steps * (a.bench_s + 1.2) + len(work) * (IDLE_S + 1.5)) / 60
    pc.banner(f'Measuring: {a.rounds} rounds x {len(work)} shapes, {n_steps} steps a round '
              f'(about {est_min:.0f} min)')
    rows, krows = [], []
    rng = np.random.default_rng(0)
    for rnd in range(a.rounds):
        order = list(work)
        rng.shuffle(order)
        for kind, N, K in order:
            t0 = time.time()
            s = shapes[(N, K)]
            M = 1 if kind == 'decode' else PREFILL_TOKENS
            W = s['w'].to('cuda')
            nbytes = 2 * N * K
            copies = max(2, math.ceil(COLD_BYTES / nbytes))
            cold = [W] + [W.clone() for _ in range(copies - 1)]
            idle_w, idle_mhz = idle_now(nvml)
            steps = [st for st in STEPS if kind == 'decode' or st[0] in PREFILL_STEPS]
            steps = [steps[i] for i in rng.permutation(len(steps))]
            line = []
            for name, how, mode, which, mult in steps:
                base = dict(round=rnd + 1, kind=kind, tokens=M * mult, N=N, K=K, step=name,
                            weights_mb=nbytes / 1e6, models=' '.join(s['models']),
                            roles=' '.join(s['roles']), idle_w=idle_w, idle_mhz=idle_mhz)
                if how == 'harness' and cb is None:
                    rows.append(dict(base, error='no direct cuBLAS call'))
                    continue
                Ws = cold if which == 'cold' else [W]
                try:
                    with blas_library('cublaslt' if how == 'linear_lt' else None):
                        fn = build('harness' if how == 'harness' else 'linear', cb, Ws,
                                   M * mult, N, K)
                        ks = kernels_of(fn, min(max(10, len(Ws)), 40), trace)
                        kus = sum(k['us_per_call'] for k in ks)
                        if mode == 'graph':
                            n = len(Ws) * max(1, math.ceil(GRAPH_US / max(kus, 1.0) / len(Ws)))
                            run, per, ok = graphed(fn, min(n, max(len(Ws), 4000)))
                        else:
                            run, per, ok = fn, 1, False
                        w = window(run, per, mode == 'sync', kus * per, nvml, idle_w, a.bench_s)
                        del run
                except Exception as exc:
                    traceback.print_exc()
                    rows.append(dict(base, error=f'{type(exc).__name__}: {str(exc)[:200]}'))
                    torch.cuda.synchronize()
                    continue
                main_k = ks[0] if ks else dict(name='', grid='', block='')
                rows.append(dict(base, copies=len(Ws), graph=ok, kernels_per_call=sum(
                    k['per_call'] for k in ks), kernel_us=kus,
                    kernels=' | '.join(k['name'] for k in ks), main_kernel=main_k['name'],
                    main_grid=main_k['grid'], main_block=main_k['block'], **w,
                    mj_per_gb=w['dyn_mj'] / (nbytes / 1e9),
                    kernel_gb_per_s=nbytes / 1e9 / (kus * 1e-6) if kus > 0 else np.nan))
                for k in ks:
                    krows.append(dict(round=rnd + 1, kind=kind, tokens=M * mult, N=N, K=K,
                                      step=name, **k))
                if w['sm_mhz'] < TARGET_MHZ - 15:
                    print(f'    NOTE: {name} ran at {w["sm_mhz"]:.0f} MHz')
                line.append(f"{name} {w['dyn_mj'] / (nbytes / 1e9):5.0f}")
            del cold, W
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(os.path.join(a.out, 'bench.csv'), index=False)
            pd.DataFrame(krows).to_csv(os.path.join(a.out, 'kernels.csv'), index=False)
            print(f'round {rnd + 1} {kind:7s} {N:6d}x{K:<5d} idle {idle_w:5.1f} W | mJ/GB: '
                  f'{" ".join(sorted(line))}   [{time.time() - t0:.0f} s]', flush=True)

    pc.banner('Medians over the rounds: mJ per GB of weights above idle, by step')
    B = pd.DataFrame(rows)
    if 'mj_per_gb' not in B.columns or B.mj_per_gb.isna().all():
        raise SystemExit('no step measured anything: read the tracebacks above')
    B = B[B.mj_per_gb.notna()]
    piv = B.pivot_table(index=['kind', 'N', 'K', 'weights_mb'], columns='step',
                        values='mj_per_gb', aggfunc='median')
    pc.show(piv.reset_index(), digits=1)
    pc.show(B.pivot_table(index=['kind', 'N', 'K'], columns='step', values='kernel_us',
                          aggfunc='median').reset_index(), 'kernel us per call (profiler)', digits=1)
    first = B[B['round'] == 1]
    kt = first[first.step.isin(['A', 'D', 'E_lt'])].pivot_table(
        index=['kind', 'N', 'K'], columns='step', values='main_kernel', aggfunc='first')
    with pd.option_context('display.max_colwidth', 70):
        pc.show(kt.reset_index(), 'the main kernel each step ran (round 1)')
    dec = piv.reset_index()
    dec = dec[dec.kind == 'decode']
    if 'D' in dec.columns and dec.D.notna().any():
        print(f'D (the model\'s call), decode shapes: {dec.D.min():.0f}-{dec.D.max():.0f} mJ/GB, '
              f'median {dec.D.median():.0f}')
    if {'A', 'B'} <= set(dec.columns):
        small = dec[dec.weights_mb < 40]
        for _, r in small.iterrows():
            print(f'{int(r.N)}x{int(r.K)} ({r.weights_mb:.0f} MB, fits in L2): A (same weights) '
                  f'{r.A:.0f}, B (rotating copies) {r.B:.0f} mJ/GB')
    print(f"\nidle at the start {clk['idle_w']:.1f} W; GEMM BENCH DONE in "
          f'{(time.time() - t_start) / 60:.1f} min; outputs in {a.out}')


if __name__ == '__main__':
    main()
