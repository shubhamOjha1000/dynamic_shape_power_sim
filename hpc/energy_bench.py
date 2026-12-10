"""
The card's own energy per kernel (GPU): every kind of kernel the LLM simulator prices, measured
alone on this A100 at 900 MHz, so that hpc/energy_fit.py can fit an energy model per kernel class
from microbenchmarks only. No LLM run goes into the constants.

    python hpc/energy_bench.py --out DIR            # via: bash hpc/run.sh energy  (~50 min)
    python hpc/energy_bench.py --out DIR --quick    # ~10 min: a subset, to compare cards
    python hpc/energy_bench.py --out DIR --only softmax,elementwise --base OLD_BENCH_DIR
        # via: bash hpc/run.sh energy-cold (~15 min): those classes again, the rest copied in

Why: with the kernel times corrected, the simulator's energy is off in both directions. Decode is
+3..+17% (EnergAIzer prices decode GEMMs at up to ~136 mJ per GB of weights; this card's
F.linear spends ~110, gemm_bench step D) and prefill is ~10% low (big GEMMs cost this card ~1.0
mJ per GFLOP, EnergAIzer 0.87-0.91). EnergAIzer's tables come from another card (A100 PCIe 40 GB)
and another harness (a sync after every call).

Measured, each in a CUDA graph and back to back, as energy above this card's idle from NVML's
energy counter (never from power peaks):
  mm           torch.nn.functional.linear(x, W) for every 2-D weight of layer 0 and the LM head of
               the five LLMs (19 shapes) at 1, 2, 4, ... 4096 tokens; weight copies cycled
               (>= 512 MB) so no weight sits in the 40 MB L2, as in a real pass
  bmm          eager attention's two batched GEMMs (Q.K^T and A.V), torch.matmul on
               [1, heads, ., .], for 32, 40 and 64 heads of 128: decode (one query) against
               128-4096 keys, and prefill of 128-2048 tokens
  softmax      fp32 rows, decode and prefill sizes
  elementwise  every (op, precision) the templates use: casts, x^2, x + c, x * c, x * y, x + y,
               SiLU, from 128 to 33.5 M elements
               Both with their inputs cycled too (>= 512 MB, at most 64 copies). The first bench
               (2026-12-08) reused one tensor: up to ~40 MB it stayed in L2 and cost ~30 mJ per GB
               against ~85-120 from HBM, so the fit priced prefill's softmax and elementwise
               kernels at about half of what the card spends on them in a real pass.
  gap          one small kernel, then the CPU waits g us before launching the next: the power
               above idle while the GPU waits for the CPU (the simulator's host_wait_w)
  heat         45 s of large GEMMs, then 60 s of idle: idle power against GPU temperature
Every point carries its features from ps_common.entry_features, the function the simulator uses,
so the fit and the simulator agree on GB and GFLOP. The idle floor is re-measured every 45 s, with
the GPU temperature, and the points run in a new shuffled order each round. Order: round 1, the
gap test, the heat test, then the other rounds; --max-min stops early but still writes everything.
--only CLASSES measures those classes alone, with no gap or heat test; with --base, a finished
bench's points of the other classes (column source = its folder) and its gap.csv and thermal.csv
are copied in, so energy_fit.py and energy_report.py read --out as one whole bench.

Writes into --out (checkpointed as it goes): points.csv (one row per round and point), gap.csv,
thermal.csv, kernels.csv (the kernels each point launched), card.json, env_bench.json.
The log ends with ENERGY BENCH DONE.
"""

import argparse
import functools
import json
import math
import os
import shutil
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402
import gemm_bench as gb                                    # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

TARGET_MHZ = int(os.environ.get('TARGET_MHZ') or 900)   # run.sh freq: the sweep's clock
CLASSES = ('mm', 'bmm', 'softmax', 'elementwise')
COLD_BYTES = 512e6        # operand copies cycled in every class: >12x the 40 MB L2
MAX_COPIES = 64
GRAPH_US = 2000.0         # one graph replay lasts at least this long
IDLE_S = 4.0
IDLE_EVERY_S = 45.0
HEAD_DIM = 128
MM_TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
HEADS = (32, 40, 64)
DECODE_KEYS = (128, 512, 1024, 2048, 4096)
PREFILL_TOKENS = (128, 512, 1024, 2048)
SOFTMAX_KEYS = (128, 512, 1024, 2048, 4096)
SOFTMAX_PREFILL_HEADS = 40
EW_DIMS = (128, 1024, 8192, 65536, 524288, 4194304, 33554432)
EW_OPS = (('typecast_to_fp32', 'bf16'), ('typecast_to_bf16', 'fp32'),
          ('unspecified_scalar', 'fp32'), ('scalar_add', 'fp32'), ('scalar_add', 'bf16'),
          ('scalar_mul', 'fp32'), ('scalar_mul', 'bf16'), ('pointwise_mul', 'fp32'),
          ('pointwise_mul', 'bf16'), ('pointwise_add', 'fp32'), ('pointwise_add', 'bf16'),
          ('silu', 'bf16'))
GAPS_US = (0, 10, 25, 50, 100, 250, 1000, 4000)
GAP_KERNEL_ELEMS = 65536
HEAT_S, COOL_S = 45.0, 60.0
# --quick: a subset of the same points (same keys), to compare cards with the full run
QUICK = dict(tokens=(1, 16, 256, 2048), heads=(40,), decode_keys=(512, 2048),
             prefill=(512,), softmax_keys=(512, 2048), ew_dims=(8192, 524288, 33554432),
             ew_ops=(('typecast_to_fp32', 'bf16'), ('pointwise_mul', 'bf16'),
                     ('scalar_add', 'fp32')), gaps=(0, 100, 1000))
FULL = dict(tokens=MM_TOKENS, heads=HEADS, decode_keys=DECODE_KEYS, prefill=PREFILL_TOKENS,
            softmax_keys=SOFTMAX_KEYS, ew_dims=EW_DIMS, ew_ops=EW_OPS, gaps=GAPS_US)


# ============================================================================ the kernels

def _dtype(prec):
    import torch
    return torch.float32 if prec == 'fp32' else torch.bfloat16


def copies_for(nbytes, at_least=1):
    return int(min(MAX_COPIES, max(at_least, math.ceil(COLD_BYTES / max(float(nbytes), 1.0)))))


def build_mm(w_cpu, tokens):
    """F.linear(x, W) as the model calls it, cycling through weight copies."""
    import torch
    W = w_cpu.to('cuda')
    N, K = W.shape
    Ws = [W] + [W.clone() for _ in range(copies_for(2 * N * K, at_least=2) - 1)]
    x = torch.randn(1, tokens, K, device='cuda', dtype=torch.bfloat16)
    i = [0]

    def fn():
        w = Ws[i[0] % len(Ws)]
        i[0] += 1
        torch.nn.functional.linear(x, w)
    return fn, len(Ws), (Ws, x)


def build_bmm(role, heads, M, N, K):
    """Eager attention's torch.matmul on [1, heads, ., .]: Q.K^T multiplies by a transposed view
    of the keys; A.V by the values as they are. Operand sets cycled."""
    import torch
    sets = []
    for _ in range(copies_for(2 * heads * (M * K + K * N))):
        a = torch.randn(1, heads, M, K, device='cuda', dtype=torch.bfloat16)
        if role == 'qk':
            b = torch.randn(1, heads, N, K, device='cuda', dtype=torch.bfloat16).transpose(2, 3)
        else:
            b = torch.randn(1, heads, K, N, device='cuda', dtype=torch.bfloat16)
        sets.append((a, b))
    i = [0]

    def fn():
        a, b = sets[i[0] % len(sets)]
        i[0] += 1
        torch.matmul(a, b)
    return fn, len(sets), sets


def build_softmax(rows, keys):
    """fp32 rows, cycling through input copies (cold, as in a real pass)."""
    import torch
    xs = [torch.randn(rows, keys, device='cuda', dtype=torch.float32)
          for _ in range(copies_for(4 * rows * keys, at_least=2))]
    i = [0]

    def fn():
        x = xs[i[0] % len(xs)]
        i[0] += 1
        torch.softmax(x, dim=-1)
    return fn, len(xs), xs


def build_ew(op_name, prec, dim):
    """One elementwise op, cycling through input copies (cold, as in a real pass)."""
    import torch
    fns = {'typecast_to_fp32': lambda x, y: x.float(),                 # x is bf16
           'typecast_to_bf16': lambda x, y: x.to(torch.bfloat16),      # x is fp32
           'unspecified_scalar': lambda x, y: x.pow(2),
           'scalar_add': lambda x, y: x + 1.0,
           'scalar_mul': lambda x, y: x * 0.5,
           'pointwise_mul': lambda x, y: x * y,
           'pointwise_add': lambda x, y: x + y,
           'silu': lambda x, y: torch.nn.functional.silu(x)}
    dt = _dtype(prec)
    two = op_name in ('pointwise_mul', 'pointwise_add')
    n = copies_for(dim * (2 if prec == 'bf16' else 4) * (2 if two else 1), at_least=2)
    xs = [torch.randn(dim, device='cuda', dtype=dt) for _ in range(n)]
    ys = [torch.randn(dim, device='cuda', dtype=dt) for _ in range(n)] if two else xs
    f = fns[op_name]
    i = [0]

    def fn():
        k = i[0] % n
        i[0] += 1
        f(xs[k], ys[k])
    return fn, n, (xs, ys)


def gemm_entry(m, n, k, batch=1):
    """A GEMM as llama.py writes it (bf16, tensor cores)."""
    return ({'batch': int(batch), 'dimM': int(m), 'dimN': int(n), 'dimK': int(k),
             'precM': 'bf16', 'precA': 'bf16', 'useTensorCore': True},
            ('gemm', 'tc', 'bf16_bf16'))


def make_point(key, name, entry, build, **cols):
    q, op = entry
    ekey, gb_, gflop = pc.entry_features(q, op)
    return dict(key=key, name=name, ekey=ekey, cls=ekey.split(':')[0], gb=gb_, gflop=gflop,
                build=build, cols=cols)


def make_points(shapes, P, quick):
    pts = []
    keys = sorted(shapes, key=lambda s: s[0] * s[1])
    if quick and keys:                         # four shapes across the size range
        keys = [keys[i] for i in sorted({0, len(keys) // 3, 2 * len(keys) // 3, len(keys) - 1})]
    for N, K in keys:
        s = shapes[(N, K)]
        for T in P['tokens']:
            pts.append(make_point(f'mm {N}x{K} T{T}', 'linear', gemm_entry(T, N, K),
                                  functools.partial(build_mm, s['w'], T), N=N, K=K, tokens=T,
                                  models=' '.join(s['models']), roles=' '.join(s['roles'])))
    for H in P['heads']:
        sizes = [(1, C) for C in P['decode_keys']] + [(T, T) for T in P['prefill']]
        for M, C in sizes:
            pts.append(make_point(f'bmm qk H{H} q{M} k{C}', 'qk', gemm_entry(M, C, HEAD_DIM, H),
                                  functools.partial(build_bmm, 'qk', H, M, C, HEAD_DIM),
                                  heads=H, tokens=M, keys=C))
            pts.append(make_point(f'bmm pv H{H} q{M} k{C}', 'pv', gemm_entry(M, HEAD_DIM, C, H),
                                  functools.partial(build_bmm, 'pv', H, M, HEAD_DIM, C),
                                  heads=H, tokens=M, keys=C))
        for C in P['softmax_keys']:
            pts.append(make_point(f'softmax R{H} k{C}', 'softmax',
                                  ({'batch': H, 'dim': C, 'prec': 'fp32'}, ('softmax', 'fp32')),
                                  functools.partial(build_softmax, H, C), heads=H, tokens=1,
                                  keys=C))
    H = SOFTMAX_PREFILL_HEADS
    for T in P['prefill']:
        pts.append(make_point(f'softmax R{H * T} k{T}', 'softmax',
                              ({'batch': H * T, 'dim': T, 'prec': 'fp32'}, ('softmax', 'fp32')),
                              functools.partial(build_softmax, H * T, T), heads=H, tokens=T,
                              keys=T))
    for op_name, prec in P['ew_ops']:
        for D in P['ew_dims']:
            pts.append(make_point(f'ew {op_name} {prec} n{D}', op_name,
                                  ({'dim': D, 'op': op_name, 'prec': prec}, ('elementwise',)),
                                  functools.partial(build_ew, op_name, prec, D), prec=prec, dim=D))
    return pts


# ============================================================================ measuring

def window(run, per_run, run_us, nvml, idle_w, bench_s, warm_s=0.3):
    """Back to back for bench_s, energy from NVML's counter. The sampler starts before the
    warm-up, so the window opens on a busy GPU; at most ~0.1 s of work is ever queued (also in
    the warm-up: gemm_bench's warm-up could queue a minute of large kernels)."""
    import torch
    sync_every = max(1, int(1e5 / max(run_us, 1.0)))
    smp = pc.NvmlSampler(nvml, 0.01).start()
    t_warm, k = time.perf_counter() + warm_s, 0
    while time.perf_counter() < t_warm:
        run()
        k += 1
        if k % sync_every == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    start, runs = time.perf_counter(), 0
    while time.perf_counter() - start < bench_s:
        run()
        runs += 1
        if runs % sync_every == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    stop = time.perf_counter()
    time.sleep(0.25)
    nv = smp.stop()
    a, b = start - smp.t0, stop - smp.t0
    t, e = pc.samples_cum(nv, nvml.have_energy)
    joules = float(np.interp(b, t, e) - np.interp(a, t, e))
    mid = nv[(nv.t_s >= a) & (nv.t_s <= b)]
    calls = runs * per_run
    return dict(calls=calls, per_replay=per_run, wall_us=1e6 * (b - a) / calls,
                dyn_mj=1000.0 * (joules - idle_w * (b - a)) / calls, board_w=joules / (b - a),
                sm_mhz=float(mid.sm_mhz.median()), temp_c=float(mid.temp_c.median()))


def idle_now(nvml, seconds=IDLE_S):
    import torch
    torch.cuda.synchronize()
    time.sleep(1.0)
    smp = pc.NvmlSampler(nvml, 0.02).start()
    time.sleep(seconds)
    df = smp.stop()
    return dict(idle_w=float(df.power_w.median()), idle_mhz=float(df.sm_mhz.median()),
                idle_temp_c=float(df.temp_c.median()))


def measure(pt, nvml, idle_w, bench_s, trace, seen, krows, rnd):
    """One point: its kernels (profiler, first time only), then the energy window."""
    import torch
    fn, copies, keep = pt['build']()
    if pt['key'] not in seen:
        ks = gb.kernels_of(fn, int(min(max(10, copies), 40)), trace)
        seen[pt['key']] = (sum(k['us_per_call'] for k in ks), sum(k['per_call'] for k in ks),
                           ks[0]['name'] if ks else '')
        for k in ks:
            krows.append(dict(round=rnd, point=pt['key'], cls=pt['cls'], **k))
    kus, kpc, main_k = seen[pt['key']]
    n = copies * max(1, math.ceil(GRAPH_US / max(kus, 1.0) / copies))
    run, per, ok = gb.graphed(fn, int(min(n, max(copies, 4000))))
    w = window(run, per, kus * per, nvml, idle_w, bench_s)
    del run, fn, keep
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return dict(kernel_us=kus, kernels_per_call=kpc, main_kernel=main_k, graph=ok, copies=copies,
                **w)


def gap_point(gap_us, nvml, idle_w, bench_s, trace, warm_s=0.3):
    """A small kernel, then the CPU spins gap_us before the next launch: the GPU waits."""
    import torch
    x = torch.randn(GAP_KERNEL_ELEMS, device='cuda', dtype=torch.bfloat16)

    def fn():
        return x * 0.5
    ks = gb.kernels_of(fn, 50, trace)
    kus = sum(k['us_per_call'] for k in ks)
    wait_s = gap_us / 1e6

    def cycle():
        fn()
        if wait_s > 0:
            t_next = time.perf_counter() + wait_s
            while time.perf_counter() < t_next:
                pass

    smp = pc.NvmlSampler(nvml, 0.01).start()
    t_warm = time.perf_counter() + warm_s
    while time.perf_counter() < t_warm:
        cycle()
    torch.cuda.synchronize()
    start, cycles = time.perf_counter(), 0
    while time.perf_counter() - start < bench_s:
        cycle()
        cycles += 1
        if cycles % 1000 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    stop = time.perf_counter()
    time.sleep(0.25)
    nv = smp.stop()
    a, b = start - smp.t0, stop - smp.t0
    t, e = pc.samples_cum(nv, nvml.have_energy)
    joules = float(np.interp(b, t, e) - np.interp(a, t, e))
    mid = nv[(nv.t_s >= a) & (nv.t_s <= b)]
    wall_us = 1e6 * (b - a) / cycles
    dyn_mj = 1000.0 * (joules - idle_w * (b - a)) / cycles
    return dict(gap_target_us=gap_us, kernel_us=kus, cycles=cycles, wall_us=wall_us,
                wait_us=max(wall_us - kus, 0.0), dyn_mj=dyn_mj,
                w_above_idle=dyn_mj / (wall_us / 1000.0), sm_mhz=float(mid.sm_mhz.median()),
                temp_c=float(mid.temp_c.median()))


def heat_test(nvml):
    """HEAT_S of large GEMMs, then COOL_S of idle with a live context: power vs temperature."""
    import torch
    x = torch.randn(8192, 8192, device='cuda', dtype=torch.bfloat16)
    smp = pc.NvmlSampler(nvml, 0.05).start()
    t_end = time.perf_counter() + HEAT_S
    while time.perf_counter() < t_end:
        for _ in range(4):
            x @ x
        torch.cuda.synchronize()
    t_load_end = time.perf_counter() - smp.t0
    del x
    torch.cuda.empty_cache()
    time.sleep(COOL_S)
    df = smp.stop()
    df['phase'] = np.where(df.t_s <= t_load_end, 'heat', 'cool')
    df['t_after_load_s'] = df.t_s - t_load_end
    return df


def load_base(base, only, out):
    """A finished bench's points and kernels of the classes not in `only`; its gap and heat
    tests copied into `out`."""
    pts_path = os.path.join(base, 'points.csv')
    if not os.path.isfile(pts_path):
        raise SystemExit(f'--base: no {pts_path}')
    P = pd.read_csv(pts_path)
    P = P[~P.cls.isin(only)].assign(source=base)
    kp = os.path.join(base, 'kernels.csv')
    K = pd.read_csv(kp) if os.path.isfile(kp) else pd.DataFrame()
    if 'cls' in K.columns:
        K = K[~K.cls.isin(only)].assign(source=base)
    for name in ('gap.csv', 'thermal.csv'):
        src = os.path.join(base, name)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(out, name))
    print(f'base bench {base}: {P.key.nunique()} points of {sorted(P.cls.unique())} copied in, '
          f'with its gap and heat tests')
    return P, K


# ============================================================================ main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--quick', action='store_true', help='a subset in one round (card spread)')
    p.add_argument('--rounds', type=int, default=int(os.environ.get('ROUNDS', 0)) or None)
    p.add_argument('--bench-s', type=float, default=float(os.environ.get('BENCH_S', 1.5)),
                   help='seconds of energy window per point')
    p.add_argument('--max-min', type=float, default=0.0,
                   help='start no new point after this many minutes (0: no limit)')
    p.add_argument('--no-clock-check', action='store_true',
                   default=os.environ.get('NO_CLOCK_CHECK', '0') == '1')
    p.add_argument('--only', default='',
                   help='comma list of classes to measure (mm, bmm, softmax, elementwise); '
                        'no gap or heat test')
    p.add_argument('--base', default='',
                   help='with --only: a finished bench whose other classes, gap and heat tests '
                        'are copied in')
    a = p.parse_args()
    a.out = os.path.abspath(a.out)
    rounds = a.rounds or (1 if a.quick else 2)
    P = QUICK if a.quick else FULL
    only = [c.strip() for c in a.only.split(',') if c.strip()]
    if set(only) - set(CLASSES):
        raise SystemExit(f'--only: unknown class {sorted(set(only) - set(CLASSES))}; '
                         f'choose from {CLASSES}')
    if a.base and not only:
        raise SystemExit('--base needs --only (the classes measured again)')
    classes = only or list(CLASSES)
    os.makedirs(a.out, exist_ok=True)
    base_pts, base_k = (load_base(os.path.abspath(a.base), only, a.out) if a.base
                        else (pd.DataFrame(), pd.DataFrame()))
    pc.enter_repo()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('no GPU visible: was this started by hpc/energy_bench.SBATCH?')
    env = pc.record_environment(a.out, 'bench', extra=dict(mode='quick' if a.quick else 'full'))
    torch.set_grad_enabled(False)
    t_start = time.time()
    t_stop = t_start + 60.0 * a.max_min if a.max_min > 0 else float('inf')
    nvml = pc.Nvml()
    clk = pc.idle_and_clock(nvml, TARGET_MHZ, require=not a.no_clock_check)
    card = dict(card=nvml.card, uuid=nvml.uuid, host=env['host'], job=env['slurm_job_id'],
                mode='quick' if a.quick else 'full', target_mhz=TARGET_MHZ, idle_w=clk['idle_w'],
                idle_mhz=clk['idle_mhz'], idle_temp_c=clk['idle_temp_c'],
                load_mhz=clk['load_mhz'], rounds=rounds, bench_s=a.bench_s, classes=classes,
                base=os.path.abspath(a.base) if a.base else '')
    if a.base:
        cj = os.path.join(a.base, 'card.json')
        if os.path.isfile(cj):
            with open(cj) as f:
                b = json.load(f)
            card.update(base_uuid=b.get('uuid', ''), base_host=b.get('host', ''))
            same = b.get('uuid') == nvml.uuid
            print(f"base bench card {b.get('uuid', '?')} ({b.get('host', '?')}): "
                  f"{'the same card' if same else 'another card (cards differ by ~4%)'}")
    with open(os.path.join(a.out, 'card.json'), 'w') as f:
        json.dump(card, f, indent=2)
    trace = os.path.join(a.out, 'tmp_trace.json')

    shapes = {}
    if 'mm' in classes:
        pc.banner('The weight matrices, from the checkpoints (layer 0 and the LM head)')
        shapes = gb.load_shapes(gb.MODELS)
        if not shapes:
            raise SystemExit('no checkpoint found in the cache: run  bash hpc/run.sh stage  first')
    pts = [q for q in make_points(shapes, P, a.quick) if q['cls'] in classes]
    if not pts:
        raise SystemExit(f'no points for {classes}')
    counts = pd.Series([q['cls'] for q in pts]).value_counts()
    est = rounds * len(pts) * (a.bench_s + 1.3) / 60 * 1.12
    pc.banner(f"{'QUICK' if a.quick else 'FULL'} bench: {len(pts)} points a round "
              f"({', '.join(f'{c} {n}' for c, n in counts.items())}), {rounds} round(s), "
              f"about {est:.0f} min")

    rows, krows, gaps, seen = [], [], [], {}
    state = dict(idle=None, idle_t=-1e9)
    stopped = []

    def idle_w_now():
        if time.time() - state['idle_t'] > IDLE_EVERY_S:
            state['idle'] = idle_now(nvml)
            state['idle_t'] = time.time()
        return state['idle']

    def save():
        own, kown = pd.DataFrame(rows), pd.DataFrame(krows)
        if a.base:
            own = pd.concat([own.assign(source='this job'), base_pts], ignore_index=True, sort=False)
            kown = pd.concat([kown.assign(source='this job'), base_k], ignore_index=True, sort=False)
        own.to_csv(os.path.join(a.out, 'points.csv'), index=False)
        kown.to_csv(os.path.join(a.out, 'kernels.csv'), index=False)
        if gaps:
            pd.DataFrame(gaps).to_csv(os.path.join(a.out, 'gap.csv'), index=False)

    def run_round(rnd):
        rng = np.random.default_rng(rnd)
        order = [pts[i] for i in rng.permutation(len(pts))]
        for k, pt in enumerate(order):
            if time.time() > t_stop:
                stopped.append(f'round {rnd}: {len(order) - k} points not run (--max-min)')
                break
            idle = idle_w_now()
            base = dict(round=rnd, key=pt['key'], name=pt['name'], ekey=pt['ekey'], cls=pt['cls'],
                        gb=pt['gb'], gflop=pt['gflop'], t_job_s=time.time() - t_start, **pt['cols'],
                        **idle)
            try:
                r = measure(pt, nvml, idle['idle_w'], a.bench_s, trace, seen, krows, rnd)
            except Exception as exc:
                traceback.print_exc()
                rows.append(dict(base, error=f'{type(exc).__name__}: {str(exc)[:200]}'))
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                continue
            rows.append(dict(base, **r))
            note = '' if r['sm_mhz'] >= TARGET_MHZ - 15 else f'  NOTE {r["sm_mhz"]:.0f} MHz'
            print(f"r{rnd} {k + 1:4d}/{len(order)} {pt['key']:34s} {r['dyn_mj']:11.4f} mJ "
                  f"{r['kernel_us']:10.1f} us  {r['dyn_mj'] / max(r['wall_us'], 1e-9) * 1000:6.1f} W "
                  f"above idle{note}", flush=True)
            if len(rows) % 10 == 0:
                save()
        save()

    pc.banner('Round 1')
    run_round(1)

    if not only:
        pc.banner('Gap test: power above idle while the GPU waits for the CPU')
    for rnd in range(1, (0 if only else 2 if a.quick else rounds) + 1):
        rng = np.random.default_rng(100 + rnd)
        for g in [P['gaps'][i] for i in rng.permutation(len(P['gaps']))]:
            if time.time() > t_stop:
                stopped.append(f'gap round {rnd}: stopped (--max-min)')
                break
            idle = idle_w_now()
            try:
                r = gap_point(g, nvml, idle['idle_w'], a.bench_s, trace)
            except Exception as exc:
                traceback.print_exc()
                gaps.append(dict(round=rnd, gap_target_us=g, error=f'{type(exc).__name__}: {exc}'))
                continue
            gaps.append(dict(round=rnd, **idle, **r))
            print(f"gap {g:5d} us: cycle {r['wall_us']:8.1f} us, kernel {r['kernel_us']:5.1f} us, "
                  f"{r['w_above_idle']:6.2f} W above idle, {r['sm_mhz']:.0f} MHz", flush=True)
    save()

    if not a.quick and not only and time.time() + HEAT_S + COOL_S < t_stop:
        pc.banner(f'Heat test: {HEAT_S:.0f} s of large GEMMs, then {COOL_S:.0f} s idle')
        try:
            th = heat_test(nvml)
            th.to_csv(os.path.join(a.out, 'thermal.csv'), index=False)
            cool = th[(th.phase == 'cool') & (th.t_after_load_s > 3.0)]
            if len(cool) > 10 and cool.temp_c.nunique() > 1:
                slope = np.polyfit(cool.temp_c, cool.power_w, 1)[0]
                print(f'cooling from {cool.temp_c.max():.0f} to {cool.temp_c.min():.0f} C: idle '
                      f'{cool.power_w.iloc[:20].median():.1f} -> {cool.power_w.iloc[-20:].median():.1f} W '
                      f'({slope:+.3f} W per C)')
        except Exception:
            traceback.print_exc()
        state['idle_t'] = -1e9                       # re-measure the floor after the heat

    for rnd in range(2, rounds + 1):
        pc.banner(f'Round {rnd}')
        run_round(rnd)

    # ---- summary
    pc.banner('Summary')
    B = pd.DataFrame(rows)
    if 'dyn_mj' not in B.columns or B.dyn_mj.isna().all():
        raise SystemExit('no point measured anything: read the tracebacks above')
    errs = int(B['error'].notna().sum()) if 'error' in B.columns else 0
    B = B[B.dyn_mj.notna()]
    print(f'{len(B)} point measurements, {errs} failed; {int((B.sm_mhz < TARGET_MHZ - 15).sum())} '
          f'below {TARGET_MHZ - 15} MHz; {int((~B.graph.astype(bool)).sum())} without a CUDA graph')
    med = B.groupby('key').agg(cls=('cls', 'first'), gb=('gb', 'first'), gflop=('gflop', 'first'),
                               dyn_mj=('dyn_mj', 'median'), kernel_us=('kernel_us', 'median'))
    mm = B[B.cls == 'mm']
    if len(mm):
        mm = mm.groupby(['N', 'K', 'tokens']).dyn_mj.median().reset_index()
        one = mm[mm.tokens == 1].assign(mj_per_gb=lambda d: d.dyn_mj / (2e-9 * d.N * d.K))
        print(f'decode GEMMs (1 token): {one.mj_per_gb.min():.0f}-{one.mj_per_gb.max():.0f} mJ per '
              f'GB of weights, median {one.mj_per_gb.median():.0f} (gemm_bench step D: ~110)')
        big = mm[mm.tokens == mm.tokens.max()]
        if len(big):
            gf = 2e-9 * big.tokens * big.N * big.K
            print(f'{int(big.tokens.iloc[0])}-token GEMMs: median {(big.dyn_mj / gf).median():.2f} '
                  'mJ per GFLOP')
    for cls, g in med.groupby('cls'):
        big = g[g.gb >= 0.05]
        per_gb = (f', {(big.dyn_mj / big.gb).median():.0f} mJ per GB at 50 MB and up'
                  if cls in ('softmax', 'elementwise') and len(big) else '')
        print(f'{cls:12s} {len(g):4d} points, {g.dyn_mj.min():.4f}-{g.dyn_mj.max():.1f} mJ per '
              f'kernel{per_gb}')
    cls_mid = [c for c in ('softmax', 'elementwise') if c in classes]
    if cls_mid:
        g = med[med.cls.isin(cls_mid) & (med.gb >= 0.002) & (med.gb < 0.05)]
        if len(g):
            print(f'{", ".join(cls_mid)} at 2-50 MB (in L2 if not cycled): median '
                  f'{(g.dyn_mj / g.gb).median():.0f} mJ per GB (first bench, one tensor: ~30)')
    if len(B):
        print(f"idle floor over the job: {B.idle_w.min():.2f}-{B.idle_w.max():.2f} W at "
              f"{B.idle_temp_c.min():.0f}-{B.idle_temp_c.max():.0f} C (start {clk['idle_w']:.2f} W)")
    if gaps:
        G = pd.DataFrame(gaps)
        if 'w_above_idle' in G.columns:
            pc.show(G.groupby('gap_target_us')[['wall_us', 'kernel_us', 'w_above_idle']].median()
                    .reset_index(), 'gap test, medians over rounds', digits=2)
    for s in stopped:
        print('NOTE:', s)
    print(f'\nENERGY BENCH DONE in {(time.time() - t_start) / 60:.1f} min on {nvml.card} '
          f'({env["host"]}); outputs in {a.out}')


if __name__ == '__main__':
    main()
