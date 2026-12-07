"""
GPT-2 on a Torch A100: notebooks/A100_Validation_Colab.ipynb as two batch steps.

    python hpc/gpt2_run.py measure  --run-dir DIR    # GPU job: everything that needs the card
    python hpc/gpt2_run.py simulate --run-dir DIR    # CPU job: EnergAIzer, simulator, outputs

Run them through hpc/run.sh, which submits both and chains them. Settings below are the
notebook's section 0, unchanged. Outputs land in DIR/compare_out and DIR/sim_vs_real.zip,
the same files the notebook downloaded.

Written by hand and not run before its first use on Torch.
"""

import copy
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

SETTINGS = dict(
    MODEL_ID='gpt2',
    CONDITIONS={
        # Mixed traffic: prefill and decode together.
        'light':  dict(kind='gamma', n=40, qps=2.0, cv=1.0),      # requests rarely overlap
        'bursty': dict(kind='gamma', n=60, qps=100.0, cv=2.0),    # all arrive at once: a decode backlog
        'spiky':  dict(kind='bursts', bursts=6, per_burst=12, spacing_s=4.0,
                       prompt=896, decode=16),                     # walls of long prompts, 4 s apart
    },
    RUN=['light', 'bursty', 'spiky'],
    REPEATS=1,          # real runs per condition; each gets its own CSV
    BUCKET=32,          # simulator: decode contexts rounded to multiples of this (1 = exact, slow)
    EXTRAS=True,        # simulator: also price the kernels the template leaves out (dynshape.extras)
    MEASURE_PRICES=True,  # time the LM head and the mask kernels on this card, price them from that
    HOST_TIME=True,     # simulator: charge the CPU time per step, fitted from the real runs
    HOST_WAIT_W=0.5,    # GPU power above idle while it waits for the CPU (measured on Colab: +0.49 W)
    TARGET_MHZ=900,     # the clock EnergAIzer's tables were measured at
    PLOT_DT_S=1.0,      # plot and comparison window
    MAX_RUN_S=600,      # safety stop for one real run
    # section 6b: measured prices
    LM_SIZES=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1000, 1024, 2048, 4096],
    MASK_SHAPES=[(1, 64), (1, 256), (1, 1024), (64, 64), (128, 128), (256, 256),
                 (512, 512), (768, 768), (1000, 1000), (1024, 1024)],      # (query, key)
    BENCH_S=2.5,        # seconds of back-to-back calls per size, for the energy counter
)

# Single passes, measured in A100_Extra_Kernels_Colab.ipynb on Colab's A100-SXM4-40GB:
# energy above idle with the CPU waiting taken out (mJ). Kept as the notebook had them;
# they come from a different card than Torch's.
REFERENCE = [('prefill 1000', 'prefill', 1000, 0, 948.6), ('prefill 512', 'prefill', 512, 0, 312.6),
             ('prefill 128', 'prefill', 128, 0, 91.8), ('decode @128', 'decode', 1, 128, 48.6),
             ('decode @512', 'decode', 1, 512, 56.2), ('decode @1000', 'decode', 1, 1000, 66.9)]


def traffic_fns(settings):
    from dynshape import GPT2_MAX_POSITIONS
    conds = settings['CONDITIONS']

    def make_traffic(name, seed=0):
        return pc.make_traffic(conds[name], seed, GPT2_MAX_POSITIONS)

    def sched_for(name):
        return pc.sched_config(conds[name], max_tokens=1024)

    return make_traffic, sched_for


# ============================================================================ measure (GPU)

def measure(args):
    pc.enter_repo()
    settings = copy.deepcopy(SETTINGS)
    pc.select_conditions(settings, args.conditions)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('no GPU visible: was this started by hpc/measure.SBATCH (--gres, --nv)?')
    env = pc.record_environment(args.run_dir, 'measure')
    tmp = os.path.join(args.run_dir, 'tmp')
    nvml = pc.Nvml()
    clk = pc.idle_and_clock(nvml, settings['TARGET_MHZ'], require=not args.no_clock_check)
    IDLE_W = clk['idle_w']

    # ---- section 4: real GPT-2, and the kernels it launches
    pc.banner('GPT-2, and the kernels it launches')
    from transformers import GPT2LMHeadModel, DynamicCache
    from dynshape import prompt_token_ids, ModelConfig
    DEV = 'cuda'
    try:
        model = GPT2LMHeadModel.from_pretrained('gpt2', torch_dtype=torch.bfloat16,
                                                attn_implementation='eager').to(DEV).eval()
    except Exception as exc:
        raise SystemExit(f'could not load gpt2 from the local cache ({type(exc).__name__}: '
                         f'{str(exc)[:300]}). Run  bash hpc/run.sh stage  first; HF_HOME is '
                         f'{os.environ.get("HF_HOME")}.') from exc
    torch.set_grad_enabled(False)
    print('attention:', model.config._attn_implementation, '| window:', model.config.n_positions)
    for _ in range(3):              # cuBLAS handles, autotuning, allocator growth
        model(input_ids=torch.zeros(1, 128, dtype=torch.long, device=DEV))
    torch.cuda.synchronize()

    class Executor:
        """One real forward pass per Piece, each request holding its own KV cache."""

        def __init__(self):
            self.cache, self.prompt, self.next_token = {}, {}, {}

        def admit(self, rid, n_prompt):
            self.prompt[rid] = torch.tensor(prompt_token_ids(n_prompt, seed=rid),
                                            dtype=torch.long, device=DEV)

        def release(self, rid):
            for d in (self.cache, self.prompt, self.next_token):
                d.pop(rid, None)

        def run_piece(self, piece):
            rid = piece.request_id
            if piece.kind == 'prefill':
                if piece.context == 0:              # fresh start, or a restart after preemption
                    self.cache[rid] = DynamicCache()
                ids = self.prompt[rid][piece.context: piece.context + piece.tokens][None, :]
            else:
                ids = self.next_token[rid].view(1, 1)
            out = model(input_ids=ids, past_key_values=self.cache[rid], use_cache=True)
            self.cache[rid] = out.past_key_values
            self.next_token[rid] = out.logits[0, -1].argmax()

    def one_prefill(n):
        ids = torch.zeros(1, n, dtype=torch.long, device=DEV)
        return lambda: model(input_ids=ids, use_cache=True)

    def one_decode(ctx):
        # The cache grows by one token per call -- irrelevant for counting kernels.
        cache = model(input_ids=torch.zeros(1, ctx, dtype=torch.long, device=DEV),
                      use_cache=True).past_key_values
        ids = torch.zeros(1, 1, dtype=torch.long, device=DEV)
        return lambda: model(input_ids=ids, past_key_values=cache, use_cache=True)

    active = 3
    rows, name_rows = [], []
    for label, fn in (('prefill, 128 tokens', one_prefill(128)),
                      ('prefill, 512 tokens', one_prefill(512)),
                      ('decode, context 512', one_decode(512))):
        n, gpu_ms, names = pc.profile_pass(fn, os.path.join(tmp, 'kernel_trace.json'), active)
        rows.append({'pass': label, 'cuda_kernels': n, 'template_entries': 242,
                     'extra_vs_template': n - 242, 'gpu_ms_per_pass': gpu_ms})
        name_rows += [{'pass': label, 'kernel': k, 'per_pass': c / active}
                      for k, c in names.items()]
    KCOUNT = pd.DataFrame(rows)
    KNAMES = pd.DataFrame(name_rows).sort_values(['pass', 'per_pass'], ascending=[True, False])
    pc.show(KCOUNT, 'kernels per forward pass')
    for label, g in KNAMES.groupby('pass', sort=False):
        print(f'\n{label}: kernels per pass, most frequent first')
        for _, r in g.head(15).iterrows():
            print(f'  {r.per_pass:6.1f}  {r.kernel[:110]}')

    # ---- section 5: the real runs
    pc.banner('The real runs')
    make_traffic, sched_for = traffic_fns(settings)
    for name in settings['RUN']:
        print(f"{name:15s} token budget per step: {sched_for(name).chunk_size:,}")
    payload = dict(model='gpt2', settings=settings, card=nvml.card, uuid=nvml.uuid,
                   have_energy=nvml.have_energy, host=env['host'], job_id=env['slurm_job_id'],
                   env=env, gpu_freq=os.environ.get('GPU_FREQ'), clock=clk,
                   kcount=KCOUNT, knames=KNAMES, real_runs={}, bench=pd.DataFrame())

    def checkpoint(done_so_far):                           # after every run: a cancel keeps them
        payload['real_runs'] = done_so_far
        pc.save_measurements(args.run_dir, payload)

    payload['real_runs'] = pc.real_runs(settings['RUN'], settings['REPEATS'], make_traffic,
                                        sched_for, Executor, ModelConfig(), nvml,
                                        settings['MAX_RUN_S'], settings['TARGET_MHZ'],
                                        checkpoint=checkpoint)
    pc.save_measurements(args.run_dir, payload)

    # ---- section 6b: time the LM head and the mask kernels on this card (raw numbers;
    # EnergAIzer's stand-ins are added by the simulate step)
    if settings['MEASURE_PRICES'] and settings['EXTRAS']:
        pc.banner('Measured prices: the LM head and the mask kernels')
        t0 = time.time()
        trace = os.path.join(tmp, 'bench_trace.json')
        bench = []

        def bench_one(name, size, q, k, fn):
            ms, nk = pc.gpu_ms_per_call(fn, trace)
            dyn, wall = pc.dyn_mj_per_call(fn, ms, nvml, IDLE_W, settings['BENCH_S'])
            if ms <= 0:                     # the profiler saw no kernel: use wall time per call
                ms = wall
            bench.append(dict(kernel=name, size=size, q=q, k=k, gpu_ms=ms, kernels_per_call=nk,
                              dyn_mj=dyn, power_above_idle_w=dyn / ms, wall_ms_per_call=wall))
            print(f'  {name:14s} {size:>12,}  {ms:8.4f} ms {dyn:9.4f} mJ', flush=True)

        lm = model.lm_head
        print('LM head: tokens x 50257 x 768, as the executor calls it')
        for m in settings['LM_SIZES']:
            x = torch.randn(1, m, 768, device=DEV, dtype=torch.bfloat16)
            bench_one('lm_head', m, m, m, lambda: lm(x))
            del x
        tril = torch.tril(torch.ones(1024, 1024, dtype=torch.bool, device=DEV)).view(1, 1, 1024, 1024)
        minv = torch.full([], torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=DEV)
        print('mask kernels: 12 heads x query x key, as eager GPT-2 runs them')
        for q, k in settings['MASK_SHAPES']:
            scores = torch.randn(1, 12, q, k, device=DEV, dtype=torch.bfloat16)
            amask = torch.zeros(1, 1, q, k, device=DEV, dtype=torch.bfloat16)
            cmask = tril[:, :, k - q:k, :k]           # the causal buffer's slice, as in GPT2Attention
            bench_one('causal_where', 12 * q * k, q, k, lambda: torch.where(cmask, scores, minv))
            bench_one('attn_mask_add', 12 * q * k, q, k, lambda: scores + amask)
            del scores, amask
        torch.cuda.empty_cache()
        payload['bench'] = pd.DataFrame(bench)
        print(f'measured in {time.time() - t0:.0f} s')
        pc.save_measurements(args.run_dir, payload)
    else:
        print('MEASURE_PRICES is off (or EXTRAS is): EnergAIzer prices every kernel')
    pc.banner('MEASURE DONE -- the simulate job takes it from here')


# ============================================================================ simulate (CPU)

def simulate(args):
    pc.enter_repo()
    m = pc.load_measurements(args.run_dir)
    settings = m['settings']
    env = pc.record_environment(args.run_dir, 'simulate')
    if settings['EXTRAS']:
        pc.run_unit_tests(['tests/test_extras.py'])

    from dynshape import ShapeRewriter, Piece, traffic_summary
    from dynshape.engine import price_kernel
    from dynshape.extras import MeasuredPrice, gpt2_hf_eager
    from dynshape.mixed import build_iteration_kernels_tagged

    XS = gpt2_hf_eager() if settings['EXTRAS'] else None
    print('extra kernels:', XS.name if XS is not None else 'off')
    IDLE_W = m['clock']['idle_w']
    gee, LUT_IDLE_W, _root = pc.build_energaizer(args.art_dir)
    rw = ShapeRewriter.from_dir('templates/gpt2')
    bucketing = pc.Bucketing(settings['BUCKET'])
    make_traffic, sched_for = traffic_fns(settings)
    RUN = pc.completed_conditions(m)
    TRAFFIC = pd.DataFrame({name: traffic_summary(make_traffic(name)) for name in RUN})
    pc.show(TRAFFIC, 'traffic', digits=2)

    # ---- section 6b, second half: EnergAIzer's stand-ins next to the measurements
    X0 = gpt2_hf_eager()                     # EnergAIzer's stand-ins, for comparison
    BENCH = m['bench'].copy() if m['bench'] is not None else pd.DataFrame()
    if len(BENCH) and XS is not None:
        pc.banner('Measured prices vs EnergAIzer')

        def energaizer_price(name, q, k):
            eq, eop = X0.kernel(name).entry(q, k)
            t_ms, _p, e_j = gee.predict(eq, eop)
            return t_ms, 1000.0 * e_j - LUT_IDLE_W * t_ms

        e = [energaizer_price(r.kernel, int(r.q), int(r.k)) for r in BENCH.itertuples()]
        BENCH['energaizer_ms'] = [a for a, _b in e]
        BENCH['energaizer_dyn_mj'] = [b for _a, b in e]
        BENCH['time_ratio'] = BENCH.gpu_ms / BENCH.energaizer_ms
        BENCH['energy_ratio'] = BENCH.dyn_mj / BENCH.energaizer_dyn_mj
        pc.show(BENCH, digits=4)

        def measured(name, field):
            d = BENCH[BENCH.kernel == name].sort_values('size')
            return MeasuredPrice(field=field, sizes=tuple(int(s) for s in d['size']),
                                 time_ms=tuple(float(v) for v in d['gpu_ms']),
                                 dyn_mj=tuple(float(v) for v in d['dyn_mj']),
                                 source=f"{m['card']} at {settings['TARGET_MHZ']} MHz, "
                                        f"hpc/gpt2_run.py (job {m['job_id']})")

        XS = XS.with_prices({'lm_head': measured('lm_head', 'dimM'),
                             'causal_where': measured('causal_where', 'dim'),
                             'attn_mask_add': measured('attn_mask_add', 'dim')})
        print(f"priced from these measurements: {', '.join(XS.priced)}")
    else:
        print('no measured prices: EnergAIzer prices every kernel')

    # ---- single passes, priced three ways (CPU only)
    PASSCHECK = pd.DataFrame()
    if XS is not None:
        pc.banner('Single passes vs the Colab reference')

        def pass_dyn_mj(piece, extras):
            t_ms = e_j = 0.0
            for (q, op), tag in build_iteration_kernels_tagged(rw, [piece], fuse_linear=False,
                                                               extras=extras):
                kt, _kp, ke = price_kernel(gee, q, op, tag, extras, LUT_IDLE_W)
                t_ms += kt
                e_j += ke
            return 1000.0 * e_j - LUT_IDLE_W * t_ms

        rows = []
        with bucketing.exact():
            for label, kind, tokens, ctx, ref in REFERENCE:
                piece = Piece(kind=kind, request_id=0, tokens=tokens, context=ctx)
                rows.append(dict(case=label, measured_gpu_work_mj=ref,
                                 template_mj=pass_dyn_mj(piece, None),
                                 extras_energaizer_mj=pass_dyn_mj(piece, X0),
                                 extras_measured_mj=pass_dyn_mj(piece, XS)))
        PASSCHECK = pd.DataFrame(rows).set_index('case')
        for col in ('template_mj', 'extras_energaizer_mj', 'extras_measured_mj'):
            PASSCHECK[col.replace('_mj', '_err_pct')] = \
                100.0 * (PASSCHECK[col] / PASSCHECK.measured_gpu_work_mj - 1.0)
        pc.show(PASSCHECK, digits=1)

    # ---- sections 5b-9
    HOST, HOSTDATA = pc.fit_host(m['real_runs'], RUN, settings['HOST_TIME'],
                                 settings['HOST_WAIT_W'])
    FLOOR, FLOORS = pc.idle_floors(m['real_runs'], RUN, IDLE_W, m['have_energy'])
    OUT = os.path.join(args.run_dir, 'compare_out')
    os.makedirs(OUT, exist_ok=True)
    S = types.SimpleNamespace(
        RUN=RUN, REPEATS=settings['REPEATS'], CONDITIONS=settings['CONDITIONS'],
        PLOT_DT_S=settings['PLOT_DT_S'], REAL_RUNS=m['real_runs'], rw=rw, gee=gee, XS=XS,
        IDLE_W=IDLE_W, LUT_IDLE_W=LUT_IDLE_W, HOST=HOST, FLOOR=FLOOR,
        have_energy=m['have_energy'], sched_for=sched_for, make_traffic=make_traffic,
        engine_kwargs={}, bucketing=bucketing, OUT=OUT, run_dir=args.run_dir)
    SUMMARY, SIM, REAL_TR, PRED_TR, STEPS = pc.compare(S)
    SERIES, CORR = pc.plot_all(S, SUMMARY, SIM, REAL_TR, PRED_TR, STEPS)

    clk = m['clock']
    tables = [('traffic.csv', TRAFFIC, True), ('kcount.csv', m['kcount'], False),
              ('knames.csv', m['knames'], False), ('measured_prices.csv', BENCH, False),
              ('pass_check.csv', PASSCHECK, True), ('idle_floors.csv', FLOORS, False),
              ('host_fit_steps.csv', HOSTDATA, False),
              ('clock_idle.csv', clk['idle_df'], False), ('clock_load.csv', clk['load_df'], False),
              ('clock_after_load.csv', clk['decay_df'], False)]
    settings_row = {
        'conditions': ','.join(RUN), 'repeats': settings['REPEATS'], 'bucket': settings['BUCKET'],
        'extras': XS.name if XS is not None else 'off',
        'measured_prices': ','.join(XS.priced) if XS is not None else '',
        'git_commit': m['env'].get('git_commit'), 'target_mhz': settings['TARGET_MHZ'],
        'gpu_freq': m.get('gpu_freq'), 'card': m['card'], 'gpu_uuid': m['uuid'],
        'host': m['host'], 'measure_job': m['job_id'], 'simulate_job': env['slurm_job_id'],
        'torch': m['env'].get('torch'), 'transformers': m['env'].get('transformers'),
        'idle_w': IDLE_W, 'idle_mhz': clk.get('idle_mhz'),
        'idle_w_at_target_clock': clk['warm_idle_w'],
        'load_mhz': clk['load_mhz'], 'lut_idle_w': LUT_IDLE_W, 'plot_dt_s': settings['PLOT_DT_S']}
    pc.export(S, SIM, REAL_TR, PRED_TR, SUMMARY, STEPS, SERIES, tables, settings_row,
              'sim_vs_real.zip')
    pc.headline(SUMMARY, CORR)


if __name__ == '__main__':
    a = pc.parse_args(__doc__)
    t_start = time.time()
    (measure if a.stage == 'measure' else simulate)(a)
    print(f'\n{a.stage} finished in {(time.time() - t_start) / 60:.1f} min')
