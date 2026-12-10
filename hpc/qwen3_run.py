"""
Qwen3-14B on a Torch A100: notebooks/A100_Qwen3_14B_Colab.ipynb as two batch steps.
The same steps run any model dynshape/llama.py has a template for: $MODEL_ID picks it
(Qwen/Qwen3-32B, allenai/OLMo-2-1124-7B, allenai/OLMo-2-1124-13B, microsoft/phi-4, and
Qwen/Qwen3-8B, the model the energy test holds out), and hpc/run.sh sets it from the mode
(qwen3, qwen3-32b, olmo2-7b, olmo2-13b, phi4, qwen3-8b).

    python hpc/qwen3_run.py measure  --run-dir DIR   # GPU job: kernel check, pass loops, real runs
    python hpc/qwen3_run.py simulate --run-dir DIR   # CPU job: EnergAIzer, simulator, outputs

Run them through hpc/run.sh. Settings below are the notebook's section 0, unchanged.
Outputs land in DIR/compare_out and DIR/<model>_sim_vs_real.zip. simulate takes the model
from measure.pkl, not from $MODEL_ID.

One difference to know: KV_FRACTION of the free memory sizes the scheduler's KV pool, and
an 80 GB card has about 5x the free memory of Colab's 40 GB one. These conditions need
at most ~22k tokens of KV, far below either pool, so no request is preempted either way.

Written by hand and not run before its first use on Torch.
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # before torch loads

import collections                                         # noqa: E402
import copy                                                # noqa: E402
import sys                                                 # noqa: E402
import time                                                # noqa: E402
import types                                               # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

SETTINGS = dict(
    MODEL_ID=os.environ.get('MODEL_ID') or 'Qwen/Qwen3-14B',   # all five are ungated
    CONDITIONS={
        # Mixed: zipf lengths, prompt:output 4:1, prompt + output <= 960 tokens.
        'light':  dict(kind='gamma', n=16, qps=0.5, cv=1.0),     # requests rarely overlap
        'bursty': dict(kind='gamma', n=16, qps=50.0, cv=2.0),    # all arrive at once: a decode backlog
        'spiky':  dict(kind='bursts', bursts=4, per_burst=6, spacing_s=8.0,
                       prompt=896, decode=16),                    # walls of long prompts, 8 s apart
    },
    RUN=['light', 'bursty', 'spiky'],
    REPEATS=1,          # real runs per condition
    BUCKET=32,          # simulator: decode contexts rounded to multiples of this (1 = exact, slow)
    EXTRAS=True,        # simulator: the kernels the template leaves out (KV cats, mask, embedding, copies)
    HOST_TIME=True,     # simulator: charge the CPU time per step, fitted from the real runs
    HOST_WAIT_W=0.5,    # GPU power above idle while it waits for the CPU (measured on GPT-2: +0.49 W)
    KV_FRACTION=0.6,    # share of free GPU memory after loading the model for the KV cache
    PASS_SHAPES=[('prefill 1000', 'prefill', 1000, 0), ('prefill 128', 'prefill', 128, 0),
                 ('decode @128', 'decode', 1, 128), ('decode @1000', 'decode', 1, 1000)],
    LOOP_S=15.0,        # seconds of back-to-back passes per shape (section 6)
    CHECK=[('prefill 512', 'prefill', 512, 0), ('decode @512', 'decode', 1, 512)],  # section 5
    # The clock the run is locked at (srun --gpu-freq). 900 = EnergAIzer's tables; run.sh freq
    # sets TARGET_MHZ (and GPU_FREQ) for the clock sweep.
    TARGET_MHZ=int(os.environ.get('TARGET_MHZ') or 900),
    PLOT_DT_S=1.0,      # window for the plots and the comparison
    MAX_RUN_S=600,      # safety stop for one real run
)
ACTIVE = 3              # profiled passes per shape

EXTRA_OP = {'embed_lookup': 'aten::index_select', 'arange_q': 'aten::arange',
            'arange_k': 'aten::arange', 'arange_scalar': 'aten::arange',
            'mask_offset': 'aten::add_', 'mask_compare': 'aten::le',
            'mask_scalar_copy': 'aten::copy_', 'mask_fill': 'aten::fill_',
            'mask_where': 'aten::where', 'kv_cache_cat': 'aten::cat',
            'merge_heads_copy': 'aten::copy_', 'repeat_kv': 'aten::copy_'}


_TEMPLATE_ROOT = []


def template_dir(name):
    """Where a model's kernel templates are written, then read: templates/<name> in the repo,
    or with PRIVATE_TEMPLATES=1 (run.sh freq) a folder of this process's own under $TMPDIR, so
    that jobs of the same model running at once never rewrite a file another one is reading."""
    if os.environ.get('PRIVATE_TEMPLATES') != '1':
        return f'templates/{name}'
    if not _TEMPLATE_ROOT:
        import tempfile
        _TEMPLATE_ROOT.append(tempfile.mkdtemp(prefix='ps_templates_'))
    return os.path.join(_TEMPLATE_ROOT[0], name)


def llm_templates(shape, extras_on):
    """(rewriter, extras, template op labels) for one LLM shape, templates under templates/."""
    from dynshape import ShapeRewriter, write_llama_templates, llama_extras
    from dynshape.llama import ANCHORS, llama_template_labeled
    tdir = template_dir(shape.name)
    write_llama_templates(shape, tdir)
    rw = ShapeRewriter.from_dir(tdir, model=shape.name, b0=ANCHORS[0][0], s0=ANCHORS[0][1])
    xs = llama_extras(shape) if extras_on else None
    labels = [lab for _e, lab in llama_template_labeled(shape, ANCHORS[0][0], ANCHORS[0][1])]
    return rw, xs, labels


def sim_pass_ops(rw, xs, gee, lut_idle_w, labels, piece, unpriced=None):
    """The simulator's kernels for one pass: the op each stands for, EnergAIzer's time, its
    energy above EnergAIzer's idle floor (mJ), its kernel class as KernelTimeSwap sees it,
    for a GEMM its M, N, K (0 otherwise), and EnergyModel's key, GB and GFLOP for it."""
    from dynshape.mixed import build_iteration_kernels_tagged
    rows, i = [], 0
    for (q, op), tag in build_iteration_kernels_tagged(rw, [piece], fuse_linear=False,
                                                       extras=xs):
        name = tag.partition('+')[2]
        if name:
            label = EXTRA_OP.get(name, name)
        else:
            label = labels[i]
            i += 1
        try:
            t_ms, _p, e_j = gee.predict(q, op)
            dyn = 1000.0 * e_j - lut_idle_w * t_ms
        except Exception as exc:
            if unpriced is not None:
                unpriced[(op[0], type(exc).__name__)] += 1
            t_ms = dyn = np.nan
        gemm = bool(op) and op[0] == 'gemm'
        ekey, gb, gflop = pc.entry_features(q, op)
        rows.append(dict(op=label, entry=name or op[0], ms=t_ms, dyn_mj=dyn,
                         kclass=pc._entry_class(q, op),
                         gemm_m=int(q.get('dimM', 0)) if gemm else 0,
                         gemm_n=int(q.get('dimN', 0)) if gemm else 0,
                         gemm_k=int(q.get('dimK', 0)) if gemm else 0,
                         ekey=ekey, gb=gb, gflop=gflop))
    return pd.DataFrame(rows)


def traffic_fns(settings, shape, kv_blocks):
    conds = settings['CONDITIONS']

    def make_traffic(name, seed=0):
        return pc.make_traffic(conds[name], seed, shape.max_position)

    def sched_for(name):
        return pc.sched_config(conds[name], max_tokens=2048, num_blocks=kv_blocks)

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

    # ---- section 3: the model, and the executor
    pc.banner(f"{settings['MODEL_ID']}, and the executor")
    from transformers import AutoModelForCausalLM, DynamicCache
    from dynshape import LlamaShape, prompt_token_ids
    DEV = 'cuda'
    MODEL_ID = settings['MODEL_ID']
    t0 = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
                                                     attn_implementation='eager',
                                                     device_map=DEV).eval()
    except Exception as exc:
        raise SystemExit(f'could not load {MODEL_ID} from the local cache ({type(exc).__name__}: '
                         f'{str(exc)[:300]}). Run  bash hpc/run.sh stage  first; HF_HOME is '
                         f'{os.environ.get("HF_HOME")}.') from exc
    torch.set_grad_enabled(False)
    SHAPE = LlamaShape.from_hf_config(model.config, name=MODEL_ID.split('/')[-1].lower())
    MC = SHAPE.model_config()
    print(f'{MODEL_ID} loaded in {time.time() - t0:.0f} s ({SHAPE.family} layout, '
          f'{torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU)')
    print(f'  {SHAPE}')
    print(f'  attention: {model.config._attn_implementation}, '
          f'{SHAPE.parameters() / 1e9:.1f} B parameters')

    PROMPT = torch.randint(3, SHAPE.vocab, (1, SHAPE.max_position), device=DEV)
    for _ in range(2):                  # cuBLAS handles, autotuning, allocator growth
        model(input_ids=PROMPT[:, :128])
    torch.cuda.synchronize()

    free_b, total_b = torch.cuda.mem_get_info()
    KV_TOKENS = int(settings['KV_FRACTION'] * free_b / SHAPE.kv_bytes_per_token())
    KV_BLOCKS = max(1, KV_TOKENS // 16)
    print(f'GPU memory: {torch.cuda.memory_allocated() / 1e9:.1f} GB in use, '
          f'{free_b / 1e9:.1f} GB free of {total_b / 1e9:.1f} GB')
    print(f'KV cache budget: {KV_TOKENS:,} tokens ({SHAPE.kv_bytes_per_token() / 1e6:.2f} MB each) '
          f'-> {KV_BLOCKS:,} blocks of 16')

    class Executor:
        """One real forward pass per Piece, each request holding its own KV cache."""

        def __init__(self):
            self.cache, self.prompt, self.next_token = {}, {}, {}

        def admit(self, rid, n_prompt):
            self.prompt[rid] = torch.tensor(prompt_token_ids(n_prompt, seed=rid, vocab=SHAPE.vocab),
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

    def exec_pass(kind, tokens, ctx):
        """One forward pass exactly as the executor runs it, repeatable: a decode pass
        crops its cache back after every call."""
        if kind == 'prefill':
            ids = PROMPT[:, :tokens]
            return lambda: model(input_ids=ids, past_key_values=DynamicCache(), use_cache=True)
        cache = model(input_ids=PROMPT[:, :ctx], use_cache=True).past_key_values
        ids = PROMPT[:, ctx:ctx + 1]

        def fn():
            model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache.crop(ctx)
        return fn

    trace = os.path.join(tmp, 'model_trace.json')
    payload = dict(model='qwen3', settings=settings, card=nvml.card, uuid=nvml.uuid,
                   have_energy=nvml.have_energy, host=env['host'], job_id=env['slurm_job_id'],
                   env=env, gpu_freq=os.environ.get('GPU_FREQ'), card_profile=os.environ.get('CARD'), clock=clk, shape=SHAPE,
                   kv_tokens=KV_TOKENS, kv_blocks=KV_BLOCKS, mem_free_gb=free_b / 1e9,
                   mem_total_gb=total_b / 1e9, opcheck_raw=[], pass_raw=[], real_runs={})

    # ---- section 5, GPU half: the ops and kernels of a real pass
    pc.banner('Kernel check, GPU half: what a real pass launches')
    for label, kind, tokens, ctx in settings['CHECK']:
        t0 = time.time()
        fn = exec_pass(kind, tokens, ctx)
        real, n_kernels, gpu_ms = pc.profile_ops(fn, trace, active=ACTIVE)
        del fn
        r = real.groupby('op').agg(real_ops=('kernels', 'size'), real_kernels=('kernels', 'sum'),
                                   real_gpu_ms=('gpu_ms', 'sum')) / ACTIVE
        payload['opcheck_raw'].append(dict(case=label, kind=kind, tokens=tokens, ctx=ctx,
                                           ops=r, n_kernels=n_kernels, gpu_ms=gpu_ms))
        print(f'{label}: real {n_kernels:.0f} kernels from {r.real_ops.sum():.0f} ops, '
              f'{gpu_ms:.2f} GPU ms   [{time.time() - t0:.0f} s]', flush=True)
    torch.cuda.empty_cache()

    # ---- section 6, GPU half: back-to-back passes with the energy counter
    pc.banner('One pass at a time, GPU half: measured energy per pass')
    IDLE_W = clk['idle_w']
    for label, kind, tokens, ctx in settings['PASS_SHAPES']:
        fn = exec_pass(kind, tokens, ctx)
        _real, _n, gpu_ms = pc.profile_ops(fn, trace, active=ACTIVE)
        r = pc.steady(fn, nvml, settings['LOOP_S'])
        del fn
        torch.cuda.empty_cache()
        payload['pass_raw'].append(dict(case=label, kind=kind, tokens=tokens, ctx=ctx,
                                        real_gpu_ms=gpu_ms, **r))
        measured = r['board_mj_per_pass'] - IDLE_W * r['ms_per_pass']
        print(f"{label:13s} {r['ms_per_pass']:8.2f} ms/pass ({gpu_ms:7.2f} GPU ms) | "
              f"{measured:9.1f} mJ above idle per pass | {r['sm_mhz']:.0f} MHz", flush=True)
    pc.save_measurements(args.run_dir, payload)            # checkpoint

    # ---- sections 7-8: the real runs
    pc.banner('The real runs')
    make_traffic, sched_for = traffic_fns(settings, SHAPE, KV_BLOCKS)
    for name in settings['RUN']:
        print(f"{name:15s} token budget per step: {sched_for(name).chunk_size:,}")
    def checkpoint(done_so_far):                           # after every run: a cancel keeps them
        payload['real_runs'] = done_so_far
        pc.save_measurements(args.run_dir, payload)

    payload['real_runs'] = pc.real_runs(settings['RUN'], settings['REPEATS'], make_traffic,
                                        sched_for, Executor, MC, nvml, settings['MAX_RUN_S'],
                                        settings['TARGET_MHZ'], checkpoint=checkpoint)
    pc.save_measurements(args.run_dir, payload)
    try:                                                   # the floor again, the card now warm
        payload['idle_after'] = pc.idle_after(nvml)
        print(f"idle floor: {clk['idle_w']:.2f} W at the start ({clk.get('idle_temp_c', np.nan):.0f} C), "
              f"{payload['idle_after']['idle_w']:.2f} W after the runs")
        pc.save_measurements(args.run_dir, payload)
    except Exception as exc:
        print(f'idle floor after the runs not measured ({type(exc).__name__}: {exc})')
    pc.banner('MEASURE DONE -- the simulate job takes it from here')


# ============================================================================ simulate (CPU)

def simulate(args):
    pc.enter_repo()
    m = pc.load_measurements(args.run_dir)
    settings = m['settings']
    RUN = pc.completed_conditions(m)
    env = pc.record_environment(args.run_dir, 'simulate')
    pc.run_unit_tests(['tests/test_llama.py', 'tests/test_extras.py'])

    from dynshape import (ShapeRewriter, Piece, write_llama_templates, llama_extras,
                          traffic_summary)
    from dynshape.llama import ANCHORS, n_template_entries, llama_template_labeled
    from dynshape.mixed import mixed_report, extras_report, build_iteration_kernels_tagged

    SHAPE = m['shape']
    MC = SHAPE.model_config()
    IDLE_W = m['clock']['idle_w']

    # ---- section 4: EnergAIzer, and the model's templates
    pc.banner(f"EnergAIzer, and the {settings['MODEL_ID']} templates ({SHAPE.family} layout)")
    TDIR = template_dir(SHAPE.name)
    write_llama_templates(SHAPE, TDIR)
    rw = ShapeRewriter.from_dir(TDIR, model=SHAPE.name, b0=ANCHORS[0][0], s0=ANCHORS[0][1])
    XS = llama_extras(SHAPE) if settings['EXTRAS'] else None
    print(f'{SHAPE.name}: {len(rw.base)} template entries (predicted {n_template_entries(SHAPE)})')
    print(' ', mixed_report(rw))
    if XS is not None:
        print(' ', extras_report(rw, XS))
    BENCH = pd.DataFrame()               # no measured prices for these models yet
    gee, LUT_IDLE_W, _root = pc.build_energaizer(args.art_dir)
    bucketing = pc.Bucketing(settings['BUCKET'])

    # ---- section 5, CPU half: real ops vs the simulator's list
    pc.banner('Kernel check: real vs predicted kernels, op by op')
    TEMPLATE_LABELS = [lab for _e, lab in llama_template_labeled(SHAPE, 1, 128)]
    unpriced = collections.Counter()

    def piece_of(kind, tokens, ctx):
        return Piece(kind=kind, request_id=0, tokens=tokens, context=ctx)

    def sim_ops(piece):
        return sim_pass_ops(rw, XS, gee, LUT_IDLE_W, TEMPLATE_LABELS, piece, unpriced)

    OPCHECK, KTOTALS = [], []
    if args.real_kernel_times and args.kernel_time_factors:
        raise SystemExit('use REAL_KERNEL_TIMES=1 or KERNEL_TIME_FACTORS=..., not both')
    # ENERGY_MODEL=<csv>: every kernel's energy from the card's microbenchmarks (energy_fit.py)
    ENERGY = pc.EnergyModel.from_csv(args.energy_model) if args.energy_model else None
    if args.kernel_time_factors:          # factors fitted elsewhere (hpc/calibrate.py)
        SWAP = pc.KernelTimeSwap.from_csv(args.kernel_time_factors)
    else:                                 # factors from this run's own kernel check
        SWAP = (pc.KernelTimeSwap() if args.real_kernel_times or ENERGY is not None
                else None)
    if SWAP is not None:
        SWAP.energy = ENERGY
    HOST_WAIT_W = settings['HOST_WAIT_W']
    if ENERGY is not None and np.isfinite(ENERGY.host_wait_w):
        HOST_WAIT_W = ENERGY.host_wait_w  # measured on the card by the gap test
    for c in m['opcheck_raw']:
        t0 = time.time()
        r = c['ops']
        s = sim_ops(piece_of(c['kind'], c['tokens'], c['ctx']))
        sg = s.groupby('op').agg(sim_entries=('ms', 'size'), energaizer_ms=('ms', 'sum'),
                                 sim_dyn_mj=('dyn_mj', 'sum'))
        t = r.join(sg, how='outer').fillna(0.0)
        t['diff'] = t.real_ops - t.sim_entries
        t = t.sort_values('real_gpu_ms', ascending=False)
        if args.real_kernel_times:
            SWAP.add(c['kind'], c['case'], t)
        OPCHECK.append(t.reset_index().assign(case=c['case']))
        KTOTALS.append(dict(case=c['case'], real_ops=float(t.real_ops.sum()),
                            real_kernels=c['n_kernels'], sim_entries=len(s),
                            real_gpu_ms=c['gpu_ms'], energaizer_ms=float(s.ms.sum()),
                            sim_dyn_mj=float(s.dyn_mj.sum())))
        bad = t[t['diff'].abs() > 0.01]
        verdict = 'every op matches' if bad.empty else f'{len(bad)} ops differ: ' + ', '.join(
            f'{op} ({d:+.0f})' for op, d in bad['diff'].items())
        print(f"{c['case']}: real {c['n_kernels']:.0f} kernels from {t.real_ops.sum():.0f} ops, "
              f"{c['gpu_ms']:.2f} GPU ms | simulator {len(s)} entries, {s.ms.sum():.2f} "
              f"EnergAIzer ms | {verdict}   [{time.time() - t0:.0f} s]")
        pc.show(t)
    OPCHECK = pd.concat(OPCHECK, ignore_index=True) if OPCHECK else pd.DataFrame()
    KTOTALS = pd.DataFrame(KTOTALS).set_index('case') if KTOTALS else pd.DataFrame()
    pc.show(KTOTALS, digits=2)
    print(f'entries EnergAIzer could not price: {dict(unpriced) or "none"}')
    if SWAP is not None:
        src = (f'kernel times corrected from {args.kernel_time_factors}'
               if args.kernel_time_factors else
               'kernel times corrected from this run\'s profiler' if args.real_kernel_times
               else 'EnergAIzer\'s kernel times')
        esrc = (f'energies from the card model {ENERGY.source}' if ENERGY is not None
                else 'energies from EnergAIzer')
        pc.banner(f'DIAGNOSTIC RUN: {src}, {esrc}')
        if ENERGY is not None:
            print('Every simulated kernel\'s energy above idle = e0 + mj_per_gb x GB + mj_per_gflop x '
                  'GFLOP + mj_per_ms x roofline ms, per kernel class, fitted to microbenchmarks '
                  f'of an A100 like this one (hpc/energy_fit.py). Power while the GPU waits for '
                  f'the CPU: {HOST_WAIT_W:.2f} W above idle (was {settings["HOST_WAIT_W"]} W).')
            pc.show(ENERGY.table, digits=4)
        if SWAP.overhead_ms or SWAP.floor_ms:
            print(f'Every simulated kernel takes {1000 * SWAP.floor_ms:.2f} us + time_factor x '
                  f'max(EnergAIzer time - {1000 * SWAP.overhead_ms:.2f} us, 0) and keeps its '
                  'energy above idle (applied from the simulation below on; sections 5-6 are '
                  'unchanged).')
        elif args.real_kernel_times:
            print('time_factor = real GPU ms / EnergAIzer ms for that class of kernel in one '
                  'real pass. Every simulated kernel gets its time x factor and keeps its energy '
                  'above idle (applied from the simulation below on; sections 5-6 are unchanged).')
        if SWAP.gemm_mj_per_gb > 0 and ENERGY is None:
            print(f'Energy patch: a decode GEMM EnergAIzer prices below {SWAP.broken_w:.0f} W '
                  f'above idle gets {SWAP.gemm_mj_per_gb:.1f} mJ per GB of its weights.')
        if SWAP.rows:
            pc.show(SWAP.table, digits=3)

    # ---- section 6, CPU half: the simulator's energy for the same passes
    pc.banner('One pass at a time: measured energy vs the simulator')
    rows = []
    for p in m['pass_raw']:
        s = sim_ops(piece_of(p['kind'], p['tokens'], p['ctx']))
        measured = p['board_mj_per_pass'] - IDLE_W * p['ms_per_pass']
        waiting = HOST_WAIT_W * max(0.0, p['ms_per_pass'] - p['real_gpu_ms'])
        model_mj = ENERGY.frame_mj(s) if ENERGY is not None else np.nan
        rows.append(dict(case=p['case'], passes=p['passes'], ms_per_pass=p['ms_per_pass'],
                         real_gpu_ms=p['real_gpu_ms'], energaizer_ms=float(s.ms.sum()),
                         measured_mj=measured, waiting_mj=waiting, gpu_work_mj=measured - waiting,
                         sim_mj=float(s.dyn_mj.sum()), sim_model_mj=model_mj,
                         w_above_idle=measured / p['ms_per_pass'], sm_mhz=p['sm_mhz'],
                         temp_c=p.get('temp_c', np.nan)))
        card = (f" | card model {model_mj:9.1f} mJ ({100 * (model_mj / (measured - waiting) - 1):+.0f}%)"
                if ENERGY is not None else '')
        print(f"{p['case']:13s} {p['ms_per_pass']:8.2f} ms/pass ({p['real_gpu_ms']:7.2f} GPU ms) | "
              f"real GPU work {measured - waiting:9.1f} mJ | simulator {s.dyn_mj.sum():9.1f} mJ "
              f"({100 * (s.dyn_mj.sum() / (measured - waiting) - 1):+.0f}%){card} | "
              f"{p['sm_mhz']:.0f} MHz")
    PASSCHECK = pd.DataFrame(rows).set_index('case') if rows else pd.DataFrame()
    if len(PASSCHECK):
        PASSCHECK['err_pct'] = 100 * (PASSCHECK.sim_mj / PASSCHECK.gpu_work_mj - 1)
        PASSCHECK['err_model_pct'] = 100 * (PASSCHECK.sim_model_mj / PASSCHECK.gpu_work_mj - 1)
        PASSCHECK['time_ratio_real_over_energaizer'] = \
            PASSCHECK.real_gpu_ms / PASSCHECK.energaizer_ms
        pc.show(PASSCHECK, digits=2)

    # ---- sections 7-11
    make_traffic, sched_for = traffic_fns(settings, SHAPE, m['kv_blocks'])
    TRAFFIC = pd.DataFrame({name: traffic_summary(make_traffic(name)) for name in RUN})
    pc.show(TRAFFIC, 'traffic', digits=2)
    print(f"KV pool: {m['kv_blocks']:,} blocks of 16 ({m['mem_free_gb']:.1f} GB free of "
          f"{m['mem_total_gb']:.1f} GB after loading)")
    HOST, HOSTDATA = pc.fit_host(m['real_runs'], RUN, settings['HOST_TIME'], HOST_WAIT_W)
    FLOOR, FLOORS = pc.idle_floors(m['real_runs'], RUN, IDLE_W, m['have_energy'])
    if args.kernel_time_factors:
        suffix = '_factors_' + os.path.splitext(os.path.basename(args.kernel_time_factors))[0]
    else:
        suffix = '_real_kernel_times' if args.real_kernel_times else ''
    if ENERGY is not None:
        suffix += '_energy_' + os.path.splitext(os.path.basename(args.energy_model))[0]
    OUT = os.path.join(args.run_dir, 'compare_out' + suffix)
    os.makedirs(OUT, exist_ok=True)
    if SWAP is not None:
        SWAP.install()
    S = types.SimpleNamespace(
        RUN=RUN, REPEATS=settings['REPEATS'], CONDITIONS=settings['CONDITIONS'],
        PLOT_DT_S=settings['PLOT_DT_S'], REAL_RUNS=m['real_runs'], rw=rw, gee=gee, XS=XS,
        IDLE_W=IDLE_W, LUT_IDLE_W=LUT_IDLE_W, HOST=HOST, FLOOR=FLOOR,
        have_energy=m['have_energy'], sched_for=sched_for, make_traffic=make_traffic,
        engine_kwargs={'model': MC}, bucketing=bucketing, OUT=OUT, run_dir=args.run_dir,
        SIM_LABEL=('simulator, factors from file' if args.kernel_time_factors
                   else 'simulator, profiler kernel times' if args.real_kernel_times
                   else 'simulator, its own clock')
        + (', card energy model' if ENERGY is not None else ''))
    SUMMARY, SIM, REAL_TR, PRED_TR, STEPS = pc.compare(S)
    SERIES, CORR = pc.plot_all(S, SUMMARY, SIM, REAL_TR, PRED_TR, STEPS)

    clk = m['clock']
    tables = [('traffic.csv', TRAFFIC, True), ('opcheck.csv', OPCHECK, False),
              ('ktotals.csv', KTOTALS, True), ('measured_prices.csv', BENCH, False),
              ('pass_check.csv', PASSCHECK, True), ('idle_floors.csv', FLOORS, False),
              ('host_fit_steps.csv', HOSTDATA, False),
              ('clock_idle.csv', clk['idle_df'], False), ('clock_load.csv', clk['load_df'], False),
              ('clock_after_load.csv', clk['decay_df'], False),
              ('kernel_time_factors.csv', SWAP.table if SWAP is not None else None, False),
              ('energy_model.csv', ENERGY.table if ENERGY is not None else None, False)]
    settings_row = {
        'conditions': ','.join(RUN), 'repeats': settings['REPEATS'], 'bucket': settings['BUCKET'],
        'extras': XS.name if XS is not None else 'off',
        'measured_prices': ','.join(XS.priced) if XS is not None else '',
        'model': settings['MODEL_ID'], 'git_commit': m['env'].get('git_commit'),
        'target_mhz': settings['TARGET_MHZ'], 'gpu_freq': m.get('gpu_freq'), 'card': m['card'],
        'card_profile': m.get('card_profile') or 'a100',
        'gpu_uuid': m['uuid'], 'host': m['host'], 'measure_job': m['job_id'],
        'simulate_job': env['slurm_job_id'], 'torch': m['env'].get('torch'),
        'transformers': m['env'].get('transformers'), 'kv_blocks': m['kv_blocks'],
        'idle_w': IDLE_W, 'idle_mhz': clk.get('idle_mhz'),
        'idle_w_at_target_clock': clk['warm_idle_w'],
        'load_mhz': clk['load_mhz'], 'lut_idle_w': LUT_IDLE_W, 'plot_dt_s': settings['PLOT_DT_S'],
        'kernel_times': (f'factors from {args.kernel_time_factors}' if args.kernel_time_factors
                         else 'profiler, per class (diagnostic)' if args.real_kernel_times
                         else 'EnergAIzer'),
        'energies': (f'card model from {args.energy_model}' if ENERGY is not None
                     else 'EnergAIzer with the GEMM patch'
                     if SWAP is not None and SWAP.gemm_mj_per_gb > 0 else 'EnergAIzer'),
        'host_wait_w': HOST_WAIT_W,
        'idle_w_after': (m.get('idle_after') or {}).get('idle_w', np.nan),
        'idle_temp_c': clk.get('idle_temp_c', np.nan)}
    pc.export(S, SIM, REAL_TR, PRED_TR, SUMMARY, STEPS, SERIES, tables, settings_row,
              f'{SHAPE.name}_sim_vs_real{suffix}.zip')
    pc.headline(SUMMARY, CORR)


if __name__ == '__main__':
    a = pc.parse_args(__doc__)
    t_start = time.time()
    (measure if a.stage == 'measure' else simulate)(a)
    print(f'\n{a.stage} finished in {(time.time() - t_start) / 60:.1f} min')
