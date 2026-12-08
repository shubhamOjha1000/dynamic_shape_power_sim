"""
Held-out checks of a kernel-time correction for EnergAIzer, from finished LLM runs (CPU only).

    python hpc/calibrate.py --out DIR [RUN_DIR ...]     # via: bash hpc/run.sh calibrate

Background. EnergAIzer's kernel times are too long on Torch's A100-SXM4-80GB. Its tables time
every kernel in a loop that syncs after each launch, on a PCIe card with less memory bandwidth.
REAL_KERNEL_TIMES=1 showed that the simulator matches the real runs in time and shape once each
kernel's time is corrected.

The first correction tried was one multiplier per pass kind and kernel class. It failed this
script's checks on 2026-12-08: fitted at 512 tokens, it made every model's 128-token prefill
31-41% too slow, because a multiplier cannot remove a fixed cost per kernel. The model is now

    new time = floor + scale(pass kind, kernel class) x max(EnergAIzer time - overhead, 0)

    overhead  the fixed cost EnergAIzer charges every kernel (its sync after each launch)
    floor     what the real card spends on a kernel that does almost nothing
    scale     the rest of the time, real over EnergAIzer, for prefill and decode x mm, bmm,
              softmax, elementwise

It is fitted by least squares to the kernel check's GPU time per op (prefill 512 tokens and
decode at 512 keys). Each op's error counts as a share of its pass's GPU time, every number is
>= 0, and each scale is pulled weakly towards 1, so a class whose kernels never exceed the
overhead keeps scale 1. The overhead is searched on a grid.

  check A   other pass sizes. Each model's own fit, applied to its four pass-check passes
            (prefill 128 and 1000, decode at 128 and 1000), against the real GPU time.
  check B   other models. Each model is predicted by one fit over the OTHER models' kernel
            checks, on all six of its passes.
  card      one fit over every model's kernel checks, on the held-out sizes.
  baseline  the multiplier, the previous correction, for comparison.
  energy    per pass, the real GPU-work energy against EnergAIzer's, and for decode the
            energy per GB of weights read.
  GEMMs     every distinct decode matrix multiply of each model: EnergAIzer's time, GB/s,
            power and energy per GB. This is for OLMo-2-7B: its decode GEMM energy per GB is
            ~40% below the other models' in EnergAIzer, while the real energy per GB is the
            same for all five. A GEMM faster than EnergAIzer's own card can stream is a time
            error in its tables; a normal speed at low power is a power error.

Run folders: those given, else the newest finished qwen3, qwen3-32b, olmo2-7b, olmo2-13b and
phi4 runs in --runs-dir. Writes into --out:
    fits.csv                    every fit: overhead, floor and the eight scales
    card_factors.csv            the fit over all models: the candidate correction for this card
    loo_factors_<model>.csv     the fit over the OTHER models, one file per model, for
                                KERNEL_TIME_FACTORS=<file> bash hpc/run.sh simulate <run_dir>
    multiplier_by_model.csv     the previous correction's factors, for comparison
    passes.csv                  every pass: real and EnergAIzer ms, every correction, errors
    energy.csv                  the energy table
    decode_gemms.csv, decode_mm_by_model.csv   the GEMM tables
"""

import argparse
import collections
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402
import qwen3_run as qr                                     # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

MODES = ('qwen3', 'qwen3-32b', 'olmo2-7b', 'olmo2-13b', 'phi4')
CLASSES = pc.KernelTimeSwap.CLASSES
KINDS = ('prefill', 'decode')
GROUPS = [(k, c) for k in KINDS for c in CLASSES]
SHORT = dict(mm='mm', bmm='bmm', softmax='softmax', elementwise='elem')
TOL_PCT = 10.0                                 # "holds" = every pass within this
OVERHEAD_GRID_MS = np.arange(0.0, 0.0605, 0.0005)   # 0 to 60 us in steps of 0.5 us
PULL = 0.01         # each scale's pull towards 1: a scale off by 1 costs as much as 1% of a pass
PCIE_GBPS = 1555.0  # memory bandwidth of the A100-PCIe-40GB that EnergAIzer's tables come from


def newest_runs(runs_dir):
    """The newest run folder with a measure.pkl for each LLM mode."""
    out = []
    for mode in MODES:
        found = sorted(d for d in glob.glob(os.path.join(runs_dir, f'{mode}_*_*'))
                       if os.path.isfile(os.path.join(d, pc.MEASURE_FILE)))
        if found:
            out.append(found[-1])
        else:
            print(f'  no finished {mode} run in {runs_dir}')
    return out


def weights_gb(shape):
    """GB of weights one forward pass reads: everything but the embedding table, which is
    only gathered (with tied embeddings the LM head reads it, so it counts)."""
    params = shape.parameters()
    if not shape.tied_embeddings:
        params -= shape.vocab * shape.hidden
    return 2.0 * params / 1e9                    # bf16


def canon(label):
    """One name for the profiler's and the simulator's label of the same op: torch 2.15 on
    Torch labels some batched GEMMs `_native::bmm_triton_0`, and the embedding aten::gather."""
    name = str(label).split('::')[-1]
    if 'bmm' in name:
        return 'aten::bmm'
    if name in ('gather', 'index_select'):
        return 'aten::index_select'
    return str(label)


# ============================================================================ the measured passes

def decode_gemms(shape, rw, xs, gee, lut_idle_w, ctx):
    """Every distinct matrix multiply of one decode pass (one token), priced once."""
    from dynshape import Piece
    from dynshape.mixed import build_iteration_kernels_tagged
    piece = Piece(kind='decode', request_id=0, tokens=1, context=ctx)
    count, first = collections.Counter(), {}
    for (q, op), _tag in build_iteration_kernels_tagged(rw, [piece], fuse_linear=False,
                                                        extras=xs):
        if pc._entry_class(q, op) != 'mm':
            continue
        key = (int(q['dimM']), int(q['dimN']), int(q['dimK']))
        count[key] += 1
        first.setdefault(key, (q, op))
    rows = []
    for (m_, n_, k_), (q, op) in first.items():
        try:
            t_ms, _p, e_j = gee.predict(q, op)
        except Exception as exc:
            print(f'  could not price GEMM {m_}x{n_}x{k_}: {type(exc).__name__}')
            continue
        dyn_mj = 1000.0 * e_j - lut_idle_w * t_ms
        gb = 2.0 * n_ * k_ / 1e9                  # the N x K weight matrix, bf16
        rows.append(dict(model=shape.name, M=m_, N=n_, K=k_, per_pass=count[(m_, n_, k_)],
                         weights_mb=1000.0 * gb, energaizer_us=1000.0 * t_ms,
                         energaizer_gb_per_s=gb / (t_ms / 1000.0),
                         power_w=1000.0 * e_j / t_ms, w_above_idle=dyn_mj / t_ms,
                         dyn_mj=dyn_mj, mj_per_gb=dyn_mj / gb))
    return rows


def per_run(run_dir, gee, lut_idle_w):
    """(shape, passes, decode GEMM rows) for one run folder. A pass is a dict with the
    simulator's kernels for it (entries: op, cls, ms, dyn_mj) and, for the kernel check,
    the profiler's GPU ms per op (real_ops, by canon label)."""
    from dynshape import Piece
    m = pc.load_measurements(run_dir)
    st, shape = m['settings'], m['shape']
    rw, xs, labels = qr.llm_templates(shape, st['EXTRAS'])
    unpriced = collections.Counter()

    def sim(kind, tokens, ctx):
        s = qr.sim_pass_ops(rw, xs, gee, lut_idle_w, labels,
                            Piece(kind=kind, request_id=0, tokens=tokens, context=ctx), unpriced)
        return s.assign(cls=s.op.astype(str).map(pc._label_class), ms=s.ms.fillna(0.0),
                        dyn_mj=s.dyn_mj.fillna(0.0))

    base = dict(model=shape.name, weights_gb=weights_gb(shape))
    passes = []
    for c in m['opcheck_raw']:                     # fit: the kernel check, per op
        real = c['ops'].groupby(canon)['real_gpu_ms'].sum()
        passes.append(dict(base, case=c['case'], kind=c['kind'], role='fit',
                           real_gpu_ms=c['gpu_ms'], real_gpu_work_mj=np.nan,
                           entries=sim(c['kind'], c['tokens'], c['ctx']), real_ops=real))
    idle_w = m['clock']['idle_w']
    for p in m['pass_raw']:                        # held out: other sizes, with energy
        measured = p['board_mj_per_pass'] - idle_w * p['ms_per_pass']
        waiting = st['HOST_WAIT_W'] * max(0.0, p['ms_per_pass'] - p['real_gpu_ms'])
        passes.append(dict(base, case=p['case'], kind=p['kind'], role='held out',
                           real_gpu_ms=p['real_gpu_ms'], real_gpu_work_mj=measured - waiting,
                           entries=sim(p['kind'], p['tokens'], p['ctx']), real_ops=None))
    if unpriced:
        print(f'  entries EnergAIzer could not price: {dict(unpriced)}')
    ctx = next((c['ctx'] for c in m['opcheck_raw'] if c['kind'] == 'decode'), 512)
    return shape, passes, decode_gemms(shape, rw, xs, gee, lut_idle_w, ctx)


# ============================================================================ the fits

def op_rows(passes):
    """The fit's data: one row per (kernel-check pass, op), the real GPU ms of that op against
    EnergAIzer's ms of each simulator kernel standing for it."""
    rows, skipped = [], []
    for p in passes:
        if p['role'] != 'fit':
            continue
        e = p['entries'].assign(key=p['entries'].op.map(canon))
        real, sim_keys = p['real_ops'], set(e.key)
        for key, g in e.groupby('key'):
            if real.get(key, 0.0) <= 0:
                skipped.append(f"{p['model']}, {p['case']}: {key} (simulator only)")
                continue
            rows.append(dict(model=p['model'], kind=p['kind'], cls=pc._label_class(key),
                             real_ms=float(real[key]), ms=g.ms.to_numpy(float),
                             pass_ms=float(p['real_gpu_ms'])))
        for key, v in real.items():
            if v > 0 and key not in sim_keys:
                skipped.append(f"{p['model']}, {p['case']}: {key} (profiler only, {v:.2f} ms)")
    return rows, skipped


def nnls(A, b):
    """Least squares with every coefficient >= 0."""
    try:
        from scipy.optimize import nnls as scipy_nnls
        return scipy_nnls(A, b)[0]
    except Exception:                              # no scipy, or it gave up: do it by hand
        pass
    free, x = np.ones(A.shape[1], bool), np.zeros(A.shape[1])
    while free.any():                              # drop the most negative, refit
        sol = np.linalg.lstsq(A[:, free], b, rcond=None)[0]
        if (sol >= 0).all():
            x[free] = sol
            break
        free[np.flatnonzero(free)[np.argmin(sol)]] = False
    return x


def fit_fixed_cost(rows, name):
    """KernelTimeSwap(overhead, floor) with a scale per (pass kind, kernel class), fitted to
    kernel-check rows (see the module docstring)."""
    if not rows:
        raise SystemExit(f'no kernel-check rows to fit ({name})')
    groups = sorted({(r['kind'], r['cls']) for r in rows})
    col = {g: j + 1 for j, g in enumerate(groups)}
    n_rows = len(rows)
    w = np.array([1.0 / r['pass_ms'] for r in rows])
    b = np.r_[np.array([r['real_ms'] for r in rows]) * w, np.full(len(groups), PULL)]
    A = np.zeros((n_rows + len(groups), len(groups) + 1))
    A[:n_rows, 0] = np.array([len(r['ms']) for r in rows]) * w            # floor, per kernel
    for j, g in enumerate(groups):
        A[n_rows + j, col[g]] = PULL                                      # scale -> 1
    gcol = np.array([col[(r['kind'], r['cls'])] for r in rows])
    best = None
    for o in OVERHEAD_GRID_MS:
        A[:n_rows, 1:] = 0.0
        A[np.arange(n_rows), gcol] = np.array(
            [np.maximum(r['ms'] - o, 0.0).sum() for r in rows]) * w
        x = nnls(A, b)
        sse = float(((A @ x - b) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, float(o), x.copy())
    _sse, o, x = best
    swap = pc.KernelTimeSwap(overhead_ms=o, floor_ms=float(x[0]))
    for g in groups:
        swap.factor[g] = float(x[col[g]])
    for k, c in GROUPS:
        swap.rows.append(dict(kind=k, kernel_class=c, time_factor=swap.factor.get((k, c), 1.0),
                              overhead_ms=o, floor_ms=float(x[0]), fitted=(k, c) in col,
                              fit=name, models=len({r['model'] for r in rows})))
    if o in (OVERHEAD_GRID_MS[0], OVERHEAD_GRID_MS[-1]):
        print(f'  NOTE: {name}: the overhead {1000 * o:.1f} us is at the edge of the search grid')
    return swap


def fit_row(name, swap):
    d = dict(fit=name, overhead_us=1000.0 * swap.overhead_ms, floor_us=1000.0 * swap.floor_ms)
    for k, c in GROUPS:
        d[f'{k} {SHORT[c]}'] = swap.factor.get((k, c), np.nan)
    return d


def class_table(p):
    """A kernel-check pass as KernelTimeSwap.add takes it: real and EnergAIzer ms per op."""
    e = p['entries']
    return pd.DataFrame({'real_gpu_ms': p['real_ops'],
                         'energaizer_ms': e.groupby(e.op.map(canon)).ms.sum()}).fillna(0.0)


def median_swap(swaps):
    """One multiplier KernelTimeSwap with, per key, the median factor of the given ones."""
    keys = sorted({k for s in swaps for k in s.factor})
    out = pc.KernelTimeSwap()
    for kind, c in keys:
        vals = [s.factor[(kind, c)] for s in swaps if (kind, c) in s.factor]
        out.factor[(kind, c)] = float(np.median(vals))
    return out


def predict_ms(swap, p):
    """A pass's GPU time with this correction: the sum over the simulator's kernels."""
    e = p['entries']
    return float(sum(swap.kernel_ms(p['kind'], c, g.ms.to_numpy(float)).sum()
                     for c, g in e.groupby('cls')))


# ============================================================================ main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dirs', nargs='*', help='LLM run folders (default: newest of each)')
    p.add_argument('--runs-dir', default=os.environ.get('RUNS_DIR', ''))
    p.add_argument('--out', required=True)
    p.add_argument('--art-dir', default=os.environ.get('ART_DIR', ''))
    a = p.parse_args()
    pc.enter_repo()
    t_start = time.time()

    pc.banner('Run folders')
    runs = [os.path.abspath(d) for d in a.run_dirs] or newest_runs(a.runs_dir)
    for d in runs:
        print(' ', d)
    if len(runs) < 2:
        raise SystemExit('need at least two finished LLM runs for the leave-one-out check')
    os.makedirs(a.out, exist_ok=True)
    gee, lut_idle_w, _root = pc.build_energaizer(a.art_dir)

    passes, gemm_rows, run_of, models = [], [], {}, []
    for d in runs:
        pc.banner(f'Pricing the profiled passes of {os.path.basename(d)}')
        shape, ps, gm = per_run(d, gee, lut_idle_w)
        if shape.name in run_of:
            raise SystemExit(f'two runs of {shape.name}: give one folder per model')
        run_of[shape.name] = d
        models.append(shape.name)
        passes += ps
        gemm_rows += gm
        print(f'  {shape.name}: {len(ps)} passes')

    # ---- the fits
    pc.banner('Fixed-cost model: new time = floor + scale x max(EnergAIzer time - overhead, 0)')
    print('overhead: the fixed cost EnergAIzer charges every kernel. floor: the real card\'s time '
          'for a kernel that does almost nothing.\nscale: real over EnergAIzer for the rest of '
          'the time, per pass kind and kernel class (1 = unchanged).\nFitted on the kernel '
          'checks (prefill 512, decode @512): own = one model, all but X = check B, all models '
          '= the card.')
    rows, skipped = op_rows(passes)
    if skipped:
        print(f'ops left out of the fit, no counterpart on the other side ({len(skipped)}):')
        for s in skipped[:20]:
            print('   ', s)
    by_model = collections.defaultdict(list)
    for r in rows:
        by_model[r['model']].append(r)
    own = {mdl: fit_fixed_cost(by_model[mdl], f'own: {mdl}') for mdl in models}
    loo = {mdl: fit_fixed_cost([r for r in rows if r['model'] != mdl], f'all but {mdl}')
           for mdl in models}
    card = fit_fixed_cost(rows, 'all models')
    FT = pd.DataFrame([fit_row(f'own: {mdl}', own[mdl]) for mdl in models]
                      + [fit_row(f'all but {mdl}', loo[mdl]) for mdl in models]
                      + [fit_row('all models', card)])
    FT.to_csv(os.path.join(a.out, 'fits.csv'), index=False)
    pc.show(FT, digits=3)
    card.table.to_csv(os.path.join(a.out, 'card_factors.csv'), index=False)
    for mdl in models:
        loo[mdl].table.to_csv(os.path.join(a.out, f'loo_factors_{mdl}.csv'), index=False)

    # the previous correction, one multiplier per class, for comparison
    mult_own = {}
    for mdl in models:
        s = pc.KernelTimeSwap()
        for q in passes:
            if q['model'] == mdl and q['role'] == 'fit':
                s.add(q['kind'], q['case'], class_table(q))
        mult_own[mdl] = s
    mult_loo = {mdl: median_swap([mult_own[o] for o in models if o != mdl]) for mdl in models}
    pd.concat([mult_own[mdl].table.assign(model=mdl) for mdl in models], ignore_index=True) \
        .to_csv(os.path.join(a.out, 'multiplier_by_model.csv'), index=False)

    # ---- checks A and B
    P = pd.DataFrame([{k: v for k, v in q.items() if k not in ('entries', 'real_ops')}
                      for q in passes])
    P['energaizer_ms'] = [float(q['entries'].ms.sum()) for q in passes]
    P['energaizer_mj'] = [float(q['entries'].dyn_mj.sum()) for q in passes]
    for c in CLASSES:
        P[f'mj_{c}'] = [float(q['entries'].dyn_mj[q['entries'].cls == c].sum()) for q in passes]
    for col, pick in (('own_ms', own), ('loo_ms', loo), ('mult_own_ms', mult_own),
                      ('mult_loo_ms', mult_loo)):
        P[col] = [predict_ms(pick[q['model']], q) for q in passes]
    P['card_ms'] = [predict_ms(card, q) for q in passes]
    for col, name in (('energaizer_ms', 'uncorrected'), ('mult_own_ms', 'mult_own'),
                      ('mult_loo_ms', 'mult_loo'), ('own_ms', 'own'), ('loo_ms', 'loo'),
                      ('card_ms', 'card')):
        P[f'err_{name}_pct'] = 100 * (P[col] / P.real_gpu_ms - 1)
    P.to_csv(os.path.join(a.out, 'passes.csv'), index=False)
    pc.banner('GPU time per pass: real vs EnergAIzer, the multiplier and the fixed-cost model')
    print('err_mult_*: the previous correction. err_own / err_loo / err_card: the fixed-cost '
          'model fitted on this model / the other models / all models.')
    pc.show(P[['model', 'case', 'role', 'real_gpu_ms', 'energaizer_ms', 'own_ms', 'loo_ms',
               'err_uncorrected_pct', 'err_mult_own_pct', 'err_mult_loo_pct', 'err_own_pct',
               'err_loo_pct', 'err_card_pct']], digits=2)

    held = P.role == 'held out'
    worst = {k: float(P.loc[held if k in ('own', 'mult_own', 'card') else slice(None),
                            f'err_{k}_pct'].abs().max())
             for k in ('uncorrected', 'mult_own', 'mult_loo', 'own', 'loo', 'card')}

    # ---- energy
    E = P[held].copy()
    E['err_energy_pct'] = 100 * (E.energaizer_mj / E.real_gpu_work_mj - 1)
    E['real_mj_per_gb'] = E.real_gpu_work_mj / E.weights_gb
    E['energaizer_mj_per_gb'] = E.energaizer_mj / E.weights_gb
    E['energaizer_mm_mj_per_gb'] = E.mj_mm / E.weights_gb
    E['mm_share_of_energaizer_mj'] = E.mj_mm / E.energaizer_mj
    ecols = ['model', 'case', 'real_gpu_work_mj', 'energaizer_mj', 'err_energy_pct', 'weights_gb',
             'real_mj_per_gb', 'energaizer_mj_per_gb', 'energaizer_mm_mj_per_gb',
             'mm_share_of_energaizer_mj']
    E[ecols + [f'mj_{c}' for c in CLASSES]].to_csv(os.path.join(a.out, 'energy.csv'), index=False)
    pc.banner('Energy per pass above idle: real GPU work vs EnergAIzer (held-out passes)')
    pc.show(E[ecols], digits=2)
    dec = E[E.kind == 'decode']
    if len(dec):
        pc.show(dec.groupby('model')[['real_mj_per_gb', 'energaizer_mj_per_gb',
                                      'energaizer_mm_mj_per_gb', 'err_energy_pct']].mean(),
                'decode, mean of the held-out decode passes: mJ per GB of weights', digits=2)

    # ---- the decode GEMMs, shape by shape
    G = pd.DataFrame(gemm_rows)
    if len(G):
        G = G.sort_values(['model', 'weights_mb']).reset_index(drop=True)
        G.to_csv(os.path.join(a.out, 'decode_gemms.csv'), index=False)
        pc.banner('Decode matrix multiplies (one token), as EnergAIzer prices them')
        print(f'EnergAIzer\'s card (A100-PCIe-40GB) streams at most {PCIE_GBPS:.0f} GB/s. A GEMM '
              'faster than that is too short in its tables (a time error); one at a normal '
              'speed\nwith low W above idle has too little power (a power error). N x K is the '
              'weight matrix.')
        pc.show(G[['model', 'N', 'K', 'per_pass', 'weights_mb', 'energaizer_us',
                   'energaizer_gb_per_s', 'power_w', 'w_above_idle', 'mj_per_gb']], digits=1)
        mm_rows = []
        for q in passes:
            if q['role'] != 'fit' or q['kind'] != 'decode':
                continue
            g = G[G.model == q['model']]
            gb = float((g.per_pass * g.weights_mb).sum()) / 1000.0
            mm = q['entries'][q['entries'].cls == 'mm']
            real_ms = float(sum(v for k, v in q['real_ops'].items()
                                if pc._label_class(k) == 'mm'))
            e_ms = float(mm.ms.sum())
            mm_rows.append(dict(model=q['model'], case=q['case'], weights_gb=gb,
                                real_mm_ms=real_ms, energaizer_mm_ms=e_ms,
                                real_gb_per_s=gb / (real_ms / 1000.0) if real_ms > 0 else np.nan,
                                energaizer_gb_per_s=gb / (e_ms / 1000.0) if e_ms > 0 else np.nan,
                                energaizer_mj_per_gb=float(mm.dyn_mj.sum()) / gb if gb else np.nan))
        MM = pd.DataFrame(mm_rows)
        MM.to_csv(os.path.join(a.out, 'decode_mm_by_model.csv'), index=False)
        pc.show(MM, 'all decode matrix multiplies of the kernel check: real (profiler) vs '
                    'EnergAIzer', digits=1)

    # ---- verdict, and the next step
    pc.banner('RESULT')
    print(f"uncorrected EnergAIzer time: worst pass {worst['uncorrected']:.0f}% off")
    print(f"the multiplier (previous correction): check A worst {worst['mult_own']:.1f}%, "
          f"check B worst {worst['mult_loo']:.1f}%")
    print(f'fixed-cost model fitted on all models: overhead {1000 * card.overhead_ms:.1f} us, '
          f'floor {1000 * card.floor_ms:.1f} us per kernel')
    for label, key in (('check A, other pass sizes, own fit', 'own'),
                       ('check B, other models\' fit (leave one out)', 'loo')):
        verdict = 'HOLDS' if worst[key] <= TOL_PCT else 'DOES NOT HOLD'
        print(f'fixed-cost {label}: worst pass {worst[key]:.1f}% off -> {verdict} '
              f'(limit {TOL_PCT:.0f}%)')
    print(f"fixed-cost fit over all models, on the held-out sizes: worst pass "
          f"{worst['card']:.1f}% off (not a held-out-model test)")
    worst_rows = P.loc[P.err_loo_pct.abs().sort_values(ascending=False).index[:3],
                       ['model', 'case', 'err_mult_loo_pct', 'err_own_pct', 'err_loo_pct']]
    pc.show(worst_rows, 'the three worst passes for check B', digits=1)
    if worst['loo'] <= TOL_PCT:
        print('\nNext, the whole traces with the leave-one-out fits (CPU jobs, one per model):')
        for mdl in models:
            print(f'  KERNEL_TIME_FACTORS={os.path.join(a.out, f"loo_factors_{mdl}.csv")} '
                  f'bash hpc/run.sh simulate {run_of[mdl]}')
    else:
        print('\nCheck B does not hold, so no whole-trace runs yet: send this log back.')
    print(f'\ncalibrate finished in {(time.time() - t_start) / 60:.1f} min; outputs in {a.out}')


if __name__ == '__main__':
    main()
