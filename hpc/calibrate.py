"""
Held-out checks of the kernel-time correction, from finished LLM runs (CPU only).

    python hpc/calibrate.py --out DIR [RUN_DIR ...]     # via: bash hpc/run.sh calibrate

Background. EnergAIzer's kernel times are too long on Torch's A100-SXM4-80GB: its tables
time every kernel with a sync after each launch, on a PCIe card with less memory bandwidth.
REAL_KERNEL_TIMES=1 showed that the simulator matches the real runs in time and shape once
each kernel's time is corrected by
    factor(pass kind, kernel class) = real GPU ms / EnergAIzer ms
for the classes mm, bmm, softmax and elementwise. Those factors came from the same passes
they were judged on. This script asks whether they hold on data they were NOT fitted to:

  check A   other pass sizes. Each model's factors come from its kernel check (prefill
            512 tokens, decode at 512 keys). They are applied to its four pass-check passes
            (prefill 128 and 1000, decode at 128 and 1000) and compared with the real GPU time.
  check B   other models. Each model is predicted with the median factors of the other
            models, on all six of its passes.
  energy    per pass, the real GPU-work energy against EnergAIzer's, and for decode the energy
            per GB of weights read. This is for OLMo-2-7B, whose energy comes out ~27% low
            while OLMo-2-13B, with the same layout, is +9%.

Run folders: those given, else the newest finished qwen3, qwen3-32b, olmo2-7b, olmo2-13b
and phi4 runs in --runs-dir. Writes into --out:
    factors_by_model.csv    each model's factors, as REAL_KERNEL_TIMES fits them
    card_factors.csv        the median over all models: the candidate correction for this card
    loo_factors_<model>.csv the median over the OTHER models, one file per model, for
                            KERNEL_TIME_FACTORS=<file> bash hpc/run.sh simulate <run_dir>
    passes.csv              every pass: real and EnergAIzer ms, both corrections, errors
    energy.csv              the energy table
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
TOL_PCT = 10.0                       # "holds" = every held-out pass within this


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


def per_run(run_dir, gee, lut_idle_w):
    """(shape, own factors, one row per pass) for one run folder."""
    from dynshape import Piece
    m = pc.load_measurements(run_dir)
    st, shape = m['settings'], m['shape']
    rw, xs, labels = qr.llm_templates(shape, st['EXTRAS'])
    unpriced = collections.Counter()

    def sim(kind, tokens, ctx):
        s = qr.sim_pass_ops(rw, xs, gee, lut_idle_w, labels,
                            Piece(kind=kind, request_id=0, tokens=tokens, context=ctx), unpriced)
        return s.assign(cls=s.op.astype(str).map(pc._label_class))

    def row(case, kind, role, real_ms, s, gpu_work_mj=np.nan):
        ms = s.groupby('cls').ms.sum()
        mj = s.groupby('cls').dyn_mj.sum()
        r = dict(model=shape.name, case=case, kind=kind, role=role, real_gpu_ms=real_ms,
                 energaizer_ms=float(s.ms.sum()), real_gpu_work_mj=gpu_work_mj,
                 energaizer_mj=float(s.dyn_mj.sum()), weights_gb=weights_gb(shape))
        for c in CLASSES:
            r[f'ms_{c}'] = float(ms.get(c, 0.0))
            r[f'mj_{c}'] = float(mj.get(c, 0.0))
        return r

    own = pc.KernelTimeSwap()
    rows = []
    for c in m['opcheck_raw']:                     # fit: the kernel check, per op
        s = sim(c['kind'], c['tokens'], c['ctx'])
        sg = s.groupby('op').agg(sim_entries=('ms', 'size'), energaizer_ms=('ms', 'sum'),
                                 sim_dyn_mj=('dyn_mj', 'sum'))
        own.add(c['kind'], c['case'], c['ops'].join(sg, how='outer').fillna(0.0))
        rows.append(row(c['case'], c['kind'], 'fit', c['gpu_ms'], s))
    idle_w = m['clock']['idle_w']
    for p in m['pass_raw']:                        # held out: other sizes, with energy
        s = sim(p['kind'], p['tokens'], p['ctx'])
        measured = p['board_mj_per_pass'] - idle_w * p['ms_per_pass']
        waiting = st['HOST_WAIT_W'] * max(0.0, p['ms_per_pass'] - p['real_gpu_ms'])
        rows.append(row(p['case'], p['kind'], 'held out', p['real_gpu_ms'], s,
                        measured - waiting))
    if unpriced:
        print(f'  entries EnergAIzer could not price: {dict(unpriced)}')
    return shape, own, rows


def median_swap(swaps):
    """One KernelTimeSwap with, per key, the median factor of the given ones."""
    keys = sorted({k for s in swaps for k in s.factor})
    out = pc.KernelTimeSwap()
    for kind, c in keys:
        vals = [s.factor[(kind, c)] for s in swaps if (kind, c) in s.factor]
        f = float(np.median(vals))
        out.factor[(kind, c)] = f
        out.rows.append(dict(kind=kind, kernel_class=c, time_factor=f, min=min(vals),
                             max=max(vals), models=len(vals)))
    return out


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

    own, rows, run_of = {}, [], {}
    for d in runs:
        pc.banner(f'Pricing the profiled passes of {os.path.basename(d)}')
        shape, swap, r = per_run(d, gee, lut_idle_w)
        if shape.name in own:
            raise SystemExit(f'two runs of {shape.name}: give one folder per model')
        own[shape.name], run_of[shape.name] = swap, d
        rows += r
        print(f'  {shape.name}: {len(r)} passes')
    P = pd.DataFrame(rows)
    models = list(own)

    # ---- the factors
    F = pd.concat([own[mdl].table.assign(model=mdl) for mdl in models], ignore_index=True)
    card = median_swap([own[mdl] for mdl in models])
    loo = {mdl: median_swap([own[o] for o in models if o != mdl]) for mdl in models}
    F.to_csv(os.path.join(a.out, 'factors_by_model.csv'), index=False)
    card.table.to_csv(os.path.join(a.out, 'card_factors.csv'), index=False)
    for mdl in models:
        loo[mdl].table.to_csv(os.path.join(a.out, f'loo_factors_{mdl}.csv'), index=False)
    pc.banner('Time factors (real GPU ms / EnergAIzer ms), per model')
    pc.show(F.pivot_table(index=['kind', 'kernel_class'], columns='model', values='time_factor'))
    pc.show(card.table, 'median over all models: card_factors.csv')

    # ---- checks A and B
    def corrected(row, swap):
        return swap.corrected_ms(row.kind, {c: getattr(row, f'ms_{c}') for c in CLASSES})

    P['own_ms'] = [corrected(r, own[r.model]) for r in P.itertuples()]
    P['loo_ms'] = [corrected(r, loo[r.model]) for r in P.itertuples()]
    for col, name in (('energaizer_ms', 'uncorrected'), ('own_ms', 'own'), ('loo_ms', 'loo')):
        P[f'err_{name}_pct'] = 100 * (P[col] / P.real_gpu_ms - 1)
    P.to_csv(os.path.join(a.out, 'passes.csv'), index=False)
    show_cols = ['model', 'case', 'role', 'real_gpu_ms', 'energaizer_ms', 'own_ms', 'loo_ms',
                 'err_uncorrected_pct', 'err_own_pct', 'err_loo_pct']
    pc.banner('GPU time per pass: real vs EnergAIzer, corrected with own and with others\' factors')
    pc.show(P[show_cols], digits=2)

    held = P[P.role == 'held out']
    a_max = float(held.err_own_pct.abs().max())
    b_max = float(P.err_loo_pct.abs().max())
    raw_max = float(P.err_uncorrected_pct.abs().max())

    # ---- energy
    E = P[P.role == 'held out'].copy()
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

    # ---- verdict, and the next step
    pc.banner('RESULT')
    print(f'uncorrected EnergAIzer time: worst pass {raw_max:.0f}% off')
    for label, worst in (('check A, other pass sizes, own factors', a_max),
                         ('check B, other models\' factors (leave one out)', b_max)):
        verdict = 'HOLDS' if worst <= TOL_PCT else 'DOES NOT HOLD'
        print(f'{label}: worst pass {worst:.1f}% off -> {verdict} (limit {TOL_PCT:.0f}%)')
    worst_rows = P.loc[P.err_loo_pct.abs().sort_values(ascending=False).index[:3],
                       ['model', 'case', 'err_own_pct', 'err_loo_pct']]
    pc.show(worst_rows, 'the three worst passes for check B', digits=1)
    print('\nNext, the whole traces with the leave-one-out factors (CPU jobs, one per model):')
    for mdl in models:
        print(f'  KERNEL_TIME_FACTORS={os.path.join(a.out, f"loo_factors_{mdl}.csv")} '
              f'bash hpc/run.sh simulate {run_of[mdl]}')
    print(f'\ncalibrate finished in {(time.time() - t_start) / 60:.1f} min; outputs in {a.out}')


if __name__ == '__main__':
    main()
