"""
The clock sweep's report (CPU, run by bash hpc/run.sh freq): every model at every clock, simulated
three ways, against the real card.

    python hpc/freq_report.py --sweep-dir DIR

DIR/manifest.csv has one row per (clock, model, variant):
  frozen   the 900 MHz calibration as it is: time factors from the calibration folder and the
           energycurve card model (what the simulator would do without a sweep)
  recal    numbers fitted at that clock: calibrate.py over the sweep's runs at that clock (the
           model itself left out) and energy_fit.py on that clock's own bench
  rule     the same, predicted from the OTHER clocks only (hpc/freq_rule.py)
boost = no clock lock (the card's own clocks under its power cap), priced with the numbers of
the highest locked clock; its real clock comes from measure.pkl.

Tables, also as CSVs in DIR/report:
  freq_phases.csv   energy above idle per phase (steps with prefill / decode-only steps), summed
                    over the three conditions, the simulator on the real steps, every variant
  freq_traces.csv   whole traces per condition (error, wall ratio)
  freq_clocks.csv   per run: the clock it really ran at, idle power, card
  freq_bench.csv    per clock: the bench (decode GEMM mJ/GB, prefill GEMM mJ/GFLOP, small kernels
                    mJ/GB, idle) and the time correction (floor, scales)
Figures: freq_errors.png (error against the clock), freq_energy.png (real energy against the
clock, relative to 900 MHz), freq_bench.png (the bench and the time correction against the clock).
VERDICT per variant: how many (clock, model, phase) checks are within +-5%.
The log ends with FREQ REPORT DONE.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402
import energy_report as er                                 # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

TOL_PCT = 5.0
VARIANTS = ('frozen', 'recal', 'rule')
COLORS = {'frozen': '#d62728', 'recal': '#1f77b4', 'rule': '#2ca02c'}
MARKERS = ('o', 's', '^', 'D', 'v', 'P')


def stem(path):
    return os.path.splitext(os.path.basename(str(path)))[0]


def compare_dir(row):
    """The simulate job's results folder for this manifest row (qwen3_run.simulate names it)."""
    return os.path.join(str(row.run_dir),
                        f'compare_out_factors_{stem(row.factors)}_energy_{stem(row.energy)}')


def run_clock(run_dir):
    """{condition: (median, 10th percentile) SM MHz while it ran}, from measure.pkl."""
    out = {}
    try:
        m = pc.load_measurements(run_dir)
    except (SystemExit, Exception) as exc:
        print(f'  {run_dir}: no clock ({type(exc).__name__})')
        return out
    for name, runs in (m.get('real_runs') or {}).items():
        if not runs:
            continue
        nv, wall = runs[0]['nvml'], runs[0]['work_end_s']
        d = nv[(nv.t_work_s >= 0) & (nv.t_work_s <= wall)]
        if len(d):
            out[name] = (float(d.sm_mhz.median()), float(d.sm_mhz.quantile(0.1)))
    return out


def bench_summary(bdir):
    P = er.read_csv(os.path.join(bdir, 'points.csv'))
    if P is None or 'dyn_mj' not in P.columns:
        return {}
    if 'error' in P.columns:
        P = P[P.error.isna()]
    P = P[P.dyn_mj.notna()]
    cols = {c: (c, 'first') for c in ('cls', 'gb', 'gflop', 'N', 'K', 'tokens') if c in P.columns}
    M = P.groupby('key').agg(dyn_mj=('dyn_mj', 'median'), **cols)
    out = dict(bench_idle_w=float(P.idle_w.median()) if 'idle_w' in P else np.nan,
               bench_sm_mhz=float(P.sm_mhz.median()) if 'sm_mhz' in P else np.nan)
    mm = M[M.cls == 'mm'] if 'cls' in M else M.iloc[:0]
    if len(mm) and {'N', 'K', 'tokens'} <= set(mm.columns):
        one = mm[mm.tokens == 1]
        out['decode_gemm_mj_per_gb'] = float((one.dyn_mj / (2e-9 * one.N * one.K)).median())
        big = mm[mm.tokens == mm.tokens.max()]
        out['prefill_gemm_mj_per_gflop'] = float((big.dyn_mj / big.gflop).median())
    sm = M[M.cls.isin(['softmax', 'elementwise']) & (M.gb >= 0.05)] if 'cls' in M else M.iloc[:0]
    if len(sm):
        out['large_small_kernels_mj_per_gb'] = float((sm.dyn_mj / sm.gb).median())
    return out


def cal_summary(cdir):
    F = er.read_csv(os.path.join(cdir, 'card_factors.csv'))
    if F is None or F.empty:
        return {}
    out = dict(floor_us=1000.0 * float(F.floor_ms.iloc[0]) if 'floor_ms' in F else np.nan)
    for kind in ('prefill', 'decode'):
        for cls in ('mm', 'elementwise'):
            s = F[(F.kind == kind) & (F.kernel_class == cls)]
            out[f'scale_{kind}_{cls}'] = float(s.time_factor.iloc[0]) if len(s) else np.nan
    return out


def fit_summary(fdir):
    E = er.read_csv(os.path.join(fdir, 'freq_card.csv'))
    if E is None or E.empty:
        return {}
    mm = E[E.kernel_class == 'mm']
    out = dict(host_wait_w=float(E.host_wait_w.iloc[0]) if 'host_wait_w' in E else np.nan)
    if len(mm):
        for c in ('mj_per_gb', 'mj_per_gflop', 'mj_per_ms'):
            if c in mm:
                out[f'fit_mm_{c}'] = float(mm[c].iloc[0])
    return out


def plots(PH, CL, BN, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = sorted(PH.model.unique())
    mk = {m: MARKERS[i % len(MARKERS)] for i, m in enumerate(models)}
    clk = CL.assign(run_mhz=CL.filter(like='run_mhz_').drop(
        columns=[c for c in CL.columns if 'p10' in c], errors='ignore').mean(axis=1))
    xb = clk.set_index(['tag', 'model']).run_mhz.to_dict()

    def x_of(r):
        if r.tag == 'boost':
            v = xb.get((r.tag, r.model), np.nan)
            return v if np.isfinite(v) else r.mhz
        return r.mhz

    PH = PH.assign(x=[x_of(r) for r in PH.itertuples()])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, phase in zip(axes, er.PHASES):
        ax.axhspan(-TOL_PCT, TOL_PCT, color='0.92')
        for v in VARIANTS:
            for m in models:
                g = PH[(PH.variant == v) & (PH.model == m) & (PH.phase == phase)]
                lk = g[g.tag != 'boost'].sort_values('x')
                ax.plot(lk.x, lk.err_pct, color=COLORS[v], marker=mk[m], lw=1, ms=5,
                        label=f'{v}, {m}' if phase == er.PHASES[0] else None)
                bo = g[g.tag == 'boost']
                ax.scatter(bo.x, bo.err_pct, facecolors='none', edgecolors=COLORS[v],
                           marker=mk[m], s=60)
        ax.axhline(0, color='k', lw=.6)
        ax.set_title(f'{phase}: simulator vs real (hollow = no clock lock)')
        ax.set_xlabel('SM clock (MHz)')
        ax.grid(alpha=.25)
    axes[0].set_ylabel('energy above idle, error %')
    fig.legend(loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(os.path.join(out, 'freq_errors.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    R = PH.drop_duplicates(['tag', 'model', 'phase'])
    base = R[R.tag == 'f900'].set_index(['model', 'phase']).real_j
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, phase in zip(axes, er.PHASES):
        for m in models:
            g = R[(R.model == m) & (R.phase == phase)]
            b = base.get((m, phase), np.nan)
            if not np.isfinite(b):
                continue
            lk = g[g.tag != 'boost'].sort_values('x')
            ax.plot(lk.x, lk.real_j / b, marker=mk[m], label=m)
            bo = g[g.tag == 'boost']
            ax.scatter(bo.x, bo.real_j / b, facecolors='none', edgecolors='k', marker=mk[m], s=60)
        ax.axhline(1, color='k', lw=.6)
        ax.set_title(f'{phase}: real energy above idle, relative to 900 MHz')
        ax.set_xlabel('SM clock (MHz)')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(os.path.join(out, 'freq_energy.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    if len(BN):
        B = BN.sort_values('mhz')
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
        ref = B[B.mhz == 900]
        for col in ('decode_gemm_mj_per_gb', 'prefill_gemm_mj_per_gflop',
                    'large_small_kernels_mj_per_gb'):
            if col in B and len(ref) and np.isfinite(ref[col].iloc[0]):
                axes[0].plot(B.mhz, B[col] / ref[col].iloc[0], marker='o', label=col)
        axes[0].set_title('bench energy per unit, relative to 900 MHz')
        for col in ('scale_prefill_mm', 'scale_decode_mm', 'scale_prefill_elementwise',
                    'scale_decode_elementwise'):
            if col in B:
                axes[1].plot(B.mhz, B[col], marker='o', label=col)
        axes[1].set_title('time correction: scale (real / EnergAIzer at 900)')
        for col in ('bench_idle_w', 'floor_us'):
            if col in B:
                axes[2].plot(B.mhz, B[col], marker='o', label=col)
        axes[2].set_title('idle W during the bench; time floor (us per kernel)')
        for ax in axes:
            ax.set_xlabel('SM clock (MHz)')
            ax.grid(alpha=.25)
            ax.legend(fontsize=7)
        fig.savefig(os.path.join(out, 'freq_bench.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sweep-dir', required=True)
    p.add_argument('--out', default='')
    a = p.parse_args()
    sw = os.path.abspath(a.sweep_dir)
    out = a.out or os.path.join(sw, 'report')
    os.makedirs(out, exist_ok=True)
    pc.enter_repo()
    man = pd.read_csv(os.path.join(sw, 'manifest.csv'))
    problems = []

    # ---- every (clock, model, variant)
    pc.banner('Every clock, model and variant: energy above idle, simulator on the real steps')
    ph_rows, tr_rows = [], []
    for r in man.itertuples():
        cdir = compare_dir(r)
        T = er.phase_table(cdir)
        if T.empty:
            problems.append(f'{r.model} at {r.tag}, {r.variant}: no results in {cdir}')
            continue
        for t in er.totals(T).itertuples():
            ph_rows.append(dict(tag=r.tag, mhz=int(r.mhz), model=r.model, variant=r.variant,
                                phase=t.phase, real_j=getattr(t, 'real', np.nan),
                                sim_j=getattr(t, 'same_steps', np.nan),
                                err_pct=getattr(t, 'err_same_steps_pct', np.nan),
                                err_own_clock_pct=getattr(t, 'err_own_clock_pct', np.nan)))
        S = er.read_csv(os.path.join(cdir, 'summary.csv'))
        for s in S[S.run == 1].itertuples():
            tr_rows.append(dict(tag=r.tag, mhz=int(r.mhz), model=r.model, variant=r.variant,
                                condition=s.condition, dyn_j_real=s.dyn_j_real,
                                err_pct=s.dyn_err_same_steps_pct, err_own_clock_pct=s.dyn_err_sim_pct,
                                wall_ratio=s.wall_ratio_sim_over_real))
    PH, TR = pd.DataFrame(ph_rows), pd.DataFrame(tr_rows)
    if PH.empty:
        for msg in problems:
            print('PROBLEM:', msg)
        raise SystemExit('no results at all: read the measure and simulate logs')
    PH.to_csv(os.path.join(out, 'freq_phases.csv'), index=False)
    TR.to_csv(os.path.join(out, 'freq_traces.csv'), index=False)
    order = PH[['tag', 'mhz']].drop_duplicates().assign(
        k=lambda d: np.where(d.tag == 'boost', 99999, d.mhz)).sort_values('k').tag.tolist()
    W = PH.pivot_table(index=['model', 'tag'], columns=['variant', 'phase'], values='err_pct')
    W = W.reindex(sorted(W.index, key=lambda i: (i[0], order.index(i[1]))))
    pc.show(W, 'error % per clock, model, variant and phase', digits=1)
    if len(TR):
        pc.show(TR.pivot_table(index=['model', 'tag'], columns=['variant', 'condition'],
                               values='err_pct'), 'whole traces per condition: error %', digits=1)
        pc.show(TR.groupby(['tag', 'variant']).wall_ratio.agg(['min', 'max']),
                'simulated / real wall time', digits=3)

    # ---- the clocks the runs really ran at
    pc.banner('The clock each run really ran at (measure.pkl), and its idle floor')
    cl_rows = []
    for (tag, model, run_dir), g in man.groupby(['tag', 'model', 'run_dir']):
        st = None
        for rr in g.itertuples():
            st = er.read_csv(os.path.join(compare_dir(rr), 'settings.csv'))
            if st is not None:
                break
        s0 = st.iloc[0] if st is not None else pd.Series(dtype=object)
        row = dict(tag=tag, model=model, mhz=int(g.mhz.iloc[0]), host=s0.get('host'),
                   idle_w=s0.get('idle_w'), idle_mhz=s0.get('idle_mhz'), load_mhz=s0.get('load_mhz'))
        for cond, (med, p10) in run_clock(run_dir).items():
            row[f'run_mhz_{cond}'] = med
            row[f'run_mhz_p10_{cond}'] = p10
        cl_rows.append(row)
    CL = pd.DataFrame(cl_rows)
    CL.to_csv(os.path.join(out, 'freq_clocks.csv'), index=False)
    pc.show(CL, digits=1)

    # ---- the bench and the time correction against the clock
    pc.banner('Per clock: the bench, the energy fit and the time correction')
    bn_rows = []
    for tdir in sorted(glob.glob(os.path.join(sw, 'f*'))):
        tag = os.path.basename(tdir)
        if not tag[1:].isdigit():
            continue
        row = dict(tag=tag, mhz=int(tag[1:]))
        cj = os.path.join(tdir, 'bench', 'card.json')
        if os.path.isfile(cj):
            with open(cj) as f:
                c = json.load(f)
            row.update(bench_host=c.get('host'), bench_load_mhz=c.get('load_mhz'))
        row.update(bench_summary(os.path.join(tdir, 'bench')))
        row.update(fit_summary(os.path.join(tdir, 'fit')))
        row.update(cal_summary(os.path.join(tdir, 'cal')))
        bn_rows.append(row)
    BN = pd.DataFrame(bn_rows)
    if len(BN):
        BN.to_csv(os.path.join(out, 'freq_bench.csv'), index=False)
        pc.show(BN.set_index('tag'), digits=3)

    # ---- real energy against the clock
    pc.banner('Real energy above idle against the clock, relative to 900 MHz')
    R = PH.drop_duplicates(['tag', 'model', 'phase'])
    base = R[R.tag == 'f900'].set_index(['model', 'phase']).real_j
    if len(base):
        R = R.assign(rel_900=[r.real_j / base.get((r.model, r.phase), np.nan)
                              for r in R.itertuples()])
        pc.show(R.pivot_table(index='tag', columns=['model', 'phase'], values='rel_900')
                .reindex([t for t in order if t in set(R.tag)]), digits=3)

    ck = er.read_csv(os.path.join(sw, 'rule', 'rule_points_check_summary.csv'))
    if ck is not None and len(ck):
        pc.banner('Rule, kernel by kernel: interpolated bench points vs each clock\'s own bench')
        pc.show(ck.pivot_table(index='tag', columns='cls', values='energy_weighted_err_pct'),
                'energy-weighted error %', digits=1)

    try:
        plots(PH, CL, BN, out)
        print(f'\nfigures: {out}/freq_errors.png, freq_energy.png, freq_bench.png')
    except Exception as exc:
        problems.append(f'figures failed: {type(exc).__name__}: {exc}')

    # ---- verdict
    pc.banner(f'VERDICT: (clock, model, phase) checks within +-{TOL_PCT:.0f}%, simulator on the real steps')
    V = []
    for v in VARIANTS:
        mine = PH[(PH.variant == v) & PH.err_pct.notna()]
        for part, sub in (('locked clocks', mine[mine.tag != 'boost']),
                          ('no lock (boost)', mine[mine.tag == 'boost'])):
            if not len(sub):
                continue
            ok = sub.err_pct.abs() <= TOL_PCT
            w = sub.loc[sub.err_pct.abs().idxmax()]
            V.append(dict(variant=v, clocks=part, checks=len(sub), within=int(ok.sum()),
                          mean_abs_err_pct=float(sub.err_pct.abs().mean()),
                          worst_pct=float(w.err_pct), worst_at=f'{w.model} {w.tag} {w.phase}'))
    V = pd.DataFrame(V)
    V.to_csv(os.path.join(out, 'freq_verdict.csv'), index=False)
    pc.show(V, digits=2)
    for r in (V.itertuples() if len(V) else []):
        print(f'{r.variant:7s} {r.clocks:16s}: {r.within} of {r.checks} within +-{TOL_PCT:.0f}% '
              f'(mean |error| {r.mean_abs_err_pct:.1f}%, worst {r.worst_pct:+.1f}% at {r.worst_at})')
    missing = man[['tag', 'model', 'variant']].merge(PH[['tag', 'model', 'variant']].drop_duplicates(),
                                                     how='left', indicator=True)
    missing = missing[missing._merge == 'left_only']
    if len(missing):
        problems.append(f'{len(missing)} (clock, model, variant) without results: '
                        + ', '.join(f'{r.model} {r.tag} {r.variant}' for r in missing.itertuples()))
    for msg in problems:
        print('PROBLEM:', msg)
    print(f'\nFREQ REPORT DONE; tables and figures in {out}')


if __name__ == '__main__':
    main()
