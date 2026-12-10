"""
The energy test's report (CPU only): everything `bash hpc/run.sh energy` produced, read back
from files, with one verdict at the end.

    python hpc/energy_report.py --bench-dir DIR --fit-dir DIR [--cards-dir DIR] \
        --pair OLD_DIR NEW_DIR LABEL [--pair ...] [--new-model LABEL[,LABEL...]] --out DIR
    python hpc/energy_report.py --models-only --pair ... --new-model LABEL,LABEL --out DIR

A pair is one model's whole-trace comparison before and after the card's energy model: two
compare_out* folders of the same run, the old one with EnergAIzer's energies (and the GEMM patch),
the new one with energy_loo_<model>.csv (the five LLMs: a fit without that model's weight shapes)
or energy_card.csv (an unseen model, --new-model). Both use the same kernel-time correction.

Sections: the bench's health; the idle floor's drift and heat; the gap test; the spread between
cards (the --quick benches on other A100s against the main one, and which cards the runs used);
the fit and its held-out checks; the split of the profiled passes; each model's kernel check and
pass check with the new energies; the traces old vs new, in total, by phase (steps with prefill /
decode-only steps; the simulator on the real steps and on its own clock) and per spiky burst.

VERDICT: the new model holds if, for every model, the energy above idle of both phases (summed
over the three conditions, the simulator on the real steps) is within +-5% of the real card.
The log ends with ENERGY REPORT DONE.
--prefix P reads the fit's P_card.csv and P_loo_*.csv (default energy); --old-label says what the
old folders are (run.sh energy-cold: the first card model's traces, not EnergAIzer's).
--models-only (run.sh heldout: models measured after the fit, priced by the frozen card model):
no bench or fit sections, only the cards the runs used, sections 7-9 and the verdict.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

TOL_PCT = 5.0
PHASES = ('with prefill', 'decode only')
CLASSES = ('mm', 'bmm', 'softmax', 'elementwise')
BURST_S = 8.0               # the spiky condition's burst spacing (qwen3_run.SETTINGS)


def read_csv(path):
    return pd.read_csv(path) if os.path.isfile(path) else None


def read_json(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def canon(label):
    """One name for the profiler's and the simulator's label of the same op (as calibrate.py):
    torch 2.15 on Torch labels some batched GEMMs `_native::bmm_triton_0`, the embedding gather."""
    name = str(label).split('::')[-1]
    if 'bmm' in name:
        return 'aten::bmm'
    if name in ('gather', 'index_select'):
        return 'aten::index_select'
    return str(label)


def kernel_check(cdir):
    """The simulate job's kernel check (opcheck.csv): per profiled pass, the real ops against
    the template's entries, op by op once the known relabels are merged."""
    O = read_csv(os.path.join(cdir, 'opcheck.csv'))
    if O is None or O.empty or not {'real_ops', 'sim_entries', 'case'} <= set(O.columns):
        return pd.DataFrame()
    col = 'op' if 'op' in O.columns else O.columns[0]
    O = O.assign(op=O[col].map(canon))
    g = O.groupby(['case', 'op'])[['real_ops', 'sim_entries']].sum().reset_index()
    g['d'] = g.real_ops - g.sim_entries
    rows = []
    for case, sub in g.groupby('case', sort=False):
        bad = sub[sub.d.abs() > 0.01]
        rows.append(dict(case=case, real_ops=float(sub.real_ops.sum()),
                         sim_entries=float(sub.sim_entries.sum()), ops_differ=len(bad),
                         which=', '.join(f'{r.op} ({r.d:+.0f})' for r in bad.head(8).itertuples())))
    return pd.DataFrame(rows)


def iterations(cdir, prefix, cond):
    for name in (f'{prefix}_{cond}_iterations.csv', f'{prefix}_{cond}_run1_iterations.csv'):
        df = read_csv(os.path.join(cdir, name))
        if df is not None:
            return df
    return None


def phase_table(cdir):
    """Per condition and phase: energy above idle (J) of the real card, the simulator on the
    real steps (same_steps) and on its own clock (own_clock)."""
    S = read_csv(os.path.join(cdir, 'summary.csv'))
    st = read_csv(os.path.join(cdir, 'settings.csv'))
    fl = read_csv(os.path.join(cdir, 'idle_floors.csv'))
    if S is None or st is None:
        return pd.DataFrame()
    st = st.iloc[0]
    rows = []
    for cond in S.condition.unique():
        f = fl[(fl.condition == cond) & (fl.run == 1)].in_run_idle_w if fl is not None else []
        floor = float(f.iloc[0]) if len(f) else float(st.idle_w)
        for who, prefix, base in (('real', 'real', floor),
                                  ('same_steps', 'sim_same_steps', float(st.idle_w)),
                                  ('own_clock', 'sim', float(st.lut_idle_w))):
            it = iterations(cdir, prefix, cond)
            if it is None or it.empty:
                continue
            span = (it.duration_ms + it.gap_ms) / 1000.0
            dyn = it.energy_j - base * span
            ph = np.where(it.prefill_tokens > 0, PHASES[0], PHASES[1])
            burst = (it.t_start_ms / 1000.0 // BURST_S).astype(int)
            for p in PHASES:
                k = ph == p
                rows.append(dict(condition=cond, who=who, phase=p, dyn_j=float(dyn[k].sum()),
                                 seconds=float(span[k].sum()), steps=int(k.sum())))
            if cond == 'spiky':
                for b, g in dyn.groupby(burst):
                    rows.append(dict(condition=cond, who=who, phase=f'burst {b + 1}',
                                     dyn_j=float(g.sum()), seconds=np.nan, steps=int(len(g))))
    return pd.DataFrame(rows)


def errors(T):
    """dyn_j by (condition, phase) with the simulator's error against the real card."""
    if T.empty:
        return T
    W = T.pivot_table(index=['condition', 'phase'], columns='who', values='dyn_j',
                      aggfunc='sum').reset_index()
    for who in ('same_steps', 'own_clock'):
        if who in W.columns and 'real' in W.columns:
            W[f'err_{who}_pct'] = 100 * (W[who] / W['real'] - 1)
    return W


def totals(T):
    """Per phase, summed over the conditions (bursts left out)."""
    if T.empty:
        return T
    T = T[T.phase.isin(PHASES)]
    W = T.pivot_table(index='phase', columns='who', values='dyn_j', aggfunc='sum')
    for who in ('same_steps', 'own_clock'):
        if who in W.columns and 'real' in W.columns:
            W[f'err_{who}_pct'] = 100 * (W[who] / W['real'] - 1)
    return W.reset_index()


def trace_corr(cdir, cond, wall_s):
    P = read_csv(os.path.join(cdir, f'power_1000ms_{cond}.csv'))
    if P is None or len(P) < 3:
        return np.nan
    m = P.t_s < wall_s
    if m.sum() < 3:
        return np.nan
    return float(np.corrcoef(P.real_dyn_w[m], P.sim_dyn_w[m])[0, 1])


def burst_peaks(cdir):
    P = read_csv(os.path.join(cdir, 'power_1000ms_spiky.csv'))
    if P is None:
        return pd.DataFrame()
    P = P.assign(burst=(P.t_s // BURST_S).astype(int) + 1)
    return P.groupby('burst')[['real_dyn_w', 'sim_same_steps_dyn_w', 'sim_dyn_w']].max().reset_index()


def card_sections(a, problems):
    """Sections 1-6: the bench, idle and heat, the gap test, the cards, the fit, the split.
    Returns the UUIDs of the benched cards."""
    card_csv = f'{a.prefix}_card.csv'

    # ---- 1. the bench
    pc.banner('1. The bench')
    card = read_json(os.path.join(a.bench_dir, 'card.json'))
    B = read_csv(os.path.join(a.bench_dir, 'points.csv'))
    if B is None:
        problems.append('no bench points (read the bench log)')
        print('no points.csv in', a.bench_dir)
    else:
        bad = int(B['error'].notna().sum()) if 'error' in B.columns else 0
        ok = B[B.dyn_mj.notna()] if 'dyn_mj' in B.columns else B.iloc[:0]
        print(f"{card.get('card', '?')} on {card.get('host', '?')} ({card.get('uuid', '?')}): "
              f"{len(ok)} measurements, {bad} failed, {ok.key.nunique() if len(ok) else 0} points, "
              f"rounds {int(ok['round'].max()) if len(ok) else 0}")
        if len(ok):
            slow = int((ok.sm_mhz < 885).sum())
            nograph = int((~ok.graph.astype(bool)).sum())
            print(f'clock below 885 MHz: {slow} measurements; without a CUDA graph: {nograph}')
            sp = ok.groupby('key').dyn_mj.agg(['std', 'mean', 'size'])
            sp = sp[sp['size'] > 1]
            if len(sp):
                cv = 100 * sp['std'] / sp['mean'].abs()
                print(f'spread across rounds: median {cv.median():.1f}%, worst {cv.max():.1f}%')

            # ---- 2. idle floor and heat
            pc.banner('2. The idle floor during the bench, and heat')
            I = ok[['t_job_s', 'idle_w', 'idle_mhz', 'idle_temp_c']].drop_duplicates(
                ['idle_w', 'idle_temp_c']).sort_values('t_job_s')
            print(f"start {card.get('idle_w', np.nan):.2f} W at {card.get('idle_temp_c', np.nan):.0f} C; "
                  f'during the bench {I.idle_w.min():.2f}-{I.idle_w.max():.2f} W at '
                  f'{I.idle_temp_c.min():.0f}-{I.idle_temp_c.max():.0f} C ({len(I)} checks)')
    if B is not None and 'source' in B.columns:
        print('points by source (this job, or copied from a base bench):')
        print(B.groupby(['source', 'cls']).key.nunique().to_string())
    E = read_csv(os.path.join(a.fit_dir, card_csv))
    if E is not None and len(E):
        print(f"heat slope used for reference: {E.heat_w_per_c.iloc[0]:+.3f} W per C")

    # ---- 3. gap
    pc.banner('3. Gap test: power above idle while the GPU waits for the CPU')
    G = read_csv(os.path.join(a.fit_dir, 'gap_fit.csv'))
    if G is not None:
        pc.show(G, digits=3)
    if E is not None and len(E):
        print(f"host_wait_w = {E.host_wait_w.iloc[0]:.2f} W (the simulator used 0.5 W, measured on "
              'GPT-2 on Colab)')

    # ---- 4. cards
    pc.banner('4. Card spread: the same points on other A100s, against the main bench')
    rows = []
    if B is not None and len(B) and 'dyn_mj' in B.columns:
        main = B[B.dyn_mj.notna()].groupby('key').agg(cls=('cls', 'first'), dyn_mj=('dyn_mj', 'median'))
        rows.append(dict(bench='main', host=card.get('host'), uuid=card.get('uuid'),
                         idle_w=card.get('idle_w'), idle_temp_c=card.get('idle_temp_c'),
                         points=len(main), **{f'{c}_ratio': 1.0 for c in CLASSES}, all_ratio=1.0))
        for d in (sorted(glob.glob(os.path.join(a.cards_dir, '*'))) if a.cards_dir else []):
            cj = read_json(os.path.join(d, 'card.json'))
            Q = read_csv(os.path.join(d, 'points.csv'))
            if Q is None or 'dyn_mj' not in Q.columns:
                rows.append(dict(bench=os.path.basename(d), host=cj.get('host'),
                                 uuid=cj.get('uuid'), points=0))
                continue
            med = Q[Q.dyn_mj.notna()].groupby('key').dyn_mj.median()
            common = med.index.intersection(main.index)
            ratio = (med[common] / main.dyn_mj[common])
            cls = main.cls[common]
            r = dict(bench=os.path.basename(d), host=cj.get('host'), uuid=cj.get('uuid'),
                     idle_w=cj.get('idle_w'), idle_temp_c=cj.get('idle_temp_c'), points=len(common),
                     all_ratio=float(ratio.median()) if len(ratio) else np.nan)
            for c in CLASSES:
                rr = ratio[cls == c]
                r[f'{c}_ratio'] = float(rr.median()) if len(rr) else np.nan
            rows.append(r)
    C = pd.DataFrame(rows)
    if len(C):
        for col in ('idle_w', 'idle_temp_c', 'all_ratio'):
            C[col] = pd.to_numeric(C.get(col), errors='coerce')
        pc.show(C, 'energy per kernel on each card / the main bench (median over common points)',
                digits=3)
        C.to_csv(os.path.join(a.out, 'report_cards.csv'), index=False)
        if len(C) > 1 and C.all_ratio.notna().sum() > 1:
            print(f'cards differ by {100 * (C.all_ratio.max() / C.all_ratio.min() - 1):.1f}% '
                  f'(max/min of the medians), idle {C.idle_w.min():.1f}-{C.idle_w.max():.1f} W')
    bench_uuids = set(C.uuid.dropna()) if len(C) else set()

    # ---- 5. the fit
    pc.banner('5. The fit and its held-out checks')
    if E is None:
        problems.append(f'no {card_csv} (read the fit log)')
        print(f'no {card_csv} in', a.fit_dir)
    else:
        cols = [c for c in ('kernel_class', 'form', 'e0_mj', 'mj_per_gb', 'mj_per_gflop', 'mj_per_ms',
                            'n_points', 'rel_rms_pct', 'heldout_rms_pct') if c in E.columns]
        pc.show(E[cols], digits=4)
        H = read_csv(os.path.join(a.fit_dir, 'holdout_mm.csv'))
        if H is not None and len(H):
            pc.show(H.groupby('tokens').err_pct.agg(['median', 'min', 'max']).reset_index(),
                    'mm at held-out token counts: error %', digits=1)
        CV = read_csv(os.path.join(a.fit_dir, 'small_kernels_curve_vs_line.csv'))
        if CV is not None and len(CV):
            pc.show(CV, 'softmax and elementwise: curve (held out) vs line (in sample), %',
                    digits=1)
        if 'priced_by' in E.columns:
            print('priced by:', E.groupby('priced_by').kernel_class.apply(list).to_dict())
        loo = sorted(f for f in glob.glob(os.path.join(a.fit_dir, f'{a.prefix}_loo_*.csv'))
                     if not f.endswith('_curve.csv'))
        if loo:
            L = pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in loo])
            pc.show(L[L.kernel_class == 'mm'][['file', 'mj_per_gb', 'mj_per_gflop', 'mj_per_ms',
                                               'n_points']], 'mm fitted without each model', digits=3)

    # ---- 6. split
    pc.banner('6. The profiled passes, split by kernel class (card fit)')
    S = read_csv(os.path.join(a.fit_dir, 'split.csv'))
    if S is not None and len(S):
        pc.show(S[['model', 'case', 'real_mj', 'old_mj', 'new_mj', 'err_old_pct', 'err_new_pct',
                   'err_rest_new_pct']], digits=1)
    else:
        print('no split.csv (read the fit log)')
    return bench_uuids


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bench-dir', default='')
    p.add_argument('--fit-dir', default='')
    p.add_argument('--cards-dir', default='')
    p.add_argument('--pair', nargs=3, action='append', default=[],
                   metavar=('OLD_DIR', 'NEW_DIR', 'LABEL'))
    p.add_argument('--new-model', default='',
                   help='the LABEL of the model nothing was fitted on (a comma list for several)')
    p.add_argument('--models-only', action='store_true',
                   help='no bench or fit sections: models priced by an earlier, frozen card model')
    p.add_argument('--out', required=True)
    p.add_argument('--prefix', default=os.environ.get('FIT_PREFIX') or 'energy')
    p.add_argument('--old-label', default='EnergAIzer energies',
                   help='what the OLD_DIR traces are')
    a = p.parse_args()
    if not a.models_only and not (a.bench_dir and a.fit_dir):
        p.error('--bench-dir and --fit-dir are needed (or --models-only)')
    new_models = {m.strip() for m in a.new_model.split(',') if m.strip()}
    os.makedirs(a.out, exist_ok=True)
    problems = []

    bench_uuids = set() if a.models_only else card_sections(a, problems)
    if a.models_only:
        pc.banner('The cards the runs were measured on')
    runs = []
    for old, new, label in a.pair:
        for d in (new, old):
            st = read_csv(os.path.join(d, 'settings.csv'))
            if st is not None:
                s = st.iloc[0]
                r = dict(model=label, card=s.get('card'), host=s.get('host'), uuid=s.get('gpu_uuid'),
                         idle_w=s.get('idle_w'), idle_mhz=s.get('idle_mhz', np.nan),
                         idle_w_after=s.get('idle_w_after', np.nan),
                         idle_temp_c=s.get('idle_temp_c', np.nan))
                if not a.models_only:
                    r['bench_on_same_card'] = s.get('gpu_uuid') in bench_uuids
                runs.append(r)
                break
    if runs:
        pc.show(pd.DataFrame(runs), 'the cards the LLM runs were measured on', digits=2)
        try:
            pc.same_card({r['model']: str(r.get('card') or '') for r in runs}, 'the runs')
        except SystemExit as exc:
            problems.append(str(exc).replace('\n', ' '))

    # ---- 7-9. each model
    trace_rows, phase_rows, kernel_rows, verdict = [], [], [], []
    for old, new, label in a.pair:
        tag = ' (UNSEEN MODEL)' if label in new_models else ''
        pc.banner(f'7. {label}{tag}: kernel check, and pass check with the new energies')
        if not os.path.isdir(new) or read_csv(os.path.join(new, 'summary.csv')) is None:
            problems.append(f'{label}: no new results in {new} (read its fetch, measure and '
                            'simulate logs)')
            print(f'missing: {new}')
            continue
        K = kernel_check(new)
        if len(K):
            pc.show(K, 'real ops per profiled pass vs the template (relabels merged); '
                    'ops_differ > 0: the template misses or adds kernels', digits=1)
            kernel_rows.append(K.assign(model=label))
            n_bad = int(K.ops_differ.sum())
            if n_bad:
                problems.append(f'{label}: the template and the real passes differ in {n_bad} '
                                'ops (section 7)')
        pcheck = read_csv(os.path.join(new, 'pass_check.csv'))
        if pcheck is not None and 'err_model_pct' in pcheck.columns:
            pc.show(pcheck[['case', 'gpu_work_mj', 'sim_mj', 'err_pct', 'sim_model_mj',
                            'err_model_pct', 'waiting_mj']], 'err_pct: EnergAIzer as is; '
                    'err_model_pct: the card model (this model held out)', digits=1)

        pc.banner(f'8. {label}{tag}: whole traces, old ({a.old_label}) vs new (card model)')
        per = {}
        for ver, d in (('old', old), ('new', new)):
            Sm = read_csv(os.path.join(d, 'summary.csv'))
            if Sm is None:
                print(f'{ver}: missing {d}')
                continue
            for r in Sm[Sm.run == 1].itertuples():
                trace_rows.append(dict(model=label, version=ver, condition=r.condition,
                                       dyn_j_real=r.dyn_j_real, err_same_steps_pct=r.dyn_err_same_steps_pct,
                                       err_own_clock_pct=r.dyn_err_sim_pct,
                                       wall_ratio=r.wall_ratio_sim_over_real,
                                       r=trace_corr(d, r.condition, r.wall_s_real)))
            per[ver] = phase_table(d)
        TR = pd.DataFrame([t for t in trace_rows if t['model'] == label])
        if len(TR):
            pc.show(TR.pivot_table(index='condition', columns='version',
                                   values=['err_same_steps_pct', 'err_own_clock_pct', 'wall_ratio',
                                           'r']), 'energy above idle, error % (and wall ratio, r)',
                    digits=2)

        pc.banner(f'9. {label}{tag}: by phase')
        for ver in ('old', 'new'):
            T = per.get(ver)
            if T is None or T.empty:
                continue
            W = errors(T)
            phase_rows.append(W.assign(model=label, version=ver))
            pc.show(W, f'{ver}: energy above idle (J) per condition and phase', digits=2)
            tot = totals(T)
            pc.show(tot, f'{ver}: summed over the conditions', digits=2)
            if ver == 'new':
                for r in tot.itertuples():
                    e = getattr(r, 'err_same_steps_pct', np.nan)
                    e2 = getattr(r, 'err_own_clock_pct', np.nan)
                    verdict.append(dict(model=label, phase=r.phase, err_same_steps_pct=e,
                                        err_own_clock_pct=e2,
                                        ok=bool(np.isfinite(e) and abs(e) <= TOL_PCT)))
        pk = burst_peaks(new)
        if len(pk):
            pc.show(pk, 'new: spiky, peak 1-s power above idle per burst (W)', digits=1)

    if trace_rows:
        pd.DataFrame(trace_rows).to_csv(os.path.join(a.out, 'report_traces.csv'), index=False)
    if phase_rows:
        pd.concat(phase_rows).to_csv(os.path.join(a.out, 'report_phases.csv'), index=False)
    if kernel_rows:
        pd.concat(kernel_rows).to_csv(os.path.join(a.out, 'report_kernels.csv'), index=False)

    # ---- verdict
    pc.banner('VERDICT (new model, energy above idle per phase, summed over the conditions)')
    V = pd.DataFrame(verdict)
    if len(V):
        V.to_csv(os.path.join(a.out, 'report_verdict.csv'), index=False)
        pc.show(V, digits=2)
        seen = [lab for _o, _n, lab in a.pair if lab not in new_models]
        for name, sub in (('held-out models (leave one out)', V[V.model.isin(seen)]),
                          ('unseen models', V[V.model.isin(new_models)])):
            if len(sub):
                print(f"{name}: {'HOLDS' if sub.ok.all() else 'DOES NOT HOLD'} "
                      f'(same steps, limit +-{TOL_PCT:.0f}%; worst '
                      f'{sub.err_same_steps_pct.abs().max():.1f}%; '
                      f'{int(sub.ok.sum())} of {len(sub)} phase checks pass)')
        missing = {lab for _o, _n, lab in a.pair} - set(V.model)
        if missing:
            problems.append(f'no verdict for {sorted(missing)}')
        print('VERDICT:', 'HOLDS' if V.ok.all() and not missing else 'DOES NOT HOLD')
    else:
        print('VERDICT: none (no new traces to judge)')
    for msg in problems:
        print('PROBLEM:', msg)
    print(f'\nENERGY REPORT DONE; tables in {a.out}')


if __name__ == '__main__':
    main()
