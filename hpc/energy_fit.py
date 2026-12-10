"""
The card's energy model, fitted per kernel class to hpc/energy_bench.py's points (CPU only),
checked on points it was not fitted to, and used to split the LLM passes' energy error by class.

    python hpc/energy_fit.py --bench-dir DIR --out DIR [--cal-dir DIR] [RUN_DIR ...]
    # via: bash hpc/run.sh energy

THE MODEL (ps_common.EnergyModel), energy above idle per kernel, one set of constants per class
(mm, bmm, softmax, elementwise, and each elementwise op on its own):
    mJ = e0 + a x GB + b x GFLOP + p x t_roof,      t_roof (ms) = max(GB / BW, GFLOP / FL)
  e0 a cost per launch, a per GB moved, b per GFLOP, p a power drawn for as long as the kernel
  runs. BW and FL are the bench's own fastest rates (90th percentile). Forms: 'bytes' (e0, a) for
  softmax and elementwise; 'lin' (e0, a, b) or 'roof' (all four) for the GEMM classes, whichever
  predicts held-out points better. Fitted by non-negative least squares on relative error, so a
  3 us kernel counts as much as a 30 ms one. Only microbenchmarks go into the constants.

CHECKS
  by tokens   mm: fitted on 1, 4, 16, ... 4096 tokens, predicting 2, 8, 32, ... 2048
  by shape    mm: each weight shape predicted by a fit without it
  by point    the other classes: each point predicted by a fit without it
  by model    mm: for each LLM, a fit without any weight shape that LLM has, predicting those
              shapes -> energy_loo_<model>.csv, for that LLM's whole-trace check
GAP    energy per cycle = kernel + host_wait_w x the time the GPU waits -> host_wait_w
HEAT   idle power against GPU temperature after a load -> W per C (reported, not used)
SPLIT  each held-out pass of the LLM runs (prefill 128 and 1000, decode at 128 and 1000): real
       GPU-work energy (host_wait_w from the gap test) against EnergAIzer (with the calibration's
       GEMM patch) and the new model, by kernel class. The matrix multiplies are also priced
       from the bench's own measurement of those very shapes (interpolated in tokens), so
       real minus that is what everything else costs, against the model's non-mm energy.
       Lead: the decode error against small kernels per GB of weights, across the models.

Writes into --out: energy_card.csv (the model, written before the split), energy_loo_<model>.csv,
fit_points.csv, holdout_mm.csv, gap_fit.csv, split.csv. The log ends with ENERGY FIT DONE.
SMALL KERNELS (--small-form curve, the default since 2026-12-08): softmax and elementwise are
priced from the bench's own points by size (P_card_curve.csv next to each model file; see
ps_common.EnergyModel), not by their line. A line per op on relative error follows the small
L2-resident points and under-priced the bench's own largest points by 35-67%: cold inputs
(run.sh energy-cold) moved prefill only 2-4 points. small_kernels_curve_vs_line.csv compares
the two, energy-weighted (sum |error| / sum energy), since the large kernels carry the energy.
--prefix P (or FIT_PREFIX) renames the first two P_card.csv and P_loo_<model>.csv: the simulator
names its results folder after the file (..._energy_P_loo_<model>), so a second fit does not
overwrite the first one's traces (run.sh energy-cold uses energycold).
"""

import argparse
import collections
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402
import calibrate as cal                                    # noqa: E402
import gemm_bench as gb                                    # noqa: E402
import qwen3_run as qr                                     # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

CLASS_ORDER = ('mm', 'bmm', 'softmax', 'elementwise')
GEMM_CLASSES = ('mm', 'bmm')
FIT_TOKENS = (1, 4, 16, 64, 256, 1024, 4096)       # mm by tokens: fit on these, predict the rest
FIRST = ('cls', 'ekey', 'name', 'gb', 'gflop', 'N', 'K', 'tokens', 'heads', 'keys', 'dim', 'prec',
         'models', 'roles')
COEF = ('e0_mj', 'mj_per_gb', 'mj_per_gflop', 'mj_per_ms')


# ============================================================================ the bench's points

def load_points(bench_dir):
    path = os.path.join(bench_dir, 'points.csv')
    if not os.path.isfile(path):
        raise SystemExit(f'no {path}: did the bench job finish? Read its log first.')
    P = pd.read_csv(path)
    if 'error' in P.columns:
        bad = P[P.error.notna()]
        if len(bad):
            print(f'{len(bad)} failed point measurements left out:')
            pc.show(bad[['round', 'key', 'error']].head(20))
        P = P[P.error.isna()]
    P = P[P.dyn_mj.notna()].copy()
    agg = {c: (c, 'first') for c in FIRST if c in P.columns}
    agg.update(dyn_mj=('dyn_mj', 'median'), dyn_mj_sd=('dyn_mj', 'std'), rounds=('dyn_mj', 'size'),
               kernel_us=('kernel_us', 'median'), wall_us=('wall_us', 'median'),
               sm_mhz=('sm_mhz', 'median'))
    M = P.groupby('key').agg(**agg).reset_index()
    M['cv_pct'] = 100.0 * M.dyn_mj_sd / M.dyn_mj.abs()
    return P, M


def roofline(df):
    """(GB per ms, GFLOP per ms): the 90th percentile of the points' own rates."""
    t = df.kernel_us.to_numpy(float) / 1000.0
    g, f = df.gb.to_numpy(float), df.gflop.to_numpy(float)
    ok = t > 0
    bw = np.percentile(g[ok & (g > 0)] / t[ok & (g > 0)], 90) if (ok & (g > 0)).any() else 0.0
    fl = np.percentile(f[ok & (f > 0)] / t[ok & (f > 0)], 90) if (ok & (f > 0)).any() else 0.0
    return float(bw), float(fl)


def t_roof(g, f, bw, fl):
    g, f = np.asarray(g, float), np.asarray(f, float)
    return np.maximum(g / bw if bw > 0 else 0.0 * g, f / fl if fl > 0 else 0.0 * f)


def fit_form(df, form, roof):
    """Constants of one form, non-negative, on relative error (points with energy <= 0 are out)."""
    y = df.dyn_mj.to_numpy(float)
    keep = y > 0
    g, f = df.gb.to_numpy(float)[keep], df.gflop.to_numpy(float)[keep]
    cols, names = [np.ones(keep.sum()), g], ['e0_mj', 'mj_per_gb']
    if form in ('lin', 'roof'):
        cols.append(f)
        names.append('mj_per_gflop')
    if form == 'roof':
        cols.append(t_roof(g, f, *roof))
        names.append('mj_per_ms')
    A = np.column_stack(cols) / y[keep][:, None]
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    x = cal.nnls(A / scale, np.ones(keep.sum())) / scale
    c = dict.fromkeys(COEF, 0.0)
    c.update({n: float(v) for n, v in zip(names, x)})
    c.update(roof_gb_per_ms=roof[0], roof_gflop_per_ms=roof[1], form=form)
    return c


def predict(c, g, f):
    g, f = np.asarray(g, float), np.asarray(f, float)
    t = (t_roof(g, f, c['roof_gb_per_ms'], c['roof_gflop_per_ms']) if c['mj_per_ms'] > 0
         else 0.0 * g)
    return c['e0_mj'] + c['mj_per_gb'] * g + c['mj_per_gflop'] * f + c['mj_per_ms'] * t


def err_pct(c, df):
    return 100.0 * (predict(c, df.gb, df.gflop) / df.dyn_mj.to_numpy(float) - 1.0)


def rms(e):
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


CURVE_CLASSES = ('softmax', 'elementwise')


def curve_sets(M):
    """{key: points} priced by curve: each elementwise op, the pooled elementwise class (the
    median over ops at each size: ops the bench did not measure), and softmax."""
    out = {}
    E = M[M.cls == 'elementwise']
    for ekey, D in E.groupby('ekey'):
        out[ekey] = D[['gb', 'dyn_mj']]
    if len(E) and 'dim' in E.columns:
        out['elementwise'] = E.groupby('dim')[['gb', 'dyn_mj']].median().reset_index(drop=True)
    S = M[M.cls == 'softmax']
    if len(S):
        out['softmax'] = S[['gb', 'dyn_mj']]
    return {k: v[(v.gb > 0) & (v.dyn_mj > 0)] for k, v in out.items() if len(v)}


def curve_heldout(P):
    """Each point predicted by the curve through the others (the ends extrapolated)."""
    gb, y = P.gb.to_numpy(float), P.dyn_mj.to_numpy(float)
    pred = np.full(len(y), np.nan)
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        if keep.sum() >= 2:
            c = pc.EnergyModel.make_curve(gb[keep], y[keep])
            if len(c[0]) >= 1:
                pred[i] = pc.EnergyModel.curve_mj(c, gb[i])
    return pred


def energy_weighted_pct(pred, y):
    """sum |pred - y| / sum y, in %: the error where the energy is."""
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    ok = np.isfinite(pred) & np.isfinite(y)
    return float(100 * np.abs(pred[ok] - y[ok]).sum() / y[ok].sum()) if ok.any() else np.nan


def leave_one_out(df, form, roof, groups=None):
    """Each point (or each group of points) predicted by a fit without it."""
    out = pd.Series(np.nan, index=df.index)
    groups = df.index.to_series() if groups is None else groups
    for gkey in groups.unique():
        test = groups == gkey
        if (~test).sum() < 3:
            continue
        c = fit_form(df[~test], form, roof)
        out[test] = err_pct(c, df[test])
    return out


# ============================================================================ gap and heat

def gap_fit(bench_dir):
    """host_wait_w (W above idle while the GPU waits) from the gap test, and its table."""
    path = os.path.join(bench_dir, 'gap.csv')
    if not os.path.isfile(path):
        print('no gap.csv: host_wait_w left unset (the simulator keeps its own)')
        return np.nan, pd.DataFrame()
    G = pd.read_csv(path)
    if 'dyn_mj' not in G.columns:
        print('gap.csv has no measurements: host_wait_w left unset')
        return np.nan, pd.DataFrame()
    G = G[G.dyn_mj.notna()]
    x, y = G.wait_us.to_numpy(float) / 1000.0, G.dyn_mj.to_numpy(float)
    if len(G) < 3 or np.ptp(x) <= 0:
        return np.nan, G
    slope, icpt = np.polyfit(x, y, 1)
    table = G.groupby('gap_target_us')[['wall_us', 'kernel_us', 'wait_us', 'dyn_mj', 'w_above_idle',
                                        'sm_mhz']].median().reset_index()
    pc.show(table, 'gap test (medians over rounds): power above idle by how long the GPU waits',
            digits=3)
    print(f'energy per cycle = {icpt:.4f} mJ (the kernel) + {slope:.2f} W x wait   '
          f'(over {len(G)} measurements)')
    if (table.sm_mhz < 885).any():
        print('NOTE: the SM clock fell below 885 MHz at some gaps: the GPU changed power state')
    return max(float(slope), 0.0), table


def heat_fit(bench_dir, P):
    """Idle W per C: from the cool-down after the heat test, else from the idle checks."""
    path = os.path.join(bench_dir, 'thermal.csv')
    slope = np.nan
    if os.path.isfile(path):
        T = pd.read_csv(path)
        cool = T[(T.phase == 'cool') & (T.t_after_load_s > 3.0)]
        if len(cool) > 10 and np.ptp(cool.temp_c) >= 2:
            slope = float(np.polyfit(cool.temp_c, cool.power_w, 1)[0])
            print(f'heat: idle power {slope:+.3f} W per C while cooling from {cool.temp_c.max():.0f} '
                  f'to {cool.temp_c.min():.0f} C after {T[T.phase == "heat"].t_s.max():.0f} s of load')
    if {'idle_temp_c', 'idle_w'} <= set(P.columns):
        I = P[['idle_w', 'idle_temp_c']].drop_duplicates()
        if len(I) >= 4 and np.ptp(I.idle_temp_c) >= 2:
            s2 = float(np.polyfit(I.idle_temp_c, I.idle_w, 1)[0])
            print(f'heat: the idle checks during the bench give {s2:+.3f} W per C '
                  f'({len(I)} checks, {I.idle_temp_c.min():.0f}-{I.idle_temp_c.max():.0f} C, '
                  f'{I.idle_w.min():.1f}-{I.idle_w.max():.1f} W)')
            if not np.isfinite(slope):
                slope = s2
    return slope


# ============================================================================ the split

def bench_mm_table(M):
    """{(N, K): (tokens, mJ)} of the bench's mm points, for the lookup."""
    out = {}
    mm = M[(M.cls == 'mm') & (M.dyn_mj > 0)]
    for (n, k), g in mm.groupby(['N', 'K']):
        g = g.sort_values('tokens')
        out[(int(n), int(k))] = (g.tokens.to_numpy(float), g.dyn_mj.to_numpy(float))
    return out


def bench_mm(table, n, k, tokens):
    """The bench's own energy for this weight shape at this many tokens (log-log in tokens)."""
    g = table.get((int(n), int(k)))
    if g is None or len(g[0]) < 2:
        return np.nan
    return float(np.exp(np.interp(np.log(max(tokens, 1)), np.log(g[0]), np.log(g[1]))))


def split_runs(runs, model, old_swap, table, host_wait_w, art_dir):
    from dynshape import Piece
    gee, lut_idle_w, _root = pc.build_energaizer(art_dir)
    rows = []
    for d in runs:
        try:
            m = pc.load_measurements(d)
            st, shape = m['settings'], m['shape']
            rw, xs, labels = qr.llm_templates(shape, st['EXTRAS'])
            idle_w, wgb = m['clock']['idle_w'], cal.weights_gb(shape)
            unpriced = collections.Counter()
            for p in m['pass_raw']:
                s = qr.sim_pass_ops(rw, xs, gee, lut_idle_w, labels,
                                    Piece(kind=p['kind'], request_id=0, tokens=p['tokens'],
                                          context=p['ctx']), unpriced)
                s = s.assign(ms=s.ms.fillna(0.0), dyn_mj=s.dyn_mj.fillna(0.0))
                measured = p['board_mj_per_pass'] - idle_w * p['ms_per_pass']
                wait_ms = max(0.0, p['ms_per_pass'] - p['real_gpu_ms'])
                real = measured - host_wait_w * wait_ms
                old = (np.asarray(old_swap.dyn_mj(s.kclass, s.gemm_m, s.gemm_n, s.gemm_k, s.ms,
                                                  s.dyn_mj), float)
                       if old_swap is not None else s.dyn_mj.to_numpy(float))
                new = model.frame_by_row(s).to_numpy(float)
                cls = s.kclass.to_numpy()
                mm = cls == 'mm'
                look = np.array([bench_mm(table, n, k, t) for t, n, k in
                                 zip(s.gemm_m[mm], s.gemm_n[mm], s.gemm_k[mm])], float)
                r = dict(model=shape.name, case=p['case'], kind=p['kind'], tokens=p['tokens'],
                         ctx=p['ctx'], weights_gb=wgb, ms_per_pass=p['ms_per_pass'],
                         real_gpu_ms=p['real_gpu_ms'], wait_ms=wait_ms, measured_mj=measured,
                         real_mj=real, energaizer_mj=float(s.dyn_mj.sum()),
                         old_mj=float(old.sum()), new_mj=float(new.sum()),
                         mm_bench_mj=(float(look.sum()) if len(look) and np.isfinite(look).all()
                                      else np.nan),
                         mm_shapes_not_in_bench=int((~np.isfinite(look)).sum()),
                         n_small=int((~mm).sum()), temp_c=p.get('temp_c', np.nan))
                for c in CLASS_ORDER:
                    r[f'old_{c}_mj'] = float(old[cls == c].sum())
                    r[f'new_{c}_mj'] = float(new[cls == c].sum())
                rows.append(r)
            print(f"  {shape.name}: {len(m['pass_raw'])} passes"
                  + (f', EnergAIzer could not price {dict(unpriced)}' if unpriced else ''))
        except Exception:
            traceback.print_exc()
            print(f'  {d}: left out of the split')
    S = pd.DataFrame(rows)
    if S.empty:
        return S
    S['err_old_pct'] = 100 * (S.old_mj / S.real_mj - 1)
    S['err_new_pct'] = 100 * (S.new_mj / S.real_mj - 1)
    S['mm_model_vs_bench_pct'] = 100 * (S.new_mm_mj / S.mm_bench_mj - 1)
    S['rest_real_mj'] = S.real_mj - S.mm_bench_mj
    S['rest_new_mj'] = S.new_mj - S.new_mm_mj
    S['rest_old_mj'] = S.old_mj - S.old_mm_mj
    S['err_rest_new_pct'] = 100 * (S.rest_new_mj / S.rest_real_mj - 1)
    S['err_rest_old_pct'] = 100 * (S.rest_old_mj / S.rest_real_mj - 1)
    S['small_per_gb'] = S.n_small / S.weights_gb
    return S


# ============================================================================ main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dirs', nargs='*', help='LLM run folders for the split (default: newest '
                                               'of each in --runs-dir)')
    p.add_argument('--bench-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cal-dir', default=os.environ.get('CAL_DIR', ''),
                   help='calibrate.py output, for the old GEMM patch in the split')
    p.add_argument('--art-dir', default=os.environ.get('ART_DIR', ''))
    p.add_argument('--runs-dir', default=os.environ.get('RUNS_DIR', ''))
    p.add_argument('--prefix', default=os.environ.get('FIT_PREFIX') or 'energy',
                   help='file names <prefix>_card.csv and <prefix>_loo_<model>.csv')
    p.add_argument('--small-form', choices=('curve', 'line'),
                   default=os.environ.get('SMALL_FORM') or 'curve',
                   help='softmax and elementwise: the bench\'s own points by size (curve, '
                        'written as <file>_curve.csv) or one line per op (line)')
    a = p.parse_args()
    pc.enter_repo()
    t_start = time.time()
    os.makedirs(a.out, exist_ok=True)
    card = {}
    cpath = os.path.join(a.bench_dir, 'card.json')
    if os.path.isfile(cpath):
        with open(cpath) as f:
            card = json.load(f)
    named = {os.path.basename(os.path.abspath(d)): pc.run_card(d) for d in a.run_dirs}
    named['bench'] = str(card.get('card') or '')
    pc.same_card(named, 'energy_fit (the bench and the runs of the split)')

    pc.banner('The bench\'s points')
    P, M = load_points(a.bench_dir)
    print(f"bench: {card.get('card', '?')} on {card.get('host', '?')} ({card.get('uuid', '?')}), "
          f'{len(P)} measurements of {len(M)} points, rounds per point {M.rounds.min()}-'
          f'{M.rounds.max()}')
    if (M.rounds > 1).any():
        cv = M[M.rounds > 1].cv_pct
        print(f'spread across rounds: median {cv.median():.1f}%, 90th percentile '
              f'{cv.quantile(0.9):.1f}%, worst {cv.max():.1f}%')
    print(M.groupby('cls').size().to_string())

    pc.banner('Gap test and heat')
    host_wait_w, gap_table = gap_fit(a.bench_dir)
    heat = heat_fit(a.bench_dir, P)

    # ---- the fits
    pc.banner('Energy model per kernel class: fits and held-out checks')
    rows, notes, card_coef, form_of = [], [], {}, {}
    M['pred_card_mj'] = np.nan
    M['err_card_pct'] = np.nan
    M['err_heldout_pct'] = np.nan
    HM = pd.DataFrame()
    for cls in CLASS_ORDER:
        D = M[M.cls == cls]
        if len(D) < 4:
            notes.append(f'{cls}: {len(D)} points, no fit (EnergAIzer keeps this class)')
            continue
        roof = roofline(D)
        forms = ('lin', 'roof') if cls in GEMM_CLASSES else ('bytes',)
        hold = {}
        for form in forms:
            if cls == 'mm':
                train = D.tokens.isin(FIT_TOKENS)
                c = fit_form(D[train], form, roof)
                hold[form] = err_pct(c, D[~train])
            else:
                hold[form] = leave_one_out(D, form, roof).to_numpy()
        form = min(forms, key=lambda fm: rms(hold[fm]))
        form_of[cls] = form
        c = fit_form(D, form, roof)
        card_coef[cls] = c
        M.loc[D.index, 'pred_card_mj'] = predict(c, D.gb, D.gflop)
        M.loc[D.index, 'err_card_pct'] = err_pct(c, D)
        if cls == 'mm':                                  # by shape
            M.loc[D.index, 'err_heldout_pct'] = leave_one_out(
                D, form, roof, groups=D.N.astype(int).astype(str) + 'x' + D.K.astype(int).astype(str))
            train = D.tokens.isin(FIT_TOKENS)
            ct = fit_form(D[train], form, roof)
            HM = D[~train][['key', 'N', 'K', 'tokens', 'gb', 'gflop', 'dyn_mj']].assign(
                pred_mj=predict(ct, D[~train].gb, D[~train].gflop), err_pct=err_pct(ct, D[~train]),
                err_by_shape_pct=M.loc[D[~train].index, 'err_heldout_pct'].to_numpy())
        else:
            M.loc[D.index, 'err_heldout_pct'] = leave_one_out(D, form, roof)
        rows.append(dict(kernel_class=cls, **{k: c[k] for k in COEF},
                         roof_gb_per_ms=c['roof_gb_per_ms'],
                         roof_gflop_per_ms=c['roof_gflop_per_ms'], form=form, n_points=len(D),
                         rel_rms_pct=rms(M.loc[D.index, 'err_card_pct']),
                         heldout_rms_pct=rms(M.loc[D.index, 'err_heldout_pct']),
                         **{f'heldout_rms_{fm}_pct': rms(hold[fm]) for fm in forms}))
    # each elementwise op on its own
    E = M[M.cls == 'elementwise']
    for ekey, D in E.groupby('ekey'):
        if len(D) < 3:
            continue
        roof = roofline(D)
        c = fit_form(D, 'bytes', roof)
        card_coef[ekey] = c
        M.loc[D.index, 'pred_card_mj'] = predict(c, D.gb, D.gflop)
        M.loc[D.index, 'err_card_pct'] = err_pct(c, D)
        M.loc[D.index, 'err_heldout_pct'] = leave_one_out(D, 'bytes', roof)
        rows.append(dict(kernel_class=ekey, **{k: c[k] for k in COEF},
                         roof_gb_per_ms=c['roof_gb_per_ms'],
                         roof_gflop_per_ms=c['roof_gflop_per_ms'], form='bytes', n_points=len(D),
                         rel_rms_pct=rms(M.loc[D.index, 'err_card_pct']),
                         heldout_rms_pct=rms(M.loc[D.index, 'err_heldout_pct'])))
    if not rows:
        raise SystemExit('nothing could be fitted: read the bench log')

    # ---- softmax and elementwise: a curve through the bench's own points, against the line
    pc.banner('Softmax and elementwise: one line per op vs the bench\'s own points by size')
    sets = curve_sets(M)
    cmp_rows, curve_rows = [], []
    for key, P in sets.items():
        y = P.dyn_mj.to_numpy(float)
        cpred = curve_heldout(P)
        big = int(np.argmax(P.gb.to_numpy(float)))
        r = dict(key=key, points=len(P),
                 curve_heldout_rms_pct=rms(100 * (cpred / y - 1)),
                 curve_energy_weighted_pct=energy_weighted_pct(cpred, y),
                 curve_err_largest_pct=float(100 * (cpred[big] / y[big] - 1)),
                 largest_mj_per_gb=float(y[big] / P.gb.iloc[big]))
        c = card_coef.get(key)
        if c is not None:                        # the line, in sample (as the simulator used it)
            lpred = predict(c, P.gb, np.zeros(len(P)))
            r.update(line_rms_pct=rms(100 * (lpred / y - 1)),
                     line_energy_weighted_pct=energy_weighted_pct(lpred, y),
                     line_err_largest_pct=float(100 * (lpred[big] / y[big] - 1)),
                     line_mj_per_gb=c['mj_per_gb'])
        cmp_rows.append(r)
        curve_rows += [dict(key=key, gb=g, mj=v) for g, v in zip(P.gb, P.dyn_mj)]
    CMP = pd.DataFrame(cmp_rows)
    if len(CMP):
        pc.show(CMP, 'held-out error of the curve (each point from the others) and the line\'s '
                'error in sample, in %; energy_weighted = sum |error| / sum energy', digits=1)
        CMP.to_csv(os.path.join(a.out, 'small_kernels_curve_vs_line.csv'), index=False)
    use_curves = a.small_form == 'curve' and bool(curve_rows)
    CURVE = pd.DataFrame(curve_rows)
    print(f"softmax and elementwise priced by: {'the curves' if use_curves else 'one line per op'}"
          f' (--small-form {a.small_form})')

    meta = dict(host_wait_w=host_wait_w, heat_w_per_c=heat, fit='card',
                bench=os.path.abspath(a.bench_dir), card=card.get('card', ''),
                gpu_uuid=card.get('uuid', ''), bench_host=card.get('host', ''))
    CARD = pd.DataFrame(rows).assign(**meta)
    CARD['priced_by'] = [('curve' if use_curves and (k in sets or k.split(':')[0] in sets)
                          else 'this row') for k in CARD.kernel_class]
    card_path = os.path.join(a.out, f'{a.prefix}_card.csv')

    def write_model(df, path):
        """The model's CSV, and its curves next to it (the simulator reads both)."""
        if use_curves:
            CURVE.to_csv(pc.EnergyModel.curve_path(path), index=False)
        df.to_csv(path, index=False)

    write_model(CARD, card_path)                         # first: the simulate jobs need it
    pc.show(CARD.drop(columns=['bench', 'card', 'gpu_uuid', 'bench_host']),
            os.path.basename(card_path), digits=4)
    for n in notes:
        print('NOTE:', n)
    if 'mm' in card_coef:
        c = card_coef['mm']
        print(f"mm: {c['mj_per_gb']:.1f} mJ per GB, {c['mj_per_gflop']:.3f} mJ per GFLOP, "
              f"{c['mj_per_ms']:.1f} W while running ({form_of['mm']} form), e0 {c['e0_mj']:.4f} mJ")
    if len(HM):
        HM.to_csv(os.path.join(a.out, 'holdout_mm.csv'), index=False)
        by_t = HM.groupby('tokens').err_pct.agg(['median', 'min', 'max']).reset_index()
        pc.show(by_t, 'mm, held-out token counts (fitted on 1, 4, 16, ... 4096): error %', digits=1)
    by_cls = M.groupby('cls')[['err_card_pct', 'err_heldout_pct']].agg(
        lambda e: rms(e)).rename(columns=lambda c: c.replace('_pct', '_rms_pct'))
    pc.show(by_cls, 'relative error by class (RMS %): in sample, and held out (mm: by shape)',
            digits=1)
    M.to_csv(os.path.join(a.out, 'fit_points.csv'), index=False)
    worst = M.loc[M.err_heldout_pct.abs().sort_values(ascending=False).index[:10],
                  ['key', 'dyn_mj', 'pred_card_mj', 'err_card_pct', 'err_heldout_pct']]
    pc.show(worst, 'the ten worst held-out points', digits=3)
    if len(gap_table):
        gap_table.to_csv(os.path.join(a.out, 'gap_fit.csv'), index=False)

    # ---- by model: mm without any weight shape of that LLM
    pc.banner('By model: each LLM\'s weight shapes predicted by a fit without them')
    loo_rows = []
    D = M[M.cls == 'mm']
    if len(D) and 'models' in D.columns:
        for name, _repo in gb.MODELS:
            has = D.models.astype(str).str.split().apply(lambda ms, n=name: n in ms)
            if not has.any() or (~has).sum() < 4:
                print(f'  {name}: no shapes in the bench, or too few without it; skipped')
                continue
            roof = roofline(D[~has])
            c = fit_form(D[~has], form_of['mm'], roof)
            e = err_pct(c, D[has])
            one = D[has].tokens == 1
            loo_rows.append(dict(model=name, shapes=int(D[has].groupby(['N', 'K']).ngroups),
                                 points=int(has.sum()), rms_pct=rms(e),
                                 decode_median_pct=float(np.median(e[one.to_numpy()]))
                                 if one.any() else np.nan,
                                 worst_pct=float(e[np.argmax(np.abs(e))]),
                                 mj_per_gb=c['mj_per_gb'], mj_per_gflop=c['mj_per_gflop'],
                                 mj_per_ms=c['mj_per_ms']))
            L = CARD.copy()
            i = L.index[L.kernel_class == 'mm']
            for k in COEF:
                L.loc[i, k] = c[k]
            L.loc[i, 'roof_gb_per_ms'], L.loc[i, 'roof_gflop_per_ms'] = roof
            L.loc[i, 'n_points'] = int((~has).sum())
            L['fit'] = f'all but {name}'
            write_model(L, os.path.join(a.out, f'{a.prefix}_loo_{name}.csv'))
    LOO = pd.DataFrame(loo_rows)
    pc.show(LOO, 'mm fitted without the model\'s shapes, predicting them (error %)', digits=2)

    # ---- the split
    pc.banner('Split: the LLM passes, real vs EnergAIzer vs the new model, by kernel class')
    runs = [os.path.abspath(d) for d in a.run_dirs] or (cal.newest_runs(a.runs_dir)
                                                        if a.runs_dir else [])
    if not runs:
        print('no run folders: split skipped')
    elif not a.art_dir:
        print('ART_DIR not set: split skipped')
    else:
        model = pc.EnergyModel.from_csv(card_path)             # the file the simulator will read
        old_swap = None
        fpath = os.path.join(a.cal_dir, 'card_factors.csv') if a.cal_dir else ''
        if fpath and os.path.isfile(fpath):
            old_swap = pc.KernelTimeSwap.from_csv(fpath)
            print(f'old = EnergAIzer with the GEMM patch of {fpath} '
                  f'({old_swap.gemm_mj_per_gb:.1f} mJ/GB below {old_swap.broken_w:.0f} W)')
        else:
            print('old = EnergAIzer as is (no calibration folder)')
        hw = host_wait_w if np.isfinite(host_wait_w) else 0.5
        print(f'real GPU work = measured above idle - {hw:.2f} W x (pass time - GPU time)')
        S = split_runs(runs, model, old_swap, bench_mm_table(M), hw, a.art_dir)
        if len(S):
            S.to_csv(os.path.join(a.out, 'split.csv'), index=False)
            pc.show(S[['model', 'case', 'real_mj', 'old_mj', 'new_mj', 'err_old_pct', 'err_new_pct',
                       'wait_ms']], 'per pass: energy above idle (mJ)', digits=1)
            pc.show(S[['model', 'case', 'mm_bench_mj', 'new_mm_mj', 'mm_model_vs_bench_pct',
                       'old_mm_mj', 'rest_real_mj', 'rest_new_mj', 'err_rest_new_pct',
                       'rest_old_mj', 'err_rest_old_pct', 'mm_shapes_not_in_bench']],
                    'the matrix multiplies from the bench itself, and everything else '
                    '(rest = real - bench mm)', digits=1)
            cls_cols = [f'{w}_{c}_mj' for c in CLASS_ORDER for w in ('old', 'new')]
            pc.show(S.groupby('kind')[cls_cols].sum().T, 'energy by class, all passes (mJ)',
                    digits=0)
            dec = S[S.kind == 'decode'].groupby('model')[['small_per_gb', 'err_old_pct',
                                                         'err_new_pct', 'err_rest_new_pct']].mean()
            pc.show(dec, 'decode, mean of the two passes per model', digits=2)
            if len(dec) >= 3 and dec.small_per_gb.std() > 0:
                for col in ('err_old_pct', 'err_new_pct'):
                    r = float(np.corrcoef(dec.small_per_gb, dec[col])[0, 1])
                    print(f'lead: decode {col} against small kernels per GB of weights: r = {r:+.2f} '
                          f'over {len(dec)} models')
            for kind in ('prefill', 'decode'):
                g = S[S.kind == kind]
                if len(g):
                    print(f'{kind}: EnergAIzer {g.err_old_pct.min():+.1f}..{g.err_old_pct.max():+.1f}%, '
                          f'new model {g.err_new_pct.min():+.1f}..{g.err_new_pct.max():+.1f}% '
                          f'({len(g)} passes)')

    pc.banner('RESULT')
    for r in rows:
        if r['kernel_class'] in CLASS_ORDER:
            print(f"{r['kernel_class']:12s} {r['form']:5s} in sample {r['rel_rms_pct']:5.1f}% RMS, "
                  f"held out {r['heldout_rms_pct']:5.1f}% RMS ({r['n_points']} points)")
    for r in (CMP[CMP.key.isin(CURVE_CLASSES)].itertuples() if len(CMP) else []):
        print(f"{r.key:12s} curve held out {r.curve_heldout_rms_pct:5.1f}% RMS, energy-weighted "
              f"{r.curve_energy_weighted_pct:5.1f}%, largest point {r.curve_err_largest_pct:+.1f}%; "
              f"line in sample: energy-weighted {getattr(r, 'line_energy_weighted_pct', np.nan):5.1f}%, "
              f"largest point {getattr(r, 'line_err_largest_pct', np.nan):+.1f}%")
    print(f"softmax and elementwise priced by {'curves' if use_curves else 'lines'}")
    if len(HM):
        print(f'mm held-out token counts: {rms(HM.err_pct):.1f}% RMS, worst {HM.err_pct.abs().max():.1f}%')
    if len(LOO):
        print(f'mm by model: {LOO.rms_pct.min():.1f}-{LOO.rms_pct.max():.1f}% RMS on the held-out '
              f'model\'s shapes')
    print(f'host_wait_w {host_wait_w:.2f} W; heat {heat:+.3f} W per C')
    print(f'\nENERGY FIT DONE in {(time.time() - t_start) / 60:.1f} min; outputs in {a.out}')


if __name__ == '__main__':
    main()
