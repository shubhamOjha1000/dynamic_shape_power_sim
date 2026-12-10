"""
The clock sweep's rule (CPU, run by bash hpc/run.sh freq): every clock predicted from the OTHER
clocks only. It answers whether a few calibrated clocks cover the ones in between.

    python hpc/freq_rule.py --sweep-dir DIR

For each target clock named by DIR/manifest.csv (rows with variant 'rule'):
  bench     the other clocks' benches combined into one: each point's energy and kernel time
            (median over rounds) interpolated linearly in MHz between the two nearest other
            clocks; outside them, the line through the two nearest. The gap and heat tests are
            copied from the nearest clock. Written to DIR/rule/<tag>/bench.
  fit       hpc/energy_fit.py on that bench, exactly as for a measured one: rule_card.csv,
            rule_loo_<model>.csv and their curves, in DIR/rule/<tag>/fit.
  factors   each model's kernel-time correction interpolated the same way per pass kind and
            kernel class, from calibrate.py's loo_factors_<model>.csv at the other clocks
            (fitted without that model). Written to DIR/rule/<tag>/rule_factors_<model>.csv.
  check     where the target clock has its own bench: the interpolated points against it, per
            class the median and the energy-weighted error. Written to
            DIR/rule/<tag>/rule_points_check.csv, so the rule is judged kernel by kernel as well
            as on whole traces.
The log ends with FREQ RULE DONE.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

HPC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HPC_DIR)
import ps_common as pc                                     # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

POINT_NUM = ('dyn_mj', 'kernel_us', 'wall_us')
FACTOR_FIXED = ('overhead_ms', 'floor_ms', 'gemm_mj_per_gb', 'broken_w')


def at(xs, ys, x):
    """Linear in MHz through (xs, ys); outside them, the line through the two nearest."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if len(xs) == 0:
        return float('nan')
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    if len(xs) == 1:
        return float(ys[0])
    if xs[0] <= x <= xs[-1]:
        return float(np.interp(x, xs, ys))
    i, j = (0, 1) if x < xs[0] else (-2, -1)
    return float(ys[i] + (ys[j] - ys[i]) * (x - xs[i]) / (xs[j] - xs[i]))


def bench_medians(bench_dir):
    """(first row per key, medians of POINT_NUM per key) of one bench's points.csv."""
    P = pd.read_csv(os.path.join(bench_dir, 'points.csv'))
    if 'error' in P.columns:
        P = P[P.error.isna()]
    P = P[P.dyn_mj.notna()]
    return P.groupby('key').first(), P.groupby('key')[list(POINT_NUM)].median()


def rule_bench(sources, mhz, out):
    """A bench at `mhz` interpolated from sources [(MHz, bench dir)] (the other clocks)."""
    meds = {m: bench_medians(b) for m, b in sources}
    near_m, near_b = min(sources, key=lambda s: abs(s[0] - mhz))
    keys = sorted(set().union(*[set(med.index) for _first, med in meds.values()]))
    rows = []
    for k in keys:
        have = [m for m, _b in sources if k in meds[m][1].index]
        base_m = min(have, key=lambda m: abs(m - mhz))
        r = dict(meds[base_m][0].loc[k].to_dict(), key=k, round=1, sm_mhz=float(mhz),
                 source=f'rule: {mhz} MHz from {sorted(have)}')
        for c in POINT_NUM:
            r[c] = at(have, [float(meds[m][1].loc[k, c]) for m in have], mhz)
        rows.append(r)
    R = pd.DataFrame(rows).drop(columns=['error'], errors='ignore')
    os.makedirs(out, exist_ok=True)
    R.to_csv(os.path.join(out, 'points.csv'), index=False)
    for name in ('gap.csv', 'thermal.csv'):
        src = os.path.join(near_b, name)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(out, name))
    card = {}
    cj = os.path.join(near_b, 'card.json')
    if os.path.isfile(cj):
        with open(cj) as f:
            card = json.load(f)
    card.update(rule=True, target_mhz=mhz, from_mhz=sorted(m for m, _b in sources),
                gap_and_heat_from_mhz=near_m)
    with open(os.path.join(out, 'card.json'), 'w') as f:
        json.dump(card, f, indent=2, default=str)
    return R


def rule_factors(sources, mhz, slug):
    """A model's time correction at `mhz` from sources [(MHz, calibrate dir)]: its leave-one-out
    file there (else the card's), per pass kind and class, and the fixed numbers."""
    frames = []
    for m, cdir in sources:
        for name in (f'loo_factors_{slug}.csv', 'card_factors.csv'):
            p = os.path.join(cdir, name)
            if os.path.isfile(p):
                frames.append((m, pd.read_csv(p), name))
                break
    if not frames:
        return None
    near = min(frames, key=lambda t: abs(t[0] - mhz))
    out = near[1].copy()
    for i, r in out.iterrows():
        have = []
        for m, d, _n in frames:
            s = d[(d.kind == r['kind']) & (d.kernel_class == r['kernel_class'])]
            if len(s) and pd.notna(s.time_factor.iloc[0]):
                have.append((m, float(s.time_factor.iloc[0])))
        if have:
            out.at[i, 'time_factor'] = max(at([m for m, _v in have], [v for _m, v in have], mhz), 0.0)
    for c in FACTOR_FIXED:
        if c in out.columns:
            have = [(m, float(d[c].iloc[0])) for m, d, _n in frames if c in d.columns]
            out[c] = max(at([m for m, _v in have], [v for _m, v in have], mhz), 0.0)
    out['fit'] = f'rule: {mhz} MHz from ' + ', '.join(f'{m} ({n})' for m, _d, n in frames)
    return out


def check_points(R, own_bench, mhz):
    """The interpolated points against the clock's own bench (median over rounds)."""
    _first, med = bench_medians(own_bench)
    C = R.set_index('key')[['cls', 'gb', 'dyn_mj']].join(med[['dyn_mj']].rename(
        columns={'dyn_mj': 'own_mj'}), how='inner')
    C = C[C.own_mj > 0]
    C['err_pct'] = 100 * (C.dyn_mj / C.own_mj - 1)
    rows = []
    for cls, g in C.groupby('cls'):
        rows.append(dict(mhz=mhz, cls=cls, points=len(g),
                         median_abs_err_pct=float(g.err_pct.abs().median()),
                         energy_weighted_err_pct=float(100 * (g.dyn_mj - g.own_mj).abs().sum()
                                                       / g.own_mj.sum()),
                         worst_pct=float(g.err_pct.iloc[int(np.argmax(g.err_pct.abs().to_numpy()))])))
    return C.reset_index(), pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sweep-dir', required=True)
    a = p.parse_args()
    sw = os.path.abspath(a.sweep_dir)
    pc.enter_repo()
    man = pd.read_csv(os.path.join(sw, 'manifest.csv'))
    clocks = man[man.tag != 'boost'][['tag', 'mhz']].drop_duplicates()
    benches = [(int(r.mhz), os.path.join(sw, r.tag, 'bench')) for r in clocks.itertuples()
               if os.path.isfile(os.path.join(sw, r.tag, 'bench', 'points.csv'))]
    cals = [(int(r.mhz), os.path.join(sw, r.tag, 'cal')) for r in clocks.itertuples()
            if os.path.isdir(os.path.join(sw, r.tag, 'cal'))]
    pc.banner('Clocks with a finished bench / a calibration')
    print('bench:', [m for m, _b in benches] or 'none')
    print('calibrate:', [m for m, _c in cals] or 'none')
    rules = man[man.variant == 'rule']
    problems, checks = [], []
    for (tag, mhz), g in rules.groupby(['tag', 'mhz']):
        mhz = int(mhz)
        pc.banner(f'{tag}: {mhz} MHz from the other clocks')
        rdir = os.path.join(sw, 'rule', tag)
        src_b = [(m, b) for m, b in benches if m != mhz]
        src_c = [(m, c) for m, c in cals if m != mhz]
        if not src_b:
            problems.append(f'{tag}: no other clock has a bench')
            continue
        R = rule_bench(src_b, mhz, os.path.join(rdir, 'bench'))
        print(f'bench: {R.key.nunique()} points from {[m for m, _b in src_b]} MHz')
        own = os.path.join(sw, tag, 'bench')
        if tag != 'boost' and os.path.isfile(os.path.join(own, 'points.csv')):
            C, Csum = check_points(R, own, mhz)
            C.to_csv(os.path.join(rdir, 'rule_points_check.csv'), index=False)
            pc.show(Csum, 'interpolated points vs this clock\'s own bench (error %)', digits=1)
            checks.append(Csum.assign(tag=tag))
        fdir = os.path.join(rdir, 'fit')
        cmd = [sys.executable, '-u', os.path.join(HPC_DIR, 'energy_fit.py'),
               '--bench-dir', os.path.join(rdir, 'bench'), '--out', fdir, '--prefix', 'rule',
               '--runs-dir', '', '--art-dir', '', '--cal-dir', '']
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=pc.REPO_DIR)
        log = (r.stdout + r.stderr).strip()
        with open(os.path.join(rdir, 'energy_fit.log'), 'w') as f:
            f.write(log)
        tail = log[max(0, log.rfind('RESULT') - 110):] if 'RESULT' in log else log[-2500:]
        print(tail)
        if r.returncode != 0:
            problems.append(f'{tag}: energy_fit failed (read {rdir}/energy_fit.log)')
        for row in g.itertuples():
            F = rule_factors(src_c, mhz, row.model)
            if F is None:
                problems.append(f'{tag} {row.model}: no calibration at another clock')
                continue
            os.makedirs(os.path.dirname(row.factors), exist_ok=True)
            F.to_csv(row.factors, index=False)
            print(f"{row.model}: time factors from {[m for m, _c in src_c]} MHz -> {row.factors}")
            for path in (row.factors, row.energy):
                if not os.path.isfile(path):
                    problems.append(f'{tag} {row.model}: {path} was not written')
    if checks:
        CK = pd.concat(checks, ignore_index=True)
        CK.to_csv(os.path.join(sw, 'rule', 'rule_points_check_summary.csv'), index=False)
        pc.banner('Rule, kernel by kernel: interpolated points vs each clock\'s own bench')
        pc.show(CK.pivot_table(index='tag', columns='cls', values='energy_weighted_err_pct'),
                'energy-weighted error %', digits=1)
    for msg in problems:
        print('PROBLEM:', msg)
    print('\nFREQ RULE DONE')


if __name__ == '__main__':
    main()
