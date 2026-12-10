"""
A100 against another card (bash hpc/run.sh newcard): one table for the paper (CPU only, reads
files).

    python hpc/card_report.py --manifest NEWCARD_DIR/manifest.csv --out DIR

manifest.csv (written by run.sh newcard), one row per simulated trace folder:
    model, set (fit = the five LLMs the time factors and energy GEMMs are fitted on, scored
    leave-one-out; unseen = models nothing was fitted on), card, variant, compare_dir
Variants:
    a100        the A100 result of the same model with the A100's own model, for reference
    recal       this card's own time factors (calibrate) and energy model (bench + fit)
    zeroshot    the A100's frozen time factors and energy model, applied to this card's runs as
                they are: what you get without recalibrating
    split       this card's time factors with the A100's energy model (SPLIT_VARIANT=1): which
                half, time or energy, fails to carry over
    energaizer  this card's time factors with EnergAIzer's energies (A100-PCIe tables)

Per model, variant and phase (steps with prefill, decode-only steps, and both): energy above idle,
the simulator on the real steps against the real card, summed over the conditions, as
energy_report.py's verdict; and the mean wall-time error over the conditions (the simulator on
its own clock). VERDICT per variant: the phase checks within +-5%.
Writes card_compare.csv, card_summary.csv and card_compare.png into --out. The log ends with
CARD REPORT DONE.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402
import energy_report as er                                 # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

TOL = er.TOL_PCT
ORDER = ('a100', 'recal', 'zeroshot', 'split', 'energaizer')
LABEL = dict(a100='A100, its own model',
             recal='this card, its own model',
             zeroshot='this card, the A100 model (not recalibrated)',
             split='this card, own times + A100 energies',
             energaizer='this card, own times + EnergAIzer energies')


def trace_rows(r):
    """Rows (model, variant, phase, real J, simulated J, error %) for one manifest row."""
    d = r.compare_dir
    T = er.phase_table(d)
    if T.empty:
        return []
    tot = er.totals(T)
    if tot.empty or not {'real', 'same_steps'} <= set(tot.columns):
        return []
    base = dict(model=r.model, set=r.set, card=r.card, variant=r.variant)
    out = [dict(base, phase=t.phase, real_j=float(t.real), sim_j=float(t.same_steps),
                err_pct=float(t.err_same_steps_pct)) for t in tot.itertuples()]
    real, sim = float(tot.real.sum()), float(tot.same_steps.sum())
    out.append(dict(base, phase='all', real_j=real, sim_j=sim, err_pct=100 * (sim / real - 1)))
    S = er.read_csv(os.path.join(d, 'summary.csv'))
    wall = np.nan
    if S is not None and 'wall_ratio_sim_over_real' in S.columns:
        w = S[S.run == 1] if 'run' in S.columns else S
        wall = float(100 * np.mean(np.abs(w.wall_ratio_sim_over_real.to_numpy(float) - 1)))
    for o in out:
        o['wall_err_pct'] = wall
    return out


def plot(R, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    shown = [v for v in ('a100', 'recal', 'zeroshot') if v in set(R.variant)]
    models = list(dict.fromkeys(R.sort_values(['set', 'model']).model))
    fig, axes = plt.subplots(1, 2, figsize=(max(10, 1.1 * len(models) + 4), 4.8), sharey=True)
    width = 0.8 / max(len(shown), 1)
    for ax, phase in zip(axes, er.PHASES):
        sub = R[R.phase == phase]
        for k, v in enumerate(shown):
            vals = [float(sub[(sub.model == m) & (sub.variant == v)].err_pct.mean())
                    if len(sub[(sub.model == m) & (sub.variant == v)]) else np.nan for m in models]
            ax.bar(np.arange(len(models)) + (k - (len(shown) - 1) / 2) * width, vals, width,
                   label=LABEL[v])
        for y in (-TOL, TOL):
            ax.axhline(y, color='0.5', lw=0.8, ls='--')
        ax.axhline(0, color='0.2', lw=0.8)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=8)
        ax.set_title(f'steps {phase}' if phase == 'with prefill' else f'{phase} steps')
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('energy above idle, simulated vs real (%)')
    axes[0].legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = pd.read_csv(a.manifest)
    pc.banner(f'Manifest: {len(M)} trace folders, cards {sorted(set(M.card))}, '
              f'variants {sorted(set(M.variant))}')
    rows, missing = [], []
    for r in M.itertuples():
        got = trace_rows(r) if os.path.isdir(str(r.compare_dir)) else []
        if not got:
            missing.append(f'{r.model} / {r.variant}: no results in {r.compare_dir}')
        rows += got
    if not rows:
        print('nothing to compare: read the simulate logs')
        for msg in missing:
            print('PROBLEM:', msg)
        print('\nCARD REPORT DONE')
        return
    R = pd.DataFrame(rows)
    R['ok'] = R.err_pct.abs() <= TOL
    R.to_csv(os.path.join(a.out, 'card_compare.csv'), index=False)

    for phase in (*er.PHASES, 'all'):
        W = R[R.phase == phase].pivot_table(index=['set', 'model'], columns='variant',
                                            values='err_pct')
        W = W[[v for v in ORDER if v in W.columns]]
        pc.banner(f'Energy above idle, {phase}: simulated (real steps) vs real, error %')
        pc.show(W, digits=1)
    Wt = R[R.phase == 'all'].pivot_table(index=['set', 'model'], columns='variant',
                                         values='wall_err_pct')
    pc.banner('Wall time: mean |simulated / real - 1| over the conditions, % (own clock)')
    pc.show(Wt[[v for v in ORDER if v in Wt.columns]], digits=1)

    P = R[R.phase.isin(er.PHASES)]
    S = P.groupby(['variant', 'set']).agg(
        checks=('ok', 'size'), passed=('ok', 'sum'),
        worst_pct=('err_pct', lambda e: float(e.abs().max())),
        mean_abs_pct=('err_pct', lambda e: float(e.abs().mean())),
        wall_err_pct=('wall_err_pct', 'mean')).reset_index()
    S.to_csv(os.path.join(a.out, 'card_summary.csv'), index=False)
    pc.banner('Summary per variant and model set (phase checks: within +-5%)')
    pc.show(S, digits=1)
    try:
        plot(R, os.path.join(a.out, 'card_compare.png'))
        print(f"\nfigure: {os.path.join(a.out, 'card_compare.png')}")
    except Exception as exc:
        print(f'figure not drawn ({type(exc).__name__}: {exc})')

    pc.banner('VERDICT (energy above idle per phase, summed over the conditions, real steps)')
    for v in ORDER:
        sub = P[P.variant == v]
        if not len(sub):
            continue
        print(f"{LABEL[v]:48s} {int(sub.ok.sum()):2d} of {len(sub):2d} phase checks within "
              f"+-{TOL:.0f}%; worst {sub.err_pct.abs().max():.1f}%, mean |error| "
              f"{sub.err_pct.abs().mean():.1f}%, wall {sub.wall_err_pct.mean():.1f}%")
    rec = P[P.variant == 'recal']
    if len(rec):
        print('this card with its own model:', 'HOLDS' if rec.ok.all() else 'DOES NOT HOLD')
    for msg in missing:
        print('PROBLEM:', msg)
    print(f'\nCARD REPORT DONE; tables in {a.out}')


if __name__ == '__main__':
    main()
