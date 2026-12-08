"""
Stages 1 and 3 of the tiling test (CPU): is EnergAIzer's choice of kernel (its "tiling") the main
reason its decode GEMM energies scatter (64-136 mJ per GB of weights by shape), or is it how its
table was measured?

    python hpc/tiling_check.py --out DIR [--bench BENCH_DIR] [RUN_DIR ...]
    (via: bash hpc/run.sh tiling           GPU bench, then this with --bench
          bash hpc/run.sh tiling-check [BENCH_DIR]   this alone)

What EnergAIzer does (gee/estimator/GemmLikeEstimator.py): boosted decision trees on log2(batch,
M, N, K) predict a kernel configuration (tiles, GEMV or not, stages, threads; split-K from a
second tree). If the exact (batch, M, N, K) is in its table, the measured row is returned and the
prediction is never used. Otherwise up to 20 rows of the predicted configuration are fitted for
time and power. `predict(..., kernel_info_provided=...)` forces the configuration. Its table comes
from cublasGemmEx with M/N/K as cuBLAS m/n/k, a sync after every call, and the same matrices on
every call (no cache flush).

STAGE 1 (EnergAIzer and its table only)
  1a  every decode GEMM shape of the given runs (one token), in the order the simulator sends it
      (M = tokens) and swapped (M = output size, the order cuBLAS gets in the model): exact table
      row or not, the predicted kernel, the rows it copied, the price
  1b  each shape re-priced with every kernel configuration the table uses for one-token GEMMs,
      forced: the spread is the most tiling can move that shape
  1c  hold-out: 5 folds over the table's own one-token rows; each fold rebuilds EnergAIzer without
      its rows and predicts them. Errors with the right kernel vs a wrong one, inside EnergAIzer's
      own data (no card difference)
  1d  the table's measured one-token rows: energy per GB against size (the 40 MB L2), kernel and
      speed (above the table card's 1555 GB/s = some bytes came from the cache)
STAGE 3 (with --bench, the GPU measurements of hpc/gemm_bench.py)
  each shape re-priced with the kernel the model's call (step D) really ran, forced; then an error
  budget: EnergAIzer -> right kernel (tiling) -> A (card, and EnergAIzer's fit) -> B (cache reuse)
  -> C (waits) -> D (the model's call, the truth). Rule fixed in advance: tiling is the main cause
  if the right kernel removes at least half of the bytes-weighted error.

Writes into --out: stage1_shapes.csv, stage1_sweep.csv, stage1_holdout.csv, stage1_lut_rows.csv,
and with --bench stage3_shapes.csv, stage3_models.csv.
"""

import argparse
import ast
import os
import re
import shutil
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ps_common as pc                                     # noqa: E402
import qwen3_run as qr                                     # noqa: E402
import calibrate as cal                                    # noqa: E402

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

FREQ = 900
SMALL_M = 16              # a "one-token" table row: min(M, N) <= this, batch 1
OVERHEAD_MS = 0.0205      # EnergAIzer's per-call overhead (calibrate, from its own prices)
PCIE_GBPS = 1555.0        # the table card's memory bandwidth
SWEEP_MAX = 40            # kernel configurations tried per shape in 1b
FOLDS = 5
HOLDOUT_MAX = 400         # table rows held out in 1c, at most
PREFILL_TOKENS = 1000
PREFILL_SHAPES = ((5120, 5120), (17408, 5120), (5120, 17408))
FIELDS14 = ['block_tile_M', 'block_tile_N', 'block_tile_K', 'warp_tile_M', 'warp_tile_N',
            'warp_tile_K', 'math_inst_M', 'math_inst_N', 'math_inst_K', 'gemv',
            'use_cuda_core_only', 'multistageK', 'threads', 'max_concurrent_block']
QKEYS = ['batch', 'dimM', 'dimN', 'dimK', 'precM', 'precA', 'useTensorCore']
SUMMARY = []


def say(line):
    print(line)
    SUMMARY.append(line)


def section(title, fn, *args):
    pc.banner(title)
    t0 = time.time()
    try:
        out = fn(*args)
        print(f'[{title.split(":")[0]}: {time.time() - t0:.0f} s]', flush=True)
        return out
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        say(f'SECTION FAILED: {title} (traceback above; the rest still runs)')
        return None


def py(v):
    return v.item() if hasattr(v, 'item') else v


def same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def scalar(x):
    from dynshape.predictor import _scalar
    return _scalar(x)


def cfg_label(d):
    if d is None:
        return ''
    g = lambda f: py(d.get(f)) if hasattr(d, 'get') else None           # noqa: E731
    tag = ('gemv ' if g('gemv') in (True, 1, 1.0, 'True') else '') + \
          ('cuda-core ' if g('use_cuda_core_only') in (True, 1, 1.0, 'True') else '')
    return (f"{tag}{g('block_tile_M')}x{g('block_tile_N')}x{g('block_tile_K')} "
            f"w{g('warp_tile_M')}x{g('warp_tile_N')} s{g('multistageK')} t{g('threads')}")


def family(name):
    """A short kernel family label from a cuBLAS kernel name."""
    n = str(name)
    m = re.search(r'gemv\w*', n, re.I)
    if m:
        return m.group(0)[:40]
    base = re.split(r'[<(]', n)[0][:48]
    t = re.search(r'\d+x\d+(?:_\d+x\d+)?', n)
    return base + (f' {t.group(0)}' if t and t.group(0) not in base else '')


def operand_gb(df):
    M, N, K = (df[c].astype(float) for c in ('dimM', 'dimN', 'dimK'))
    return 2.0 * df['batch'].astype(float) * (M * K + K * N + M * N) / 1e9


# ============================================================================ EnergAIzer's insides

class Gemm:
    """EnergAIzer's GEMM estimator, its bf16 tensor-core table and its kernel fields."""

    def __init__(self, gee, idle_w):
        self.gee, self.idle_w = gee, idle_w
        self.ge = gee.backend.estimator.gemm_estimator
        keys = [k for k in self.ge.model_database
                if isinstance(k, tuple) and k[0] == 'gemm' and 'tc' in k and 'bf16' in str(k[-1])]
        if not keys:
            raise SystemExit(f'no bf16 tensor-core GEMM table among {list(self.ge.model_database)}')
        self.key = keys[0]
        self.lut = self.ge.model_database[self.key][self.ge.model_database_main_id[self.key]]
        self.fields = [f for f in getattr(self.ge, 'fields', FIELDS14) if f in self.lut.columns]
        self.f13 = [f for f in self.fields if f != 'max_concurrent_block']
        lut = self.lut
        self.small = lut[(lut['batch'] == 1) &
                         (np.minimum(lut['dimM'], lut['dimN']) <= SMALL_M)].copy()
        self.parser = next((v for v in vars(self.ge).values()
                            if 'parser' in type(v).__name__.lower()), None)

    def mj(self, t_ms, e_j):
        return 1000.0 * e_j - self.idle_w * t_ms

    def exact(self, q):
        L = self.lut
        return L[(L['batch'] == q['batch']) & (L['dimM'] == q['dimM']) &
                 (L['dimN'] == q['dimN']) & (L['dimK'] == q['dimK'])]

    def predicted(self, q, ge=None):
        """(kernel fields EnergAIzer predicts, its reference flag and rows)."""
        ge = ge or self.ge
        qq = {k: py(v) for k, v in q.items()}
        ge.predict_kernel(qq, 'gemm')
        cfg = {f: qq.get(f) for f in self.fields}
        cfg['splitK'] = qq.get('splitK')
        try:
            flag, ref = ge.get_references(dict(qq), 'gemm', condition_subset=self.f13)
        except Exception as exc:
            flag, ref = f'error {type(exc).__name__}', None
        return cfg, flag, ref

    def price(self, q, cfg=None, ge=None):
        """(time ms, energy J) from the GEMM estimator, the kernel forced if cfg is given."""
        ge = ge or self.ge
        kw = dict(condition_subset=self.f13)
        if cfg is not None:
            kw['kernel_info_provided'] = {f: py(cfg[f]) for f in self.fields}
        t, _p, e = ge.predict({k: py(v) for k, v in q.items()}, 'gemm', FREQ, **kw)
        return scalar(t), scalar(e)

    def configs(self):
        """Kernel configurations of the one-token table rows, most frequent first."""
        if not self.fields:
            return []
        g = self.small.groupby(self.fields, dropna=False).size().sort_values(ascending=False)
        return [dict(zip(self.fields, idx if isinstance(idx, tuple) else (idx,)))
                for idx in g.index[:SWEEP_MAX]]

    def config_for_kernel(self, name, grid, block, q):
        """EnergAIzer's fields for a kernel the GPU really ran: from a table row with the same
        kernel name, else from EnergAIzer's own parser of the name."""
        if not isinstance(name, str) or not name:
            return None, 'no kernel recorded'
        if 'kernel_name' in self.lut.columns:
            hit = self.lut[self.lut['kernel_name'].astype(str) == name]
            if len(hit):
                return {f: py(hit.iloc[0][f]) for f in self.fields}, 'in the table'
        if self.parser is None:
            return None, 'not in the table; no parser found'
        try:
            def tup(s):
                v = ast.literal_eval(str(s))
                return str(tuple(v)) if isinstance(v, (list, tuple)) else str(v)
            pq = {k: py(q[k]) for k in QKEYS if k in q}
            pq.update(kernel_name=name, grid_size=tup(grid), block_size=tup(block))
            parsed = self.parser.parse(pq, 'gemm')
            cfg = {f: py(parsed[f]) for f in self.fields if f in parsed}
        except Exception as exc:
            return None, f'not in the table; parser failed ({type(exc).__name__})'
        if 'max_concurrent_block' in self.fields and 'max_concurrent_block' not in cfg:
            m = self.small
            for f in self.f13:
                if f in cfg:
                    m = m[m[f].astype(str) == str(cfg[f])]
            cfg['max_concurrent_block'] = py(m['max_concurrent_block'].iloc[0]) if len(m) else \
                py(self.lut['max_concurrent_block'].median())
        missing = [f for f in self.fields if f not in cfg]
        if missing:
            return None, f'not in the table; parser gave no {missing[:3]}'
        return cfg, 'not in the table; parsed from the name'


# ============================================================================ the shapes

def decode_queries(run_dirs):
    """{(N, K): dict(q, op, per_pass={model: count})} for every one-token GEMM of the runs."""
    from dynshape import Piece
    from dynshape.mixed import build_iteration_kernels_tagged
    shapes = {}
    for d in run_dirs:
        m = pc.load_measurements(d)
        shape = m['shape']
        rw, xs, _labels = qr.llm_templates(shape, m['settings']['EXTRAS'])
        piece = Piece(kind='decode', request_id=0, tokens=1, context=512)
        for (q, op), _tag in build_iteration_kernels_tagged(rw, [piece], fuse_linear=False,
                                                            extras=xs):
            if pc._entry_class(q, op) != 'mm':
                continue
            key = (int(q['dimN']), int(q['dimK']))
            s = shapes.setdefault(key, dict(q=dict(q), op=tuple(op), per_pass={}))
            s['per_pass'][shape.name] = s['per_pass'].get(shape.name, 0) + 1
    return shapes


def swapped(q):
    s = dict(q)
    s['dimM'], s['dimN'] = q['dimN'], q['dimM']
    return s


# ============================================================================ stage 1

def stage1ab(G, shapes, out):
    configs = G.configs()
    print(f'{len(G.lut)} rows in the bf16 GEMM table, {len(G.small)} of them one-token '
          f'(batch 1, min(M, N) <= {SMALL_M}); {len(configs)} kernel configurations among those '
          f'tried in 1b. Kernel fields: {", ".join(G.fields)}')
    rows, sweep = [], []
    for (N, K), s in sorted(shapes.items(), key=lambda kv: kv[0][0] * kv[0][1]):
        gb = 2.0 * N * K / 1e9
        for orient, q in (('as sent (M = 1 token)', s['q']), ('swapped (M = N)', swapped(s['q']))):
            ex = G.exact(q)
            cfg, flag, ref = G.predicted(q)
            try:
                if orient.startswith('as sent'):
                    t, _p, e = G.gee.predict(s['q'], s['op'])        # exactly what the simulator got
                else:
                    t, e = G.price(q)
            except Exception as exc:
                t = e = np.nan
                print(f'  {N}x{K} {orient}: no price ({type(exc).__name__})')
            mj = G.mj(t, e)
            vals = []
            if len(ex) == 0:
                for c in configs:
                    try:
                        tc, ec = G.price(q, c)
                        v = G.mj(tc, ec) / gb
                    except Exception:
                        v = np.nan
                    vals.append(v)
                    sweep.append(dict(N=N, K=K, orient=orient, config=cfg_label(c),
                                      mj_per_gb=v))
            vals = np.array([v for v in vals if np.isfinite(v)])
            rr = {}
            if ref is not None and len(ref):
                rgb = operand_gb(ref)
                rmj = 1000.0 * ref['energy'].astype(float) - G.idle_w * ref['time'].astype(float)
                rr = dict(ref_rows=len(ref),
                          ref_shapes=', '.join(f'{int(a)}x{int(b)}x{int(c)}' for a, b, c in
                                               ref[['dimM', 'dimN', 'dimK']].values[:3]),
                          ref_kernels=' | '.join(sorted(set(ref['kernel_name'].astype(str)))[:2])
                          if 'kernel_name' in ref.columns else '',
                          ref_mj_per_gb=float(np.median(rmj / rgb)))
            rows.append(dict(N=N, K=K, weights_mb=1000 * gb,
                             models=' '.join(f'{m}x{c}' for m, c in s['per_pass'].items()),
                             per_pass=sum(s['per_pass'].values()), orient=orient,
                             exact_row=len(ex) > 0,
                             exact_kernel=str(ex['kernel_name'].iloc[0]) if len(ex) and
                             'kernel_name' in ex.columns else '',
                             predicted=cfg_label(cfg), splitK=cfg.get('splitK'), ref_flag=flag,
                             energaizer_us=1000 * t, w_above_idle=mj / t if t else np.nan,
                             mj_per_gb=mj / gb, sweep_n=len(vals),
                             sweep_min=vals.min() if len(vals) else np.nan,
                             sweep_max=vals.max() if len(vals) else np.nan, **rr))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, 'stage1_shapes.csv'), index=False)
    pd.DataFrame(sweep).to_csv(os.path.join(out, 'stage1_sweep.csv'), index=False)
    print('\n1a/1b. exact_row: the measured row is returned and the predicted kernel is never '
          'used. sweep: mJ/GB with each table kernel forced (the most tiling can move it).')
    cols = ['N', 'K', 'weights_mb', 'orient', 'exact_row', 'predicted', 'ref_flag', 'ref_rows',
            'energaizer_us', 'mj_per_gb', 'sweep_min', 'sweep_max', 'ref_mj_per_gb']
    pc.show(R[[c for c in cols if c in R.columns]], digits=1)
    with pd.option_context('display.max_colwidth', 80):
        pc.show(R[['N', 'K', 'orient', 'exact_kernel', 'ref_shapes', 'ref_kernels']]
                if 'ref_shapes' in R.columns else R[['N', 'K', 'orient', 'exact_kernel']],
                'the measured rows behind each price')
    sent = R[R.orient.str.startswith('as sent')]
    swp = R[R.orient.str.startswith('swapped')]
    say(f'1a: {int(sent.exact_row.sum())} of {len(sent)} decode shapes are exact table rows as '
        f'sent (tile never used), {int(swp.exact_row.sum())} when M and N are swapped')
    say(f'1a: EnergAIzer mJ/GB as sent {sent.mj_per_gb.min():.0f}-{sent.mj_per_gb.max():.0f}, '
        f'swapped {swp.mj_per_gb.min():.0f}-{swp.mj_per_gb.max():.0f}')
    rng_ = (sent.sweep_max - sent.sweep_min) / sent.mj_per_gb.abs()
    if rng_.notna().any():
        say(f'1b: forcing other kernels moves a non-exact shape by a median {100 * rng_.median():.0f}% '
            f'(max {100 * rng_.max():.0f}%) of its price, as sent')
    return R


def holdout(G, root, out):
    from dynshape.energaizer import ArtifactPaths, build_estimator, locate_artifact, required_luts
    paths = locate_artifact(root)
    keys = G.small[['batch', 'dimM', 'dimN', 'dimK']].drop_duplicates()
    if len(keys) > HOLDOUT_MAX:
        keys = keys.sample(HOLDOUT_MAX, random_state=0)
    keys = keys.reset_index(drop=True)
    fold = np.random.default_rng(0).permutation(np.arange(len(keys)) % FOLDS)
    gemm_files = [n for n in required_luts(paths.lut_yaml)
                  if 'gemm' in n.lower() and 'bf16bf16' in n.lower()]
    print(f'{len(keys)} one-token shapes held out over {FOLDS} folds; their rows are removed from '
          f'{gemm_files}')
    dims = ['batch', 'dimM', 'dimN', 'dimK']
    rows = []
    for f in range(FOLDS):
        t0 = time.time()
        hold = keys[fold == f]
        tmp = tempfile.mkdtemp(prefix='lut_fold_')
        try:
            removed = 0
            for name in os.listdir(paths.lut_dir):
                src, dst = os.path.join(paths.lut_dir, name), os.path.join(tmp, name)
                if name in gemm_files:
                    df = pd.read_csv(src)
                    if set(dims) <= set(df.columns):
                        mk = df[dims].merge(hold.assign(_h=1), how='left', on=dims)['_h']
                        keep = mk.isna().to_numpy()
                        removed += int((~keep).sum())
                        df[keep].to_csv(dst, index=False)
                        continue
                os.symlink(os.path.realpath(src), dst)
            g2 = build_estimator(ArtifactPaths(root=paths.root, gpu_yaml=paths.gpu_yaml,
                                               lut_yaml=paths.lut_yaml, lut_dir=tmp)).gemm_estimator
            sub = G.small.merge(hold, on=dims).drop_duplicates(dims)
            for _, row in sub.iterrows():
                q = {k: py(row[k]) for k in QKEYS}
                true = {f: row[f] for f in G.fields}
                try:
                    cfg, flag, _ref = G.predicted(q, ge=g2)
                    t, e = G.price(q, ge=g2)
                except Exception as exc:
                    rows.append(dict(fold=f, **{k: q[k] for k in dims}, error=type(exc).__name__))
                    continue
                right = all(same(cfg.get(k), true[k]) for k in G.f13)
                gb = 2.0 * (q['dimM'] * q['dimK'] + q['dimK'] * q['dimN'] + q['dimM'] * q['dimN']) \
                    * q['batch'] / 1e9
                true_mj = G.mj(float(row['time']), float(row['energy']))
                rows.append(dict(fold=f, **{k: q[k] for k in dims}, op_gb=gb,
                                 kernel=str(row.get('kernel_name', '')),
                                 true_cfg=cfg_label(true), pred_cfg=cfg_label(cfg),
                                 right_kernel=right, ref_flag=flag,
                                 true_us=1000 * float(row['time']), pred_us=1000 * t,
                                 true_mj_per_gb=true_mj / gb, pred_mj_per_gb=G.mj(t, e) / gb,
                                 err_energy_pct=100 * (G.mj(t, e) / true_mj - 1)
                                 if true_mj > 0 else np.nan,
                                 err_time_pct=100 * (t / float(row['time']) - 1)))
            print(f'fold {f + 1}: {len(hold)} shapes held out ({removed} table rows removed), '
                  f'{len(sub)} predicted   [{time.time() - t0:.0f} s]', flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    H = pd.DataFrame(rows)
    H.to_csv(os.path.join(out, 'stage1_holdout.csv'), index=False)
    if 'right_kernel' not in H.columns or H.right_kernel.isna().all():
        say('1c: no held-out row could be predicted')
        return H
    H = H[H.right_kernel.notna()]
    leak = (H.ref_flag == 'exact').sum()
    if leak:
        print(f'{leak} held-out rows still found an exact row (a duplicate elsewhere); left out')
        H = H[H.ref_flag != 'exact']
    H['abs_err'] = H.err_energy_pct.abs()
    g = H.groupby('right_kernel').agg(rows=('abs_err', 'size'),
                                      median_abs_energy_err_pct=('abs_err', 'median'),
                                      median_abs_time_err_pct=('err_time_pct',
                                                               lambda s: s.abs().median()))
    pc.show(g.reset_index(), '1c: held-out one-token rows, by whether the kernel was predicted '
            'right', digits=1)
    wrong_share = H.loc[~H.right_kernel.astype(bool), 'abs_err'].sum() / H.abs_err.sum()
    say(f'1c: kernel predicted right for {100 * H.right_kernel.astype(bool).mean():.0f}% of '
        f'{len(H)} held-out one-token rows; median energy error {H.abs_err.median():.0f}%; '
        f'wrong-kernel rows carry {100 * wrong_share:.0f}% of the total energy error')
    return H


def lut_rows(G, out):
    L = G.small.copy()
    L['op_mb'] = 1000 * operand_gb(L)
    L['mj_per_gb'] = (1000.0 * L['energy'].astype(float) - G.idle_w * L['time'].astype(float)) \
        / (L['op_mb'] / 1000)
    L['gb_per_s'] = (L['op_mb'] / 1000) / (L['time'].astype(float) / 1000)
    work = (L['time'].astype(float) - OVERHEAD_MS).clip(lower=1e-6)
    L['gb_per_s_after_overhead'] = (L['op_mb'] / 1000) / (work / 1000)
    L['above_card_peak'] = L.gb_per_s_after_overhead > PCIE_GBPS
    L['small_side'] = np.where(L['dimM'] <= SMALL_M, 'M small', 'N small')
    L['family'] = L['kernel_name'].map(family) if 'kernel_name' in L.columns else ''
    L['size_bin'] = pd.cut(L.op_mb, [0, 20, 40, 80, 160, 400, 1e9],
                           labels=['<20', '20-40', '40-80', '80-160', '160-400', '>400'])
    keep = ['batch', 'dimM', 'dimN', 'dimK', 'op_mb', 'time', 'energy', 'mj_per_gb', 'gb_per_s',
            'gb_per_s_after_overhead', 'above_card_peak', 'small_side', 'family', 'kernel_name']
    L[[c for c in keep if c in L.columns]].to_csv(os.path.join(out, 'stage1_lut_rows.csv'),
                                                  index=False)
    big = L[L.op_mb >= 1]
    t = big.groupby(['size_bin', 'small_side'], observed=True).agg(
        rows=('mj_per_gb', 'size'), median_mj_per_gb=('mj_per_gb', 'median'),
        p10=('mj_per_gb', lambda s: s.quantile(0.1)), p90=('mj_per_gb', lambda s: s.quantile(0.9)),
        share_above_card_peak=('above_card_peak', 'mean'))
    pc.show(t.reset_index(), f'1d: the table\'s measured one-token rows of >= 1 MB, energy per GB '
            f'by size (L2 = 40 MB). above_card_peak: faster than {PCIE_GBPS:.0f} GB/s after the '
            f'{1000 * OVERHEAD_MS:.1f} us overhead, so some bytes came from the cache', digits=2)
    top = big.family.value_counts().index[:8]
    f = big[big.family.isin(top)].pivot_table(index='family', columns='size_bin',
                                              values='mj_per_gb', aggfunc='median', observed=True)
    with pd.option_context('display.max_colwidth', 60):
        pc.show(f.reset_index(), '1d: median mJ/GB by kernel family and size', digits=0)
    lo, hi = big[big.op_mb < 40], big[big.op_mb >= 80]
    if len(lo) and len(hi):
        say(f'1d: table one-token rows: median {lo.mj_per_gb.median():.0f} mJ/GB under 40 MB vs '
            f'{hi.mj_per_gb.median():.0f} at 80 MB and up; {100 * big.above_card_peak.mean():.0f}% '
            f'of rows >= 1 MB run faster than the card\'s memory allows')
    return L


# ============================================================================ stage 3

def mode_str(s):
    m = s.dropna().astype(str).mode()
    return m.iat[0] if len(m) else ''


def stage3(G, shapes, R1, bench_dir, out):
    B = pd.read_csv(os.path.join(bench_dir, 'bench.csv'))
    if 'mj_per_gb' not in B.columns:
        raise SystemExit(f'{bench_dir}/bench.csv has no measurements')
    B = B[B.mj_per_gb.notna()]
    med = B.groupby(['kind', 'N', 'K', 'step']).agg(
        mj_per_gb=('mj_per_gb', 'median'), dyn_mj=('dyn_mj', 'median'),
        kernel_us=('kernel_us', 'median'), wall_us=('wall_us', 'median'),
        spread=('mj_per_gb', lambda s: s.max() - s.min()), main_kernel=('main_kernel', mode_str),
        main_grid=('main_grid', mode_str), main_block=('main_block', mode_str)).reset_index()
    get = lambda kind, n, k, st, col: med.loc[(med.kind == kind) & (med.N == n) & (med.K == k)  # noqa: E731
                                             & (med.step == st), col]
    sent = R1[R1.orient.str.startswith('as sent')].set_index(['N', 'K']) if R1 is not None else None
    rows = []
    for (N, K), s in sorted(shapes.items(), key=lambda kv: kv[0][0] * kv[0][1]):
        gb = 2.0 * N * K / 1e9
        q = s['q']
        if sent is not None and (N, K) in sent.index:
            e0, e0_us = float(sent.loc[(N, K), 'mj_per_gb']), float(sent.loc[(N, K), 'energaizer_us'])
        else:
            t, _p, e = G.gee.predict(q, s['op'])
            e0, e0_us = G.mj(t, e) / gb, 1000 * t
        r = dict(N=N, K=K, weights_mb=1000 * gb, per_pass=s['per_pass'], E0=e0, E0_us=e0_us)
        for st in ('A', 'B', 'C', 'D', 'Dw', 'E_lt', 'E_m2'):
            v = get('decode', N, K, st, 'mj_per_gb')
            r[st] = float(v.iat[0]) if len(v) else np.nan
            for col, tag in (('kernel_us', '_us'), ('spread', '_spread')):
                v = get('decode', N, K, st, col)
                r[st + tag] = float(v.iat[0]) if len(v) else np.nan
        v = get('decode', N, K, 'A', 'wall_us')
        r['A_wall_us'] = float(v.iat[0]) if len(v) else np.nan
        for st, side in (('D', swapped(q)), ('A', q)):        # the kernel cuBLAS ran, in its order
            k_ = get('decode', N, K, st, 'main_kernel')
            name = str(k_.iat[0]) if len(k_) else ''
            grid = get('decode', N, K, st, 'main_grid')
            block = get('decode', N, K, st, 'main_block')
            cfg, how = G.config_for_kernel(name, grid.iat[0] if len(grid) else '',
                                           block.iat[0] if len(block) else '', side)
            r[f'{st}_kernel'], r[f'{st}_kernel_source'], r[f'{st}_cfg'] = name, how, cfg_label(cfg)
            for qtag, qq in (('', q), ('_swapped', swapped(q))):
                try:
                    t, e = G.price(qq, cfg) if cfg is not None else (np.nan, np.nan)
                    r[f'E1{qtag}_{st}'] = G.mj(t, e) / gb
                except Exception as exc:
                    r[f'E1{qtag}_{st}'] = np.nan
                    r[f'{st}_kernel_source'] += f'; forced price failed ({type(exc).__name__})'
        rows.append(r)
    S = pd.DataFrame(rows)
    S['E1'] = S['E1_D']                       # EnergAIzer with the model's real kernel, as sent
    S.to_csv(os.path.join(out, 'stage3_shapes.csv'), index=False)
    pc.show(S[['N', 'K', 'weights_mb', 'E0', 'E1', 'E1_swapped_D', 'A', 'B', 'C', 'D', 'Dw',
               'E_lt', 'E_m2', 'D_spread']],
            'Stage 3, decode shapes, mJ per GB of weights above idle. E0 EnergAIzer as the '
            'simulator uses it; E1 with the kernel step D ran forced (E1_swapped_D: also M/N '
            'swapped); A-E_m2 measured on this card (medians over the rounds; D_spread: max-min)',
            digits=1)
    with pd.option_context('display.max_colwidth', 70):
        pc.show(S[['N', 'K', 'A_kernel', 'D_kernel', 'D_cfg', 'D_kernel_source']],
                'the kernels cuBLAS ran: A = EnergAIzer\'s call, D = the model\'s', digits=1)
    pc.show(S[['N', 'K', 'E0_us', 'A_wall_us', 'A_us', 'C_us', 'D_us', 'E_lt_us', 'E_m2_us']],
            'time per call, us: EnergAIzer, A wall (call + wait), kernel time by step', digits=1)

    # ---- the budget, weighted by bytes per pass (summed over the models that have the shape)
    w = np.array([sum(pp.values()) for pp in S.per_pass]) * S.weights_mb.to_numpy() / 1000
    d = S.D.to_numpy()
    ok = np.isfinite(d) & np.isfinite(S.E0.to_numpy())
    e1 = np.where(np.isfinite(S.E1), S.E1, S.E0)      # no forced price: tiling fixed nothing

    def rms(x):
        x, ww = x[ok], w[ok]
        return float(np.sqrt(np.sum(ww * x * x) / np.sum(ww))) if ww.sum() > 0 else np.nan

    err0, err1 = rms(S.E0.to_numpy() - d), rms(e1 - d)
    share = 1 - err1 / err0 if err0 > 0 else np.nan
    steps = [('tiling: EnergAIzer -> its price with the right kernel', e1 - S.E0.to_numpy()),
             ('card and EnergAIzer\'s fit: -> A, its own method on this card', S.A - e1),
             ('cache reuse: A -> B, rotating weight copies', S.B - S.A),
             ('the waits: B -> C, back to back', S.C - S.B),
             ('the model\'s call: C -> D (M/N order, real kernel)', S.D - S.C)]
    mags = []
    for label, x in steps:
        x = np.asarray(x, float)
        good = ok & np.isfinite(x)
        mags.append(float(np.sum(w[good] * np.abs(x[good])) / np.sum(w[good]))
                    if good.any() else np.nan)
    tot = np.nansum(mags)
    print('\nError budget, bytes-weighted mean |change| in mJ/GB along the chain (each step '
          'changes one thing):')
    for (label, _x), m in zip(steps, mags):
        print(f'  {label:62s} {m:6.1f}  ({100 * m / tot:3.0f}%)' if tot > 0 else f'  {label}')
    say(f'3: EnergAIzer vs the model\'s call (D): bytes-weighted RMS error {err0:.1f} mJ/GB; with '
        f'the right kernel forced {err1:.1f}: tiling removes {100 * share:.0f}% of it')
    dd = S.D[np.isfinite(S.D)]
    if len(dd):
        say(f'3: the model\'s call (D) across {len(dd)} decode shapes: {dd.min():.0f}-{dd.max():.0f}'
            f' mJ/GB (median {dd.median():.0f}); EnergAIzer {S.E0.min():.0f}-{S.E0.max():.0f}')
    for a_, b_ in (('E0', 'A'), ('E0', 'D'), ('A', 'D')):
        x, y = S[a_].to_numpy(float), S[b_].to_numpy(float)
        g = np.isfinite(x) & np.isfinite(y)
        if g.sum() >= 3:
            say(f'3: correlation across shapes, {a_} vs {b_}: r = {np.corrcoef(x[g], y[g])[0, 1]:.2f}')
    small = S[S.weights_mb < 40]
    for _, r in small.iterrows():
        say(f'3: {int(r.N)}x{int(r.K)} ({r.weights_mb:.0f} MB, fits in L2): EnergAIzer {r.E0:.0f}, '
            f'A {r.A:.0f} (same weights), B {r.B:.0f} (rotating), D {r.D:.0f} mJ/GB')
    j = int(np.nanargmax(mags)) if np.isfinite(mags).any() else None
    if np.isfinite(share) and share >= 0.5:
        say('3: VERDICT: TILING IS THE MAIN CAUSE -- the right kernel removes at least half of '
            'EnergAIzer\'s decode GEMM energy error (rule fixed in advance)')
    elif j is not None:
        say(f'3: VERDICT: tiling is NOT the main cause (removes {100 * share:.0f}% < 50%); the '
            f'largest step is "{steps[j][0]}"')

    # ---- per model
    mrows = []
    models = sorted({m for pp in S.per_pass for m in pp})
    for mdl in models:
        ww = np.array([pp.get(mdl, 0) for pp in S.per_pass]) * S.weights_mb.to_numpy() / 1000
        rr = dict(model=mdl, weights_gb=ww.sum())
        for c in ('E0', 'E1', 'A', 'B', 'C', 'D'):
            x = np.where(np.isfinite(S[c]), S[c], np.nan) if c != 'E1' else e1
            g = np.isfinite(x) & (ww > 0)
            rr[c] = float(np.sum(ww[g] * x[g]) / np.sum(ww[g])) if g.any() else np.nan
            rr[f'{c}_covers'] = float(ww[g].sum() / ww.sum()) if ww.sum() else np.nan
        rr['err_E0_vs_D_pct'] = 100 * (rr['E0'] / rr['D'] - 1)
        rr['err_E1_vs_D_pct'] = 100 * (rr['E1'] / rr['D'] - 1)
        mrows.append(rr)
    MT = pd.DataFrame(mrows)
    MT.to_csv(os.path.join(out, 'stage3_models.csv'), index=False)
    pc.show(MT[['model', 'weights_gb', 'E0', 'E1', 'A', 'B', 'C', 'D', 'err_E0_vs_D_pct',
                'err_E1_vs_D_pct']], 'per model, bytes-weighted mJ/GB of all decode GEMMs',
            digits=1)

    # ---- prefill controls: energy per call
    prow = []
    for (N, K) in PREFILL_SHAPES:
        if (N, K) not in shapes:
            continue
        q = dict(shapes[(N, K)]['q'], dimM=PREFILL_TOKENS)
        try:
            t, _p, e = G.gee.predict(q, shapes[(N, K)]['op'])
            r = dict(N=N, K=K, tokens=PREFILL_TOKENS, E0_mj=G.mj(t, e), E0_us=1000 * t)
        except Exception as exc:
            r = dict(N=N, K=K, tokens=PREFILL_TOKENS, error=type(exc).__name__)
        for st in ('A', 'B', 'C', 'D'):
            v = get('prefill', N, K, st, 'dyn_mj')
            r[f'{st}_mj'] = float(v.iat[0]) if len(v) else np.nan
            v = get('prefill', N, K, st, 'kernel_us')
            r[f'{st}_us'] = float(v.iat[0]) if len(v) else np.nan
        prow.append(r)
    if prow:
        P = pd.DataFrame(prow)
        if 'E0_mj' in P.columns:
            P['E0_vs_D_pct'] = 100 * (P.E0_mj / P.D_mj - 1)
            P['A_vs_D_pct'] = 100 * (P.A_mj / P.D_mj - 1)
        pc.show(P, f'prefill controls at {PREFILL_TOKENS} tokens: mJ above idle per call and kernel '
                'us (EnergAIzer vs A-D)', digits=1)
        P.to_csv(os.path.join(out, 'stage3_prefill.csv'), index=False)
        if 'E0_vs_D_pct' in P.columns and P.E0_vs_D_pct.notna().any():
            say(f'3: prefill controls, EnergAIzer vs the model\'s call: '
                f'{P.E0_vs_D_pct.min():+.0f}..{P.E0_vs_D_pct.max():+.0f}% energy')
    return S


# ============================================================================ main

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dirs', nargs='*', help='LLM run folders (default: newest of each)')
    p.add_argument('--runs-dir', default=os.environ.get('RUNS_DIR', ''))
    p.add_argument('--out', required=True)
    p.add_argument('--art-dir', default=os.environ.get('ART_DIR', ''))
    p.add_argument('--bench', default='', help='folder with bench.csv from hpc/gemm_bench.py')
    p.add_argument('--no-holdout', action='store_true')
    a = p.parse_args()
    a.out = os.path.abspath(a.out)
    a.bench = os.path.abspath(a.bench) if a.bench else ''
    os.makedirs(a.out, exist_ok=True)
    pc.enter_repo()
    t_start = time.time()

    pc.banner('Run folders (for the decode GEMM shapes)')
    runs = [os.path.abspath(d) for d in a.run_dirs] or cal.newest_runs(a.runs_dir)
    for d in runs:
        print(' ', d)
    if not runs:
        raise SystemExit('no finished LLM run found')
    gee, idle_w, root = pc.build_energaizer(a.art_dir)
    G = Gemm(gee, idle_w)
    shapes = decode_queries(runs)
    ms = sorted({int(s['q']['dimM']) for s in shapes.values()})
    print(f'{len(shapes)} distinct decode GEMM shapes (M = {ms}); EnergAIzer idle floor '
          f'{idle_w:.2f} W; GEMM table {G.key}, {len(G.lut)} rows')

    R1 = section('Stage 1a/1b: each decode shape inside EnergAIzer, and the forced-kernel sweep',
                 stage1ab, G, shapes, a.out)
    if not a.no_holdout:
        section('Stage 1c: hold-out test of the kernel prediction on EnergAIzer\'s own rows',
                holdout, G, root, a.out)
    section('Stage 1d: the table\'s own one-token rows: size, kernel, speed', lut_rows, G, a.out)
    if a.bench:
        if not os.path.isfile(os.path.join(a.bench, 'bench.csv')):
            say(f'no bench.csv in {a.bench}: stage 3 skipped')
        else:
            section('Stage 3: the GPU measurements, and the error budget', stage3, G, shapes, R1,
                    a.bench, a.out)
    else:
        print('\nno --bench folder: stage 3 needs the GPU job (bash hpc/run.sh tiling)')

    pc.banner('RESULT')
    for line in SUMMARY:
        print(line)
    print(f'\ntiling check finished in {(time.time() - t_start) / 60:.1f} min; outputs in {a.out}')


if __name__ == '__main__':
    main()
