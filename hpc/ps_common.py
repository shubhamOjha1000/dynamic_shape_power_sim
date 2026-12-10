"""
Shared code for the Torch (NYU HPC) runs of the power-trace validation.

Ported from notebooks/A100_Validation_Colab.ipynb (GPT-2) and
notebooks/A100_Qwen3_14B_Colab.ipynb (Qwen3-14B). The measurement and simulation
logic is the notebooks', unchanged. What differs:

* Nothing is installed, cloned or downloaded at run time: hpc/stage.SBATCH sets the
  environment, EnergAIzer, its tables and the models up once on /scratch.
* No /content paths: everything goes under the run folder.
* The clock is set by Slurm (`srun --gpu-freq=900,...`), not `nvidia-smi -lgc`, and a
  run STOPS if the SM clock under load is not TARGET_MHZ (the notebooks only warned).
* NVML reads the GPU this job was given, matched by UUID: a Torch node has several
  GPUs, and NVML index 0 need not be ours.
* Each notebook is split in two. `measure` (GPU job) does everything that needs the
  card and saves measure.pkl; `simulate` (CPU job) builds EnergAIzer, runs the
  simulator and writes the same CSVs, figures and zip as the notebooks. EnergAIzer's
  pricing is most of the notebooks' run time and leaves the GPU idle, which Torch
  cancels.

Written by hand and not run before its first use on Torch.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import json
import os
import pickle
import platform
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

HPC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(HPC_DIR)
MEASURE_FILE = 'measure.pkl'
LUT_IDLE_PCIE_W = 47.35          # EnergAIzer's measured idle at 900 MHz (A100-PCIe)


# ============================================================================ general

def enter_repo():
    """Import dynshape from this checkout, and run from its root (templates/ are relative)."""
    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)
    os.chdir(REPO_DIR)


def banner(text):
    print('\n' + '=' * 100 + '\n' + text + '\n' + '=' * 100, flush=True)


def show(df, title=None, digits=3):
    """The notebooks' display(), as plain text in the job log."""
    if title:
        print(f'\n{title}')
    if df is None or len(df) == 0:
        print('  (empty)', flush=True)
        return
    with pd.option_context('display.width', 250, 'display.max_columns', 80,
                           'display.max_rows', 500):
        try:
            print(df.round(digits).to_string())
        except Exception:
            print(df.to_string())
    sys.stdout.flush()


def parse_args(doc):
    p = argparse.ArgumentParser(description=doc,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['measure', 'simulate'])
    p.add_argument('--run-dir', required=True, help='folder for this run (measure.pkl, outputs)')
    p.add_argument('--conditions', default='',
                   help='measure only: comma list, e.g. "light" or "light,bursty" (default: all in RUN)')
    p.add_argument('--no-clock-check', action='store_true',
                   help='measure only: keep going even if the clock under load is not TARGET_MHZ')
    p.add_argument('--art-dir', default=os.environ.get('ART_DIR', ''),
                   help='simulate only: EnergAIzer checkout with its tables (default: $ART_DIR)')
    p.add_argument('--real-kernel-times', action='store_true',
                   help='simulate only, qwen3_run.py: kernel times from the profiler, energies '
                        'from EnergAIzer (a diagnostic; see KernelTimeSwap)')
    p.add_argument('--kernel-time-factors', default='',
                   help='simulate only, qwen3_run.py: kernel times corrected with a CSV from '
                        'hpc/calibrate.py (kind, kernel_class, time_factor, and optionally '
                        'overhead_ms, floor_ms)')
    p.add_argument('--energy-model', default='',
                   help='simulate only, qwen3_run.py: each kernel\'s energy above idle from a CSV '
                        'of hpc/energy_fit.py (energy_card.csv or energy_loo_<model>.csv) instead '
                        'of EnergAIzer\'s; combines with --kernel-time-factors')
    a = p.parse_args()
    a.run_dir = os.path.abspath(a.run_dir)
    os.makedirs(os.path.join(a.run_dir, 'tmp'), exist_ok=True)
    return a


def select_conditions(settings, arg):
    """--conditions light,bursty -> settings['RUN'] (checked against CONDITIONS)."""
    if not arg:
        return
    names = [n.strip() for n in arg.split(',') if n.strip()]
    bad = [n for n in names if n not in settings['CONDITIONS']]
    if bad or not names:
        raise SystemExit(f'unknown condition(s) {bad}; known: {list(settings["CONDITIONS"])}')
    settings['RUN'] = names
    print('conditions for this run:', ', '.join(names))


def git_commit(repo):
    try:
        r = subprocess.run(['git', '-C', repo, 'rev-parse', 'HEAD'],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    try:                                    # no git in the container: read .git by hand
        head = open(os.path.join(repo, '.git', 'HEAD')).read().strip()
        if not head.startswith('ref:'):
            return head
        ref = head.split(None, 1)[1]
        path = os.path.join(repo, '.git', ref)
        if os.path.isfile(path):
            return open(path).read().strip()
        with open(os.path.join(repo, '.git', 'packed-refs')) as f:
            for line in f:
                if line.strip().endswith(ref):
                    return line.split()[0]
    except Exception:
        pass
    return 'unknown'


def record_environment(run_dir, stage, extra=None):
    """Versions, host, Slurm job, git commit, pip freeze and nvidia-smi -q, into run_dir."""
    info = dict(stage=stage, time=time.strftime('%Y-%m-%d %H:%M:%S'), host=socket.gethostname(),
                python=platform.python_version(),
                slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                slurm_job_name=os.environ.get('SLURM_JOB_NAME'),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                hf_home=os.environ.get('HF_HOME'), hf_offline=os.environ.get('HF_HUB_OFFLINE'),
                repo=REPO_DIR, git_commit=git_commit(REPO_DIR))
    for mod in ('torch', 'transformers', 'numpy', 'pandas', 'scipy', 'sklearn', 'cvxpy',
                'dynshape'):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, '__version__', '?')
        except Exception as exc:
            info[mod] = f'not importable ({type(exc).__name__})'
    try:
        import torch
        info['torch_cuda'] = torch.version.cuda
        if torch.cuda.is_available():
            info['device'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    if extra:
        info.update(extra)
    with open(os.path.join(run_dir, f'env_{stage}.json'), 'w') as f:
        json.dump(info, f, indent=2, default=str)
    for name, cmd in ((f'pip_freeze_{stage}.txt', [sys.executable, '-m', 'pip', 'freeze']),
                      (f'nvidia_smi_{stage}.txt', ['nvidia-smi', '-q'])):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            with open(os.path.join(run_dir, name), 'w') as f:
                f.write(r.stdout + r.stderr)
        except Exception:
            pass
    print(f"host {info['host']} | job {info['slurm_job_id']} | commit {info['git_commit'][:10]} "
          f"| torch {info.get('torch')} (CUDA {info.get('torch_cuda')}) "
          f"| transformers {info.get('transformers')} | dynshape {info.get('dynshape')}", flush=True)
    if str(info.get('transformers')) != '4.57.6':
        print(f"NOTE: transformers is {info.get('transformers')}, not 4.57.6 (the version the "
              'extra-kernel lists were matched to on Colab); kernel counts may differ.')
    return info


def run_unit_tests(paths):
    t0 = time.time()
    r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--tb=short', '-rf',
                        '-p', 'no:cacheprovider', *paths],
                       capture_output=True, text=True, cwd=REPO_DIR)
    for line in (r.stdout + r.stderr).strip().splitlines()[-30:]:
        print(' ', line)
    verdict = 'all passed' if r.returncode == 0 else 'SOME FAILED -- the rest still runs; send this output'
    print(f'unit tests ({", ".join(paths)}): {verdict}   [{time.time() - t0:.0f} s]', flush=True)
    return r.returncode == 0


def save_measurements(run_dir, payload):
    """measure.pkl for the simulate job. If pickling fails, the raw NVML samples and steps
    are still written to run_dir/rescue/ so the GPU work is not lost."""
    path = os.path.join(run_dir, MEASURE_FILE)
    tmp = path + '.tmp'
    try:
        with open(tmp, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except Exception:
        rescue = os.path.join(run_dir, 'rescue')
        os.makedirs(rescue, exist_ok=True)
        for name, runs in (payload.get('real_runs') or {}).items():
            for k, run in enumerate(runs):
                try:
                    run['nvml'].to_csv(os.path.join(rescue, f'nvml_{name}_run{k + 1}.csv'),
                                       index=False)
                    with open(os.path.join(rescue, f'steps_{name}_run{k + 1}.json'), 'w') as f:
                        json.dump(dict(steps=run['steps'], idles=run['idles'],
                                       work_end_s=run['work_end_s']), f, default=str)
                except Exception as exc:
                    print(f'rescue of {name} run {k + 1} failed: {exc!r}')
        print(f'COULD NOT SAVE {path}; raw samples are in {rescue}')
        raise
    print(f'saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)', flush=True)
    return path


def completed_conditions(m):
    """The conditions measure.pkl has real runs for, in RUN order. A cancelled measure
    job leaves only some; the simulate step then compares those and says what is missing."""
    planned = m['settings']['RUN']
    done = [n for n in planned if (m.get('real_runs') or {}).get(n)]
    missing = [n for n in planned if n not in done]
    if missing:
        print(f"NOTE: no real runs for {', '.join(missing)} (the measure job stopped early); "
              f"comparing {', '.join(done) or 'nothing'}")
    if not done:
        raise SystemExit('measure.pkl has no real runs: read the measure log')
    return done


def load_measurements(run_dir):
    path = os.path.join(run_dir, MEASURE_FILE)
    if not os.path.isfile(path):
        raise SystemExit(f'no {path}: the measure job did not finish (read its log first)')
    with open(path, 'rb') as f:
        m = pickle.load(f)
    print(f"loaded {path}: measured on {m.get('card')} ({m.get('host')}, job {m.get('job_id')})")
    return m


def run_card(run_dir):
    """The GPU a run was measured on, without loading measure.pkl: torch's device name in
    env_measure.json ('' if the file is missing)."""
    try:
        with open(os.path.join(run_dir, 'env_measure.json')) as f:
            return str(json.load(f).get('device') or '')
    except Exception:
        return ''


def same_card(named, what):
    """Stop when {label: GPU name} mixes GPU types: a fit or a check must come from one kind of
    card (run.sh newcard keeps another card's runs in their own folder; this is the backstop).
    Unknown names ('') are skipped. Returns the one card name, or ''."""
    def norm(name):
        return ' '.join(str(name).lower().replace('nvidia', '').split())
    known = {k: v for k, v in named.items() if v}
    kinds = sorted({norm(v) for v in known.values()})
    if len(kinds) > 1:
        lines = '\n'.join(f'  {k}: {v}' for k, v in known.items())
        raise SystemExit(f'{what}: these come from different GPU types, and one fit or check must '
                         f'use one card type:\n{lines}')
    return next(iter(known.values()), '')


# ============================================================================ NVML

def _norm_uuid(u):
    u = str(u).strip().lower()
    if u.startswith('gpu-'):
        u = u[4:]
    return u.replace('-', '')


class Nvml:
    """NVML for the GPU this job was given -- matched by UUID, never just index 0."""

    def __init__(self):
        import pynvml
        import torch
        self.pynvml = pynvml
        pynvml.nvmlInit()
        self.handle, self.how = self._find_handle(pynvml, torch)
        name = pynvml.nvmlDeviceGetName(self.handle)
        self.card = name.decode() if isinstance(name, bytes) else name
        uuid = pynvml.nvmlDeviceGetUUID(self.handle)
        self.uuid = uuid.decode() if isinstance(uuid, bytes) else uuid
        try:
            self.energy_j()
            self.have_energy = True
        except pynvml.NVMLError:
            self.have_energy = False

    @staticmethod
    def _find_handle(pynvml, torch):
        count = pynvml.nvmlDeviceGetCount()
        handles = []
        for i in range(count):
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                u = pynvml.nvmlDeviceGetUUID(h)
                handles.append((i, h, _norm_uuid(u.decode() if isinstance(u, bytes) else u)))
            except pynvml.NVMLError:
                continue
        if not handles:
            raise RuntimeError('NVML cannot open any GPU')
        try:                                            # 1. torch's own UUID for cuda:0
            tu = _norm_uuid(torch.cuda.get_device_properties(0).uuid)
            for i, h, u in handles:
                if u == tu:
                    return h, f'matched to torch cuda:0 by UUID (NVML index {i} of {count})'
        except Exception:
            pass
        cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
        if cvd.lower().startswith('gpu-'):              # 2. CUDA_VISIBLE_DEVICES holds a UUID
            for i, h, u in handles:
                if u == _norm_uuid(cvd):
                    return h, f'matched to CUDA_VISIBLE_DEVICES by UUID (NVML index {i})'
        if len(handles) == 1:                           # 3. the only GPU we can see
            return handles[0][1], 'the only GPU NVML can open'
        raise RuntimeError(
            f'NVML sees {len(handles)} GPUs and none matches torch cuda:0 '
            f'(CUDA_VISIBLE_DEVICES={cvd!r}): power would be read from the wrong card. '
            'Send this message.')

    def energy_j(self):
        return self.pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000.0   # mJ -> J

    def temp_c(self):
        """GPU die temperature, NaN if NVML will not say (a missing reading never stops a run)."""
        try:
            return float(self.pynvml.nvmlDeviceGetTemperature(self.handle,
                                                              self.pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            return float('nan')


class NvmlSampler:
    """Board power, the cumulative energy counter, the SM clock and the GPU temperature,
    every interval_s. (temp_c was added in Dec 2026; older measure.pkl files have no such
    column.)"""

    COLUMNS = ['t_s', 'power_w', 'energy_j', 'sm_mhz', 'temp_c']

    def __init__(self, nvml, interval_s=0.01):
        self.nvml = nvml
        self.interval_s = interval_s
        self._stop = threading.Event()

    def _loop(self):
        nv, h = self.nvml.pynvml, self.nvml.handle
        while not self._stop.is_set():
            try:
                t = time.perf_counter() - self.t0
                p = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
                e = self.nvml.energy_j() if self.nvml.have_energy else np.nan
                c = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
            except nv.NVMLError:
                self.errors += 1
            else:
                self.rows.append((t, p, e, c, self.nvml.temp_c()))
            self._stop.wait(self.interval_s)

    def start(self):
        self.rows, self.errors = [], 0
        self._stop.clear()
        self.t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(2.0)
        df = pd.DataFrame(self.rows, columns=self.COLUMNS)
        if df.empty:
            raise RuntimeError(f'NVML returned no samples ({self.errors} errors)')
        df['energy_j'] -= df['energy_j'].iloc[0]
        return df


def idle_and_clock(nvml, target_mhz, require=True, idle_s=30.0, decay_s=10.0):
    """Section 2 of the notebooks: this card's idle floor, and whether the clock holds
    under load.

    On Torch (Slurm --gpu-freq, no -lgc) an idle A100 with NO CUDA context drops to
    210 MHz (~64 W); with a live context after some work it stays at the set clock
    (~80 W). The real runs hold a context the whole time, so the idle floor is measured
    with a live context too, and its clock is recorded (idle_mhz). `decay_s` of samples
    after the load stops show the same thing from the other side; warm_idle_w is the
    board power at the target clock with no work.

    Returns a dict: idle_w, idle_mhz, load_mhz, warm_idle_w, idle_df, load_df, decay_df."""
    import torch
    banner('Idle floor and clock check')
    print(f'card           : {nvml.card}  {nvml.uuid}  ({nvml.how})')
    print('energy counter :', 'yes' if nvml.have_energy else
          'NOT SUPPORTED -- energy comes from integrating power')
    w = torch.ones(1024, 1024, device='cuda')          # a live CUDA context, as in the runs
    (w @ w).sum().item()
    del w
    torch.cuda.synchronize()
    time.sleep(2)
    smp = NvmlSampler(nvml, 0.02).start()
    time.sleep(idle_s)
    idle_df = smp.stop()
    idle_w = float(idle_df.power_w.median())
    idle_mhz = float(idle_df.sm_mhz.median())
    idle_temp_c = float(idle_df.temp_c.median()) if 'temp_c' in idle_df else float('nan')
    print(f'idle           : {idle_w:.2f} W median over {idle_s:.0f} s, SM clock '
          f'{idle_mhz:.0f} MHz (CUDA context live), GPU at {idle_temp_c:.0f} C')
    if abs(idle_mhz - target_mhz) > 15:
        print(f'NOTE: idle clock {idle_mhz:.0f} MHz, not {target_mhz}: this idle floor is from a '
              'different power state than the runs; trust idle_w_in_run over idle_w_start.')
    print(f'EnergAIzer tables (A100-PCIe, 900 MHz): {LUT_IDLE_PCIE_W} W, difference '
          f'{idle_w - LUT_IDLE_PCIE_W:+.2f} W')

    x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
    smp = NvmlSampler(nvml, 0.02).start()
    t_end = time.time() + 3
    while time.time() < t_end:
        for _ in range(20):
            x @ x
        torch.cuda.synchronize()
    t_load_end = time.perf_counter() - smp.t0
    del x
    torch.cuda.empty_cache()
    time.sleep(decay_s)
    both = smp.stop()
    load_df = both[both.t_s <= t_load_end].reset_index(drop=True)
    decay_df = both[both.t_s > t_load_end].reset_index(drop=True)
    decay_df['t_after_load_s'] = decay_df.t_s - t_load_end

    load_mhz = float(load_df.sm_mhz.median())
    print(f'under load     : {load_mhz:.0f} MHz median, {load_df.power_w.median():.0f} W')
    print('after the load stops (board power and SM clock, medians):')
    edges = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, decay_s]
    for lo, hi in zip(edges[:-1], edges[1:]):
        w = decay_df[(decay_df.t_after_load_s > lo) & (decay_df.t_after_load_s <= hi)]
        if len(w):
            print(f'  {lo:4.2f}-{hi:5.2f} s : {w.power_w.median():6.2f} W at '
                  f'{w.sm_mhz.median():5.0f} MHz')
    warm = decay_df[(decay_df.sm_mhz - target_mhz).abs() <= 15]
    warm = warm[warm.t_after_load_s > 0.1]                    # past the tail of the last kernel
    warm_idle_w = float(warm.power_w.median()) if len(warm) >= 3 else float('nan')
    print(f'idle while still at {target_mhz} MHz: ' +
          (f'{warm_idle_w:.2f} W ({warm_idle_w - idle_w:+.2f} W vs the idle above)'
           if np.isfinite(warm_idle_w) else 'not seen (the clock fell at once)'))

    if abs(load_mhz - target_mhz) > 15:
        msg = (f'the SM clock under load is {load_mhz:.0f} MHz, not {target_mhz} MHz. Was this '
               'step started with srun --gpu-freq (hpc/measure.SBATCH does that)?')
        if require:
            raise SystemExit('STOP: ' + msg + ' Rerun with NO_CLOCK_CHECK=1 to measure anyway.')
        print('WARNING: ' + msg + ' Compare shapes, not absolute watts.')
    else:
        print(f'CLOCK OK: {target_mhz} MHz under load')
    sys.stdout.flush()
    return dict(idle_w=idle_w, idle_mhz=idle_mhz, load_mhz=load_mhz, warm_idle_w=warm_idle_w,
                idle_temp_c=idle_temp_c, idle_df=idle_df, load_df=load_df, decay_df=decay_df)


def idle_after(nvml, seconds=20.0):
    """The idle floor again, at the end of a measure job, with the GPU temperature: a card
    that has worked for minutes is warmer, and leaks more, than at the start."""
    import torch
    torch.cuda.synchronize()
    time.sleep(2.0)
    smp = NvmlSampler(nvml, 0.02).start()
    time.sleep(seconds)
    df = smp.stop()
    out = dict(idle_w=float(df.power_w.median()), idle_mhz=float(df.sm_mhz.median()),
               idle_temp_c=float(df.temp_c.median()), seconds=seconds)
    print(f"idle after the runs: {out['idle_w']:.2f} W at {out['idle_mhz']:.0f} MHz, GPU at "
          f"{out['idle_temp_c']:.0f} C", flush=True)
    return out


# ============================================================================ GPU timing helpers

def _traced_kernels(prof, path):
    prof.export_chrome_trace(path)
    with open(path) as f:
        ev = json.load(f)['traceEvents']
    return [e for e in ev if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]


def profile_pass(fn, trace_path, active=3, warmup=3):
    """(CUDA kernels per pass, GPU ms per pass, kernel-name counts over `active` passes)."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(active):
            fn()
        torch.cuda.synchronize()
    ker = _traced_kernels(prof, trace_path)
    names = collections.Counter(e['name'] for e in ker)
    return len(ker) / active, sum(e['dur'] for e in ker) / active / 1000.0, names


def profile_ops(fn, trace_path, active=3, warmup=2):
    """(per-op table, kernels per pass, GPU ms per pass) over `active` passes."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(active):
            fn()
        torch.cuda.synchronize()
    rows = []
    for ev in prof.events():
        ks = getattr(ev, 'kernels', None) or []
        if ks:
            rows.append(dict(op=ev.name, kernels=len(ks),
                             gpu_ms=sum(float(k.duration) for k in ks) / 1000.0))
    traced = _traced_kernels(prof, trace_path)
    return (pd.DataFrame(rows, columns=['op', 'kernels', 'gpu_ms']), len(traced) / active,
            sum(e['dur'] for e in traced) / active / 1000.0)


def gpu_ms_per_call(fn, trace_path, calls=10):
    """(GPU ms, kernels) per call: profiled kernel durations, averaged over calls."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    ker = _traced_kernels(prof, trace_path)
    return sum(e['dur'] for e in ker) / calls / 1000.0, len(ker) / calls


def graphed(fn, n=50):
    """n calls of fn captured in one CUDA graph, so tiny kernels run back to back."""
    import torch
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(n):
                fn()
        torch.cuda.synchronize()
        return graph.replay, n
    except Exception as exc:
        torch.cuda.synchronize()
        print(f'    (graph capture failed: {type(exc).__name__}; using plain calls)')
        return fn, 1


def samples_cum(nv, have_energy, column='t_s'):
    """(t, E) on one clock, keeping only the moments the energy counter changed;
    without a counter, integrate board power."""
    t = nv[column].to_numpy()
    if have_energy:
        e = nv.energy_j.to_numpy()
        keep = np.r_[True, np.diff(e) != 0]
        return t[keep], e[keep]
    w = nv.power_w.to_numpy()
    return t, np.r_[0.0, np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(t))]


def dyn_mj_per_call(fn, gpu_ms, nvml, idle_w, bench_s):
    """(mJ above this card's idle, wall ms) per call, over bench_s of back-to-back calls."""
    import torch
    run, per = graphed(fn) if gpu_ms < 0.05 else (fn, 1)
    gpu_per_run = max(gpu_ms * per, 1e-3)
    for _ in range(max(3, min(2000, int(300.0 / gpu_per_run)))):      # ~0.3 s of warm-up
        run()
    torch.cuda.synchronize()
    sync_every = max(1, int(100.0 / gpu_per_run))                     # at most ~0.1 s queued
    smp = NvmlSampler(nvml, 0.01).start()
    time.sleep(0.3)
    start, runs = time.perf_counter(), 0
    while time.perf_counter() - start < bench_s:
        run()
        runs += 1
        if runs % sync_every == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    stop = time.perf_counter()
    time.sleep(0.3)
    nv = smp.stop()
    a, b = start - smp.t0, stop - smp.t0
    t, e = samples_cum(nv, nvml.have_energy)
    joules = float(np.interp(b, t, e) - np.interp(a, t, e))
    calls = runs * per
    return 1000.0 * (joules - idle_w * (b - a)) / calls, 1000.0 * (b - a) / calls


def steady(fn, nvml, seconds, warm_s=3.0):
    """Run fn back to back, synchronising after each pass; energy from NVML's counter."""
    import torch
    t_warm = time.perf_counter() + warm_s
    while time.perf_counter() < t_warm:
        fn()
        torch.cuda.synchronize()
    smp = NvmlSampler(nvml, 0.01).start()
    time.sleep(0.3)
    start, n = time.perf_counter(), 0
    while time.perf_counter() - start < seconds:
        fn()
        torch.cuda.synchronize()
        n += 1
    stop = time.perf_counter()
    time.sleep(0.3)
    nv = smp.stop()
    a, b = start - smp.t0, stop - smp.t0
    t, e = samples_cum(nv, nvml.have_energy)
    joules = float(np.interp(b, t, e) - np.interp(a, t, e))
    mid = nv[(nv.t_s >= a) & (nv.t_s <= b)]
    return dict(passes=n, ms_per_pass=1000.0 * (b - a) / n, board_mj_per_pass=1000.0 * joules / n,
                sm_mhz=float(mid.sm_mhz.median()),
                temp_c=float(mid.temp_c.median()) if 'temp_c' in mid else float('nan'))


# ============================================================================ traffic and real runs

def make_traffic(c, seed, max_positions):
    """Fresh request objects for one condition (dict c). The scheduler mutates them, so
    every run, real or simulated, gets its own copy from the same seed."""
    from dynshape import (TrafficConfig, generate_traffic, TraceInterval, FixedLength,
                          build_replay_traffic, check_fits_context)
    if 'prompt' not in c:                     # zipf lengths, as in the simulator notebook
        return build_replay_traffic(num_requests=c['n'], qps=c['qps'], cv=c['cv'],
                                    min_tokens=64, max_total_tokens=960, theta=0.85,
                                    prefill_to_decode_ratio=4.0, seed=seed)
    lengths = FixedLength(c['prompt'], c['decode'])
    if c['kind'] == 'gamma':
        cfg = TrafficConfig(interval='gamma', qps=c['qps'], cv=c['cv'],
                            length_generator=lengths, num_requests=c['n'], seed=seed)
    else:
        rng = np.random.default_rng(seed)
        times = sorted(t for b in range(c['bursts'])
                       for t in b * c['spacing_s'] + rng.uniform(0, 0.005, c['per_burst']))
        cfg = TrafficConfig(interval_generator=TraceInterval(times), length_generator=lengths,
                            num_requests=len(times), seed=seed)
    reqs = generate_traffic(cfg)
    check_fits_context(reqs, max_positions)
    return reqs


def sched_config(c, max_tokens, num_blocks=None):
    """One scheduler config per condition, shared by BOTH sides. With fixed-length prompts
    the token budget is a whole number of prompts, so every prefill kernel is full size."""
    from dynshape import SchedulerConfig
    if 'prompt' not in c:
        chunk = 2048                                          # the simulator notebook's setting
    elif c['kind'] == 'bursts':
        chunk = c['per_burst'] * c['prompt'] + (512 if c['decode'] > 1 else 0)
    else:
        chunk = 4 * c['prompt'] if c['decode'] <= 1 else max(4 * c['prompt'], 512)
    kw = dict(chunk_size=chunk, max_num_seqs=256, block_size=16, max_tokens=max_tokens)
    if num_blocks is not None:
        kw['num_blocks'] = num_blocks
    return SchedulerConfig(**kw)


def run_real(requests, sched_cfg, executor, model_config, nvml, max_run_s,
             sample_s=0.01, pad_s=1.0):
    """Our scheduler on the real clock: one forward pass per piece, NVML alongside."""
    import torch
    from dynshape import ChunkedPrefillScheduler, HardwareConfig
    sched = ChunkedPrefillScheduler(sched_cfg, model_config, HardwareConfig())
    pending = sorted(requests, key=lambda r: (r.arrived_at, r.id))
    for r in pending:
        executor.admit(r.id, r.num_prefill_tokens)

    sampler = NvmlSampler(nvml, sample_s).start()
    time.sleep(pad_s)                              # a second of idle before the first request
    t0 = time.perf_counter()
    work_start_s = t0 - sampler.t0                 # traffic time 0, on the sampler clock

    steps, idles = [], []
    cursor = done = 0
    truncated = False
    while done < len(pending):
        now = time.perf_counter() - t0
        if now > max_run_s:
            truncated = True
            break
        while cursor < len(pending) and pending[cursor].arrived_at <= now:
            sched.add_request(pending[cursor])
            cursor += 1

        batch = sched.get_next_batch()
        if batch is None:
            if cursor >= len(pending):
                raise RuntimeError('nothing runnable and nothing left to arrive')
            a = time.perf_counter() - t0
            time.sleep(max(0.0, pending[cursor].arrived_at - a))
            idles.append((a, time.perf_counter() - t0))
            continue

        pieces = batch.pieces
        t_it = time.perf_counter() - t0
        batch.on_schedule(t_it)
        for p in pieces:
            executor.run_piece(p)
        torch.cuda.synchronize()
        t_end = time.perf_counter() - t0
        steps.append(dict(t_start_s=t_it, t_end_s=t_end,
                          pieces=[(p.kind, p.request_id, p.tokens, p.context) for p in pieces],
                          n_waiting=sched.num_waiting, n_running=sched.num_running,
                          kv_blocks=sched.allocator.num_allocated_blocks,
                          kv_utilisation=sched.allocator.utilisation,
                          preemptions_total=sched.num_preemptions))

        batch.on_batch_end(time.perf_counter() - t0)
        sched.on_batch_end(batch)
        for r in batch.requests:
            if r.completed:
                executor.release(r.id)
                done += 1

    work_end_s = time.perf_counter() - t0
    time.sleep(pad_s)                              # and a second after the last
    nv = sampler.stop()
    nv['t_work_s'] = nv.t_s - work_start_s         # sampler time on the traffic clock
    return dict(steps=steps, idles=idles, nvml=nv, work_end_s=work_end_s,
                truncated=truncated, requests=pending, sched_report=sched.report())


def real_runs(run_names, repeats, make_traffic_fn, sched_for, executor_cls, model_config,
              nvml, max_run_s, target_mhz, checkpoint=None):
    """Every condition, `repeats` times. checkpoint(results_so_far) is called after each
    run, so a job Torch cancels part way keeps the runs it finished."""
    out = {}
    for name in run_names:
        out[name] = []
        for k in range(repeats):
            t0 = time.time()
            run = run_real(make_traffic_fn(name), sched_for(name), executor_cls(), model_config,
                           nvml, max_run_s)
            out[name].append(run)
            if checkpoint is not None:
                checkpoint(out)
            nv, wall = run['nvml'], run['work_end_s']
            during = nv[(nv.t_work_s >= 0) & (nv.t_work_s <= wall)]
            status = 'TRUNCATED at MAX_RUN_S' if run['truncated'] else 'complete'
            med = float(during.sm_mhz.median()) if len(during) else float('nan')
            print(f'{name:7s} run {k + 1}: {len(run["steps"]):5d} steps in {wall:6.1f} s, '
                  f'clock {med:.0f} MHz (min {during.sm_mhz.min():.0f}), '
                  f'{status}   [{time.time() - t0:.0f} s]', flush=True)
            # The clock drops in idle gaps under --gpu-freq; only a low median is a problem.
            if np.isfinite(med) and med < target_mhz - 15:
                print(f'  NOTE: median clock {med:.0f} MHz during {name} is below {target_mhz}; '
                      'look at nvml_*.csv before trusting this condition.')
    return out


def cumulative_energy(nv, have_energy):
    """(t, E) on the traffic clock."""
    return samples_cum(nv, have_energy, column='t_work_s')


def energy_between(cum, a, b):
    """Joules between traffic times a and b."""
    t, e = cum
    return float(np.interp(b, t, e) - np.interp(a, t, e))


# ============================================================================ simulate side

def build_energaizer(art_dir):
    """EnergAIzer's predictor from the checkout hpc/stage.SBATCH made. (gee, idle W, root)"""
    from dynshape.energaizer import (find_artifact_root, lut_status, locate_artifact,
                                     build_gee_predictor, measured_idle_power_w)
    if not art_dir:
        raise SystemExit('ART_DIR is not set; run  bash hpc/run.sh stage  first')
    root = find_artifact_root(art_dir) if os.path.isdir(art_dir) else None
    if root is None:
        raise SystemExit(f'no EnergAIzer checkout under {art_dir}; run  bash hpc/run.sh stage')
    st = lut_status(locate_artifact(root))
    if not st['complete']:
        raise SystemExit(f"EnergAIzer's tables are incomplete under {root}: missing "
                         f"{st['missing'][:5]}; rerun the stage job")
    t0 = time.time()
    gee = build_gee_predictor(root)
    lut_idle_w = measured_idle_power_w(root, 900)      # the floor inside every predicted kernel
    print(f'EnergAIzer built in {time.time() - t0:.0f} s; idle floor {lut_idle_w:.2f} W', flush=True)
    return gee, lut_idle_w, root


class Bucketing:
    """Decode contexts rounded to multiples of `bucket` for the template and the extra
    kernels (the notebooks' set_bucketing / exact_contexts, as one object)."""

    def __init__(self, bucket):
        import dynshape.mixed as mixed
        self.mixed = mixed
        self.bucket = bucket
        self._exact_entries = getattr(mixed, '_exact_piece_entries', mixed._piece_entries)
        mixed._exact_piece_entries = self._exact_entries
        self._exact_extras = getattr(mixed, '_exact_piece_extras',
                                     getattr(mixed, '_piece_extras', None))
        mixed._exact_piece_extras = self._exact_extras
        self.set(bucket > 1)
        print(f'BUCKET = {bucket}' + ('  (exact contexts)' if bucket <= 1 else ''))

    def context(self, ctx):
        return max(self.bucket, int(round(ctx / self.bucket)) * self.bucket)

    def _bucketed(self, piece):
        if piece.kind == 'decode' and self.bucket > 1:
            return dataclasses.replace(piece, context=self.context(piece.context))
        return piece

    def _entries(self, rewriter, piece, indices=None):
        return self._exact_entries(rewriter, self._bucketed(piece), indices)

    def _extras(self, extras, piece):
        return self._exact_extras(extras, self._bucketed(piece))

    def set(self, on):
        self.mixed._piece_entries = self._entries if on else self._exact_entries
        if self._exact_extras is not None:
            self.mixed._piece_extras = self._extras if on else self._exact_extras

    @contextmanager
    def exact(self):
        """Temporarily switch bucketing off -- for the shapes the GPU really ran."""
        saved = (self.mixed._piece_entries, getattr(self.mixed, '_piece_extras', None))
        self.set(False)
        try:
            yield
        finally:
            self.mixed._piece_entries = saved[0]
            if saved[1] is not None:
                self.mixed._piece_extras = saved[1]


def _label_class(label):
    """Kernel class of a profiler op label (aten::mm, aten::bmm, aten::_softmax, ...).
    torch 2.15 on Torch labels some batched GEMMs `_native::bmm_triton_0`: still bmm."""
    name = label.split('::')[-1]
    if 'softmax' in name:
        return 'softmax'
    if 'bmm' in name:
        return 'bmm'
    if name in ('mm', 'addmm') or name.startswith(('mm_', 'addmm_')):
        return 'mm'
    return 'elementwise'


def _entry_class(q, op):
    """The same class for an EnergAIzer entry, matching _label_class on the LLM templates:
    linear layers are batch-1 GEMMs (aten::mm); attention and the rotary GEMM (K = 1) are
    aten::bmm."""
    kind = op[0] if op else ''
    if kind == 'gemm':
        return 'mm' if q.get('batch', 1) == 1 and q.get('dimK', 0) > 1 else 'bmm'
    if kind.startswith('softmax'):
        return 'softmax'
    return 'elementwise'


PREC_BYTES = {'bf16': 2, 'fp16': 2, 'fp32': 4}


def entry_features(q, op):
    """(energy key, GB moved, GFLOP) of one simulator entry: the inputs of EnergyModel.
    hpc/energy_bench.py computes its points' features with this same function.

    key    mm, bmm or softmax (as _entry_class), or elementwise:<op> (EnergyModel falls back
           to the elementwise row when that op has no fit of its own)
    GB     a GEMM reads A and B and writes C once, batch x (M K + K N + M N) elements;
           softmax reads and writes batch x dim; an elementwise kernel moves 6 bytes per
           element for a cast (bf16 <-> fp32), 3 elements for a two-input op (pointwise_*)
           and 2 for the rest (one in, one out)
    GFLOP  2 x batch x M x N x K for a GEMM, 0 otherwise"""
    kind = op[0] if op else ''
    if kind == 'gemm':
        b, m = float(q.get('batch', 1)), float(q.get('dimM', 0))
        n, k = float(q.get('dimN', 0)), float(q.get('dimK', 0))
        w = PREC_BYTES.get(str(q.get('precM', 'bf16')), 2)
        return _entry_class(q, op), b * (m * k + k * n + m * n) * w / 1e9, 2.0 * b * m * n * k / 1e9
    if kind.startswith('softmax'):
        w = PREC_BYTES.get(str(q.get('prec', 'fp32')), 4)
        return 'softmax', 2.0 * float(q.get('batch', 1)) * float(q.get('dim', 0)) * w / 1e9, 0.0
    eop = str(q.get('op', kind or 'elementwise'))
    w = PREC_BYTES.get(str(q.get('prec', 'bf16')), 2)
    per = 6.0 if eop.startswith('typecast') else 3.0 * w if eop.startswith('pointwise') else 2.0 * w
    return f'elementwise:{eop}', float(q.get('dim', 0)) * per / 1e9, 0.0


class EnergyModel:
    """Each kernel's energy above idle from microbenchmarks of this card (hpc/energy_bench.py,
    fitted by hpc/energy_fit.py), in place of EnergAIzer's:

        mJ = e0 + mj_per_gb x GB + mj_per_gflop x GFLOP + mj_per_ms x t_roof
        t_roof (ms) = max(GB / roof_gb_per_ms, GFLOP / roof_gflop_per_ms)

    GB and GFLOP come from entry_features. e0 is a cost per launch. The t_roof term is power
    drawn for as long as the kernel runs whatever it does (the fit sets it to 0 unless it
    predicts held-out prompt sizes better). One CSV row per key: mm, bmm, softmax,
    elementwise, and elementwise:<op> for ops measured on their own. A kernel whose key has no
    row keeps EnergAIzer's energy. The CSV also carries host_wait_w, the power above idle while
    the GPU waits for the CPU (the bench's gap test).

    CURVES: a file next to the CSV, <stem>_curve.csv (key, gb, mj), prices its keys from the
    bench's own points instead: log-log interpolation in GB; below the smallest point its
    energy (a launch-bound kernel), above the largest its mJ per GB. A curve wins over a row of
    the same key, and an op's own row or curve over its class's. Why: one straight line per op,
    fitted on relative error, follows the many small kernels that stay in L2 (~25 mJ/GB) and
    under-prices the large ones that stream from HBM (85-120 mJ/GB) by 35-67%, and prefill's
    softmax and elementwise kernels are large."""

    COLUMNS = ('kernel_class', 'e0_mj', 'mj_per_gb', 'mj_per_gflop')
    OPTIONAL = ('mj_per_ms', 'roof_gb_per_ms', 'roof_gflop_per_ms')

    def __init__(self, coef, host_wait_w=float('nan'), source='', rows=None, curves=None):
        self.coef = dict(coef)          # key -> (e0, a, b, p, roof GB/ms, roof GFLOP/ms)
        self.curves = dict(curves or {})  # key -> (log GB, log mJ), sorted by GB
        self.host_wait_w = float(host_wait_w)
        self.source = source
        self.rows = rows if rows is not None else pd.DataFrame()

    @staticmethod
    def curve_path(path):
        return os.path.splitext(path)[0] + '_curve.csv'

    @staticmethod
    def make_curve(gb, mj):
        """(log GB, log mJ) through positive points, sorted; equal GB merged (mean of logs)."""
        d = pd.DataFrame(dict(gb=np.asarray(gb, float), mj=np.asarray(mj, float)))
        d = d[(d.gb > 0) & (d.mj > 0)]
        g = np.log(d.mj).groupby(d.gb).mean().sort_index()
        return np.log(g.index.to_numpy(float)), g.to_numpy(float)

    @staticmethod
    def curve_mj(curve, gb):
        lg, lm = curve
        if gb <= 0 or len(lg) == 0:
            return float(np.exp(lm[0])) if len(lm) else 0.0
        x = float(np.log(gb))
        if x <= lg[0]:
            return float(np.exp(lm[0]))
        if x >= lg[-1]:
            return float(np.exp(lm[-1] + x - lg[-1]))          # its last mJ per GB
        return float(np.exp(np.interp(x, lg, lm)))

    @classmethod
    def from_csv(cls, path):
        df = pd.read_csv(path)
        missing = set(cls.COLUMNS) - set(df.columns)
        if missing:
            raise SystemExit(f'{path} has no column(s) {sorted(missing)}: not a file from '
                             'hpc/energy_fit.py')
        coef = {}
        for r in df.to_dict('records'):
            opt = tuple(float(r[c]) if c in r and pd.notna(r[c]) else 0.0 for c in cls.OPTIONAL)
            coef[str(r['kernel_class'])] = tuple(float(r[c]) for c in cls.COLUMNS[1:]) + opt
        hw = float('nan')
        if 'host_wait_w' in df.columns and df.host_wait_w.notna().any():
            hw = float(df.host_wait_w.dropna().iloc[0])
        curves = {}
        cpath = cls.curve_path(path)
        if os.path.isfile(cpath):
            C = pd.read_csv(cpath)
            for key, g in C.groupby('key'):
                curves[str(key)] = cls.make_curve(g.gb, g.mj)
            print(f'energy model {os.path.basename(path)}: curves for {sorted(curves)} '
                  f'({os.path.basename(cpath)})')
        return cls(coef, hw, os.path.basename(path), df, curves)

    def lookup(self, key):
        c = self.coef.get(key)
        return c if c is not None else self.coef.get(str(key).split(':')[0])

    def mj(self, key, gb, gflop):
        """Energy above idle (mJ) for these features, None if the key has no row or curve."""
        key, cls_key = str(key), str(key).split(':')[0]
        for k in (key, cls_key):
            if k in self.curves:
                return self.curve_mj(self.curves[k], gb)
            if k in self.coef:
                break
        c = self.lookup(key)
        if c is None:
            return None
        e0, a, b, p, bw, fl = c
        t = 0.0
        if p > 0:
            t = max(gb / bw if bw > 0 else 0.0, gflop / fl if fl > 0 else 0.0)
        return e0 + a * gb + b * gflop + p * t

    def dyn_mj(self, q, op):
        return self.mj(*entry_features(q, op))

    def frame_by_row(self, df):
        """Per row of a sim_pass_ops frame (ekey, gb, gflop, dyn_mj): the model's mJ, or the
        row's own dyn_mj (EnergAIzer's) where the key has no fit."""
        out = []
        for key, gb, gf, d in zip(df.ekey, df.gb, df.gflop, df.dyn_mj):
            v = self.mj(key, float(gb), float(gf))
            out.append(v if v is not None else (0.0 if pd.isna(d) else float(d)))
        return pd.Series(out, index=df.index, dtype=float)

    def frame_mj(self, df):
        return float(self.frame_by_row(df).sum())

    @property
    def table(self):
        return self.rows


def _has_measured_price(extras, tag):
    """True for an extra kernel that engine.price_kernel prices from a measurement."""
    name = tag.partition('+')[2]
    if not name or extras is None:
        return False
    x = extras.kernel(name)
    return x is not None and getattr(x, 'price', None) is not None


class KernelTimeSwap:
    """The simulator with corrected kernel times and EnergAIzer's energies above idle.

    Every kernel the simulator prices gets
        new time = floor_ms + factor(pass kind, kernel class) x max(EnergAIzer ms - overhead_ms, 0)
    for the classes mm, bmm, softmax and elementwise, and keeps its energy above
    EnergAIzer's idle floor, so its power rises as its time shrinks. The step still lasts
    at least the CPU time fitted from the real runs (engine.py), so where the real
    executor was CPU-bound the simulator now is too.

    Two sources for the numbers:
    * add(): the REAL_KERNEL_TIMES diagnostic. overhead and floor are 0, and
          factor = real GPU ms of a class / EnergAIzer ms of the same kernels
      in the kernel check's profiled prefill and decode pass (section 5). The class
      totals of those two passes come out exactly right; other sizes reuse the factors.
      Per class, not per kernel: the profiler gives times per aten op, and the
      simulator's kernels do not line up one to one with the real ones. It answers: if
      every kernel took the real GPU's time and kept EnergAIzer's energy above idle,
      would the simulated trace match the real one in time and power?
    * from_csv(): a fit from hpc/calibrate.py. EnergAIzer's tables time each kernel in a
      loop that syncs after every launch, so each of its times carries a fixed cost
      (overhead_ms) the real card does not pay, and floor_ms is what the real card spends
      on a kernel that does almost nothing. A plain factor cannot remove a fixed cost:
      fitted at 512 tokens, it made every model's 128-token prefill 31-41% too slow.
      The same CSV may carry an energy patch (gemm_mj_per_gb > 0): EnergAIzer prices some
      decode GEMM shapes at about its idle power, so they get no energy above idle
      (OLMo-2-7B's 4096 x 4096, a third of its weights). A decode-sized GEMM (M <= 16)
      priced below broken_w above idle gets its weights' GB x gemm_mj_per_gb instead.
    * energy (an EnergyModel, set by the caller): every kernel's energy above idle from the
      card's microbenchmarks instead of EnergAIzer's (and the patch above is then unused).
      Extras with a measured price keep it. Times are unaffected.
    """

    CLASSES = ('mm', 'bmm', 'softmax', 'elementwise')
    FIXED = ('overhead_ms', 'floor_ms', 'gemm_mj_per_gb', 'broken_w')   # one value per CSV
    DECODE_M_MAX = 16

    def __init__(self, overhead_ms=0.0, floor_ms=0.0, gemm_mj_per_gb=0.0, broken_w=0.0):
        self.rows, self.factor = [], {}
        self.overhead_ms, self.floor_ms = float(overhead_ms), float(floor_ms)
        self.gemm_mj_per_gb, self.broken_w = float(gemm_mj_per_gb), float(broken_w)
        self.energy = None

    def add(self, kind, case, table):
        """table: one kernel-check case, indexed by op label, with real_gpu_ms and
        energaizer_ms per pass."""
        real, sim = collections.Counter(), collections.Counter()
        for label, row in table.iterrows():
            c = _label_class(str(label))
            real[c] += float(row['real_gpu_ms'])
            sim[c] += float(row['energaizer_ms'])
        for c in self.CLASSES:
            f = real[c] / sim[c] if real[c] > 0 and sim[c] > 0 else 1.0
            self.factor[(kind, c)] = f
            self.rows.append(dict(kind=kind, case=case, kernel_class=c, real_gpu_ms=real[c],
                                  energaizer_ms=sim[c], time_factor=f))

    @property
    def table(self):
        return pd.DataFrame(self.rows)

    def kernel_ms(self, kind, cls, t_ms):
        """Corrected time of kernels of one pass kind and class; t_ms is EnergAIzer's ms,
        one number or an array."""
        f = self.factor.get((kind, cls), 1.0)
        work = np.maximum(np.asarray(t_ms, dtype=float) - self.overhead_ms, 0.0)
        return self.floor_ms + f * work

    def broken(self, cls, m, t_ms, dyn_mj):
        """True where EnergAIzer prices a decode-sized GEMM (class mm, M <= 16) below
        broken_w above its idle floor: a broken table row. Numbers or arrays."""
        t, d = np.asarray(t_ms, dtype=float), np.asarray(dyn_mj, dtype=float)
        m = np.asarray(m, dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            w_above_idle = np.where(t > 0, d / t, np.inf)
        return ((self.gemm_mj_per_gb > 0) & (np.asarray(cls) == 'mm') & (m >= 1)
                & (m <= self.DECODE_M_MAX) & (w_above_idle < self.broken_w))

    def dyn_mj(self, cls, m, n, k, t_ms, dyn_mj):
        """Energy above idle (mJ): EnergAIzer's, except that a broken decode GEMM gets its
        N x K bf16 weights' GB x gemm_mj_per_gb."""
        fixed = self.gemm_mj_per_gb * 2.0 * np.asarray(n, float) * np.asarray(k, float) / 1e9
        return np.where(self.broken(cls, m, t_ms, dyn_mj), fixed, np.asarray(dyn_mj, float))

    @classmethod
    def from_csv(cls, path):
        """Numbers fitted elsewhere: a CSV with kind, kernel_class and time_factor, and
        optionally overhead_ms, floor_ms, gemm_mj_per_gb and broken_w (one value each,
        repeated on every row)."""
        df = pd.read_csv(path)
        missing = {'kind', 'kernel_class', 'time_factor'} - set(df.columns)
        if missing:
            raise SystemExit(f'{path} has no column(s) {sorted(missing)}')
        fixed = []
        for col in cls.FIXED:
            if col in df.columns and df[col].nunique() > 1:
                raise SystemExit(f'{path}: {col} differs between rows')
            fixed.append(float(df[col].iloc[0]) if col in df.columns else 0.0)
        swap = cls(*fixed)
        for r in df.itertuples():
            swap.factor[(r.kind, r.kernel_class)] = float(r.time_factor)
        swap.rows = df.assign(source=os.path.basename(path)).to_dict('records')
        return swap

    def install(self):
        """Wrap dynshape.engine.price_kernel, which the engine and compare() both call."""
        import dynshape.engine as eng
        if getattr(eng.price_kernel, 'time_swap', False):
            raise RuntimeError('KernelTimeSwap is already installed')
        if not self.factor:
            print('kernel times: EnergAIzer\'s (no time factors)')
        for kind in ('prefill', 'decode'):
            if self.factor and not any(k == kind for k, _c in self.factor):
                print(f'NOTE: no kernel check for {kind} passes; their times stay EnergAIzer\'s')
        orig, swap = eng.price_kernel, self

        def price_kernel(predictor, q, op, tag='', extras=None, idle_w=eng.IDLE_W):
            t_ms, _p, e_j = orig(predictor, q, op, tag, extras, idle_w)
            kind = 'decode' if tag.partition('+')[0].endswith('decode') else 'prefill'
            cls = _entry_class(q, op)
            t2 = max(float(swap.kernel_ms(kind, cls, t_ms)), 1e-4)
            dyn_j = e_j - idle_w * t_ms / 1000.0                     # energy above idle, kept
            model_mj = None
            if swap.energy is not None and not _has_measured_price(extras, tag):
                model_mj = swap.energy.dyn_mj(q, op)
            if model_mj is not None:                                 # the card's own model
                dyn_j = model_mj / 1000.0
            elif swap.gemm_mj_per_gb > 0 and cls == 'mm':
                dyn_j = float(swap.dyn_mj(cls, q.get('dimM', 0), q.get('dimN', 0),
                                          q.get('dimK', 0), t_ms, 1000.0 * dyn_j)) / 1000.0
            e2 = dyn_j + idle_w * t2 / 1000.0
            return t2, e2 / (t2 / 1000.0), e2

        price_kernel.time_swap = True
        eng.price_kernel = price_kernel


def fit_host(real_runs_, run_names, host_time, host_wait_w):
    """CPU time per step, fitted from the real runs (section 5b / 8b)."""
    banner('CPU time per step, fitted from the real runs')
    rows, gaps = [], []
    for name in run_names:
        for run in real_runs_[name]:
            st = run['steps']
            for i, s in enumerate(st):
                rows.append(dict(condition=name, step_ms=1000.0 * (s['t_end_s'] - s['t_start_s']),
                                 passes=len(s['pieces']), tokens=sum(p[2] for p in s['pieces'])))
                if i + 1 < len(st):
                    g = 1000.0 * (st[i + 1]['t_start_s'] - s['t_end_s'])
                    if 0.0 <= g < 20.0:                      # back to back, no idle wait between
                        gaps.append(g)
    hostdata = pd.DataFrame(rows)
    A = np.c_[hostdata['passes'], hostdata['tokens'], np.ones(len(hostdata))]
    coef, *_ = np.linalg.lstsq(A, hostdata['step_ms'].to_numpy(), rcond=None)
    per_pass, per_token, per_step = (max(0.0, float(c)) for c in coef)
    fit = A @ np.array([per_pass, per_token, per_step])
    resid = hostdata['step_ms'].to_numpy() - fit
    denom = float(((hostdata['step_ms'] - hostdata['step_ms'].mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / denom if denom > 0 else float('nan')
    gap_ms = float(np.median(gaps)) if gaps else 0.05
    host = (dict(host_ms_per_pass=per_pass, host_ms_per_token=per_token,
                 host_ms_per_step=per_step, host_wait_w=host_wait_w, gap_ms=gap_ms)
            if host_time else {})
    print(f'real step time = {per_pass:.2f} ms per pass + {per_token:.4f} ms per token '
          f'+ {per_step:.2f} ms per step   (R^2 {r2:.3f} over {len(hostdata)} steps)')
    print(f'gap between back-to-back steps: {gap_ms:.2f} ms (median of {len(gaps)})')
    print('the simulator will use these' if host_time else 'HOST_TIME is off: kernel time only')
    hostdata = hostdata.assign(fit_ms=fit)
    show(hostdata.groupby('condition')[['step_ms', 'fit_ms']].median(), digits=2)
    return host, hostdata


def idle_floors(real_runs_, run_names, idle_w, have_energy, trim_s=0.3, min_gap_s=0.5,
                need_s=2.0):
    """Each run's idle floor from its own idle gaps (section 5c / 8c)."""
    banner('The idle floor during each run')

    def in_run_idle_w(run):
        cum = cumulative_energy(run['nvml'], have_energy)
        spans = [(a + trim_s, b) for a, b in run['idles'] if b - a >= min_gap_s + trim_s]
        secs = sum(b - a for a, b in spans)
        if secs < need_s:
            return idle_w, secs, 'start (too few idle gaps)'
        return sum(energy_between(cum, a, b) for a, b in spans) / secs, secs, 'idle gaps'

    floor, rows = {}, []
    for name in run_names:
        floor[name] = []
        for k, run in enumerate(real_runs_[name]):
            w, secs, src = in_run_idle_w(run)
            floor[name].append(w)
            rows.append(dict(condition=name, run=k + 1, start_idle_w=idle_w, in_run_idle_w=w,
                             above_start_w=w - idle_w, idle_gap_s=secs, floor_from=src))
    floors = pd.DataFrame(rows)
    show(floors, digits=2)
    return floor, floors


def dyn_energy(tr, floor):
    """Energy above an idle floor, over the whole trace."""
    return tr.total_energy_j - floor * tr.total_time_ms / 1000.0


def compare(S):
    """Section 7 / 9: simulate each condition, and price the real steps.

    S needs: RUN, REAL_RUNS, rw, gee, XS, IDLE_W, LUT_IDLE_W, HOST, FLOOR, have_energy,
    sched_for, make_traffic, engine_kwargs, bucketing.
    "Same steps" prices each real step's kernels, and (as the engine does on its own clock)
    charges HOST['host_wait_w'] above idle for the part of the real step they do not fill.
    Returns (SUMMARY, SIM, REAL_TR, PRED_TR, STEPS)."""
    from dynshape import (EngineConfig, EngineTrace, IterationRecord, Segment, run_engine,
                          kernel_work, WORK_FIELDS, iteration_token_shapes, Piece)
    from dynshape.engine import price_kernel
    from dynshape.mixed import build_iteration_kernels_tagged

    banner('Simulate each condition, and price the real steps')
    skipped = collections.Counter()
    host_wait_w = float((S.HOST or {}).get('host_wait_w', 0.0))

    def expand(pieces, exact):
        ps = [Piece(kind=k, request_id=r, tokens=t, context=c) for k, r, t, c in pieces]
        with (S.bucketing.exact() if exact else contextlib.nullcontext()):
            return ps, build_iteration_kernels_tagged(S.rw, ps, fuse_linear=False, extras=S.XS)

    def work_vector(ps, tagged):
        sh = iteration_token_shapes(ps)
        share = sh['prefill_tokens'] / sh['total_tokens'] if sh['total_tokens'] else 0.0
        w = {f: 0.0 for f in WORK_FIELDS}
        for (q, op), tag in tagged:
            phase = tag.partition('+')[0]          # an extra kernel is tagged '<phase>+<name>'
            fl, by, wb = kernel_work(q, op, strict=False)
            if phase.endswith('prefill') or phase.endswith('decode'):
                w['attn_flops'] += fl
                w['attn_bytes'] += by
                w['prefill_flops' if phase.endswith('prefill') else 'decode_flops'] += fl
            else:
                w['linear_flops'] += fl
                w['linear_bytes'] += by
                w['weight_bytes'] += wb
                w['prefill_flops'] += fl * share
                w['decode_flops'] += fl * (1.0 - share)
        return sh, w

    def predicted_dynamic(tagged):
        t_ms = e_j = 0.0
        for (q, op), tag in tagged:
            try:
                kt, _kp, ke = price_kernel(S.gee, q, op, tag, S.XS, S.LUT_IDLE_W)
            except Exception:
                skipped[op[0]] += 1
                continue
            t_ms += kt
            e_j += ke
        return e_j - S.LUT_IDLE_W * t_ms / 1000.0, t_ms

    def build_traces(name, run):
        nv, end = run['nvml'], run['work_end_s']
        cum = cumulative_energy(nv, S.have_energy)
        events = sorted([(s['t_start_s'], 'step', s) for s in run['steps']]
                        + [(a, 'idle', None) for a, _b in run['idles']], key=lambda ev: ev[0])
        starts = [ev[0] for ev in events] + [end]
        cfg = EngineConfig(scheduler=S.sched_for(name), fuse_linear=False, idle_w=S.IDLE_W,
                           extras=S.XS)
        real = EngineTrace(requests=list(run['requests']), scheduler_report=run['sched_report'],
                           config=cfg)
        pred = EngineTrace(requests=list(run['requests']), scheduler_report=run['sched_report'],
                           config=cfg)
        rows = []

        def add_idle(a, b):
            e = energy_between(cum, a, b)
            real.idle_segments.append(Segment(kind='IDLE', t_start_ms=1000 * a,
                                              time_ms=1000 * (b - a), power_w=e / (b - a),
                                              energy_j=e, op='idle'))
            pred.idle_segments.append(Segment(kind='IDLE', t_start_ms=1000 * a,
                                              time_ms=1000 * (b - a), power_w=S.IDLE_W,
                                              energy_j=S.IDLE_W * (b - a), op='idle'))

        if starts[0] > 0:
            add_idle(0.0, starts[0])
        for i, (a, kind, s) in enumerate(events):
            b = starts[i + 1]
            if b <= a:
                continue
            if kind == 'idle':
                add_idle(a, b)
                continue
            dur = s['t_end_s'] - a
            span = max(b - a, dur)
            gap = span - dur
            ps, exact_kernels = expand(s['pieces'], exact=True)
            sh, work = work_vector(ps, exact_kernels)
            _, sim_kernels = expand(s['pieces'], exact=False)
            dyn_j, kern_ms = predicted_dynamic(sim_kernels)
            e_real = energy_between(cum, a, a + span)
            e_pred = S.IDLE_W * span + dyn_j + host_wait_w * max(0.0, dur - kern_ms / 1000.0)
            inside = nv.power_w[(nv.t_work_s >= a) & (nv.t_work_s <= a + span)]
            common = dict(t_start_ms=1000 * a, duration_ms=1000 * dur, gap_ms=1000 * gap,
                          decode_batch=sh['decode_batch'], prefill_chunks=sh['prefill_chunks'],
                          prefill_tokens=sh['prefill_tokens'], decode_tokens=sh['decode_batch'],
                          total_tokens=sh['total_tokens'], context_mean=sh['context_mean'],
                          context_max=sh['context_max'], n_kernels=len(exact_kernels),
                          n_skipped=0, energy_fused_j=np.nan, energy_attn_prefill_j=np.nan,
                          energy_attn_decode_j=np.nan,
                          n_waiting=s['n_waiting'], n_running=s['n_running'],
                          kv_blocks=s['kv_blocks'], kv_utilisation=s['kv_utilisation'],
                          preemptions_total=s['preemptions_total'], **work)
            real.iterations.append(IterationRecord(
                idx=len(real.iterations), energy_j=e_real, avg_power_w=e_real / span,
                peak_power_w=float(inside.max()) if len(inside) else e_real / span, **common))
            pred.iterations.append(IterationRecord(
                idx=len(pred.iterations), energy_j=e_pred, avg_power_w=e_pred / span,
                peak_power_w=np.nan, **common))
            rows.append(dict(real_ms=1000 * dur, sim_kernel_ms=kern_ms, passes=len(ps),
                             prefill_tokens=sh['prefill_tokens']))
        return real, pred, rows

    SIM, REAL_TR, PRED_TR, STEPS = {}, {}, {}, []
    for name in S.RUN:
        t0, shapes0 = time.time(), len(S.gee.cache)
        SIM[name] = run_engine(S.make_traffic(name), S.rw, S.gee,
                               EngineConfig(scheduler=S.sched_for(name), fuse_linear=False,
                                            record_kernels_until_ms=0.0, idle_w=S.LUT_IDLE_W,
                                            extras=S.XS, **S.engine_kwargs, **S.HOST))
        REAL_TR[name], PRED_TR[name] = [], []
        for k, run in enumerate(S.REAL_RUNS[name]):
            real, pred, rows = build_traces(name, run)
            REAL_TR[name].append(real)
            PRED_TR[name].append(pred)
            STEPS += [dict(condition=name, run=k + 1, **r) for r in rows]
        new_shapes = len(S.gee.cache) - shapes0
        print(f'{name:14s} simulated and priced in {time.time() - t0:.0f} s '
              f'({new_shapes:,} new shapes)', flush=True)
    STEPS = pd.DataFrame(STEPS)
    print(f'kernels EnergAIzer could not price: {dict(skipped) or "none"}')
    if S.XS is not None:
        print('simulator:', SIM[S.RUN[0]].shape_report)

    rows = []
    for name in S.RUN:
        sim = SIM[name]
        ss = sim.summary()
        sim_wall = sim.total_time_ms / 1000.0
        sim_dyn = dyn_energy(sim, S.LUT_IDLE_W)
        for k, (real, pred) in enumerate(zip(REAL_TR[name], PRED_TR[name])):
            sr = real.summary()
            wall = real.total_time_ms / 1000.0
            floor = S.FLOOR[name][k]
            real_dyn = dyn_energy(real, floor)
            real_dyn_start = dyn_energy(real, S.IDLE_W)
            rows.append({
                'condition': name, 'run': k + 1, 'requests': sr['requests'],
                'idle_w_start': S.IDLE_W, 'idle_w_in_run': floor,
                'dyn_j_real_start_floor': real_dyn_start,
                'steps_real': sr['iterations'], 'steps_sim': ss['iterations'],
                'wall_s_real': wall, 'wall_s_sim': sim_wall,
                'dyn_j_real': real_dyn, 'dyn_j_sim_same_steps': dyn_energy(pred, S.IDLE_W),
                'dyn_j_sim': sim_dyn,
                'avg_dyn_w_real': real_dyn / wall, 'avg_dyn_w_sim': sim_dyn / sim_wall,
                'board_w_real': sr['avg_power_w_wallclock'],
                'board_w_sim': ss['avg_power_w_wallclock'],
                'tokens_per_s_real': sr['output_tokens_per_s'],
                'tokens_per_s_sim': ss['output_tokens_per_s'],
                'ttft_p50_s_real': sr['ttft_p50_s'], 'ttft_p50_s_sim': ss['ttft_p50_s'],
                'itl_p50_ms_real': sr['itl_p50_ms'], 'itl_p50_ms_sim': ss['itl_p50_ms']})
    SUMMARY = pd.DataFrame(rows)
    SUMMARY['wall_ratio_sim_over_real'] = SUMMARY.wall_s_sim / SUMMARY.wall_s_real
    SUMMARY['dyn_err_same_steps_pct'] = 100 * (SUMMARY.dyn_j_sim_same_steps / SUMMARY.dyn_j_real - 1)
    SUMMARY['dyn_err_sim_pct'] = 100 * (SUMMARY.dyn_j_sim / SUMMARY.dyn_j_real - 1)
    SUMMARY['dyn_err_same_steps_start_floor_pct'] = \
        100 * (SUMMARY.dyn_j_sim_same_steps / SUMMARY.dyn_j_real_start_floor - 1)
    SUMMARY['dyn_err_sim_start_floor_pct'] = \
        100 * (SUMMARY.dyn_j_sim / SUMMARY.dyn_j_real_start_floor - 1)
    show(SUMMARY.set_index(['condition', 'run']).T, 'SUMMARY')
    return SUMMARY, SIM, REAL_TR, PRED_TR, STEPS


SIM_COLOR = '#FFB300'                      # bright amber-yellow: the simulator, own clock
PREFILL_C, DECODE_C = '#6a3d9a', '#1b9e77'  # traffic bars: prefill purple, decode green


def plot_all(S, SUMMARY, SIM, REAL_TR, PRED_TR, STEPS):
    """Section 8 / 10: the three figures, saved into S.OUT. Returns (SERIES, CORR)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def dt_for(name):
        return S.CONDITIONS[name].get('dt', S.PLOT_DT_S)

    def dyn_series(tr, floor, total_s, dt_s):
        t_ms, p = tr.resample(dt_ms=1000 * dt_s, total_ms=1000 * total_s, pad_power_w=floor)
        return t_ms / 1000.0, p - floor

    def traffic_series(run, total_s, dt_s):
        n = int(np.ceil(total_s / dt_s)) + 1
        arrivals, prefill, decode = np.zeros(n), np.zeros(n), np.zeros(n)
        for r in run['requests']:
            i = int(r.arrived_at // dt_s)
            if 0 <= i < n:
                arrivals[i] += 1
        for s in run['steps']:
            i = int(s['t_start_s'] // dt_s)
            if 0 <= i < n:
                for kind, _rid, _tokens, _ctx in s['pieces']:
                    if kind == 'prefill':
                        prefill[i] += 1
                    else:
                        decode[i] += 1
        return np.arange(n) * dt_s, arrivals, prefill, decode

    SERIES, CORR, GROUPS = {}, {}, {}
    for name in S.RUN:
        GROUPS.setdefault(S.CONDITIONS[name].get('scale', 'base'), []).append(name)

    for tag, names in GROUPS.items():
        fig = plt.figure(figsize=(13, 4.6 * len(names)))
        gs = fig.add_gridspec(2 * len(names), 1, height_ratios=[3.0, 1.3] * len(names),
                              hspace=0.6)
        for j, name in enumerate(names):
            dt = dt_for(name)
            ax = fig.add_subplot(gs[2 * j])
            axt = fig.add_subplot(gs[2 * j + 1], sharex=ax)
            real, pred, sim = REAL_TR[name][0], PRED_TR[name][0], SIM[name]
            total = max(real.total_time_ms, sim.total_time_ms) / 1000.0
            t, p_real = dyn_series(real, S.FLOOR[name][0], total, dt)
            _, p_pred = dyn_series(pred, S.IDLE_W, total, dt)
            _, p_sim = dyn_series(sim, S.LUT_IDLE_W, total, dt)
            n = min(len(t), len(p_pred), len(p_sim))
            SERIES[name] = pd.DataFrame({'t_s': t[:n], 'real_dyn_w': p_real[:n],
                                         'sim_same_steps_dyn_w': p_pred[:n],
                                         'sim_dyn_w': p_sim[:n]})
            ser = SERIES[name]
            m = (ser.t_s < real.total_time_ms / 1000.0).to_numpy()
            CORR[name] = (float(np.corrcoef(ser.real_dyn_w[m], ser.sim_dyn_w[m])[0, 1])
                          if m.sum() > 2 else np.nan)
            ax.step(ser.t_s, ser.sim_dyn_w, where='post', color=SIM_COLOR, lw=2.6,
                    label=getattr(S, 'SIM_LABEL', 'simulator, its own clock'))
            ax.step(ser.t_s, ser.real_dyn_w, where='post', color='black', lw=1.3,
                    label='real A100 (NVML)')
            s = SUMMARY[(SUMMARY.condition == name) & (SUMMARY.run == 1)].iloc[0]
            ax.set_title(f'{name} ({dt:g} s windows): real {s.wall_s_real:.1f} s vs simulated '
                         f'{s.wall_s_sim:.1f} s   |   energy above idle: real {s.dyn_j_real:.0f} J, '
                         f'simulator {s.dyn_j_sim:.0f} J ({s.dyn_err_sim_pct:+.0f}%)   |   '
                         f'r = {CORR[name]:.2f}', fontsize=10)
            ax.set_ylabel('power above idle (W)')
            ax.grid(alpha=.25)
            ax.legend(prop={'size': 13, 'weight': 'bold'}, loc='upper right')
            plt.setp(ax.get_xticklabels(), visible=False)

            tt, arrivals, prefill, decode = traffic_series(S.REAL_RUNS[name][0], total, dt)
            arrivals, prefill, decode = arrivals / dt, prefill / dt, decode / dt
            axt.bar(tt, prefill, width=dt, align='edge', color=PREFILL_C, label='prefill passes')
            axt.bar(tt, decode, width=dt, align='edge', bottom=prefill, color=DECODE_C,
                    label='decode passes')
            axt.step(tt, arrivals, where='post', color='black', lw=1.0, ls=':',
                     label='requests arriving')
            axt.set_ylabel('prefill + decode runs/s (bars),\nnew requests/s (dotted)', fontsize=8)
            axt.set_xlabel('time from first request (s)', fontsize=8)
            axt.grid(alpha=.25)
            axt.legend(fontsize=7, loc='upper right', ncol=3)
        fig.savefig(os.path.join(S.OUT, 'fig_power_traces' + ('' if tag == 'base' else f'_{tag}')
                                 + '.png'), dpi=120, bbox_inches='tight')
        plt.close(fig)

    label = {'real': 'real A100', 'sim': 'simulator, own clock'}
    color = {'real': 'black', 'sim': SIM_COLOR}
    S1 = SUMMARY[SUMMARY.run == 1].set_index('condition').loc[S.RUN]
    panels = [('time the run took (s)', [('real', 'wall_s_real'), ('sim', 'wall_s_sim')], False),
              ('energy above idle (J, log scale)', [('real', 'dyn_j_real'), ('sim', 'dyn_j_sim')],
               True),
              ('average power above idle (W)', [('real', 'avg_dyn_w_real'),
                                                ('sim', 'avg_dyn_w_sim')], False)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    x = np.arange(len(S.RUN))
    for ax, (title, bars, logy) in zip(axes, panels):
        w = 0.8 / len(bars)
        for j, (who, col) in enumerate(bars):
            ax.bar(x + (j - (len(bars) - 1) / 2) * w, S1[col].to_numpy(), w,
                   color=color[who], edgecolor='#555555', linewidth=0.4, label=label[who])
        if logy:
            ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels(S.RUN, rotation=30, ha='right', fontsize=8)
        ax.set_title(title)
        ax.grid(alpha=.25, axis='y')
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(S.OUT, 'fig_summary_bars.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    palette = ['#2ca02c', '#1f77b4', '#ff7f0e', '#9467bd', '#d62728', '#8c564b',
               '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    for name, c in zip(S.RUN, palette * 3):
        g = STEPS[(STEPS.condition == name) & (STEPS.run == 1)]
        ax[0].scatter(g.sim_kernel_ms, g.real_ms, s=7, alpha=.5, color=c, label=name)
        ax[1].scatter(g.passes, g.real_ms - g.sim_kernel_ms, s=7, alpha=.5, color=c, label=name)
    lim = [0, max(STEPS.real_ms.max(), STEPS.sim_kernel_ms.max())]
    ax[0].plot(lim, lim, 'k--', lw=.8, label='equal')
    ax[0].set_xlabel('simulator: kernel time for the step (ms)')
    ax[0].set_ylabel('real: measured step time (ms)')
    ax[0].set_title('step time, same steps')
    ax[1].set_xlabel('forward passes in the step')
    ax[1].set_ylabel('real minus simulated (ms)')
    ax[1].set_title('time the simulator does not model')
    for a in ax:
        a.grid(alpha=.25)
        a.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(S.OUT, 'fig_step_time.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    per_pass = (STEPS.real_ms - STEPS.sim_kernel_ms) / STEPS.passes
    overhead = STEPS.assign(per_pass=per_pass).groupby('condition').per_pass.median()
    for name in S.RUN:
        if name in overhead.index:
            print(f'{name:14s} real minus simulated time per forward pass: '
                  f'{overhead[name]:.2f} ms (median)')
    return SERIES, CORR


def export(S, SIM, REAL_TR, PRED_TR, SUMMARY, STEPS, SERIES, tables, settings_row, zip_name):
    """Section 9 / 11: CSVs into S.OUT, then one zip of them in the run folder."""
    import zipfile
    OUT = S.OUT

    def sfx(k):
        return '' if S.REPEATS == 1 else f'_run{k + 1}'

    def dt_for(name):
        return S.CONDITIONS[name].get('dt', S.PLOT_DT_S)

    for name in S.RUN:
        sim_iters, sim_reqs, _ = SIM[name].to_dataframes()
        sim_iters.to_csv(os.path.join(OUT, f'sim_{name}_iterations.csv'), index=False)
        sim_reqs.to_csv(os.path.join(OUT, f'sim_{name}_requests.csv'), index=False)
        for k, (real, pred) in enumerate(zip(REAL_TR[name], PRED_TR[name])):
            real_iters, real_reqs, _ = real.to_dataframes()
            real_iters.to_csv(os.path.join(OUT, f'real_{name}{sfx(k)}_iterations.csv'), index=False)
            real_reqs.to_csv(os.path.join(OUT, f'real_{name}{sfx(k)}_requests.csv'), index=False)
            pred.to_dataframes()[0].to_csv(
                os.path.join(OUT, f'sim_same_steps_{name}{sfx(k)}_iterations.csv'), index=False)
            S.REAL_RUNS[name][k]['nvml'].to_csv(os.path.join(OUT, f'nvml_{name}{sfx(k)}.csv'),
                                                index=False)
        if name in SERIES:
            SERIES[name].to_csv(os.path.join(OUT, f'power_{int(dt_for(name) * 1000)}ms_{name}.csv'),
                                index=False)

    SUMMARY.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    STEPS.to_csv(os.path.join(OUT, 'steps_real_vs_sim.csv'), index=False)
    for fname, df, index in tables:
        if df is not None and len(df):
            df.to_csv(os.path.join(OUT, fname), index=index)
    if S.XS is not None:
        S.XS.save(os.path.join(OUT, 'extras.json'))       # with the measured prices, if any
    pd.DataFrame([settings_row]).to_csv(os.path.join(OUT, 'settings.csv'), index=False)

    zpath = os.path.join(S.run_dir, zip_name)
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(OUT)):
            z.write(os.path.join(OUT, f), f)
    files = sorted(os.listdir(OUT))
    print(f'{zpath}: {len(files)} files')
    for f in files:
        print('  ', f)
    return zpath


def headline(SUMMARY, CORR):
    """One line per condition, at the very end of the log."""
    banner('RESULT (energy above idle; time; shape)')
    for r in SUMMARY.itertuples():
        print(f'{r.condition:10s} run {r.run}: energy real {r.dyn_j_real:8.1f} J | simulator '
              f'{r.dyn_j_sim:8.1f} J ({r.dyn_err_sim_pct:+5.0f}%) | same steps '
              f'{r.dyn_j_sim_same_steps:8.1f} J ({r.dyn_err_same_steps_pct:+5.0f}%) | wall real '
              f'{r.wall_s_real:6.1f} s, sim {r.wall_s_sim:6.1f} s | r = '
              f'{CORR.get(r.condition, float("nan")):.2f}')
    sys.stdout.flush()
