# Running the A100 validation on NYU Torch

These jobs replace the two Colab notebooks: `notebooks/A100_Validation_Colab.ipynb` (GPT-2) and `notebooks/A100_Qwen3_14B_Colab.ipynb` (Qwen3-14B). They use the same settings, measurements and simulator, and write the same output files.

Each notebook is split into two jobs:

- **measure** runs on one A100 for 10–20 minutes. It measures the idle floor, checks the clock, profiles kernels, runs the real traffic and times the measured prices. It saves everything to `measure.pkl`.
- **simulate** runs on CPU only. It builds EnergAIzer, runs the simulator and writes the CSVs, figures and zip.

`run.sh` submits both and chains them with `--dependency=afterok`. Splitting them matters because EnergAIzer's pricing was most of the notebooks' run time and leaves the GPU idle, and Torch cancels GPU jobs that use too little of the GPU.

GPT-2 has run on Torch (7 Dec 2026). Qwen3-14B and the four models added after it (Qwen3-32B, OLMo-2-7B, OLMo-2-13B, Phi-4) have not run yet. Expect small fixes on their first pass.

## Files

| file | what it does |
|---|---|
| `run.sh` | submits everything: `stage`, `smoke`, `gpt2`, `qwen3`, `simulate RUN_DIR` |
| `config.sh` | paths and knobs (all under `/scratch/$USER/powersim`; each can be overridden) |
| `stage.SBATCH`, `stage.py`, `setup_env.sh`, `check_env.py` | one-time setup on a CPU node: missing packages added to the overlay, EnergAIzer and its tables, model weights, unit tests |
| `smoke.SBATCH`, `smoke.py` | a few minutes on an A100 that checks everything the real runs need |
| `measure.SBATCH`, `simulate.SBATCH` | the two halves of a run |
| `gpt2_run.py`, `qwen3_run.py` | the notebooks' code, as `measure` and `simulate` steps. `qwen3_run.py` also runs Qwen3-32B, OLMo-2 and Phi-4: `$MODEL_ID` picks the checkpoint |
| `ps_common.py` | code the two models share (NVML sampler, run loop, simulator comparison, plots, export, the card energy model) |
| `energy_bench.py`, `energy_fit.py`, `energy_report.py` (+ `.SBATCH`), `fetch.SBATCH` | the card's own energy model: `run.sh energy`, then `energy-cold`, `energy-refit`, and `heldout` for models nothing was fitted on |
| `freq_rule.py`, `freq_report.py`, `freq.SBATCH` | the clock sweep, `run.sh freq`: each clock predicted from the others, and the report |
| `card_report.py`, `card_report.SBATCH` | another card type, `CARD=h100 run.sh newcard`: the A100 against that card, every variant, per phase |

## Steps

**0 · On the Mac:** push this folder.

```bash
cd ~/Desktop/AI_DC/Making_my_own_power_trace_sim/My_Code
git add hpc && git commit -m "Torch sbatch jobs for the A100 validation" && git push origin extra-kernels
```

**1 · On the Torch login node** (a `torch-login-*` prompt; never submit from inside a compute-node session): get the code and stage everything. By default this downloads all six models into `/scratch/$USER/hf_cache`, about 210 GB. OLMo-2 alone is about 84 GB because it is stored in fp32. Models already in the cache are skipped. To stage only some, run `STAGE_MODELS=Qwen/Qwen3-32B,microsoft/phi-4 bash hpc/run.sh stage`.

The stage job does three things:
- It adds what EnergAIzer and the simulator need to the existing overlay, `/scratch/$USER/power/power.ext3`, and keeps the overlay's own torch. This uses `--fakeroot`, so no other job may have the overlay open while it runs.
- It downloads EnergAIzer's tables and the model weights.
- It runs the unit tests.

```bash
export SBATCH_ACCOUNT=<your account>          # every new login session; my_slurm_accounts lists them
mkdir -p /scratch/$USER/powersim && cd /scratch/$USER/powersim
git clone -b extra-kernels https://github.com/shubhamOjha1000/dynamic_shape_power_sim.git
cd dynamic_shape_power_sim
bash hpc/run.sh stage
```

The log ends with `STAGE DONE`. Its offline check prints one line per model. For each LLM, that line gives its template layout and entry count; a model with no template fails the stage.

GPU jobs ask for `--gres=gpu:1 --constraint=a100` with no partition, and land on `a100_tandon` (`ga*` nodes). Every job sets `HF_HOME=/scratch/$USER/hf_cache`, whatever the login shell has.

**2 · Smoke test on an A100** (about 5 minutes):

```bash
bash hpc/run.sh smoke
```

The log must end with `SMOKE PASSED` and show `CLOCK OK: 900 MHz under load`.

**3 · GPT-2:**

```bash
bash hpc/run.sh gpt2
```

This prints the run folder, `/scratch/$USER/powersim/runs/gpt2_<time>/`. The results are its `compare_out/` folder and `sim_vs_real.zip`. The last lines of the simulate log give the energy for each condition, real against simulated.

**4 · Qwen3-14B:**

```bash
bash hpc/run.sh qwen3
```

This writes `qwen3-14b_sim_vs_real.zip` in its own run folder.

**4b · The other LLMs.** Each mode below runs the same measure and simulate steps as Qwen3-14B. Each one gets its own run folder, `runs/<mode>_<time>/`, and zip, `<model>_sim_vs_real.zip`.

| mode | checkpoint | bf16 on the GPU | template entries per pass (+ extras prefill / decode) | layout |
|---|---|---|---|---|
| `qwen3-32b` | Qwen/Qwen3-32B | 65.5 GB | 3,858 (+330 / +266) | Qwen3. The KV pool is ~10 GB, enough for these conditions. Its measure limit is 60 min, simulate 6 h |
| `olmo2-7b` | allenai/OLMo-2-1124-7B | 14.6 GB | 2,000 (+106 / +74) | norms after each sublayer, RoPE in fp32, no GQA |
| `olmo2-13b` | allenai/OLMo-2-1124-13B | 27.4 GB | 2,496 (+130 / +90) | same as OLMo-2-7B |
| `phi4` | microsoft/phi-4 | 29.3 GB | 1,738 (+210 / +170) | fused qkv and gate_up GEMMs, one more `cat` after each RoPE |

```bash
bash hpc/run.sh qwen3-32b
bash hpc/run.sh olmo2-7b
bash hpc/run.sh olmo2-13b
bash hpc/run.sh phi4
```

The template counts come from transformers 4.57.6's source and have not been checked on a GPU. The first thing to read in each simulate log is the kernel check, `real N kernels ... | every op matches` or `k ops differ: ...`, which compares them against the profiler. If ops differ, fix `dynshape/llama.py` and rerun only the CPU half with `bash hpc/run.sh simulate <run_dir>`.

**5 · Bring the results back.** Download the zip with Open OnDemand's file browser, or copy it with `scp` from the Mac.

### Day-to-day

- After changing code on the Mac: `git push` there, then `git pull` in `/scratch/$USER/powersim/dynamic_shape_power_sim`.
- To run only some conditions: `CONDITIONS=light bash hpc/run.sh gpt2`.
- To redo only the CPU half, for example after a simulator change: `bash hpc/run.sh simulate /scratch/$USER/powersim/runs/gpt2_<time>`. The GPU measurements are reused.
- A diagnostic, for LLM runs only: `REAL_KERNEL_TIMES=1 bash hpc/run.sh simulate <run_dir>`. It reruns the simulator with each kernel's time set to what the profiler measured on the real GPU, with one factor per kernel class (matrix multiply, attention matrix multiply, softmax, elementwise) and pass kind. It keeps EnergAIzer's energy above idle. Results go to `compare_out_real_kernel_times/` and `<model>_sim_vs_real_real_kernel_times.zip`; the factors are in `kernel_time_factors.csv`. If the yellow line now matches the black one in both time and height, EnergAIzer's kernel times were the error.
- To fit a kernel-time correction and check it on data it was not fitted to, run `bash hpc/run.sh calibrate` (CPU). With no run folders given, it takes the newest run of each LLM.
  - One multiplier per kernel class failed these checks (every 128-token prefill came out 31–41% too slow), because EnergAIzer charges a fixed cost of about 20 µs to every kernel and a multiplier cannot remove it. The model is now: new time = floor + scale × max(EnergAIzer time − overhead, 0). The overhead comes from EnergAIzer's own prices (the median time of its decode elementwise kernels), because the fit cannot find it from one pass size. The floor, shared by all kernels, and one scale per pass kind and kernel class are fitted on the kernel check's per-op GPU times.
  - Energy patch: EnergAIzer prices some decode GEMM shapes at about its idle power (OLMo-2-7B's 4096 × 4096, a third of its weights), so they get no energy. A decode GEMM priced below 20 W above idle gets the median mJ per GB of EnergAIzer's other decode GEMMs instead. The patch travels in the same CSV as the time correction.
  - Check A applies each model's own fit to its other pass sizes.
  - Check B predicts each model with one fit over the other models.
  - It also prints the multiplier's errors for comparison, an energy table (energy per pass, and mJ per GB of weights for decode), and every decode matrix multiply as EnergAIzer prices it (time, GB/s, power, mJ per GB).
  - It writes `card_factors.csv` and one `loo_factors_<model>.csv` per model into `runs/calibration_<time>/`. If check B holds, the log ends with the commands that rerun each whole trace with its leave-one-out file: `KERNEL_TIME_FACTORS=<file> bash hpc/run.sh simulate <run_dir>`.
- To test whether EnergAIzer's kernel choice (its "tiling") is why its decode GEMM energies scatter (64–136 mJ per GB of weights by shape, against ~122 on the real card), run `bash hpc/run.sh tiling`. It submits two jobs into `runs/tiling_<time>/`.
  - The GPU job (`hpc/gemm_bench.py`, ~35 min) measures every decode GEMM shape of the five LLMs alone, with the real weights. Each step changes one thing:
    - A: EnergAIzer's own benchmark call, with cublasGemmEx's M = tokens, the same weights every call, and a sync after every call.
    - B: as A, with rotating weight copies, so no weight stays in the 40 MB L2.
    - C: as B, back to back.
    - D: the model's own `F.linear`, the truth.
    - Variants: D with the same weights (Dw), through cuBLASLt (E_lt), and with 2 tokens (E_m2).
  - The CPU job (`hpc/tiling_check.py`) runs after it.
    - Stage 1, EnergAIzer alone: whether each shape is an exact table row (then its predicted kernel is never used), in both M/N orders; a sweep with every table kernel forced; a 5-fold hold-out of its own one-token rows; and the table's rows by size, kernel and speed.
    - Stage 3: EnergAIzer re-priced with the kernel step D really ran, and an error budget (tiling, card, cache reuse, waits, the model's call). The rule was fixed in advance: tiling is the main cause if the right kernel removes at least half of the bytes-weighted error.
  - `bash hpc/run.sh tiling-check [BENCH_DIR]` reruns the CPU part alone.
- To replace EnergAIzer's kernel energies with this card's own, run `bash hpc/run.sh energy`. With the kernel times corrected, decode energy is still 3–17% high and prefill about 10% low. It submits one chain into `runs/energy_<time>/`, and needs a calibration folder (`CAL_DIR`, default the newest with `card_factors.csv`):
  - `fetch` (CPU) downloads Qwen3-8B, the model nothing is fitted on (`stage.py --weights-only`; `FETCH_MODELS=<ids> bash hpc/run.sh fetch` does this alone).
  - `energy_bench.py` (A100, ~50 min) measures every kind of kernel the simulator prices, alone, in CUDA graphs, as energy above idle from NVML's counter:
    - the five LLMs' 19 weight shapes at 1–4096 tokens;
    - attention's two batched GEMMs (decode and prefill), softmax, and every elementwise op and precision the templates use;
    - a gap test (power while the GPU waits for the CPU) and a heat test (idle power against temperature).
    - The idle floor is re-measured every 45 s. `CARDS=3` short `--quick` copies run on other A100s to compare cards; they are dropped if they have not started within 8 h.
  - Qwen3-8B is measured like the other LLMs (`run.sh qwen3-8b` alone).
  - `energy_fit.py` (CPU) fits, per kernel class, energy = e0 + a × GB + b × GFLOP (+ power × roofline time for the GEMMs, if that predicts held-out points better). It checks the fit on held-out token counts, shapes and models, and gets `host_wait_w` from the gap test. It writes `energy_card.csv` and `energy_loo_<model>.csv`, then splits each LLM's profiled passes by kernel class.
  - Every LLM run is re-simulated with its leave-one-out time factors and energies (`compare_out_factors_loo_factors_<m>_energy_energy_loo_<m>/`). Qwen3-8B is simulated with the card factors, with and without the new energies.
  - `energy_report.py` (CPU) runs after all of them and ends with a verdict: every model's energy above idle, in steps with prefill and in decode-only steps, within ±5% of the real card.
  - `ENERGY_MODEL=<csv> bash hpc/run.sh simulate <run_dir>` reruns one trace with a model file; it combines with `KERNEL_TIME_FACTORS`.
- The first `energy` run (8 Dec 2026) put decode within ±5% for all six models (−1.4 to −4.6%), but steps with prefill were 5–10% low. The split showed why. The GEMMs matched the bench, but softmax and elementwise came out at about half of what the card spends on them. The bench had reused one tensor per point, so up to ~40 MB the data stayed in L2: about 30 mJ per GB, against 85–120 from HBM. `bash hpc/run.sh energy-cold` measures those two classes again with their inputs cycled through ≥ 512 MB, as the GEMMs were. It submits one chain into `runs/energy-cold_<time>/`:
  - a bench of softmax and elementwise only (A100, ~15 min). The GEMM points and the gap and heat tests of the newest `runs/energy_*/bench` (or `BASE_BENCH`) are copied in, with a `source` column;
  - the fit, written as `energycold_card.csv` and `energycold_loo_<model>.csv`, so the first fit's traces stay;
  - every LLM run and the newest Qwen3-8B run simulated again (`..._energy_energycold_loo_<m>/`, `..._energy_energycold_card/`);
  - the report, comparing against the first card model's traces.
- energy-cold moved prefill only 2–4 points (spiky steps with prefill still −5..−10%). The reason is the fit, not the data. One line per op, fitted on relative error, follows the many small kernels that stay in L2 (~25 mJ/GB), and it priced the bench's own largest points 35–67% low. Prefill's softmax and elementwise kernels are large. `energy_fit.py` now prices these two classes from the bench's own points by size (`--small-form curve`, the default): log-log interpolation in GB, written as `<model file>_curve.csv` next to each model file, which `ps_common.EnergyModel` reads. `small_kernels_curve_vs_line.csv` compares the two, energy-weighted. `bash hpc/run.sh energy-refit` (CPU only, no bench) refits the newest `runs/energy-cold_*/bench`, re-simulates everything (`..._energy_energycurve_loo_<m>/`) and reports against the energy-cold traces. `SMALL_FORM=line` gives the old line; `BASE_BENCH`, `FIT_PREFIX` and `OLD_PREFIX` override the defaults.
- energy-refit (8 Dec 2026) passed 11 of 12 phase checks, and every whole trace was within 5%. To test how it generalises, `bash hpc/run.sh heldout` runs models nothing was fitted on, priced by the frozen card model. The list is `HELDOUT_MODELS`, comma-separated. The default is five ungated dense LLMs over 10B: 01-ai/Yi-1.5-34B, allenai/OLMo-2-0325-32B, deepseek-ai/deepseek-coder-33b-base, tiiuae/Falcon3-10B-Base and upstage/SOLAR-10.7B-v1.0, about 240 GB of weights. Each model gets its own folder, `runs/heldout-<model>_<time>/`, and its own chain:
  - `fetch` (CPU) downloads the weights. Its offline check stops the chain if `dynshape/llama.py` has no template for the model.
  - `measure` (A100, limit `MEAS_TIME`, default 60 min) is the same as every other LLM run.
  - `simulate` (CPU, limit `SIM_TIME`, default 6 h) uses the card time factors (`CAL_DIR/card_factors.csv`) and the frozen energies (`ENERGY_CARD`, default the newest `runs/energy-refit_*/fit/energycurve_card.csv` with its curves). It writes `compare_out_factors_card_factors_energy_energycurve_card/`, with the plots and the zip.
  - A second `simulate` uses the same time factors with EnergAIzer's energies, for comparison (`compare_out_factors_card_factors/`). `OLD_SIM=0` skips it.
  - One report, `runs/heldout_<time>/report/` (`energy_report.py --models-only`), runs after all of them. It gives each model's kernel check (real ops against the template, relabels merged; any difference is listed as a PROBLEM), the pass check, the traces by condition and phase, and the ±5% verdict.
  - Yi-1.5-34B and deepseek-coder-33b leave only ~10–13 GB of GPU memory after loading, which is still enough KV cache for these conditions. Four of the five use the `llama` layout, which no earlier run has checked on the GPU, so read the kernel check first.
- Everything above ran at 900 MHz, the clock of EnergAIzer's tables. `bash hpc/run.sh freq` tests other clocks. It submits everything at once into `runs/freq_<time>/`, and Slurm runs it in parallel as far as the dependencies allow. The clocks are `FREQS`, default 705, 900, 1005, 1110, 1215, 1320 and 1410 MHz (`srun --gpu-freq=<MHz>,memory=1593`). With `UNLOCKED=1` (the default) there is also one run with no lock, tagged `boost`: the card's own clocks under its power cap. The models are `FREQ_MODELS`, default Qwen/Qwen3-8B, microsoft/phi-4 and 01-ai/Yi-1.5-34B. For each clock:
  - `bench` (A100, ~75 min): `energy_bench.py` at that clock. There is none for boost.
  - `measure` (A100): each model at that clock, after its `fetch`. Runs go to `runs/<model>_<clock>/` inside the sweep folder.
  - `calibrate` (CPU, after that clock's measures): the kernel-time correction from that clock's runs. EnergAIzer has tables only at 900 MHz, so the scales map its 900 MHz times to the real times at this clock. A failed measure is left out.
  - `fit` (CPU, after the bench): `energy_fit.py` on that clock's bench, written as `freq_card.csv` and `freq_loo_<model>.csv`.
  - `simulate` (CPU) runs every run three ways:
    - frozen: the 900 MHz calibration (`CAL_DIR`) and card model (`ENERGY_CARD`) as they are;
    - recal: that clock's own calibration and fit, with the model left out (boost uses the highest clock's);
    - rule: the same numbers predicted from the other clocks only (`freq_rule.py`; `RULE=0` skips it). Each point's energy and time is interpolated linearly in MHz, refitted, and each kernel class's time scale is interpolated. `rule_points_check.csv` compares the interpolated points with each clock's own bench.
  - `freq_report.py` (CPU) runs after all of them and writes into `report/`:
    - the error by clock, model, variant and phase, and the traces by condition;
    - the clock each run really ran at (from `measure.pkl`);
    - the bench and the time scales against the clock, and real energy relative to 900 MHz;
    - the figures `freq_errors.png`, `freq_energy.png` and `freq_bench.png`;
    - a verdict per variant: how many (clock, model, phase) checks are within ±5%, with locked clocks and boost counted separately.
  - The clock check is off, because the report shows the real clocks. `FREQ_CLOCK_CHECK=1` stops a run whose clock under load is not the one asked for.
  - It is 119 jobs: 3 fetches, 7 benches, 24 measures, 7 calibrations, 7 fits, 69 simulations, the rule and the report. If Slurm refuses some for a submit limit, use fewer clocks (`FREQS=705,900,1110,1410`) or `RULE=0`.
  - `PRIVATE_TEMPLATES=1` (set by this mode) gives each process its own templates folder, because many jobs of one model run at once.
- Everything above ran on one card type, the A100. `CARD` picks another one (`config.sh`):
  - `h100`: `--constraint=h100` (h100_tandon, `gh*` nodes), `--gpu-freq=1185,memory=2619`, runs in `/scratch/$USER/powersim/runs_h100/`.
  - `h200`: the fallback. It uses `--constraint=h200` and `1185,memory=3201`, and runs go in `runs_h200/`.
  - 1185 MHz is 60% of these cards' 1980 MHz, as 900 is of the A100's 1410. A probe on 10 Dec 2026 showed the H100 lock holding under load. The H100 idles at about 68 W without a CUDA context (345 MHz) and about 75 W with one.
  - Every mode takes `CARD`. Each card's runs stay in their own folder, so "the newest run" never mixes cards. `calibrate.py` and `energy_fit.py` stop if their runs, or their bench, come from more than one GPU type. `energy_report.py` reports a mix as a PROBLEM.
  - Prefix any mode with `DRY_RUN=1` to print its sbatch lines without submitting anything.
- `CARD=h100 bash hpc/run.sh newcard` repeats the A100 work on that card. It submits everything at once into `runs_h100/newcard_<time>/`:
  - `smoke` (~5 min). Every other GPU job waits for it to pass.
  - `fetch` and `measure` for the 5 fitting LLMs and the unseen models. `NEWCARD_UNSEEN` defaults to Qwen3-8B and the five held-out models. Each run goes to `runs/<model>/`.
  - `calibrate` (CPU), on the 5 fitting runs. EnergAIzer's tables are the A100's at 900 MHz, far from this card. So `CAL_PULL_TO=median`, set by this mode, pulls each scale towards the median real/EnergAIzer ratio of its group instead of towards 1.
  - `bench` (~75 min) on the card, plus `CARDS` (default 2) quick benches on other cards of that type, then `fit` (CPU). The fit writes `energy_card.csv` and `energy_loo_<model>.csv`.
  - `simulate` (CPU) runs every model in up to four variants. Each variant gets its own `compare_out_*` folder, listed in `manifest.csv`:
    - recal: this card's time factors and energy model, leave-one-out for the 5 fitting models.
    - zeroshot: the A100's frozen factors and energy model, unchanged.
    - energaizer: this card's time factors with EnergAIzer's energies.
    - split: this card's time factors with the A100's energies. It runs only with `SPLIT_VARIANT=1`.
  - The A100's frozen model is copied first into `a100/` with an `a100_` prefix, with its sources in `SOURCES.txt`. It comes from `A100_CAL_DIR` and `A100_ENERGY_CARD`, by default the newest `calibration_*` and `energy-refit_*/fit/energycurve_card.csv` under `A100_RUNS`.
  - Two reports run after everything else:
    - `report/` (`energy_report.py`) holds this card's ±5% verdict, energaizer against recal.
    - `card_report/` (`card_report.py`) compares the A100's own result for each model with every variant on this card, per phase. It writes `card_compare.csv`, `card_summary.csv` and `card_compare.png`, and ends `CARD REPORT DONE`.
  - The recommended order:
    1. `CARD=h100 DRY_RUN=1 bash hpc/run.sh newcard`, and read the lines it prints.
    2. A pilot: `CARD=h100 bash hpc/run.sh smoke`, then `CARD=h100 bash hpc/run.sh qwen3`.
    3. The full `newcard` run: 62 jobs (1 smoke, 11 fetches, 11 measures, calibrate, bench, 2 cards, fit, 33 simulations, 2 reports), plus 11 more with `SPLIT_VARIANT=1`.
  - Torch auto-cancels `gh*` jobs below 60% GPU use, which is stricter than the 50% on `ga*`.
- Watch jobs with `squeue -u $USER`. Each run folder holds both logs, `env_*.json` (versions, node, git commit), `pip_freeze_*.txt` and `nvidia_smi_*.txt`.

## What differs from Colab

| | Colab | Torch | effect |
|---|---|---|---|
| card | A100-SXM4-40GB (1.55 TB/s) | A100-SXM4-80GB (~2.0 TB/s, memory clock 1593) | memory-bound kernels run faster, so Torch results are a **new baseline**, not a rerun of Colab's |
| clock lock | `nvidia-smi -lgc 900,900` | Slurm `srun --gpu-freq=900,memory=1593` (Torch refuses `-lgc`) | holds 900 MHz under load; the job **stops** if it does not (`NO_CLOCK_CHECK=1` overrides) |
| idle clock | stays at 900 MHz | 900 MHz (~80 W) while a CUDA context is live; 210 MHz (~64 W) with none | the runs keep a context open, so the start idle floor is measured with one too. Its clock is logged and saved as `idle_mhz` in `settings.csv`; a NOTE is printed if it is not 900. `clock_after_load.csv` holds 10 s of samples after a load. With GPT-2's 3–4 W above idle, a floor from the wrong state would swamp the result |
| GPU picked by NVML | index 0 | matched to the job's GPU by UUID | on a shared node, index 0 can be someone else's card |
| Qwen3 KV pool | 60% of ~10 GB free | 60% of ~50 GB free | these conditions need under 22k tokens of KV, so nothing is preempted either way |
| software | Python 3.13, torch 2.11, transformers 4.57.6 | Python 3.12, torch 2.15 (cu132), transformers 4.57.6 (the `power.ext3` overlay) | transformers matches. A newer torch may launch slightly different kernels, so check `kcount.csv` (GPT-2) and `opcheck.csv` (Qwen3) before trusting the energy numbers. Versions are recorded in `env_measure.json` |
| GPT-2 `pass_check.csv` reference | measured on Colab's card | the same Colab numbers | compare its trend, not its percentages |

## When something fails

| symptom | what to do |
|---|---|
| `STOP: the SM clock under load is ... not 900 MHz` | Check the `GpuFreq=` line near the top of the log. If it is missing, Slurm ignored `--gpu-freq`; ask NYU HPC. On a 40 GB card, use `GPU_FREQ=900,memory=1215`. |
| job cancelled for low GPU use | This is Torch's automatic cancel of `ga*` nodes below 50% (`gh*`, the H100s: below 60%). `measure.pkl` is saved after every condition, so run `bash hpc/run.sh simulate <run_dir>` to compare the conditions that finished. Then run the rest one at a time, e.g. `CONDITIONS=spiky bash hpc/run.sh gpt2`. Never add dummy GPU load to stay above the threshold: it corrupts the power data. An exemption has been requested from hpc@nyu.edu. |
| `could not load gpt2 from the local cache` | Staging did not finish. Check that the stage log shows `HF_HOME /scratch/<you>/hf_cache`. |
| stage: `still missing after pip` or a `--fakeroot` error | Some other job had `power.ext3` open. Wait until `squeue -u $USER` is empty, then rerun stage. |
| simulate job stays `PENDING (DependencyNeverSatisfied)` | The measure job failed. Read its log. `--kill-on-invalid-dep` should cancel the simulate job on its own. |
| `COULD NOT SAVE measure.pkl` | The raw NVML samples and steps are in `RUN_DIR/rescue/`. Send the traceback. |
