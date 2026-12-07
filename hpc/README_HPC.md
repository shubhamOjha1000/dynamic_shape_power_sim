# Running the A100 validation on NYU Torch

These jobs replace the two Colab notebooks: `notebooks/A100_Validation_Colab.ipynb` (GPT-2) and `notebooks/A100_Qwen3_14B_Colab.ipynb` (Qwen3-14B). They use the same settings, measurements and simulator, and write the same output files.

Each notebook is split into two jobs:

- **measure** runs on one A100 for 10–20 minutes. It measures the idle floor, checks the clock, profiles kernels, runs the real traffic and times the measured prices. It saves everything to `measure.pkl`.
- **simulate** runs on CPU only. It builds EnergAIzer, runs the simulator and writes the CSVs, figures and zip.

`run.sh` submits both and chains them with `--dependency=afterok`. Splitting them matters because EnergAIzer's pricing was most of the notebooks' run time and leaves the GPU idle, and Torch cancels GPU jobs that use too little of the GPU.

Nothing here has been run yet. Expect to fix small things on the first pass.

## Files

| file | what it does |
|---|---|
| `run.sh` | submits everything: `stage`, `smoke`, `gpt2`, `qwen3`, `simulate RUN_DIR` |
| `config.sh` | paths and knobs (all under `/scratch/$USER/powersim`; each can be overridden) |
| `stage.SBATCH`, `stage.py`, `setup_env.sh` | one-time setup on a CPU node: Python overlay, EnergAIzer and its tables, model weights, unit tests |
| `smoke.SBATCH`, `smoke.py` | a few minutes on an A100 that checks everything the real runs need |
| `measure.SBATCH`, `simulate.SBATCH` | the two halves of a run |
| `gpt2_run.py`, `qwen3_run.py` | the notebooks' code, as `measure` and `simulate` steps |
| `ps_common.py` | code the two models share (NVML sampler, run loop, simulator comparison, plots, export) |

## Steps

**0 · On the Mac:** push this folder.

```bash
cd ~/Desktop/AI_DC/Making_my_own_power_trace_sim/My_Code
git add hpc && git commit -m "Torch sbatch jobs for the A100 validation" && git push origin extra-kernels
```

**1 · On the Torch login node:** get the code and stage everything. This takes 30–60 minutes and includes 29.5 GB of Qwen3 weights.

```bash
export SBATCH_ACCOUNT=<your account>          # needed in every new login session
mkdir -p /scratch/$USER/powersim && cd /scratch/$USER/powersim
git clone -b extra-kernels https://github.com/shubhamOjha1000/dynamic_shape_power_sim.git
cd dynamic_shape_power_sim
bash hpc/run.sh stage
```

The log ends with `STAGE DONE`. To stage only GPT-2 first, run `STAGE_MODELS=gpt2 bash hpc/run.sh stage`.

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

This writes `qwen3_sim_vs_real.zip` in its own run folder.

**5 · Bring the results back.** Download the zip with Open OnDemand's file browser, or copy it with `scp` from the Mac.

### Day-to-day

- After changing code on the Mac: `git push` there, then `git pull` in `/scratch/$USER/powersim/dynamic_shape_power_sim`.
- To run only some conditions: `CONDITIONS=light bash hpc/run.sh gpt2`.
- To redo only the CPU half, for example after a simulator change: `bash hpc/run.sh simulate /scratch/$USER/powersim/runs/gpt2_<time>`. The GPU measurements are reused.
- Watch jobs with `squeue -u $USER`. Each run folder holds both logs, `env_*.json` (versions, node, git commit), `pip_freeze_*.txt` and `nvidia_smi_*.txt`.

## What differs from Colab

| | Colab | Torch | effect |
|---|---|---|---|
| card | A100-SXM4-40GB (1.55 TB/s) | A100-SXM4-80GB (~2.0 TB/s, memory clock 1593) | memory-bound kernels run faster, so Torch results are a **new baseline**, not a rerun of Colab's |
| clock lock | `nvidia-smi -lgc 900,900` | Slurm `srun --gpu-freq=900,memory=1593` (Torch refuses `-lgc`) | holds 900 MHz under load; the job **stops** if it does not (`NO_CLOCK_CHECK=1` overrides) |
| idle clock | stays at 900 MHz | drops to 210 MHz | the idle floor measured at the start is at 210 MHz, below the idle power of a card sitting at 900 MHz. The measure log prints `idle while still at 900 MHz` from 10 s of samples after a load, and `clock_after_load.csv` keeps them. For GPT-2, whose power above idle is only 3–4 W, this difference matters |
| GPU picked by NVML | index 0 | matched to the job's GPU by UUID | on a shared node, index 0 can be someone else's card |
| Qwen3 KV pool | 60% of ~10 GB free | 60% of ~50 GB free | these conditions need under 22k tokens of KV, so nothing is preempted either way |
| software | Python 3.13, torch 2.11, transformers 4.57.6 | Python 3.12, torch 2.11.* (`TORCH_SPEC`), transformers 4.57.6 | recorded in `env_measure.json` |
| GPT-2 `pass_check.csv` reference | measured on Colab's card | the same Colab numbers | compare its trend, not its percentages |

## When something fails

| symptom | what to do |
|---|---|
| `STOP: the SM clock under load is ... not 900 MHz` | Check the `GpuFreq=` line near the top of the log. If it is missing, Slurm ignored `--gpu-freq`; ask NYU HPC. On a 40 GB card, use `GPU_FREQ=900,memory=1215`. |
| job cancelled for low GPU use | This is Torch's automatic cancel of `ga*` nodes below 50%. Rerun with `CONDITIONS=light` and so on, one at a time, and ask hpc@nyu.edu for an exemption for power-measurement jobs. |
| `could not load gpt2 from the local cache` | Staging did not finish, or `HF_HOME` differs between the stage job and this job. Compare `HF_HOME` in both logs. |
| sbatch rejects `--gres=gpu:a100:1` | Use `GPU_GRES=gpu:1 EXTRA_SBATCH_ARGS="--constraint=a100" bash hpc/run.sh ...` |
| simulate job stays `PENDING (DependencyNeverSatisfied)` | The measure job failed. Read its log. `--kill-on-invalid-dep` should cancel the simulate job on its own. |
| `COULD NOT SAVE measure.pkl` | The raw NVML samples and steps are in `RUN_DIR/rescue/`. Send the traceback. |
