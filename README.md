# ODC A100 Profiling — r(p), P(p), E(p) for 1.3B GPT pre-training

Trace inputs for an Orbital-Data-Center LLM-training scheduling simulator.
Single NVIDIA A100-PCIE-40GB, PyTorch (existing `neo` env, unmodified), NVML telemetry.

## Layout
- `config.yaml` — all model/measurement/experiment parameters
- `scripts/check_environment.py` — GPU/driver/power-limit/MIG/scheduler/disk/BF16 checks → `results/environment_info.json`
- `scripts/model.py` — 24L/2048d/16h/8192ff GPT, tied embeddings, 1,313,626,112 params
- `scripts/monitor.py` — NVML sampler (100 ms), energy counter, power-limit control
- `scripts/benchmark.py` — one measurement per process (`memtest`, `idle`, `train`)
- `scripts/orchestrate.py` — resumable, 8-h bounded driver; randomizes run order; restores power limit on exit/SIGINT/SIGTERM
- `scripts/analyze.py` — CSV tables + `results/experiment_report.md`
- `scripts/plot_results.py` — IEEE-style PDF + 600-dpi PNG figures
- `data/raw/runs/` — per-run JSON + telemetry CSV; `data/processed/raw_telemetry.csv` — merged telemetry
- `results/` — `per_run_results.csv`, `summary_statistics.csv`, `power_throughput_lookup.csv`,
  `batch_scaling_default_power.csv`, `idle_power.csv`, `experiment_config.json`, `experiment_report.md`, `STATUS.json`
- `figures/`, `logs/`, `smoke_test/` (short validation run)

## Usage
    ./run_all.sh --smoke     # ~10 min foreground smoke test → smoke_test/
    ./run_all.sh             # full experiment in detached tmux session 'odc_profiling'
    ./status.sh              # progress
    tmux send-keys -t odc_profiling C-c   # graceful stop (restores power limit, writes STATUS)
Re-running `./run_all.sh` resumes: valid completed runs are skipped.
To regenerate tables/figures only: `python scripts/analyze.py && python scripts/plot_results.py`.

## Dependencies
`nvidia-ml-py` and `pyyaml` are installed into `./.pylibs` (added to `sys.path` by the scripts), so the
`neo` environment is not modified. torch/numpy/scipy/matplotlib come from `neo`.

## Important status of this server (2026-12-16)
- No job scheduler (no Slurm); shared, directly accessed machine; compute mode Default. Other users log in,
  so exclusivity is **not guaranteed**. Every run checks for foreign GPU processes every 100 ms; contaminated runs are excluded and retried.
- NVML power-limit changes return *Insufficient Permissions* (root required). Therefore **no controlled power sweep**
  was run; only the default 250 W operating point plus a separately labelled micro-batch scaling experiment.
  Fig. 1–5 (power-limit curves) are intentionally not generated.
- To run the true sweep: obtain an exclusive allocation with power-limit permission (e.g. an admin runs
  `nvidia-smi -pl` on your behalf or grants a privileged job), set `experiments.exclusive_gpu_confirmed: true`, and run `./run_all.sh`.

## Measurement definitions
Throughput = tokens/elapsed (tokens = steps × MBS × 1024); energy = Δ NVML cumulative energy counter (mJ→J),
cross-checked with trapezoidal integration of instantaneous power; P = E/t; J/token = E/tokens; tokens/J = tokens/E;
incremental power = P − idle. GPU board power only — not whole-server energy, not orbital thermal conditions.
