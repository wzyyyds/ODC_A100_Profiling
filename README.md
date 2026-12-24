# ODC A100 Profiling — Phase 2 GPU Power-Limit Sweep

Phase 2 measures training throughput, GPU power, energy per token, and energy efficiency for a 1.3B GPT model on one NVIDIA A100 PCIe 40 GB GPU at a micro-batch size of 4. The sweep covers 150–250 W in 10 W increments, with five randomized complete blocks and 55 training runs in total.

## Repository layout

| Path | Purpose |
| --- | --- |
| `configs/config.yaml` | Phase 2 workload, measurement, and sweep parameters |
| `start.sh`, `status.sh`, `stop.sh` | Launch, monitor, and stop the sweep |
| `scripts/orchestrate_sweep.py` | Plan, preflight, and execute the sweep as a regular user |
| `scripts/benchmark.py` | Measure one training or idle run |
| `scripts/analyze_sweep.py`, `scripts/plot_sweep.py` | Generate the report, statistics, and figures |
| `powerd/`, `scripts/powerctl.py` | Privileged GPU power-control helper and its regular-user client |
| `data/raw/runs/`, `data/processed/`, `logs/` | Run records, merged telemetry, and logs |
| `results/`, `figures/` | Phase 2 report, tables, and figures |

## Run the sweep

Run these commands from the repository root on the GPU host. The launch scripts use the `neo` Conda environment.

```bash
~/miniconda3/envs/neo/bin/python scripts/orchestrate_sweep.py --mode plan
./start.sh preflight           # Verify power control and restoration on the GPU
./start.sh full                # Run the 55-run sweep
./status.sh                    # Show sweep, helper, and GPU status
./stop.sh                      # Restore the original limit and keep the helper running
./stop.sh --all                # Also stop the helper and close the tmux session
tmux attach -t odc_power_sweep # Detach with Ctrl-b d
```

Plan mode prints the randomized schedule and runtime estimates without accessing the GPU. The preflight briefly changes the power limit and writes its report to `logs/preflight/preflight_report.json`. Set `experiments.exclusive_gpu_confirmed` to `true` in `configs/config.yaml` when the GPU is exclusively available for the sweep.

Run `./start.sh full` again to resume. The orchestrator skips valid runs and retains invalid attempts as `*.attemptN.json`. Use `./start.sh auto` to start the full sweep after a successful preflight.

## Power control

`powerd/start_powerd.sh` uses one `sudo` invocation to copy the helper into the root-owned `/run/odc-powerd/`, verify its SHA-256 digest, and launch it with `/usr/bin/python3 -I -S -B`. The same helper can serve subsequent runs while it remains active.

The helper is bound to the configured GPU index and UUID and accepts only the 11 tested power limits. It accepts requests from the launching user over a Unix socket with mode `0600`. The orchestrator independently verifies changes through NVML, and the benchmark checks the enforced limit at every 100 ms sample.

The helper restores and verifies the original limit on a restore or shutdown request, after 90 seconds without a heartbeat, when it detects a GPU process from another user, or when it reaches its runtime limit. It also handles termination signals and exits after 60 minutes of inactivity. If the helper is forcibly killed and the limit needs manual restoration, the original limit on the experiment host was 250 W. Run `sudo nvidia-smi -i 0 -pl 250` on that host.

## Results

- [Experiment report](results/experiment_report.md) with the setup, measured results, and validity checks.
- [Power and throughput lookup](results/power_throughput_lookup.csv) for scheduling simulations. The `MFU` column is a fraction between 0 and 1.
- [Per-level summary](results/summary_by_power.csv) and [comparison with the 250 W baseline](results/relative_to_baseline.csv).
- [Best measured levels](results/best_levels.json), [Pareto frontier](results/pareto_frontier.csv), [model comparison](results/model_comparison.csv), and [model parameters](results/model_parameters.json).
- [Per-run results](results/per_run_results.csv), [all attempts](results/all_attempts.csv), [idle power](results/idle_power.csv), and [drift checks](results/drift_check.csv).
- [Figures](figures/) 1–9 and S1 as PDF and 600 dpi PNG. Figure 9 labels each point with the power limit in watts.

To regenerate the tables and figures, run `python scripts/analyze_sweep.py && python scripts/plot_sweep.py` in the `neo` environment.
