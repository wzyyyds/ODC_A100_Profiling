"""Aggregate raw per-run JSON/telemetry into CSV tables and a markdown report.
Only valid (complete, uninterrupted, interference-free) runs enter statistics."""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load(p):
    with open(p) as f:
        return json.load(f)


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def mstat(v):
    v = np.array([x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    n = len(v)
    if n == 0:
        return dict(n=0, mean=None, std=None, ci95=None)
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    ci = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else None
    return dict(n=n, mean=float(v.mean()), std=sd, ci95=ci)


PER_RUN_FIELDS = [
    "run_id", "experiment", "repetition", "valid", "invalid_reason", "gpu_uuid", "mbs", "tokens_per_step",
    "requested_power_limit_w", "enforced_power_limit_w_mean", "steps", "tokens", "elapsed_s",
    "throughput_tokens_per_s", "step_time_ms_mean", "step_time_ms_event_mean", "step_time_ms_event_std",
    "energy_source", "energy_j", "energy_counter_j", "energy_trapz_instant_j", "energy_trapz_avg_j",
    "counter_vs_trapz_rel_diff", "avg_power_w", "power_instant_w_mean", "power_instant_w_std",
    "power_instant_w_max", "idle_power_w", "incremental_power_w", "energy_j_per_token",
    "incremental_energy_j_per_token", "tokens_per_j", "temperature_c_mean", "temperature_c_max",
    "sm_clock_mhz_mean", "sm_clock_mhz_std", "mem_clock_mhz_mean", "gpu_util_pct_mean", "mem_util_pct_mean",
    "mem_used_mib_mean", "peak_allocated_gib", "peak_reserved_gib", "thermal_throttle_fraction",
    "power_cap_fraction", "max_foreign_procs", "n_samples", "max_sample_gap_s", "loss_first", "loss_last",
    "losses_finite", "warmup_steps", "warmup_s", "start_unix", "end_unix",
]

METRICS = [("throughput_tokens_per_s", "throughput"), ("avg_power_w", "power"),
           ("incremental_power_w", "incremental_power"), ("energy_j_per_token", "energy_j_per_token"),
           ("incremental_energy_j_per_token", "incremental_energy_j_per_token"),
           ("tokens_per_j", "efficiency_tokens_per_j"), ("step_time_ms_mean", "step_time_ms"),
           ("peak_allocated_gib", "gpu_memory_gib"), ("temperature_c_mean", "temperature_c"),
           ("sm_clock_mhz_mean", "sm_clock_mhz"), ("enforced_power_limit_w_mean", "enforced_power_limit_w")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "raw"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    runs_dir = os.path.join(a.raw, "runs")
    proc = os.path.join(os.path.dirname(a.raw), "processed")
    os.makedirs(proc, exist_ok=True)
    env = load(os.path.join(a.results, "environment_info.json"))
    exp = load(os.path.join(a.results, "experiment_config.json"))
    uuid = env["gpu"]["uuid"]

    # ---- idle ------------------------------------------------------------------
    idle_rows = []
    for p in sorted(glob.glob(os.path.join(runs_dir, "A_idle_*.json"))):
        if ".attempt" in p:
            continue
        r = load(p)
        idle_rows.append({k: r.get(k) for k in (
            "run_id", "valid", "invalid_reason", "gpu_uuid", "duration_s", "n_samples",
            "power_instant_w_mean", "power_instant_w_std", "power_instant_w_min", "power_instant_w_max",
            "power_avg_w_mean", "power_from_counter_w", "energy_counter_j", "energy_trapz_j",
            "temperature_c_mean", "temperature_c_std", "temperature_c_min", "temperature_c_max",
            "gpu_util_pct_mean", "gpu_util_pct_max", "mem_used_mib_mean", "max_foreign_procs")})
    write_csv(os.path.join(a.results, "idle_power.csv"), idle_rows)
    vi = [r for r in idle_rows if r["valid"]]
    pre = [r for r in vi if r["run_id"] == "A_idle_pre"]
    idle_ref = (pre or vi or [None])[0]
    idle_w = (idle_ref["power_from_counter_w"] or idle_ref["power_instant_w_mean"]) if idle_ref else None

    # ---- per-run -----------------------------------------------------------------
    runs = []
    for p in sorted(glob.glob(os.path.join(runs_dir, "*.json"))):
        if ".attempt" in p or os.path.basename(p).startswith("A_idle"):
            continue
        r = load(p)
        if r.get("mode") != "train":
            continue
        r["idle_power_w"] = idle_w
        if r.get("avg_power_w") is not None and idle_w is not None:
            r["incremental_power_w"] = r["avg_power_w"] - idle_w
            r["incremental_energy_j_per_token"] = r["incremental_power_w"] / r["throughput_tokens_per_s"]
        if r.get("valid") and r.get("gpu_uuid") != uuid:
            r["valid"], r["invalid_reason"] = False, "GPU UUID mismatch"
        runs.append(r)
    runs.sort(key=lambda r: r.get("start_unix") or 0)
    write_csv(os.path.join(a.results, "per_run_results.csv"), runs, PER_RUN_FIELDS)

    # ---- raw telemetry -------------------------------------------------------------
    tel = sorted(glob.glob(os.path.join(runs_dir, "*_telemetry.csv")))
    with open(os.path.join(proc, "raw_telemetry.csv"), "w", newline="") as fo:
        header_done = False
        for p in tel:
            with open(p) as fi:
                lines = fi.readlines()
            if not lines:
                continue
            fo.writelines(lines if not header_done else lines[1:])
            header_done = True

    # ---- summary statistics ---------------------------------------------------------
    valid = [r for r in runs if r.get("valid")]
    groups = {}
    for r in valid:
        key = (r["experiment"], round(r["requested_power_limit_w"] or 0, 1), r["mbs"])
        groups.setdefault(key, []).append(r)
    summary = []
    for (e, pw, b), rs in sorted(groups.items()):
        row = {"experiment": e, "power_limit_w": pw, "mbs": b, "tokens_per_step": rs[0]["tokens_per_step"],
               "power_limit_controlled": e == "B_power_sweep", "n_valid_runs": len(rs),
               "n_invalid_runs": sum(1 for x in runs if not x.get("valid") and x["experiment"] == e and x["mbs"] == b)}
        for k, name in METRICS:
            s = mstat([x.get(k) for x in rs])
            row.update({f"{name}_mean": s["mean"], f"{name}_std": s["std"], f"{name}_ci95": s["ci95"]})
        summary.append(row)
    write_csv(os.path.join(a.results, "summary_statistics.csv"), summary)

    # ---- lookup tables ---------------------------------------------------------------
    sel = exp["selected_micro_batch_size"]
    lut_fields = ["power_limit_w", "actual_power_w", "idle_power_w", "incremental_power_w",
                  "throughput_tokens_per_s", "energy_j_per_token", "efficiency_tokens_per_j", "step_time_ms",
                  "gpu_memory_gib", "temperature_c", "number_of_repetitions", "throughput_std", "power_std",
                  "throughput_ci95", "power_ci95", "energy_j_per_token_std", "energy_j_per_token_ci95",
                  "incremental_energy_j_per_token", "sm_clock_mhz", "enforced_power_limit_w",
                  "power_limit_controlled", "micro_batch_size", "tokens_per_step", "experiment"]

    def lut_row(s):
        return {"power_limit_w": s["power_limit_w"], "actual_power_w": s["power_mean"], "idle_power_w": idle_w,
                "incremental_power_w": s["incremental_power_mean"],
                "throughput_tokens_per_s": s["throughput_mean"], "energy_j_per_token": s["energy_j_per_token_mean"],
                "efficiency_tokens_per_j": s["efficiency_tokens_per_j_mean"], "step_time_ms": s["step_time_ms_mean"],
                "gpu_memory_gib": s["gpu_memory_gib_mean"], "temperature_c": s["temperature_c_mean"],
                "number_of_repetitions": s["n_valid_runs"], "throughput_std": s["throughput_std"],
                "power_std": s["power_std"], "throughput_ci95": s["throughput_ci95"], "power_ci95": s["power_ci95"],
                "energy_j_per_token_std": s["energy_j_per_token_std"],
                "energy_j_per_token_ci95": s["energy_j_per_token_ci95"],
                "incremental_energy_j_per_token": s["incremental_energy_j_per_token_mean"],
                "sm_clock_mhz": s["sm_clock_mhz_mean"], "enforced_power_limit_w": s["enforced_power_limit_w_mean"],
                "power_limit_controlled": s["power_limit_controlled"], "micro_batch_size": s["mbs"],
                "tokens_per_step": s["tokens_per_step"], "experiment": s["experiment"]}

    lut = sorted([lut_row(s) for s in summary if s["experiment"].startswith("B_") and s["mbs"] == sel],
                 key=lambda r: r["power_limit_w"])
    write_csv(os.path.join(a.results, "power_throughput_lookup.csv"), lut, lut_fields)
    bs = sorted([lut_row(s) for s in summary if s["power_limit_controlled"] is False],
                key=lambda r: r["micro_batch_size"])
    write_csv(os.path.join(a.results, "batch_scaling_default_power.csv"), bs, lut_fields)

    # ---- validation -----------------------------------------------------------------
    seq = exp["config"]["model"]["seq_len"]
    checks = []

    def chk(name, ok, detail):
        checks.append((name, bool(ok), detail))

    chk("Backward + optimizer actually executed (loss changes across measured steps)",
        valid and all(abs(r["loss_last"] - r["loss_first"]) > 1e-4 for r in valid),
        "loss_first vs loss_last differ in every valid run; step = fwd+CE, backward, clip, AdamW.step, zero_grad")
    chk("All losses finite", valid and all(r["losses_finite"] for r in valid), "checked every measured step")
    chk("Token counting", valid and all(r["tokens"] == r["steps"] * r["mbs"] * seq for r in valid),
        f"tokens = steps x mbs x {seq} (next-token targets per step)")
    chk("Telemetry from the correct GPU", valid and all(r["gpu_uuid"] == uuid for r in valid), uuid)
    if exp["controlled_power_sweep"]:
        chk("Power limits applied", all(abs(r["enforced_power_limit_w_mean"] - r["requested_power_limit_w"]) < 1
                                        for r in valid), "enforced limit == requested in every valid run")
    else:
        chk("Power limit unchanged (no control permitted)",
            all(abs(r["enforced_power_limit_w_mean"] - exp["original_power_limit_w"]) < 1 for r in valid),
            f"enforced limit stayed {exp['original_power_limit_w']} W")
    chk("Warm-up excluded", valid and all(r["warmup_steps"] >= r.get("warmup_steps_required", exp["config"]["measurement"]["warmup_steps"])
                                          for r in valid),
        f"min warm-up steps executed = {min((r['warmup_steps'] for r in valid), default=0)}; measurement window starts after warm-up + synchronize")
    rd = [abs(r["counter_vs_trapz_rel_diff"]) for r in valid if r.get("counter_vs_trapz_rel_diff") is not None]
    chk("Energy units consistent (NVML counter vs trapezoid of instantaneous power)", rd and max(rd) < 0.05,
        f"max |rel diff| = {max(rd):.3%}" if rd else "n/a")
    chk("No foreign GPU processes during valid runs", all(r["max_foreign_procs"] == 0 for r in valid), "")
    chk("Invalid runs excluded", True, f"{len(runs) - len(valid)} invalid of {len(runs)} total excluded")
    chk("Idle baseline valid", idle_ref is not None, f"idle = {idle_w:.2f} W" if idle_w else "missing")

    write_report(a, env, exp, idle_rows, idle_w, runs, valid, summary, lut, bs, checks)
    print(f"analysis: {len(valid)}/{len(runs)} valid runs, {len(summary)} conditions")
    return 0


def f(x, nd=2):
    return "n/a" if x is None else f"{x:,.{nd}f}"


def write_report(a, env, exp, idle_rows, idle_w, runs, valid, summary, lut, bs, checks):
    g, t, c = env["gpu"], env["torch"], exp["config"]
    m = c["model"]
    L = []
    L += ["# A100 LLM Pre-training Power/Throughput Profiling Report", "",
          f"*Auto-generated by `scripts/analyze.py`. Smoke test: {exp.get('smoke')}.*", "",
          "## 1. Hardware and software environment", "",
          f"- GPU: {g['name']} (UUID `{g['uuid']}`, PCI {g['pci_bus_id']}), {g['memory_total_mib']:.0f} MiB, MIG mode {g['mig_mode_current']}",
          f"- Driver {g['driver_version']}; PyTorch {t.get('version')} (CUDA {t.get('cuda')}, cuDNN {t.get('cudnn')}); BF16 supported: {t.get('bf16_supported')}",
          f"- Power-limit range: {g['power_limits_w']['min_w']:.0f}-{g['power_limits_w']['max_w']:.0f} W, default {g['power_limits_w']['default_w']:.0f} W, original {exp['original_power_limit_w']:.0f} W",
          f"- Power-limit control permitted for this user: **{g['power_limit_control_permitted']}** ({g['power_limit_control_message']})",
          f"- Controlled power sweep executed: **{exp['controlled_power_sweep']}**",
          f"- Job scheduler detected: {env['scheduler']['detected']}; exclusivity: {env['gpu_exclusive_assessment']}",
          f"- Host: {env['hostname']}, kernel {env['kernel']}, {env['cpu_count']} CPUs", "",
          "## 2. Model configuration", "",
          f"Decoder-only GPT (pre-LayerNorm, learned positional embeddings, GELU MLP, causal SDPA attention, tied input/output embeddings): "
          f"{m['n_layers']} layers, d_model {m['d_model']}, {m['n_heads']} heads, FFN {m['d_ff']}, vocab {m['vocab_size']}, sequence {m['seq_len']}.",
          f"**Exact parameter count: {exp['n_params']:,}** (tied embedding counted once).", "",
          f"Training: BF16 autocast with FP32 master weights, fused AdamW (lr {c['training']['lr']}, betas {c['training']['betas']}, wd {c['training']['weight_decay']}), "
          f"gradient clipping {c['training']['grad_clip']}, seed {c['training']['seed']}. Each step = forward, next-token cross-entropy, backward, clip, optimizer step, zero_grad(set_to_none). "
          f"GPU-resident synthetic uniform-random tokens, a fresh batch every step generated on-device from a seeded generator (no data repetition; identical token stream across runs). DP=TP=PP=1, single GPU.", "",
          "Memory feasibility test:", "", "| MBS | fits | peak allocated (GiB) | peak reserved (GiB) | reserved fraction |", "|---|---|---|---|---|"]
    for b, r in exp["memory_test"].items():
        L.append(f"| {b} | {r.get('ok')} | {f(r.get('peak_allocated_gib'))} | {f(r.get('peak_reserved_gib'))} | {f(r.get('reserved_fraction'), 3)} |")
    L += ["", f"Selected micro-batch size: **{exp['selected_micro_batch_size']}** "
              f"({exp['tokens_per_step_selected']} tokens/step), the largest with reserved memory <= "
              f"{c['memory_test']['max_reserved_fraction']:.0%} of device memory.", "",
          "## 3. Profiling methodology", "",
          f"- NVML (nvidia-ml-py) telemetry every {c['measurement']['sample_interval_s']} s in a background thread: instantaneous power "
          "(NVML_FI_DEV_POWER_INSTANT), nvmlDeviceGetPowerUsage (driver-averaged), temperature, utilization, memory, SM/memory clocks, "
          "clock-event (throttle) reasons, cumulative energy counter, enforced power limit, and foreign GPU process count.",
          f"- Warm-up >= {c['measurement']['warmup_steps']} steps and >= {c['measurement']['warmup_min_seconds']} s (excluded). "
          f"Measurement >= {c['measurement']['measure_min_steps']} optimizer steps AND >= {c['measurement']['measure_min_seconds']} s, bounded by torch.cuda.synchronize().",
          "- Energy = difference of the NVML cumulative energy counter (mJ -> J); cross-validated by trapezoidal integration of the instantaneous-power samples.",
          "- Throughput = tokens / elapsed; average power = energy / elapsed; J/token = energy / tokens; tokens/J = tokens / energy.",
          "- Incremental power = average power - idle power (Experiment A). Gross and idle-subtracted energy are reported separately.",
          f"- {c['experiments']['repetitions']} independent repetitions, each a fresh process with identical initialization and data; condition order randomized per repetition; "
          f"{c['measurement']['cooldown_between_runs_s']} s cool-down between runs.",
          "- A run is invalid (excluded) if interrupted, any loss non-finite, a foreign GPU process appeared, the window was too short, "
          "thermal/HW slowdown > 5% of samples, or telemetry was too sparse.", "",
          "## 4. Experiment A - idle power", "",
          "| run | valid | mean (W) | std | min | max | counter-based (W) | temp mean (C) | util max (%) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in idle_rows:
        L.append(f"| {r['run_id']} | {r['valid']} | {f(r['power_instant_w_mean'])} | {f(r['power_instant_w_std'])} | {f(r['power_instant_w_min'])} | "
                 f"{f(r['power_instant_w_max'])} | {f(r['power_from_counter_w'])} | {f(r['temperature_c_mean'],1)} | {r['gpu_util_pct_max']} |")
    L += ["", f"Idle reference used for incremental power: **{f(idle_w)} W** (pre-experiment idle, persistence mode off, GPU in P0 with no CUDA context).", ""]

    L += ["## 5. Power-throughput relationship", ""]
    if exp["controlled_power_sweep"]:
        L += ["Controlled power-limit sweep (mean +/- std, 95% CI over repetitions):", ""]
    else:
        L += ["**No controlled power-limit sweep was possible**: setting the NVML power limit requires root on this server "
              "(probe returned *Insufficient Permissions*) and the GPU is not exclusively allocated. "
              "The table therefore contains ONLY the default-limit operating point. No r(p), P(p) or E(p) values at other "
              "limits were measured, and none are interpolated or fabricated.", ""]
    L += ["| limit (W) | n | throughput (tok/s) | 95% CI | actual power (W) | 95% CI | incr. power (W) | J/token | tokens/J | step (ms) | SM clk (MHz) | temp (C) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in lut:
        L.append(f"| {f(r['power_limit_w'],0)} | {r['number_of_repetitions']} | {f(r['throughput_tokens_per_s'],1)} +/- {f(r['throughput_std'],1)} | "
                 f"{f(r['throughput_ci95'],1)} | {f(r['actual_power_w'])} +/- {f(r['power_std'])} | {f(r['power_ci95'])} | {f(r['incremental_power_w'])} | "
                 f"{f(r['energy_j_per_token'],5)} | {f(r['efficiency_tokens_per_j'],2)} | {f(r['step_time_ms'],1)} | {f(r['sm_clock_mhz'],0)} | {f(r['temperature_c'],1)} |")
    if exp["controlled_power_sweep"] and len(lut) > 1:
        best = max(lut, key=lambda r: r["efficiency_tokens_per_j"])
        L += ["", f"Most energy-efficient measured operating point: **{best['power_limit_w']:.0f} W** "
                  f"({best['efficiency_tokens_per_j']:.2f} tokens/J, {best['throughput_tokens_per_s']:.0f} tokens/s)."]
    else:
        L += ["", "Energy-efficient operating point across power limits: *not determinable without a controlled sweep.*"]
    if lut:
        r0 = lut[0]
        fl = 6 * exp["n_params"] + 12 * m["n_layers"] * m["d_model"] * m["seq_len"]
        L += ["", f"Model FLOPs utilization at the default limit (6N + attention approximation, {fl/1e9:.2f} GFLOP/token): "
                  f"{r0['throughput_tokens_per_s'] * fl / 1e12:.1f} TFLOP/s = {r0['throughput_tokens_per_s'] * fl / 312e12:.1%} of the 312 TFLOP/s BF16 dense peak."]

    L += ["", "## 6. Supplementary: micro-batch scaling at the default power limit", "",
          "This is **not** a power sweep: the power limit is fixed at the default; only the micro-batch size changes, "
          "which alters arithmetic intensity and therefore both throughput and power draw.", "",
          "| MBS | tokens/step | n | throughput (tok/s) | actual power (W) | J/token | tokens/J | step (ms) | peak mem (GiB) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in bs:
        L.append(f"| {r['micro_batch_size']} | {r['tokens_per_step']} | {r['number_of_repetitions']} | {f(r['throughput_tokens_per_s'],1)} +/- {f(r['throughput_std'],1)} | "
                 f"{f(r['actual_power_w'])} +/- {f(r['power_std'])} | {f(r['energy_j_per_token'],5)} | {f(r['efficiency_tokens_per_j'],2)} | "
                 f"{f(r['step_time_ms'],1)} | {f(r['gpu_memory_gib'])} |")

    L += ["", "## 7. Statistical uncertainty and run validity", "",
          f"Valid runs: {len(valid)} / {len(runs)}. Reported uncertainty: sample std (ddof=1) and Student-t 95% CI half-width across independent repetitions.", ""]
    inv = [r for r in runs if not r.get("valid")]
    if inv:
        L += ["Excluded runs:", ""] + [f"- `{r['run_id']}`: {r.get('invalid_reason')}" for r in inv] + [""]
    L += ["Validation checklist:", "", "| check | pass | detail |", "|---|---|---|"]
    L += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in checks]

    L += ["", "## 8. Limitations", "",
          "- Measurements are **GPU board power only** (NVML); CPU, DRAM, NIC, PSU losses, fans and cooling are excluded. They are not whole-server energy.",
          "- GPU temperature reflects a terrestrial air-cooled PCIe server; it does **not** represent orbital thermal conditions or radiator-limited cooling.",
          "- Single GPU, DP=TP=PP=1: no inter-GPU/inter-satellite communication, gradient all-reduce, pipeline bubbles or straggler effects are captured; "
          "these must not be extrapolated from this data.",
          "- Synthetic uniform-random tokens: compute cost matches real data for a dense Transformer, but loss values are not meaningful for convergence.",
          "- A100-PCIe NVML power has limited sensor bandwidth; sub-100 ms transients are not resolved (energy uses the hardware counter, which is unaffected).",
          "- Shared server without a scheduler: exclusivity was enforced per-run by foreign-process detection, not by allocation.",
          "- Eager PyTorch (no torch.compile, no FlashAttention-3/fused kernels beyond SDPA); an optimized stack would raise throughput and may shift the curve.",
          "" if exp["controlled_power_sweep"] else
          "- **No controlled power-limit sweep** was performed (permission). r(p), P(p), E(p) are only known at the default limit.", "",
          "## 9. Using the lookup table in an ODC simulator", "",
          "`results/power_throughput_lookup.csv` gives, per power limit p, measured r(p) [`throughput_tokens_per_s`], P(p) [`actual_power_w`] and "
          "E(p) [`energy_j_per_token`] with std/CI. Suggested use:",
          "",
          "1. Treat each row as a discrete DVFS/power-cap state of one A100-class accelerator for this 1.3B workload; a scheduler choosing p for a satellite "
          "with power budget B_sat consumes P(p) (not p) and progresses r(p) tokens/s.",
          "2. Between measured points, use monotone piecewise-linear interpolation (do not assume linearity outside the measured range; do not extrapolate).",
          "3. Use `incremental_power_w` when the idle floor is accounted for separately in the satellite power model; use `actual_power_w` for total GPU draw.",
          "4. Propagate uncertainty by sampling r and P from N(mean, std) per row, or use the CI columns for robust (worst-case) scheduling.",
          "5. Add separately-modelled server overhead, communication, and thermal/radiator constraints; these are NOT in this data.",
          "6. Scale to other model sizes only with an explicit model (e.g., FLOPs/token ratio) and state it as an assumption.", ""]
    if not exp["controlled_power_sweep"]:
        L += ["Because only the default limit was measured, the current table provides one anchor point (p = default). To obtain r(p), "
              "rerun `run_all.sh` on a machine where you (or an admin) can set the NVML power limit and the GPU is exclusively allocated, "
              "with `experiments.exclusive_gpu_confirmed: true` in `config.yaml`; the same code then performs the randomized sweep and restores the original limit.", ""]
    with open(os.path.join(a.results, "experiment_report.md"), "w") as fo:
        fo.write("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
