"""IEEE-style figures (PDF vector + 600-dpi PNG). Only measured data are plotted.
Power-sweep figures (Fig. 1-5) are produced ONLY when a controlled sweep with
>= 2 power levels exists. Otherwise, supplementary batch-scaling figures are
produced and clearly labelled as such."""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

INK = "#1f2937"
C1 = "#1f5fa8"   # primary series (blue)
C2 = "#c2571a"   # secondary series (orange)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.linewidth": 0.3, "grid.color": "#d0d0d0", "axes.edgecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
})
W1 = 3.5  # IEEE single column (in)


def rcsv(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def save(fig, figdir, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(figdir, name + ".pdf"))
    fig.savefig(os.path.join(figdir, name + ".png"), dpi=600)
    plt.close(fig)
    print("wrote", name)


def errplot(ax, x, y, e, xs_runs=None, ys_runs=None, label="Measured mean ± 95% CI"):
    if xs_runs is not None:
        ax.scatter(xs_runs, ys_runs, s=8, color=C1, alpha=0.35, linewidths=0, label="Individual runs", zorder=2)
    ax.errorbar(x, y, yerr=e, fmt="o-", color=C1, ms=4, capsize=2.5, elinewidth=0.8, label=label, zorder=3)


def ci(rows, k):
    return [r.get(k) if isinstance(r.get(k), float) else 0.0 for r in rows]


def power_sweep_figs(lut, runs, figdir, sel_mbs):
    x = [r["power_limit_w"] for r in lut]
    rr = [r for r in runs if r["valid"] == "True" and r["experiment"] == "B_power_sweep"]
    rx = [r["requested_power_limit_w"] for r in rr]
    specs = [
        ("fig1_power_limit_vs_throughput", "throughput_tokens_per_s", "throughput_ci95", "throughput_tokens_per_s",
         "Training throughput (tokens/s)"),
        ("fig2_power_limit_vs_actual_power", "actual_power_w", "power_ci95", "avg_power_w", "Actual GPU power (W)"),
        ("fig3_power_limit_vs_efficiency", "efficiency_tokens_per_j", None, "tokens_per_j", "Energy efficiency (tokens/J)"),
        ("fig4_power_limit_vs_energy_per_token", "energy_j_per_token", "energy_j_per_token_ci95", "energy_j_per_token",
         "Energy per token (J/token)"),
        ("fig5_power_limit_vs_step_time", "step_time_ms", None, "step_time_ms_mean", "Training step time (ms)"),
    ]
    for name, k, kci, rk, ylab in specs:
        fig, ax = plt.subplots(figsize=(W1, 2.4))
        e = ci(lut, kci) if kci else None
        if e is None:  # CI from per-run values
            e = []
            for xv in x:
                v = np.array([r[rk] for r in rr if abs(r["requested_power_limit_w"] - xv) < 0.5])
                e.append(_ci(v))
        errplot(ax, x, [r[k] for r in lut], e, rx, [r[rk] for r in rr])
        if k == "actual_power_w":
            lim = np.array([min(x), max(x)])
            ax.plot(lim, lim, "--", color="#888888", lw=0.8, label="Power limit (y = x), reference")
        ax.set_xlabel("GPU power limit (W)")
        ax.set_ylabel(ylab)
        ax.legend(loc="best")
        ax.set_title(f"A100-PCIe-40GB, 1.3B GPT, MBS {sel_mbs} (measured)", fontsize=7, color=INK)
        save(fig, figdir, name)


def _ci(v):
    from scipy import stats
    n = len(v)
    return float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def batch_figs(bs, runs, figdir, limit_w):
    rr = [r for r in runs if r["valid"] == "True" and r["experiment"] != "B_power_sweep"]
    x = [r["micro_batch_size"] for r in bs]
    specs = [("figS1_batch_vs_throughput", "throughput_tokens_per_s", "throughput_tokens_per_s", "Training throughput (tokens/s)"),
             ("figS2_batch_vs_actual_power", "actual_power_w", "avg_power_w", "Actual GPU power (W)"),
             ("figS3_batch_vs_energy_per_token", "energy_j_per_token", "energy_j_per_token", "Energy per token (J/token)"),
             ("figS4_batch_vs_efficiency", "efficiency_tokens_per_j", "tokens_per_j", "Energy efficiency (tokens/J)")]
    for name, k, rk, ylab in specs:
        fig, ax = plt.subplots(figsize=(W1, 2.4))
        e = [_ci(np.array([r[rk] for r in rr if r["mbs"] == xv])) for xv in x]
        errplot(ax, x, [r[k] for r in bs], e, [r["mbs"] for r in rr], [r[rk] for r in rr])
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in x])
        ax.set_xlabel("Micro-batch size (sequences of 1024 tokens)")
        ax.set_ylabel(ylab)
        ax.set_title(f"Fixed default power limit {limit_w:.0f} W - NOT a power sweep", fontsize=7, color=INK)
        ax.legend(loc="best")
        save(fig, figdir, name)


def timeseries_fig(tel_path, runs, figdir, name="fig6_power_temperature_timeseries"):
    rr = [r for r in runs if r["valid"] == "True" and r["experiment"].startswith("B_")]
    if not rr or not os.path.exists(tel_path):
        return
    rid = rr[0]["run_id"]
    rows = [r for r in rcsv(tel_path) if r["run_id"] == rid]
    if not rows:
        return
    t0 = rows[0]["t_mono"]
    t = np.array([r["t_mono"] - t0 for r in rows])
    p = np.array([r["power_instant_w"] if isinstance(r["power_instant_w"], float) else np.nan for r in rows])
    tc = np.array([r["temperature_c"] for r in rows])
    ph = [r["phase"] for r in rows]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W1, 3.2), sharex=True)
    a1.plot(t, p, color=C1, lw=0.6, label="Instantaneous power (NVML)")
    lim = [r["enforced_power_limit_w"] for r in rows if isinstance(r["enforced_power_limit_w"], float)]
    if lim:
        a1.axhline(np.median(lim), ls="--", color="#888888", lw=0.8, label=f"Enforced limit {np.median(lim):.0f} W")
    a2.plot(t, tc, color=C2, lw=0.9)
    for ax in (a1, a2):
        for phase, shade in (("warmup", "#eeeeee"), ("measure", "#e3edf8")):
            idx = [i for i, x in enumerate(ph) if x == phase]
            if idx:
                ax.axvspan(t[idx[0]], t[idx[-1]], color=shade, lw=0, zorder=0)
    ym = np.nanmax(p)
    for phase, lab in (("warmup", "warm-up"), ("measure", "measurement window")):
        idx = [i for i, x in enumerate(ph) if x == phase]
        if idx:
            a1.text((t[idx[0]] + t[idx[-1]]) / 2, ym * 1.02, lab, ha="center", va="bottom", fontsize=6, color=INK)
    a1.set_ylim(0, ym * 1.15)
    a1.set_ylabel("GPU power (W)")
    a2.set_ylabel("GPU temperature (°C)")
    a2.set_xlabel("Time since process start (s)")
    a1.legend(loc="lower right", fontsize=6)
    a1.set_title(f"Measured telemetry, run {rid}", fontsize=7, color=INK)
    save(fig, figdir, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--figures", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    with open(os.path.join(a.results, "experiment_config.json")) as f:
        exp = json.load(f)
    lut = rcsv(os.path.join(a.results, "power_throughput_lookup.csv"))
    bs = rcsv(os.path.join(a.results, "batch_scaling_default_power.csv"))
    runs = rcsv(os.path.join(a.results, "per_run_results.csv"))
    tel = os.path.join(os.path.dirname(a.results), "data", "processed", "raw_telemetry.csv")
    if exp["controlled_power_sweep"] and len(lut) >= 2:
        power_sweep_figs(lut, runs, a.figures, exp["selected_micro_batch_size"])
    else:
        print("No controlled power sweep available: Fig. 1-5 (power-limit curves) NOT generated.")
        with open(os.path.join(a.figures, "README_figures.txt"), "w") as f:
            f.write("Fig. 1-5 (power-limit sweeps) were not generated because no controlled power-limit sweep was "
                    "measured (NVML power-limit control not permitted / GPU not exclusive). figS* are a supplementary "
                    "micro-batch scaling experiment at the fixed default power limit and are NOT a power sweep.\n")
    if len(bs) >= 2:
        batch_figs(bs, runs, a.figures, exp["original_power_limit_w"])
    timeseries_fig(tel, runs, a.figures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
