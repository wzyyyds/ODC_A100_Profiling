"""IEEE-style figures for the phase-2 power sweep (vector PDF + 600-dpi PNG). Measured data only:
individual runs (light markers), level means, and Student-t 95% CI error bars. No curve fitting.

Fig.1 limit vs throughput      Fig.2 limit vs actual power     Fig.3 limit vs energy/token
Fig.4 limit vs efficiency      Fig.5 limit vs MFU              Fig.6 limit vs temperature
Fig.7 limit vs SM clock        Fig.8 normalized time & energy  Fig.9 energy-performance Pareto frontier
Fig.S1 telemetry time series of one run at the lowest and the highest limit.
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, ".pylibs"))
import yaml  # noqa: E402

INK, C1, C2, C3 = "#1f2937", "#1f5fa8", "#c2571a", "#2e7d32"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.linewidth": 0.3, "grid.color": "#d0d0d0", "axes.edgecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
})
W1 = 3.5


def rcsv(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v in ("True", "False"):
                r[k] = v == "True"
                continue
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def save(fig, d, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(d, name + ".pdf"))
    fig.savefig(os.path.join(d, name + ".png"), dpi=600)
    plt.close(fig)
    print("wrote", name)


def ci95(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def num(x):
    return x if isinstance(x, float) else np.nan


def level_plot(ax, runs, levels, key, color=C1, label="Mean ± 95% CI", scale=1.0, runs_label="Individual runs"):
    xs = [r["requested_power_limit_w"] for r in runs]
    ys = [num(r.get(key)) * scale for r in runs]
    ax.scatter(xs, ys, s=7, color=color, alpha=0.35, linewidths=0, label=runs_label, zorder=2)
    m = [np.nanmean([num(r.get(key)) * scale for r in runs if r["requested_power_limit_w"] == w]) for w in levels]
    e = [ci95([num(r.get(key)) * scale for r in runs if r["requested_power_limit_w"] == w]) for w in levels]
    ax.errorbar(levels, m, yerr=e, fmt="o-", color=color, ms=3.2, capsize=2.2, elinewidth=0.8, label=label, zorder=3)
    return m, e


def style_x(ax, levels):
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{w:.0f}" for w in levels], rotation=0)
    ax.set_xlabel("GPU power limit (W)")
    ax.set_xlim(min(levels) - 6, max(levels) + 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "config.yaml"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--figures", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--telemetry", default=os.path.join(ROOT, "data", "processed", "raw_telemetry.csv"))
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(a.figures, exist_ok=True)
    runs = [r for r in rcsv(os.path.join(a.results, "per_run_results.csv")) if r.get("valid") is True]
    if not runs:
        print("no valid runs: no figures")
        return 0
    levels = sorted({r["requested_power_limit_w"] for r in runs})
    if len(levels) < 2:
        print("fewer than 2 power levels: no sweep figures")
        return 0
    base = float(cfg["analysis"]["baseline_w"])
    title = f"A100-PCIe-40GB, 1.3B GPT, MBS {cfg['micro_batch_size']} (measured, n = 5 per limit)"

    specs = [("fig1_power_limit_vs_throughput", "throughput_tokens_per_s", "Training throughput (tokens/s)"),
             ("fig2_power_limit_vs_actual_power", "avg_power_w", "Actual GPU power (W)"),
             ("fig3_power_limit_vs_energy_per_token", "energy_j_per_token", "Energy per token (J/token)"),
             ("fig4_power_limit_vs_energy_efficiency", "tokens_per_j", "Energy efficiency (tokens/J)"),
             ("fig5_power_limit_vs_mfu", "mfu_pct", "MFU (% of 312 TFLOP/s BF16)"),
             ("fig7_power_limit_vs_sm_clock", "sm_clock_mhz_mean", "Mean SM clock (MHz)")]
    for name, key, ylab in specs:
        fig, ax = plt.subplots(figsize=(W1, 2.4))
        level_plot(ax, runs, levels, key)
        if key == "avg_power_w":
            lim = np.array([min(levels), max(levels)])
            ax.plot(lim, lim, "--", color="#888888", lw=0.8, label="Power limit (y = x)", zorder=1)
        if key == "energy_j_per_token":
            level_plot(ax, runs, levels, "incremental_energy_j_per_token", color=C2,
                       label="Idle-subtracted (incremental)", runs_label=None)
        style_x(ax, levels)
        ax.set_ylabel(ylab)
        ax.legend(loc="best")
        ax.set_title(title, fontsize=6.5, color=INK)
        save(fig, a.figures, name)

    # Fig.6 temperature: mean during measurement + at measurement start
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    level_plot(ax, runs, levels, "temperature_c_mean", label="Mean over measurement window")
    level_plot(ax, runs, levels, "temperature_c_measure_start", color=C2, label="At measurement start", runs_label=None)
    style_x(ax, levels)
    ax.set_ylabel("GPU temperature (°C)")
    ax.legend(loc="best")
    ax.set_title(title, fontsize=6.5, color=INK)
    save(fig, a.figures, "fig6_power_limit_vs_temperature")

    # Fig.8 normalized training time and energy for an equal number of tokens (baseline = 1)
    if base in levels:
        b = [r for r in runs if r["requested_power_limit_w"] == base]
        r0 = np.mean([r["throughput_tokens_per_s"] for r in b])
        e0 = np.mean([r["energy_j_per_token"] for r in b])
        ei0 = np.mean([num(r.get("incremental_energy_j_per_token")) for r in b])
        for r in runs:
            r["_t_norm"] = r0 / r["throughput_tokens_per_s"]
            r["_e_norm"] = r["energy_j_per_token"] / e0
            r["_ei_norm"] = num(r.get("incremental_energy_j_per_token")) / ei0
        fig, ax = plt.subplots(figsize=(W1, 2.5))
        level_plot(ax, runs, levels, "_t_norm", color=C1, label="Training time", runs_label=None)
        level_plot(ax, runs, levels, "_e_norm", color=C2, label="GPU energy (incl. idle)", runs_label=None)
        level_plot(ax, runs, levels, "_ei_norm", color=C3, label="Incremental energy (idle-subtracted)", runs_label=None)
        ax.axhline(1.0, ls="--", color="#888888", lw=0.7)
        style_x(ax, levels)
        ax.set_ylabel(f"Normalized to {base:.0f} W (equal tokens)")
        ax.legend(loc="best")
        ax.set_title(title, fontsize=6.5, color=INK)
        save(fig, a.figures, "fig8_normalized_time_and_energy")

    # Fig.9 Pareto frontier (mean throughput vs mean energy/token, 95% CI in both directions)
    par = [r for r in rcsv(os.path.join(a.results, "pareto_frontier.csv")) if r.get("energy_basis") == "energy_per_token"]
    if par:
        fig, ax = plt.subplots(figsize=(W1, 2.7))
        for w in levels:
            rr = [r for r in runs if r["requested_power_limit_w"] == w]
            x = [r["throughput_tokens_per_s"] for r in rr]
            y = [r["energy_j_per_token"] for r in rr]
            opt = any(p["power_limit_w"] == w and p["pareto_optimal"] for p in par)
            ax.errorbar(np.mean(x), np.mean(y), xerr=ci95(x), yerr=ci95(y), fmt="o", ms=3.4, capsize=1.8,
                        elinewidth=0.7, color=C2 if opt else C1, mfc=C2 if opt else "white", zorder=3)
            ax.annotate(f"{w:.0f}", (np.mean(x), np.mean(y)), textcoords="offset points", xytext=(3, 3), fontsize=5.5)
        front = sorted([p for p in par if p["pareto_optimal"]], key=lambda p: p["throughput_mean"])
        ax.plot([p["throughput_mean"] for p in front], [p["energy_per_token_mean"] for p in front], "-", color=C2,
                lw=0.9, label="Pareto frontier (measured levels)", zorder=2)
        ax.plot([], [], "o", color=C1, mfc="white", ms=3.4, label="Dominated level")
        ax.plot([], [], "o", color=C2, ms=3.4, label="Pareto-optimal level")
        ax.set_xlabel("Training throughput (tokens/s)")
        ax.set_ylabel("Energy per token (J/token)")
        ax.legend(loc="best")
        ax.set_title(title, fontsize=6.5, color=INK)
        save(fig, a.figures, "fig9_energy_performance_pareto")

    # Fig.S1 telemetry of the first valid run at the lowest and highest limit
    tel = rcsv(a.telemetry)
    if tel:
        fig, axes = plt.subplots(2, 1, figsize=(W1, 3.4), sharex=True)
        for w, col in ((min(levels), C2), (max(levels), C1)):
            cand = sorted([r for r in runs if r["requested_power_limit_w"] == w], key=lambda r: r["start_unix"])
            if not cand:
                continue
            rid = cand[0]["run_id"]
            rows = [t for t in tel if t["run_id"] == rid]
            if not rows:
                continue
            t0 = rows[0]["t_mono"]
            t = np.array([r["t_mono"] - t0 for r in rows])
            axes[0].plot(t, [num(r["power_instant_w"]) for r in rows], color=col, lw=0.4, label=f"{w:.0f} W limit: power")
            axes[0].plot(t, [num(r["enforced_power_limit_w"]) for r in rows], "--", color=col, lw=0.8,
                         label=f"{w:.0f} W limit: enforced limit")
            axes[1].plot(t, [num(r["temperature_c"]) for r in rows], color=col, lw=0.8, label=f"{w:.0f} W")
        axes[0].set_ylabel("GPU power (W)")
        axes[1].set_ylabel("Temperature (°C)")
        axes[1].set_xlabel("Time since process start (s)")
        axes[0].legend(loc="lower right", fontsize=5.5)
        axes[1].legend(loc="lower right", fontsize=5.5)
        axes[0].set_title("Measured NVML telemetry (100 ms), first block", fontsize=6.5, color=INK)
        save(fig, a.figures, "figS1_telemetry_timeseries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
