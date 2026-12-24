"""Phase-2 analysis: measured data only (no interpolated/simulated values enter any table except the
explicitly labelled model-comparison section, which never extrapolates outside the measured range).

Outputs (results/): per_run_results.csv, all_attempts.csv, idle_power.csv, summary_by_power.csv,
relative_to_baseline.csv, best_levels.json, pareto_frontier.csv, model_comparison.csv,
model_parameters.json, phase1_crossval.csv, drift_check.csv, power_throughput_lookup.csv,
experiment_report.md (also copied to the repository root).
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import sys
import warnings

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, ".pylibs"))
import yaml  # noqa: E402

RUNS = os.path.join(ROOT, "data", "raw", "runs")
RES = os.path.join(ROOT, "results")

METRICS = [  # (per-run key, short name, unit)
    ("throughput_tokens_per_s", "throughput", "tokens/s"),
    ("avg_power_w", "actual_power", "W"),
    ("peak_sampled_power_w", "peak_sampled_power", "W"),
    ("incremental_power_w", "incremental_power", "W"),
    ("energy_j_per_token", "energy_per_token", "J/token"),
    ("incremental_energy_j_per_token", "incremental_energy_per_token", "J/token"),
    ("tokens_per_j", "efficiency", "tokens/J"),
    ("incremental_tokens_per_j", "incremental_efficiency", "tokens/J"),
    ("step_time_ms_mean", "step_time", "ms"),
    ("step_time_ms_event_mean", "step_time_cuda_event", "ms"),
    ("tokens", "total_tokens", "tokens"),
    ("elapsed_s", "measurement_time", "s"),
    ("energy_j", "gpu_energy", "J"),
    ("incremental_energy_j", "incremental_energy", "J"),
    ("mfu_pct", "mfu", "%"),
    ("mfu_clock_adjusted_pct", "mfu_clock_adjusted", "%"),
    ("gpu_util_pct_mean", "gpu_utilization", "%"),
    ("mem_used_gib", "gpu_memory_used", "GiB"),
    ("peak_allocated_gib", "torch_peak_allocated", "GiB"),
    ("temperature_c_mean", "temperature", "C"),
    ("temperature_c_measure_start", "temperature_at_start", "C"),
    ("temperature_c_max", "temperature_max", "C"),
    ("sm_clock_mhz_mean", "sm_clock", "MHz"),
    ("mem_clock_mhz_mean", "mem_clock", "MHz"),
    ("enforced_power_limit_w_mean", "enforced_power_limit", "W"),
    ("power_cap_fraction", "power_cap_fraction", "-"),
    ("thermal_throttle_fraction", "thermal_throttle_fraction", "-"),
    ("loss_mean", "training_loss_mean", "nats"),
    ("counter_vs_trapz_rel_diff", "counter_vs_trapz_rel_diff", "-"),
]
PER_RUN_FIELDS = [
    "run_id", "valid", "invalid_reason", "block", "sequence_index", "requested_power_limit_w",
    "enforced_power_limit_w_mean", "enforced_power_limit_w_min", "enforced_power_limit_w_max",
    "enforced_mismatch_samples", "enforced_samples", "mbs", "steps", "tokens", "elapsed_s",
    "measure_t0_unix", "measure_t1_unix", "throughput_tokens_per_s", "step_time_ms_mean",
    "step_time_ms_event_mean", "step_time_ms_event_std", "energy_source", "energy_j", "energy_counter_j",
    "energy_trapz_instant_j", "counter_vs_trapz_rel_diff", "avg_power_w", "power_instant_w_mean",
    "peak_sampled_power_w", "power_avg_w_max", "idle_power_w", "incremental_power_w", "incremental_energy_j",
    "energy_j_per_token", "incremental_energy_j_per_token", "tokens_per_j", "incremental_tokens_per_j",
    "mfu_pct", "mfu_clock_adjusted_pct", "gpu_util_pct_mean", "mem_util_pct_mean", "mem_used_gib",
    "peak_allocated_gib", "peak_reserved_gib", "temperature_c_process_start", "temperature_c_measure_start",
    "temperature_c_mean", "temperature_c_max", "temperature_c_measure_end", "sm_clock_mhz_mean",
    "sm_clock_mhz_std", "mem_clock_mhz_mean", "power_cap_fraction", "thermal_throttle_fraction",
    "throttle_gpu_idle_fraction", "throttle_sw_power_cap_fraction", "throttle_hw_slowdown_fraction",
    "throttle_sw_thermal_fraction", "throttle_hw_thermal_fraction", "throttle_hw_power_brake_fraction",
    "max_foreign_procs", "n_samples", "max_sample_gap_s", "loss_first", "loss_last", "loss_mean",
    "losses_finite", "warmup_steps", "warmup_s", "gate_waited_s", "gate_reached", "gpu_uuid", "start_unix"]


def load(p):
    with open(p) as f:
        return json.load(f)


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def clean(v):
    return np.array([x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))], float)


def mstat(v):
    v = clean(v)
    n = len(v)
    if n == 0:
        return dict(n=0, mean=None, std=None, ci95=None, cv_pct=None)
    sd = float(v.std(ddof=1)) if n > 1 else None
    ci = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else None
    mean = float(v.mean())
    return dict(n=n, mean=mean, std=sd, ci95=ci, cv_pct=(100 * sd / abs(mean)) if sd is not None and mean else None)


def welch_p(a, b):
    a, b = clean(a), clean(b)
    if len(a) < 2 or len(b) < 2:
        return None
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def f(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:,.{nd}f}"


# ----------------------------------------------------------------------------- models
def sat(x, a, b, c):
    return a + b * np.exp(-c * (x - 150.0) / 100.0)


def fit_model(name, x, y):
    """Returns a predict(x) callable and #params, or (None, k) if the fit fails."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if name == "linear":
        c = np.polyfit(x, y, 1)
        return (lambda z: np.polyval(c, z)), 2, {"coef_high_to_low": c.tolist()}
    if name == "quadratic":
        c = np.polyfit(x, y, 2)
        return (lambda z: np.polyval(c, z)), 3, {"coef_high_to_low": c.tolist()}
    if name == "saturating":
        lv = np.unique(x)
        ymax_lv, ymin_lv = y[x == lv.max()].mean(), y[x == lv.min()].mean()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p, _ = curve_fit(sat, x, y, p0=[ymax_lv, ymin_lv - ymax_lv, 1.0],
                                 bounds=([-np.inf, -np.inf, 0.01], [np.inf, np.inf, 20.0]), maxfev=50000)
            return (lambda z: sat(np.asarray(z, float), *p)), 3, {"a": p[0], "b": p[1], "c": p[2],
                                                                    "form": "y = a + b*exp(-c*(p-150)/100)"}
        except Exception:  # noqa: BLE001
            return None, 3, {"error": "fit failed"}
    if name in ("lookup", "piecewise_linear"):
        lv = np.unique(x)
        means = np.array([y[x == v].mean() for v in lv])
        if name == "lookup":
            table = dict(zip(lv.tolist(), means.tolist()))
            return (lambda z: np.array([table.get(float(v), np.nan) for v in np.atleast_1d(z)])), len(lv), \
                {"levels": lv.tolist(), "means": means.tolist()}
        return (lambda z: np.interp(z, lv, means, left=np.nan, right=np.nan)), len(lv), \
            {"levels": lv.tolist(), "means": means.tolist()}
    raise ValueError(name)


def err_metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ok = ~np.isnan(yhat)
    y, yhat = y[ok], yhat[ok]
    if len(y) == 0:
        return dict(rmse=None, mae=None, mape_pct=None, max_abs_pct=None, r2=None)
    e = yhat - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()),
                mape_pct=float(100 * np.abs(e / y).mean()), max_abs_pct=float(100 * np.abs(e / y).max()),
                r2=(1 - float((e ** 2).sum()) / ss_tot) if ss_tot > 0 else None)


MODEL_NAMES = ["lookup", "piecewise_linear", "linear", "quadratic", "saturating"]
MODEL_TARGETS = [("throughput_tokens_per_s", "r(p) throughput"), ("avg_power_w", "P(p) actual power"),
                 ("energy_j_per_token", "e(p) energy/token"), ("tokens_per_j", "eta(p) efficiency"),
                 ("incremental_energy_j_per_token", "e_inc(p) incremental energy/token")]


def model_comparison(valid):
    rows, params = [], {}
    for key, label in MODEL_TARGETS:
        x = np.array([r["requested_power_limit_w"] for r in valid if r.get(key) is not None], float)
        y = np.array([r[key] for r in valid if r.get(key) is not None], float)
        lv = np.unique(x)
        if len(lv) < 4:
            continue
        interior = lv[1:-1]
        for mname in MODEL_NAMES:
            pred, k, par = fit_model(mname, x, y)
            row = {"target": key, "label": label, "model": mname, "n_params": k, "n_runs": len(y),
                   "n_levels": len(lv), "domain_w": f"[{lv.min():.0f}, {lv.max():.0f}]"}
            if pred is None:
                row["note"] = "fit failed"
                rows.append(row)
                continue
            fit = err_metrics(y, pred(x))
            rss = float(((pred(x) - y) ** 2).sum())
            row.update({f"fit_{m}": v for m, v in fit.items()})
            row["fit_aic"] = len(y) * math.log(rss / len(y)) + 2 * k if rss > 0 else None
            # leave-one-power-level-out CV on interior levels (no extrapolation)
            if mname == "lookup":
                row.update(cv_rmse=None, cv_mape_pct=None, cv_max_abs_pct_level_mean=None, cv_folds=0,
                           note="lookup has no value at an unmeasured level: LOPO-CV not applicable; "
                                "fit error = replicate scatter around level means")
            else:
                ys, yh, lvl_err = [], [], []
                for L in interior:
                    tr = x != L
                    pr, _, _ = fit_model(mname, x[tr], y[tr])
                    if pr is None:
                        continue
                    yhat_L = float(np.atleast_1d(pr(np.array([L])))[0])
                    yt = y[x == L]
                    ys += yt.tolist()
                    yh += [yhat_L] * len(yt)
                    lvl_err.append(100 * abs(yhat_L - yt.mean()) / abs(yt.mean()))
                cv = err_metrics(ys, yh)
                row.update(cv_rmse=cv["rmse"], cv_mape_pct=cv["mape_pct"],
                           cv_max_abs_pct_level_mean=max(lvl_err) if lvl_err else None, cv_folds=len(lvl_err),
                           note="LOPO-CV over interior levels only (endpoints would require extrapolation)")
            rows.append(row)
            params.setdefault(key, {})[mname] = {**par, "valid_domain_w": [float(lv.min()), float(lv.max())]}
    return rows, params


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "config.yaml"))
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--results", default=RES)
    ap.add_argument("--report-root", default=ROOT)
    a = ap.parse_args()
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    an = cfg["analysis"]
    base_w = float(an["baseline_w"])
    os.makedirs(a.results, exist_ok=True)
    proc = os.path.join(os.path.dirname(os.path.dirname(a.runs)), "processed")
    os.makedirs(proc, exist_ok=True)
    env = {}
    try:
        env = load(os.path.join(a.results, "environment_info.json"))
    except Exception:  # noqa: BLE001
        pass
    uuid = cfg["gpu_uuid"]

    # ---- idle ----------------------------------------------------------------------------
    idle_rows = []
    for tag in ("A_idle_pre", "A_ctxidle_pre", "A_idle_post"):
        p = os.path.join(a.runs, tag + ".json")
        if os.path.exists(p):
            r = load(p)
            idle_rows.append({k: r.get(k) for k in (
                "run_id", "mode", "valid", "invalid_reason", "duration_s", "requested_power_limit_w",
                "power_from_counter_w", "power_instant_w_mean", "power_instant_w_std", "power_instant_w_min",
                "power_instant_w_max", "energy_counter_j", "energy_trapz_j", "temperature_c_mean",
                "gpu_util_pct_max", "mem_used_mib_mean", "sm_clock_mhz_mean", "max_foreign_procs",
                "window_t0_unix", "window_t1_unix")})
    write_csv(os.path.join(a.results, "idle_power.csv"), idle_rows)
    by = {r["run_id"]: r for r in idle_rows if r.get("valid")}
    idle_w = (by.get("A_idle_pre") or by.get("A_idle_post") or {}).get("power_from_counter_w")
    idle_src = "A_idle_pre" if "A_idle_pre" in by else ("A_idle_post" if "A_idle_post" in by else None)
    ctx_idle_w = (by.get("A_ctxidle_pre") or {}).get("power_from_counter_w")

    # ---- per-run ---------------------------------------------------------------------------
    peak_flops = an["peak_bf16_tflops"] * 1e12
    runs, attempts = [], []
    for p in sorted(glob.glob(os.path.join(a.runs, "*.json"))):
        r = load(p)
        if r.get("mode") != "train":
            continue
        g = r.get("thermal_gate") or {}
        r["gate_waited_s"], r["gate_reached"] = g.get("waited_s"), g.get("reached")
        thr, P, el = r.get("throughput_tokens_per_s"), r.get("avg_power_w"), r.get("elapsed_s")
        if thr and r.get("flops_per_token"):
            r["mfu_pct"] = 100 * thr * r["flops_per_token"] / peak_flops
            if r.get("sm_clock_mhz_mean"):
                r["mfu_clock_adjusted_pct"] = r["mfu_pct"] * an["peak_sm_clock_mhz"] / r["sm_clock_mhz_mean"]
        if r.get("mem_used_mib_mean") is not None:
            r["mem_used_gib"] = r["mem_used_mib_mean"] / 1024
        r["idle_power_w"] = idle_w
        if P is not None and idle_w is not None and thr:
            r["incremental_power_w"] = P - idle_w
            r["incremental_energy_j"] = r["energy_j"] - idle_w * el
            r["incremental_energy_j_per_token"] = r["incremental_power_w"] / thr
            r["incremental_tokens_per_j"] = thr / r["incremental_power_w"] if r["incremental_power_w"] > 0 else None
        if r.get("valid") and r.get("gpu_uuid") != uuid:
            r["valid"], r["invalid_reason"] = False, "GPU UUID mismatch"
        r["file"] = os.path.basename(p)
        attempts.append(r)
        if ".attempt" not in p:
            runs.append(r)
    runs.sort(key=lambda r: r.get("start_unix") or 0)
    write_csv(os.path.join(a.results, "per_run_results.csv"), runs, PER_RUN_FIELDS)
    write_csv(os.path.join(a.results, "all_attempts.csv"), sorted(attempts, key=lambda r: r.get("start_unix") or 0),
              ["file"] + PER_RUN_FIELDS)
    tel = sorted(glob.glob(os.path.join(a.runs, "*_telemetry.csv")))
    with open(os.path.join(proc, "raw_telemetry.csv"), "w", newline="") as fo:
        header_done = False
        for p in tel:
            with open(p) as fi:
                lines = fi.readlines()
            if lines:
                fo.writelines(lines if not header_done else lines[1:])
                header_done = True

    valid = [r for r in runs if r.get("valid") and r.get("experiment") == "B_power_sweep"]
    levels = sorted({float(r["requested_power_limit_w"]) for r in valid})
    grp = {w: [r for r in valid if float(r["requested_power_limit_w"]) == w] for w in levels}

    # ---- summary ----------------------------------------------------------------------------
    summary = []
    for w in levels:
        row = {"power_limit_w": w, "n_valid_runs": len(grp[w]),
               "n_invalid_runs": sum(1 for r in runs if not r.get("valid") and float(r.get("requested_power_limit_w") or -1) == w)}
        for key, name, unit in METRICS:
            s = mstat([x.get(key) for x in grp[w]])
            row.update({f"{name}_mean": s["mean"], f"{name}_std": s["std"], f"{name}_ci95": s["ci95"],
                        f"{name}_cv_pct": s["cv_pct"]})
        summary.append(row)
    write_csv(os.path.join(a.results, "summary_by_power.csv"), summary)
    S = {r["power_limit_w"]: r for r in summary}

    # ---- relative to baseline ------------------------------------------------------------------
    rel_rows, best = [], {}
    rng = np.random.default_rng(an["bootstrap_seed"])
    B = int(an["bootstrap_resamples"])
    if base_w in grp and len(grp[base_w]) >= 2:
        b = grp[base_w]

        def boot(stat_fn, run_l, run_b):
            out = np.empty(B)
            for i in range(B):
                il = rng.integers(0, len(run_l), len(run_l))
                ib = rng.integers(0, len(run_b), len(run_b))
                out[i] = stat_fn(run_l[il], run_b[ib])
            return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

        defs = [  # name, metric key, function(level_mean, base_mean)
            ("throughput_reduction_pct", "throughput_tokens_per_s", lambda l, b0: 100 * (1 - l / b0)),
            ("power_reduction_pct", "avg_power_w", lambda l, b0: 100 * (1 - l / b0)),
            ("energy_saving_equal_tokens_pct", "energy_j_per_token", lambda l, b0: 100 * (1 - l / b0)),
            ("incremental_energy_saving_equal_tokens_pct", "incremental_energy_j_per_token",
             lambda l, b0: 100 * (1 - l / b0)),
            ("training_time_increase_pct", "throughput_tokens_per_s", lambda l, b0: 100 * (b0 / l - 1)),
            ("energy_efficiency_improvement_pct", "tokens_per_j", lambda l, b0: 100 * (l / b0 - 1)),
        ]
        for w in levels:
            row = {"power_limit_w": w, "n_valid_runs": len(grp[w])}
            for name, key, fn in defs:
                lvals, bvals = clean([x.get(key) for x in grp[w]]), clean([x.get(key) for x in b])
                if len(lvals) == 0 or len(bvals) == 0:
                    continue
                row[name] = fn(lvals.mean(), bvals.mean())
                if len(lvals) >= 2:
                    lo, hi = boot(lambda l, bb: fn(l.mean(), bb.mean()), lvals, bvals)
                    row[name + "_ci95_lo"], row[name + "_ci95_hi"] = lo, hi
                row[name.replace("_pct", "") + "_welch_p_vs_baseline"] = welch_p(lvals, bvals)
            rel_rows.append(row)
        write_csv(os.path.join(a.results, "relative_to_baseline.csv"), rel_rows)
    R = {r["power_limit_w"]: r for r in rel_rows}

    # ---- best levels, budgets, Pareto ------------------------------------------------------------
    def best_level(key, maximize):
        cand = [w for w in levels if S[w].get(f"{key}_mean") is not None]
        if not cand:
            return None
        w0 = (max if maximize else min)(cand, key=lambda w: S[w][f"{key}_mean"])
        same = [w for w in cand if w != w0 and (welch_p([x.get(KEYS[key]) for x in grp[w]],
                                                        [x.get(KEYS[key]) for x in grp[w0]]) or 0) >= 0.05]
        return {"power_limit_w": w0, "mean": S[w0][f"{key}_mean"], "ci95": S[w0][f"{key}_ci95"],
                "not_significantly_different_levels_welch_p_ge_0.05": same}

    KEYS = {name: key for key, name, _ in METRICS}
    if levels:
        best["highest_throughput"] = best_level("throughput", True)
        best["lowest_energy_per_token"] = best_level("energy_per_token", False)
        best["lowest_incremental_energy_per_token"] = best_level("incremental_energy_per_token", False)
        best["highest_efficiency"] = best_level("efficiency", True)
        budgets = {}
        if rel_rows:
            for X in an["throughput_loss_budgets_pct"]:
                out = {}
                for mode, cond in (("mean_based", lambda r: r.get("throughput_reduction_pct", 1e9) <= X),
                                   ("conservative_ci_upper", lambda r: r.get("throughput_reduction_pct_ci95_hi", 1e9) <= X)):
                    feas = [r for r in rel_rows if cond(r)]
                    if feas:
                        r0 = max(feas, key=lambda r: r.get("energy_saving_equal_tokens_pct", -1e9))
                        out[mode] = {"power_limit_w": r0["power_limit_w"],
                                     "throughput_reduction_pct": r0.get("throughput_reduction_pct"),
                                     "energy_saving_equal_tokens_pct": r0.get("energy_saving_equal_tokens_pct"),
                                     "energy_saving_ci95": [r0.get("energy_saving_equal_tokens_pct_ci95_lo"),
                                                            r0.get("energy_saving_equal_tokens_pct_ci95_hi")],
                                     "incremental_energy_saving_pct": r0.get("incremental_energy_saving_equal_tokens_pct"),
                                     "feasible_levels": [r["power_limit_w"] for r in feas]}
                    else:
                        out[mode] = None
                budgets[f"loss_le_{X}pct"] = out
        best["throughput_loss_budgets"] = budgets

    def pareto(ekey):
        pts = [(w, S[w]["throughput_mean"], S[w][f"{ekey}_mean"]) for w in levels if S[w].get(f"{ekey}_mean") is not None]
        front = []
        for w, r, e in pts:
            dom = any((r2 >= r and e2 <= e) and (r2 > r or e2 < e) for w2, r2, e2 in pts if w2 != w)
            front.append({"power_limit_w": w, "throughput_mean": r, f"{ekey}_mean": e, "pareto_optimal": not dom,
                          "energy_basis": ekey})
        return front

    par_rows = pareto("energy_per_token") + pareto("incremental_energy_per_token")
    write_csv(os.path.join(a.results, "pareto_frontier.csv"), par_rows)
    best["pareto_optimal_levels_total_energy"] = [r["power_limit_w"] for r in par_rows
                                                  if r["energy_basis"] == "energy_per_token" and r["pareto_optimal"]]
    best["pareto_optimal_levels_incremental_energy"] = [r["power_limit_w"] for r in par_rows
                                                        if r["energy_basis"] != "energy_per_token" and r["pareto_optimal"]]
    with open(os.path.join(a.results, "best_levels.json"), "w") as fh:
        json.dump(best, fh, indent=2)

    # ---- model comparison ---------------------------------------------------------------------
    mc_rows, mc_params = model_comparison(valid)
    write_csv(os.path.join(a.results, "model_comparison.csv"), mc_rows)
    with open(os.path.join(a.results, "model_parameters.json"), "w") as fh:
        json.dump(mc_params, fh, indent=2)

    # ---- phase-1 cross-validation at 250 W ------------------------------------------------------
    xv_rows = []
    p1csv = os.path.normpath(os.path.join(ROOT, cfg["phase1_root"], "results", "per_run_results.csv"))
    if os.path.exists(p1csv) and base_w in grp:
        with open(p1csv) as fh:
            p1 = [r for r in csv.DictReader(fh) if r["experiment"] == "B_default_power_baseline" and r["valid"] == "True"]
        for key in ("throughput_tokens_per_s", "avg_power_w", "energy_j_per_token", "tokens_per_j",
                    "step_time_ms_mean", "temperature_c_mean", "sm_clock_mhz_mean"):
            v1 = clean([float(r[key]) for r in p1 if r.get(key) not in (None, "")])
            v2 = clean([r.get(key) for r in grp[base_w]])
            if len(v1) and len(v2):
                d = 100 * (v2.mean() / v1.mean() - 1)
                xv_rows.append({"metric": key, "phase1_n": len(v1), "phase1_mean": v1.mean(),
                                "phase1_std": v1.std(ddof=1) if len(v1) > 1 else None, "phase2_n": len(v2),
                                "phase2_mean": v2.mean(), "phase2_std": v2.std(ddof=1) if len(v2) > 1 else None,
                                "rel_diff_pct": d, "welch_p": welch_p(v1, v2),
                                "within_tolerance": abs(d) <= an["phase1_crossval_tolerance_pct"],
                                "tolerance_pct": an["phase1_crossval_tolerance_pct"]})
    if xv_rows:
        write_csv(os.path.join(a.results, "phase1_crossval.csv"), xv_rows)

    # ---- drift / order / temperature check ----------------------------------------------------------
    drift = []
    for key in ("throughput_tokens_per_s", "avg_power_w", "energy_j_per_token"):
        res, seqs, temps, blocks = [], [], [], []
        for w in levels:
            mu = np.mean([r[key] for r in grp[w]])
            for r in grp[w]:
                res.append(100 * (r[key] / mu - 1))
                seqs.append(r.get("sequence_index"))
                temps.append(r.get("temperature_c_measure_start"))
                blocks.append(r.get("block"))
        row = {"metric": key, "n": len(res)}
        for lab, xs in (("sequence_index", seqs), ("start_temperature_c", temps)):
            pairs = [(x, y) for x, y in zip(xs, res) if x is not None]
            if len(pairs) >= 3 and len({p[0] for p in pairs}) > 1:
                xx, yy = np.array(pairs, float).T
                pr = stats.pearsonr(xx, yy)
                row[f"pearson_r_vs_{lab}"], row[f"p_vs_{lab}"] = float(pr[0]), float(pr[1])
                row[f"slope_pct_per_unit_{lab}"] = float(np.polyfit(xx, yy, 1)[0])
        bg = {}
        for bl, y in zip(blocks, res):
            bg.setdefault(bl, []).append(y)
        if len(bg) >= 2 and all(len(v) >= 2 for v in bg.values()):
            fo = stats.f_oneway(*bg.values())
            row["block_anova_F"], row["block_anova_p"] = float(fo.statistic), float(fo.pvalue)
            row["block_mean_residual_pct"] = json.dumps({str(k): round(float(np.mean(v)), 4) for k, v in sorted(bg.items())})
        drift.append(row)
    write_csv(os.path.join(a.results, "drift_check.csv"), drift)

    # ---- lookup table for simulation -------------------------------------------------------------------
    lut = []
    for w in levels:
        s = S[w]
        lut.append({
            "power_limit_W": w, "actual_power_W": s["actual_power_mean"], "throughput_tokens_s": s["throughput_mean"],
            "energy_per_token_J": s["energy_per_token_mean"], "efficiency_tokens_J": s["efficiency_mean"],
            "idle_power_W": idle_w, "incremental_power_W": s["incremental_power_mean"],
            "incremental_energy_per_token_J": s["incremental_energy_per_token_mean"],
            "MFU": s["mfu_mean"] / 100 if s["mfu_mean"] is not None else None,
            "temperature_C": s["temperature_mean"], "sm_clock_MHz": s["sm_clock_mean"],
            "step_time_ms": s["step_time_mean"], "idle_power_ctx_W": ctx_idle_w, "n_runs": s["n_valid_runs"],
            "throughput_std": s["throughput_std"], "throughput_ci95": s["throughput_ci95"],
            "actual_power_std": s["actual_power_std"], "actual_power_ci95": s["actual_power_ci95"],
            "energy_per_token_std": s["energy_per_token_std"], "energy_per_token_ci95": s["energy_per_token_ci95"],
            "efficiency_std": s["efficiency_std"], "efficiency_ci95": s["efficiency_ci95"],
            "micro_batch_size": cfg["micro_batch_size"], "source": "measured (phase 2), mean of valid runs"})
    write_csv(os.path.join(a.results, "power_throughput_lookup.csv"), lut)

    # ---- validation checks --------------------------------------------------------------------------------
    seq = cfg["model"]["seq_len"]
    N = cfg["measurement"]["measure_steps"]
    checks = []

    def chk(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    chk("Backward + optimizer executed (loss changes within every valid run)",
        valid and all(abs(r["loss_last"] - r["loss_first"]) > 1e-4 for r in valid))
    chk("All losses finite", valid and all(r["losses_finite"] for r in valid))
    chk("Identical workload: exactly N steps and tokens = N x MBS x seq in every valid run",
        valid and all(r["steps"] == N and r["tokens"] == N * r["mbs"] * seq for r in valid),
        f"N = {N}, tokens/run = {N * cfg['micro_batch_size'] * seq}")
    chk("Enforced limit == requested in every telemetry sample of every valid run",
        valid and all(r.get("enforced_mismatch_samples") == 0 for r in valid))
    chk("Measurement window >= 60 s in every valid run",
        valid and all(r["elapsed_s"] >= cfg["measurement"]["measure_min_seconds"] for r in valid),
        f"min = {min((r['elapsed_s'] for r in valid), default=0):.1f} s")
    rd = [abs(r["counter_vs_trapz_rel_diff"]) for r in valid if r.get("counter_vs_trapz_rel_diff") is not None]
    chk("NVML energy counter vs trapezoid of 100-ms power samples", rd and max(rd) < 0.05,
        f"max |rel diff| = {max(rd):.3%}" if rd else "n/a")
    chk("No foreign GPU process in valid runs", all(r["max_foreign_procs"] == 0 for r in valid))
    chk("Telemetry from the configured GPU", valid and all(r["gpu_uuid"] == uuid for r in valid), uuid)
    chk("Thermal gate reached before every valid run", valid and all(r.get("gate_reached") for r in valid),
        f"{sum(1 for r in valid if not r.get('gate_reached'))} run(s) started above threshold")
    chk("All 11 levels x 5 blocks valid", len(valid) == len(cfg["experiments"]["power_levels_w"]) * cfg["experiments"]["blocks"],
        f"{len(valid)} valid of {len(runs)} recorded runs ({len(attempts) - len(runs)} superseded attempts kept)")
    chk("Idle baseline valid", idle_w is not None, f"{f(idle_w)} W from {idle_src}")

    write_report(a, cfg, env, idle_rows, idle_w, idle_src, ctx_idle_w, runs, valid, levels, S, rel_rows, best,
                 mc_rows, xv_rows, drift, checks)
    print(f"analysis: {len(valid)}/{len(runs)} valid runs, {len(levels)} power levels")
    return 0


def write_report(a, cfg, env, idle_rows, idle_w, idle_src, ctx_idle_w, runs, valid, levels, S, rel_rows, best,
                 mc_rows, xv_rows, drift, checks):
    L = ["# Phase 2: A100 GPU power-limit sweep (MBS 4) - measured results", "",
         "*Auto-generated by `scripts/analyze_sweep.py` from raw run records in `data/raw/runs/`. "
         "Every number below is a measurement or a statistic of measurements, except Section 6 (explicitly labelled "
         "regression models, evaluated only inside the measured range).*", ""]
    g = env.get("gpu", {})
    L += ["## 1. Setup", "",
          f"- GPU: {g.get('name', 'n/a')} `{g.get('uuid', cfg['gpu_uuid'])}`, driver {g.get('driver_version', 'n/a')}, "
          f"persistence mode {g.get('persistence_mode', 'n/a')}; PyTorch {env.get('torch', {}).get('version', 'n/a')}",
          f"- Workload identical to phase 1: 1.3B GPT (24L/2048d/16h/8192ff, seq 1024), BF16 autocast, fused AdamW "
          f"(lr 1e-4), grad-clip 1.0, seeds 1234/4321, synthetic uniform tokens, MBS {cfg['micro_batch_size']}, "
          "no gradient accumulation (optimizer step every micro-batch), single GPU.",
          f"- Power limits {cfg['experiments']['power_levels_w']} W; {cfg['experiments']['blocks']} randomized complete "
          "blocks (each block = every level once, shuffled); limits set by the privileged helper `odc_powerd`, verified "
          "via NVML + nvidia-smi + an independent user-side NVML read, and checked in every 100-ms telemetry sample.",
          f"- Each run: warm-up >= {cfg['measurement']['warmup_steps']} steps and >= {cfg['measurement']['warmup_min_seconds']} s "
          f"(excluded), then EXACTLY {cfg['measurement']['measure_steps']} optimizer steps bounded by "
          "`torch.cuda.synchronize()`; energy = NVML cumulative energy counter over the same window, cross-checked "
          f"by trapezoidal integration. Thermal gate: launch when GPU <= {cfg['thermal']['start_temp_max_c']} C "
          f"(>= {cfg['thermal']['min_cooldown_s']} s pause, <= {cfg['thermal']['max_wait_s']} s wait).",
          "- Definitions: r = tokens / t; P = E / t; e = E / tokens; eta = tokens / E; P_inc = P - P_idle; "
          "e_inc = P_inc / r; MFU = r x FLOPs/token / 312 TFLOP/s (FLOPs/token = 6N + 12 L d T); "
          "'clock-adjusted MFU' divides by 312 x f_SM / 1410 instead.", ""]
    L += ["## 2. Idle power", "", "| record | valid | counter power (W) | mean inst. (W) | temp (C) | util max | memory used (MiB) |",
          "|---|---|---|---|---|---|---|"]
    for r in idle_rows:
        L.append(f"| {r['run_id']} | {r['valid']} | {f(r['power_from_counter_w'])} | {f(r['power_instant_w_mean'])} | "
                 f"{f(r['temperature_c_mean'], 1)} | {r['gpu_util_pct_max']} | {f(r['mem_used_mib_mean'], 0)} |")
    L += ["", f"Idle reference subtracted for incremental quantities: **{f(idle_w)} W** ({idle_src}, no CUDA context, "
          f"same definition as phase 1). Idle with a resident CUDA context + model/optimizer: **{f(ctx_idle_w)} W** "
          "(reported separately; not subtracted).", ""]
    L += ["## 3. Per-level results (mean +/- SD, [95% CI half-width], CV)", "",
          "| limit (W) | n | throughput (tok/s) | actual P (W) | peak P (W) | J/token | incr. J/token | tokens/J | step (ms) | MFU (%) | temp (C) | SM (MHz) | mem clk (MHz) | util (%) | power-cap frac |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def ms(s, k, nd=2):
        return f"{f(s.get(k + '_mean'), nd)} +/- {f(s.get(k + '_std'), nd)} [{f(s.get(k + '_ci95'), nd)}] ({f(s.get(k + '_cv_pct'), 2)}%)"

    for w in levels:
        s = S[w]
        L.append(f"| {w:.0f} | {s['n_valid_runs']} | {ms(s, 'throughput', 1)} | {ms(s, 'actual_power')} | "
                 f"{f(s['peak_sampled_power_mean'], 1)} | {ms(s, 'energy_per_token', 5)} | "
                 f"{f(s['incremental_energy_per_token_mean'], 5)} | {ms(s, 'efficiency')} | {f(s['step_time_mean'], 1)} | "
                 f"{f(s['mfu_mean'], 2)} | {f(s['temperature_mean'], 1)} | {f(s['sm_clock_mean'], 0)} | "
                 f"{f(s['mem_clock_mean'], 0)} | {f(s['gpu_utilization_mean'], 1)} | {f(s['power_cap_fraction_mean'], 3)} |")
    L += ["", "Full statistics for every metric (incl. energy, tokens, time, memory, loss, throttling): "
          "`results/summary_by_power.csv`.", ""]
    if rel_rows:
        L += [f"## 4. Relative to the {cfg['analysis']['baseline_w']} W baseline (point estimate [bootstrap 95% CI])", "",
              "| limit (W) | throughput reduction (%) | power reduction (%) | energy saving, equal tokens (%) | incr. energy saving (%) | training-time increase (%) | efficiency improvement (%) |",
              "|---|---|---|---|---|---|---|"]

        def rc(r, k):
            return f"{f(r.get(k))} [{f(r.get(k + '_ci95_lo'))}, {f(r.get(k + '_ci95_hi'))}]"
        for r in rel_rows:
            L.append(f"| {r['power_limit_w']:.0f} | {rc(r, 'throughput_reduction_pct')} | {rc(r, 'power_reduction_pct')} | "
                     f"{rc(r, 'energy_saving_equal_tokens_pct')} | {rc(r, 'incremental_energy_saving_equal_tokens_pct')} | "
                     f"{rc(r, 'training_time_increase_pct')} | {rc(r, 'energy_efficiency_improvement_pct')} |")
        L.append("")
    L += ["## 5. Best levels within the measured range (150-250 W)", "", "```json", json.dumps(best, indent=2), "```",
          "", "`not_significantly_different_levels` lists levels whose mean is not distinguishable from the best one "
          "(Welch t-test p >= 0.05, n = 5 per level): treat the optimum as that set, not a single point. "
          "'conservative_ci_upper' requires the bootstrap upper 95% bound of the throughput loss to stay within budget.", ""]
    if mc_rows:
        L += ["## 6. Model comparison (regression models; NOT measurements)", "",
              "Fit = all valid runs; LOPO-CV = leave-one-power-level-out on interior levels (all replicates of the "
              "held-out level removed; endpoints excluded because predicting them would be extrapolation).", "",
              "| target | model | k | fit RMSE | fit MAPE (%) | fit R2 | AIC | LOPO RMSE | LOPO MAPE (%) | LOPO max level err (%) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in mc_rows:
            L.append(f"| {r['label']} | {r['model']} | {r['n_params']} | {f(r.get('fit_rmse'), 5)} | {f(r.get('fit_mape_pct'), 3)} | "
                     f"{f(r.get('fit_r2'), 4)} | {f(r.get('fit_aic'), 1)} | {f(r.get('cv_rmse'), 5)} | "
                     f"{f(r.get('cv_mape_pct'), 3)} | {f(r.get('cv_max_abs_pct_level_mean'), 3)} |")
        L += ["", "Applicability: all models are valid only for 150-250 W, MBS 4, this GPU/software stack. "
              "Parameters: `results/model_parameters.json`.", ""]
    L += ["## 7. Cross-validation of the 250 W point against phase 1", ""]
    if xv_rows:
        L += ["| metric | phase 1 mean (n) | phase 2 mean (n) | diff (%) | Welch p | within +/-" +
              f"{cfg['analysis']['phase1_crossval_tolerance_pct']}% |", "|---|---|---|---|---|---|"]
        for r in xv_rows:
            L.append(f"| {r['metric']} | {f(r['phase1_mean'], 4)} ({r['phase1_n']}) | {f(r['phase2_mean'], 4)} ({r['phase2_n']}) | "
                     f"{f(r['rel_diff_pct'], 3)} | {f(r['welch_p'], 4)} | {r['within_tolerance']} |")
        L += ["", "Protocol difference: phase 2 adds a thermal start gate and stops at exactly 300 steps "
              "(phase 1 also ended at exactly 300 steps for MBS 4).", ""]
    elif os.path.isfile(os.path.join(a.results, "phase1_crossval.csv")):
        L += ["The comparison was not recomputed. The original sweep's cross-validation is archived in "
              "`results/phase1_crossval.csv`.", ""]
    else:
        L += ["No phase-2 250 W data or phase-1 file available.", ""]
    L += ["## 8. Order / temperature drift check (residual % from level mean)", "",
          "| metric | r vs sequence | p | r vs start temp | p | block ANOVA p |", "|---|---|---|---|---|---|"]
    for r in drift:
        L.append(f"| {r['metric']} | {f(r.get('pearson_r_vs_sequence_index'), 3)} | {f(r.get('p_vs_sequence_index'), 4)} | "
                 f"{f(r.get('pearson_r_vs_start_temperature_c'), 3)} | {f(r.get('p_vs_start_temperature_c'), 4)} | "
                 f"{f(r.get('block_anova_p'), 4)} |")
    L += ["", "## 9. Run validity", "", "| check | pass | detail |", "|---|---|---|"]
    for n, ok, d in checks:
        L.append(f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |")
    inval = [r for r in runs if not r.get("valid")]
    if inval:
        L += ["", "Invalid / excluded runs (raw records kept):", "", "| run | reason |", "|---|---|"]
        L += [f"| {r['run_id']} | {r.get('invalid_reason')} |" for r in inval]
    L += ["", "## 10. Limitations", "",
          "- GPU board power only (NVML); no CPU/DRAM/PSU/cooling. Terrestrial air-cooled PCIe server, not orbital thermal conditions.",
          "- Single GPU, no gradient accumulation, no communication; synthetic tokens (loss not meaningful for convergence).",
          "- n = 5 per level on one GPU in one session: CIs describe run-to-run repeatability, not chip-to-chip or day-to-day variation; "
          "NVML sensor accuracy is a systematic error not contained in the CIs.",
          "- Results must not be extrapolated outside 150-250 W or to other models/batch sizes without stating the assumption.", ""]
    txt = "\n".join(L)
    with open(os.path.join(a.results, "experiment_report.md"), "w") as fh:
        fh.write(txt)
    shutil.copy(os.path.join(a.results, "experiment_report.md"), os.path.join(a.report_root, "experiment_report.md"))


if __name__ == "__main__":
    sys.exit(main())
