"""Standalone experiment orchestrator (resumable, deadline-bounded).

Order: env check -> memory test -> idle (pre) -> randomized training runs ->
idle (post) -> analysis -> plots. Each measurement runs in its own subprocess.
"""
import argparse
import atexit
import hashlib
import json
import logging
import os
import random
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, ".pylibs"))
import yaml  # noqa: E402

import monitor  # noqa: E402

PY = sys.executable
RAW = os.path.join(ROOT, "data", "raw")
RUNS = os.path.join(RAW, "runs")
RES = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")
STATUS = os.path.join(RES, "STATUS.json")

log = logging.getLogger("orch")
STATE = {"child": None, "orig_limit_w": None, "limit_changed": False, "h": None, "stopping": False}


def set_status(state, **kw):
    d = {"state": state, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), **kw}
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2, default=str)
    os.replace(tmp, STATUS)
    with open(os.path.join(RES, "STATUS"), "w") as f:
        f.write(state + "\n")


def restore_power_limit():
    if STATE["limit_changed"] and STATE["orig_limit_w"] is not None:
        try:
            enf = monitor.set_power_limit_w(STATE["h"], STATE["orig_limit_w"])
            log.info("Restored power limit to %.1f W (enforced %.1f W)", STATE["orig_limit_w"], enf)
            STATE["limit_changed"] = abs(enf - STATE["orig_limit_w"]) > 1
        except Exception as e:  # noqa: BLE001
            log.error("FAILED to restore power limit: %s", e)
    if STATE["h"] is not None:
        cur = monitor.power_limits(STATE["h"])["current_w"]
        log.info("Final power limit check: current=%.1f W, original=%.1f W", cur, STATE["orig_limit_w"] or -1)
        return cur
    return None


def on_signal(signum, frame):
    if STATE["stopping"]:
        return
    STATE["stopping"] = True
    log.warning("Received signal %d: stopping child and restoring power limit", signum)
    c = STATE["child"]
    if c and c.poll() is None:
        c.terminate()
        try:
            c.wait(60)
        except subprocess.TimeoutExpired:
            c.kill()
    restore_power_limit()
    set_status("STOPPED", reason=f"signal {signum}")
    sys.exit(130)


def run_child(args, logfile, timeout):
    with open(logfile, "a") as lf:
        lf.write(f"\n==== {time.strftime('%F %T')} {' '.join(args)}\n")
        lf.flush()
        p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
        STATE["child"] = p
        try:
            return p.wait(timeout)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
            return -999
        finally:
            STATE["child"] = None


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def wait_until_free(h, max_wait):
    t0 = time.time()
    while True:
        fp = monitor.foreign_pids(h, [os.getpid()])
        if not fp:
            return True
        if time.time() - t0 > max_wait:
            return False
        log.info("Foreign GPU processes %s present; waiting...", fp)
        time.sleep(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end test into ./smoke_test/")
    a = ap.parse_args()
    global RAW, RUNS, RES, LOGS, STATUS
    if a.smoke:
        base = os.path.join(ROOT, "smoke_test")
        RAW, RES, LOGS = (os.path.join(base, d) for d in ("data/raw", "results", "logs"))
        RUNS, STATUS = os.path.join(RAW, "runs"), os.path.join(RES, "STATUS.json")
    for d in (RUNS, RES, LOGS):
        os.makedirs(d, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(LOGS, "orchestrator.log")),
                                  logging.StreamHandler(sys.stdout)])
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    atexit.register(restore_power_limit)

    with open(a.config) as f:
        cfg_text = f.read()
    cfg = yaml.safe_load(cfg_text)
    cfg_hash = hashlib.sha256(cfg_text.encode()).hexdigest()[:12]
    rt, mc, ex = cfg["runtime"], cfg["measurement"], cfg["experiments"]
    t_start = time.time()
    deadline = t_start + rt["max_total_hours"] * 3600 - 20 * 60  # reserve 20 min for analysis
    set_status("RUNNING", stage="environment", started=time.strftime("%F %T"), smoke=a.smoke)
    log.info("Orchestrator PID %d, config hash %s, smoke=%s", os.getpid(), cfg_hash, a.smoke)

    try:
        # ---- 1. environment --------------------------------------------------
        import check_environment
        env = check_environment.main(os.path.join(RES, "environment_info.json"))
        monitor.init()
        h = STATE["h"] = monitor.handle(cfg["gpu_index"])
        lim = monitor.power_limits(h)
        STATE["orig_limit_w"] = lim["current_w"]
        log.info("GPU %s %s; power limits %s", env["gpu"]["name"], env["gpu"]["uuid"], lim)
        assert env["gpu"]["mig_mode_current"] in (0, "0", None) or "Not Supported" in str(env["gpu"]["mig_mode_current"])
        assert env["torch"].get("bf16_supported"), "BF16 not supported"
        sweep = bool(env["gpu"]["power_limit_control_permitted"] and ex.get("exclusive_gpu_confirmed", False))
        log.info("Controlled power sweep enabled: %s (permitted=%s, exclusive_confirmed=%s)", sweep,
                 env["gpu"]["power_limit_control_permitted"], ex.get("exclusive_gpu_confirmed", False))

        # ---- 2. memory feasibility ------------------------------------------
        set_status("RUNNING", stage="memtest")
        mem = {}
        for b in cfg["memory_test"]["micro_batch_sizes"]:
            out = os.path.join(RAW, f"memtest_mbs{b}")
            if load(out + ".json") is None:
                wait_until_free(h, rt["wait_for_foreign_procs_s"])
                run_child([PY, "scripts/benchmark.py", "memtest", "--mbs", str(b), "--out", out,
                           "--config", a.config], os.path.join(LOGS, "memtest.log"), 900)
            mem[b] = load(out + ".json") or {"ok": False, "error": "no result"}
            log.info("memtest mbs=%d: %s", b, {k: mem[b].get(k) for k in ("ok", "peak_reserved_gib", "reserved_fraction")})
        feasible = [b for b, r in mem.items() if r.get("ok") and r.get("finite")]
        safe = [b for b in feasible if r_frac(mem[b]) <= cfg["memory_test"]["max_reserved_fraction"]]
        if not safe:
            raise RuntimeError("No micro-batch size fits with the required memory margin")
        mbs_sel = max(safe)
        n_params = mem[mbs_sel]["n_params"]
        log.info("Feasible MBS %s; within safety margin %s; selected MBS=%d", feasible, safe, mbs_sel)

        # ---- plan --------------------------------------------------------------
        default_w = lim["default_w"]
        conds = []  # (experiment, requested_power_w or None, mbs)
        if sweep:
            levels = sorted({min(max(p, lim["min_w"]), lim["max_w"]) for p in ex["power_levels_w"]} | {default_w})
            conds += [("B_power_sweep", p, mbs_sel) for p in levels]
        else:
            conds += [("B_default_power_baseline", None, mbs_sel)]
        if ex.get("batch_scaling", True):
            conds += [("C_batch_scaling_default_power", None, b) for b in feasible if b != mbs_sel]
        reps = 1 if a.smoke else ex["repetitions"]
        plan = []
        for r in range(1, reps + 1):
            cr = list(conds)
            random.Random(1000 + r).shuffle(cr)
            for e, p, b in cr:
                pw = f"p{int(p)}" if p else "pdefault"
                plan.append({"run_id": f"{e}_{pw}_mbs{b}_r{r}", "experiment": e, "power_w": p, "mbs": b, "rep": r})
        expcfg = {"config": cfg, "config_sha256_12": cfg_hash, "n_params": n_params,
                  "selected_micro_batch_size": mbs_sel, "feasible_micro_batch_sizes": feasible,
                  "memory_test": mem, "controlled_power_sweep": sweep,
                  "power_limit_control_permitted": env["gpu"]["power_limit_control_permitted"],
                  "original_power_limit_w": STATE["orig_limit_w"], "power_limits_w": lim,
                  "tokens_per_step_selected": mbs_sel * cfg["model"]["seq_len"],
                  "conditions": conds, "plan": plan, "smoke": a.smoke}
        prev = load(os.path.join(RES, "experiment_config.json"))
        if prev and prev.get("config_sha256_12") != cfg_hash:
            log.warning("config.yaml changed since previous launch (%s -> %s); completed runs are still reused",
                        prev.get("config_sha256_12"), cfg_hash)
        with open(os.path.join(RES, "experiment_config.json"), "w") as f:
            json.dump(expcfg, f, indent=2, default=str)

        smoke_over = ["--warmup-steps", "5", "--warmup-min-seconds", "0",
                      "--measure-min-steps", "20", "--measure-min-seconds", "10"] if a.smoke else []
        attempts_path = os.path.join(RAW, "attempts.json")
        attempts = load(attempts_path) or {}

        def do_idle(tag, settle):
            out = os.path.join(RUNS, tag)
            r = load(out + ".json")
            if r and r.get("valid"):
                return
            for k in range(rt["max_attempts_per_run"]):
                if not wait_until_free(h, rt["wait_for_foreign_procs_s"]):
                    log.warning("GPU busy; idle %s skipped", tag)
                    return
                dur = "15" if a.smoke else str(mc["idle_duration_s"])
                run_child([PY, "scripts/benchmark.py", "idle", "--out", out, "--run-id", tag,
                           "--duration", dur, "--settle", str(0 if a.smoke else settle),
                           "--config", a.config], os.path.join(LOGS, f"{tag}.log"), 900)
                r = load(out + ".json") or {}
                log.info("Idle %s: valid=%s mean=%.2f W (%s)", tag, r.get("valid"),
                         r.get("power_instant_w_mean") or float("nan"), r.get("invalid_reason", ""))
                if r.get("valid"):
                    return

        # ---- 3. Experiment A: idle (pre) -------------------------------------
        set_status("RUNNING", stage="idle_pre")
        do_idle("A_idle_pre", mc["idle_settle_s"])

        # ---- 4. training runs ------------------------------------------------
        def pending():
            return [p for p in plan if not (load(os.path.join(RUNS, p["run_id"]) + ".json") or {}).get("valid")
                    and attempts.get(p["run_id"], 0) < rt["max_attempts_per_run"]]

        avg_run_s = 240.0
        done_n = 0
        while pending():
            todo = pending()
            for p in todo:
                if time.time() + avg_run_s > deadline:
                    raise TimeoutError("8-hour runtime budget reached")
                rid = p["run_id"]
                out = os.path.join(RUNS, rid)
                set_status("RUNNING", stage="training", current=rid,
                           completed=len(plan) - len(pending()), total=len(plan),
                           eta=time.strftime("%F %T", time.localtime(time.time() + avg_run_s * len(pending()))))
                if not wait_until_free(h, rt["wait_for_foreign_procs_s"]):
                    log.warning("GPU still busy; deferring %s", rid)
                    attempts[rid] = attempts.get(rid, 0) + 1
                    continue
                req = p["power_w"]
                if req is not None:
                    enf = monitor.set_power_limit_w(h, req)
                    STATE["limit_changed"] = True
                    if abs(enf - req) > 1:
                        raise RuntimeError(f"Power limit {req} W not applied (enforced {enf} W)")
                    log.info("Applied power limit %.0f W (enforced %.1f W)", req, enf)
                req_w = req if req is not None else monitor.power_limits(h)["enforced_w"]
                if os.path.exists(out + ".json"):  # keep failed attempt for audit
                    os.replace(out + ".json", f"{out}.attempt{attempts.get(rid, 0)}.json")
                t0 = time.time()
                rc = run_child([PY, "scripts/benchmark.py", "train", "--mbs", str(p["mbs"]), "--out", out,
                                "--run-id", rid, "--experiment", p["experiment"], "--rep", str(p["rep"]),
                                "--requested-w", str(req_w), "--config", a.config] + smoke_over,
                               os.path.join(LOGS, f"{rid}.log"), rt["run_timeout_s"])
                attempts[rid] = attempts.get(rid, 0) + 1
                with open(attempts_path, "w") as f:
                    json.dump(attempts, f, indent=2)
                r = load(out + ".json") or {}
                done_n += 1
                avg_run_s = 0.7 * avg_run_s + 0.3 * (time.time() - t0 + mc["cooldown_between_runs_s"])
                log.info("Run %s rc=%s valid=%s thr=%.0f tok/s P=%.1f W E=%.4f J/tok loss %.3f->%.3f %s",
                         rid, rc, r.get("valid"), r.get("throughput_tokens_per_s") or 0, r.get("avg_power_w") or 0,
                         r.get("energy_j_per_token") or 0, r.get("loss_first") or 0, r.get("loss_last") or 0,
                         r.get("invalid_reason", ""))
                time.sleep(2 if a.smoke else mc["cooldown_between_runs_s"])
            if STATE["limit_changed"]:
                restore_power_limit()

        # ---- 5. idle (post) ----------------------------------------------------
        set_status("RUNNING", stage="idle_post")
        do_idle("A_idle_post", mc["idle_settle_s"] * 4)
        final_limit = restore_power_limit()
        n_valid = sum(1 for p in plan if (load(os.path.join(RUNS, p["run_id"]) + ".json") or {}).get("valid"))
        idle_ok = any((load(os.path.join(RUNS, t) + ".json") or {}).get("valid") for t in ("A_idle_pre", "A_idle_post"))
        if n_valid == len(plan) and idle_ok:
            state, reason = "COMPLETED", f"{n_valid}/{len(plan)} valid runs"
        elif n_valid > 0:
            state, reason = "COMPLETED_PARTIAL", f"{n_valid}/{len(plan)} valid runs; idle valid={idle_ok}"
        else:
            state, reason = "FAILED", f"0/{len(plan)} valid training runs (see logs/)"
    except TimeoutError as e:
        log.error("%s", e)
        final_limit = restore_power_limit()
        state, reason = "TIMEOUT_PARTIAL", str(e)
    except Exception as e:  # noqa: BLE001
        log.exception("Orchestrator failure")
        final_limit = restore_power_limit()
        state, reason = "FAILED", f"{type(e).__name__}: {e}"

    # ---- 6. analysis & plots (always attempted) -----------------------------
    set_status("RUNNING", stage="analysis")
    ana = run_child([PY, "scripts/analyze.py", "--raw", RAW, "--results", RES],
                    os.path.join(LOGS, "analysis.log"), 1200)
    plt_rc = run_child([PY, "scripts/plot_results.py", "--results", RES,
                        "--figures", os.path.join(os.path.dirname(RES), "figures")],
                       os.path.join(LOGS, "analysis.log"), 1200)
    if state.startswith("COMPLETED") and (ana != 0 or plt_rc != 0):
        state, reason = "FAILED", f"analysis rc={ana}, plot rc={plt_rc}"
    set_status(state, reason=reason, final_power_limit_w=final_limit,
               original_power_limit_w=STATE["orig_limit_w"],
               elapsed_h=(time.time() - t_start) / 3600, finished=time.strftime("%F %T"))
    log.info("Finished with state %s %s", state, reason)
    return 0 if state.startswith("COMPLETED") else 1


def r_frac(m):
    return m.get("reserved_fraction", 1.0)


if __name__ == "__main__":
    sys.exit(main())
