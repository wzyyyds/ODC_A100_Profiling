"""Phase-2 power-sweep orchestrator. Runs as the NORMAL user; never calls sudo.

Power limits are changed only by asking the privileged helper odc_powerd (scripts/powerctl.py).
Every change is verified twice (helper: NVML + nvidia-smi; here: an independent NVML read), and every
100 ms telemetry sample of each run records the enforced limit (benchmark.py invalidates mismatches).

Modes:
  --mode plan       print the randomized block plan + runtime estimate (no GPU access, no helper needed)
  --mode preflight  ~6 min functional test of power control/restore on the real GPU (needs helper)
  --mode full       idle(pre) -> ctx-idle(pre) -> 55 runs -> restore -> idle(post) -> analysis -> plots
Resumable: valid runs are skipped; invalid attempts are kept as *.attemptN.json for audit.
"""
import argparse
import hashlib
import json
import logging
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, ".pylibs"))
import yaml  # noqa: E402

import monitor  # noqa: E402
import powerctl  # noqa: E402

PY = sys.executable
RAW = os.path.join(ROOT, "data", "raw")
RUNS = os.path.join(RAW, "runs")
RES = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")
STATUS = os.path.join(RES, "STATUS.json")
HELPER_LOG = "/run/odc-powerd/powerd.log"
log = logging.getLogger("sweep")
STATE = {"child": None, "h": None, "orig_w": None, "stopping": False, "hb": None, "status": {}}


class ForeignStop(Exception):
    pass


class HelperLost(Exception):
    pass


class PowerSetError(Exception):
    pass


# ----------------------------------------------------------------------------- utilities
def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def set_status(state, **kw):
    STATE["status"].update(kw)
    d = {"state": state, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), **STATE["status"]}
    dump(STATUS, d)
    with open(os.path.join(RES, "STATUS"), "w") as f:
        f.write(state + "\n")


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


def user_limits():
    lim = monitor.power_limits(STATE["h"])
    return lim["current_w"], lim["enforced_w"]


def temperature():
    return monitor.N.nvmlDeviceGetTemperature(STATE["h"], monitor.N.NVML_TEMPERATURE_GPU)


def foreign_now():
    return monitor.foreign_pids(STATE["h"], [os.getpid()])


def sleep_interruptible(sec):
    t_end = time.monotonic() + sec
    while time.monotonic() < t_end and not STATE["stopping"]:
        time.sleep(min(1.0, t_end - time.monotonic()))


# ----------------------------------------------------------------------------- helper interaction
class Heartbeat(threading.Thread):
    def __init__(self, interval):
        super().__init__(daemon=True)
        self.interval, self.stop_evt, self.paused = interval, threading.Event(), threading.Event()
        self.fail_count, self.last_state = 0, None

    def run(self):
        while not self.stop_evt.is_set():
            if not self.paused.is_set():
                try:
                    self.last_state = powerctl.call("heartbeat", timeout=15)["state"]
                    self.fail_count = 0
                except (powerctl.PowerdError, ValueError, KeyError) as e:
                    self.fail_count += 1
                    log.warning("heartbeat failed (%d): %s", self.fail_count, e)
            self.stop_evt.wait(self.interval)


def helper_state():
    return powerctl.call("status", timeout=20)["state"]


def set_and_verify(w):
    r = powerctl.call("set", watts=int(w), timeout=120)
    if not r.get("ok"):
        raise PowerSetError(f"helper refused/failed to set {w} W: {r.get('error')}")
    for _ in range(40):  # independent user-side NVML verification
        cur, enf = user_limits()
        if abs(cur - w) < 0.5 and abs(enf - w) < 0.5:
            log.info("Power limit %d W applied; helper: %s; user NVML: limit=%.1f enforced=%.1f",
                     w, r.get("info"), cur, enf)
            return r["state"]
        time.sleep(0.25)
    raise PowerSetError(f"user-side NVML shows limit={cur} enforced={enf} after setting {w} W")


def restore_and_verify(why):
    orig = STATE["orig_w"]
    if orig is None or STATE["h"] is None:
        return None
    ok_helper = False
    try:
        r = powerctl.call("restore", timeout=120)
        ok_helper = bool(r.get("ok"))
    except (powerctl.PowerdError, ValueError) as e:
        log.error("restore request failed (%s): %s", why, e)
    try:
        cur, enf = user_limits()
    except Exception as e:  # noqa: BLE001
        log.error("cannot read limits: %s", e)
        return False
    good = abs(cur - orig) < 0.5 and abs(enf - orig) < 0.5
    (log.info if good else log.error)("Restore (%s): helper_ok=%s, user NVML limit=%.1f enforced=%.1f, "
                                      "original=%.1f -> %s", why, ok_helper, cur, enf, orig,
                                      "VERIFIED" if good else "NOT RESTORED")
    if not good:
        log.error("MANUAL ACTION: sudo nvidia-smi -i 0 -pl %.0f", orig)
    STATE["status"]["last_restore_verified"] = good
    return good


def on_signal(signum, frame):
    if STATE["stopping"]:
        return
    STATE["stopping"] = True
    log.warning("Received signal %d: stopping measurement and restoring the original power limit", signum)
    c = STATE["child"]
    if c and c.poll() is None:
        c.terminate()
        try:
            c.wait(90)
        except subprocess.TimeoutExpired:
            c.kill()
    good = restore_and_verify(f"signal {signum}")
    set_status("STOPPED", reason=f"signal {signum}", restore_verified=good)
    if STATE["hb"]:
        STATE["hb"].stop_evt.set()
    os._exit(130)


def thermal_gate(tc):
    t0 = time.time()
    sleep_interruptible(tc["min_cooldown_s"])
    while temperature() > tc["start_temp_max_c"] and time.time() - t0 < tc["max_wait_s"] and not STATE["stopping"]:
        time.sleep(2)
    t = temperature()
    return {"threshold_c": tc["start_temp_max_c"], "waited_s": round(time.time() - t0, 1),
            "temp_c_at_launch": t, "reached": t <= tc["start_temp_max_c"]}


# ----------------------------------------------------------------------------- planning
def make_plan(cfg):
    ex = cfg["experiments"]
    plan, seq = [], 0
    for b in range(1, ex["blocks"] + 1):
        lv = list(ex["power_levels_w"])
        random.Random(ex["block_seed"] + b).shuffle(lv)
        for w in lv:
            seq += 1
            plan.append({"run_id": f"B_power_sweep_p{int(w)}_mbs{cfg['micro_batch_size']}_r{b}",
                         "experiment": "B_power_sweep", "power_w": int(w), "mbs": cfg["micro_batch_size"],
                         "rep": b, "block": b, "seq": seq})
    return plan


def control_variable_check(cfg):
    p1root = os.path.normpath(os.path.join(ROOT, cfg["phase1_root"]))
    with open(os.path.join(p1root, "config.yaml")) as f:
        p1 = yaml.safe_load(f)
    p1exp = load(os.path.join(p1root, "results", "experiment_config.json")) or {}
    p1_mbs = p1exp.get("selected_micro_batch_size", p1.get("selected_micro_batch_size"))
    diffs = []
    for sec in ("model", "training"):
        if p1[sec] != cfg[sec]:
            diffs.append(f"{sec}: phase1={p1[sec]} phase2={cfg[sec]}")
    if p1_mbs != cfg["micro_batch_size"]:
        diffs.append(f"MBS phase1={p1_mbs} phase2={cfg['micro_batch_size']}")
    for k in ("sample_interval_s", "warmup_steps", "warmup_min_seconds"):
        if p1["measurement"][k] != cfg["measurement"][k]:
            diffs.append(f"measurement.{k}: phase1={p1['measurement'][k]} phase2={cfg['measurement'][k]}")
    p1_bench = os.path.join(p1root, "scripts", "benchmark.py")
    return {"phase1_root": p1root, "identical": not diffs, "differences": diffs,
            "phase1_benchmark_sha256": hashlib.sha256(open(p1_bench, "rb").read()).hexdigest(),
            "phase1_model_sha256": hashlib.sha256(open(os.path.join(p1root, "scripts", "model.py"), "rb").read()).hexdigest(),
            "phase2_model_sha256": hashlib.sha256(open(os.path.join(HERE, "model.py"), "rb").read()).hexdigest()}


def estimate(cfg, plan, step_s_by_w=None):
    """Planning estimate only (never used as data). Phase-1 MBS-4 at 250 W: 288.4 ms/step,
    ~17 s process start-up, 20 s minimum warm-up."""
    m, tc = cfg["measurement"], cfg["thermal"]
    s250 = 0.2884

    def per_run(step_s, gate):
        return 17 + max(m["warmup_min_seconds"], m["warmup_steps"] * step_s) + m["measure_steps"] * step_s + gate + 5

    scen = {}
    if step_s_by_w:
        ws = sorted(step_s_by_w)
        def st(w):
            if w <= ws[0]:
                return step_s_by_w[ws[0]]
            for a, b in zip(ws, ws[1:]):
                if a <= w <= b:
                    return step_s_by_w[a] + (step_s_by_w[b] - step_s_by_w[a]) * (w - a) / (b - a)
            return step_s_by_w[ws[-1]]
        scen["from preflight step times"] = lambda w: st(w)
    scen.update({"no slowdown (lower bound)": lambda w: s250,
                 "throughput proportional to limit": lambda w: s250 * 250 / w,
                 "stress: r(150) = 0.5 r(250), linear": lambda w: s250 / (0.5 + 0.5 * (w - 150) / 100)})
    extra = (m["idle_settle_s"] + m["idle_duration_s"]) + (4 * m["idle_settle_s"] + m["idle_duration_s"]) \
        + (17 + m["ctx_idle_settle_s"] + m["ctx_idle_duration_s"]) + 300
    out = {}
    for name, f in scen.items():
        lo = sum(per_run(f(p["power_w"]), tc["min_cooldown_s"]) for p in plan) + extra
        hi = sum(per_run(f(p["power_w"]), 90) for p in plan) + extra
        out[name] = (lo / 3600, hi / 3600)
    return out


# ----------------------------------------------------------------------------- preflight
def preflight(cfg):
    d = os.path.join(LOGS, "preflight")
    os.makedirs(d, exist_ok=True)
    rep = {"started": time.strftime("%F %T"), "checks": []}

    def chk(name, ok, detail=""):
        rep["checks"].append({"check": name, "pass": bool(ok), "detail": detail})
        (log.info if ok else log.error)("PREFLIGHT %s: %s %s", "PASS" if ok else "FAIL", name, detail)
        return ok

    def hold(w, sec, tag):
        bad, n = 0, 0
        for _ in range(int(sec)):
            cur, enf = user_limits()
            n += 1
            bad += abs(cur - w) > 0.5 or abs(enf - w) > 0.5
            time.sleep(1)
        return chk(f"limit {w} W held for {sec} s {tag}", bad == 0, f"{bad}/{n} mismatching 1-s reads")

    def short_train(w):
        out = os.path.join(d, f"train_{w}W")
        run_child([PY, "scripts/benchmark.py", "train", "--out", out, "--run-id", f"preflight_{w}",
                   "--experiment", "preflight", "--requested-w", str(w), "--config", ARGS.config,
                   "--warmup-steps", "10", "--warmup-min-seconds", "0", "--measure-steps", "30",
                   "--measure-min-seconds", "0"], os.path.join(d, "preflight_train.log"), 900)
        r = load(out + ".json") or {}
        chk(f"short training at {w} W: enforced limit in every telemetry sample",
            r.get("enforced_mismatch_samples") == 0 and (r.get("enforced_samples") or 0) > 0,
            f"{r.get('enforced_mismatch_samples')}/{r.get('enforced_samples')} mismatches; "
            f"step {r.get('step_time_ms_mean', 0):.1f} ms; P {r.get('avg_power_w', 0):.1f} W; "
            f"SM {r.get('sm_clock_mhz_mean', 0):.0f} MHz (preflight only, NOT experiment data)")
        return (r.get("step_time_ms_mean") or 0) / 1000

    orig = STATE["orig_w"]
    st = {}
    try:
        chk("no foreign GPU process", not foreign_now())
        set_and_verify(200)
        chk("set 200 W verified (helper NVML + nvidia-smi + user NVML)", True)
        hold(200, 45, "with NO CUDA context (persistence mode disabled test)")
        st[200] = short_train(200)
        hold(200, 30, "after the CUDA process exited")
        set_and_verify(150)
        chk("set 150 W verified", True)
        st[150] = short_train(150)
        log.info("Heartbeat-loss test: pausing heartbeats (helper timeout %.0f s)", helper_state()["heartbeat_timeout_s"])
        STATE["hb"].paused.set()
        t0, restored = time.time(), False
        while time.time() - t0 < 150:
            cur, enf = user_limits()
            if abs(cur - orig) < 0.5 and abs(enf - orig) < 0.5:
                restored = True
                break
            time.sleep(2)
        STATE["hb"].paused.clear()
        hs = helper_state()
        chk("helper auto-restores original limit after heartbeat loss", restored and "heartbeat" in str(hs["last_restore_reason"]),
            f"after {time.time() - t0:.0f} s; reason={hs['last_restore_reason']}")
        set_and_verify(160)
        chk("explicit restore verified", restore_and_verify("preflight explicit restore"))
        hs = helper_state()
        chk("no enforced-limit drift reported by helper", hs["drift_count"] == 0, f"drift_count={hs['drift_count']}")
        st[250] = 0.2884
    except Exception as e:  # noqa: BLE001
        chk("preflight completed without exception", False, f"{type(e).__name__}: {e}")
    finally:
        STATE["hb"].paused.clear()
        chk("final restore to original limit", restore_and_verify("preflight end"))
    rep["step_time_s_preflight"] = st
    plan = make_plan(cfg)
    if len(st) >= 2:
        rep["runtime_estimate_h"] = estimate(cfg, plan, {k: v for k, v in st.items() if v})
    rep["all_pass"] = all(c["pass"] for c in rep["checks"])
    rep["finished"] = time.strftime("%F %T")
    dump(os.path.join(d, "preflight_report.json"), rep)
    log.info("PREFLIGHT %s; report: %s", "ALL PASS" if rep["all_pass"] else "FAILED", os.path.join(d, "preflight_report.json"))
    for k, (lo, hi) in rep.get("runtime_estimate_h", {}).items():
        log.info("  estimated full-sweep runtime [%s]: %.1f-%.1f h", k, lo, hi)
    return 0 if rep["all_pass"] else 1


# ----------------------------------------------------------------------------- full sweep
def stop_foreign(where, pids):
    log.error("Foreign GPU process(es) %s detected (%s): restoring the original limit and stopping the sweep", pids, where)
    good = restore_and_verify("foreign GPU process")
    raise ForeignStop(f"foreign GPU process {pids} at {where}; restore_verified={good}")


def full(cfg, cfg_hash, cvc):
    m, rt, tc = cfg["measurement"], cfg["runtime"], cfg["thermal"]
    plan = make_plan(cfg)
    hs = helper_state()
    budget_end = min(T_START + rt["max_total_hours"] * 3600, hs["deadline_unix"] - 1200)
    expcfg = {"config": cfg, "config_sha256_12": cfg_hash, "control_variable_check": cvc,
              "selected_micro_batch_size": cfg["micro_batch_size"], "controlled_power_sweep": True,
              "original_power_limit_w": STATE["orig_w"], "power_limits_w": monitor.power_limits(STATE["h"]),
              "helper_state_at_start": hs, "plan": plan, "smoke": False,
              "conditions": [["B_power_sweep", w, cfg["micro_batch_size"]] for w in cfg["experiments"]["power_levels_w"]]}
    prev = load(os.path.join(RES, "experiment_config.json"))
    if prev and prev.get("config_sha256_12") != cfg_hash:
        log.warning("configs/config.yaml changed since previous launch (%s -> %s)", prev.get("config_sha256_12"), cfg_hash)
        expcfg["previous_config_sha256_12"] = prev.get("config_sha256_12")
    dump(os.path.join(RES, "experiment_config.json"), expcfg)
    attempts_path = os.path.join(RAW, "attempts.json")
    attempts = load(attempts_path) or {}

    def ensure_original():
        cur, enf = user_limits()
        if abs(cur - STATE["orig_w"]) > 0.5 or abs(enf - STATE["orig_w"]) > 0.5:
            if not restore_and_verify("before idle measurement"):
                raise PowerSetError("could not restore original limit")

    def do_idle(tag, mode, settle, duration):
        out = os.path.join(RUNS, tag)
        r = load(out + ".json")
        if r and r.get("valid"):
            return
        for k in range(rt["max_attempts_per_run"]):
            fp = foreign_now()
            if fp:
                stop_foreign(tag, fp)
            ensure_original()
            if os.path.exists(out + ".json"):
                os.replace(out + ".json", f"{out}.attempt{k}.json")
            set_status("RUNNING", stage=tag)
            run_child([PY, "scripts/benchmark.py", mode, "--out", out, "--run-id", tag, "--duration", str(duration),
                       "--settle", str(settle), "--requested-w", str(STATE["orig_w"]), "--config", ARGS.config],
                      os.path.join(LOGS, f"{tag}.log"), 1200)
            r = load(out + ".json") or {}
            log.info("%s: valid=%s counter-power=%.2f W (%s)", tag, r.get("valid"),
                     r.get("power_from_counter_w") or float("nan"), r.get("invalid_reason", ""))
            if r.get("valid"):
                return
            if (r.get("max_foreign_procs") or 0) > 0:
                stop_foreign(tag, "during idle measurement")

    do_idle("A_idle_pre", "idle", m["idle_settle_s"], m["idle_duration_s"])
    do_idle("A_ctxidle_pre", "ctxidle", m["ctx_idle_settle_s"], m["ctx_idle_duration_s"])

    def pending():
        return [p for p in plan if not (load(os.path.join(RUNS, p["run_id"]) + ".json") or {}).get("valid")
                and attempts.get(p["run_id"], 0) < rt["max_attempts_per_run"]]

    avg_run_s = 200.0
    while pending():
        for p in pending():
            if STATE["stopping"]:
                return "STOPPED"
            if time.time() + avg_run_s > budget_end:
                raise TimeoutError("runtime budget reached (orchestrator max_total_hours or helper deadline)")
            if STATE["hb"].fail_count >= 3:
                raise HelperLost("odc_powerd not answering heartbeats")
            rid, w = p["run_id"], p["power_w"]
            out = os.path.join(RUNS, rid)
            n_left = len(pending())
            set_status("RUNNING", stage="training", current=rid, power_w=w, block=p["block"], seq=p["seq"],
                       completed=len(plan) - n_left, total=len(plan),
                       eta=time.strftime("%F %T", time.localtime(time.time() + avg_run_s * n_left)),
                       helper_seconds_left=(STATE["hb"].last_state or {}).get("seconds_left"))
            fp = foreign_now()
            if fp:
                stop_foreign(f"before {rid}", fp)
            t_run0 = time.time()
            gate = thermal_gate(tc)
            fp = foreign_now()
            if fp:
                stop_foreign(f"before {rid}", fp)
            set_and_verify(w)
            sleep_interruptible(m["settle_after_set_s"])
            rc_before = helper_state()["restore_count"]
            if os.path.exists(out + ".json"):
                os.replace(out + ".json", f"{out}.attempt{attempts.get(rid, 0)}.json")
                if os.path.exists(out + "_telemetry.csv"):
                    os.replace(out + "_telemetry.csv", f"{out}.attempt{attempts.get(rid, 0)}_telemetry.csv")
            rc = run_child([PY, "scripts/benchmark.py", "train", "--out", out, "--run-id", rid,
                            "--experiment", p["experiment"], "--rep", str(p["rep"]), "--seq", str(p["seq"]),
                            "--requested-w", str(w), "--gate-json", json.dumps(gate), "--config", ARGS.config],
                           os.path.join(LOGS, f"{rid}.log"), rt["run_timeout_s"])
            attempts[rid] = attempts.get(rid, 0) + 1
            dump(attempts_path, attempts)
            r = load(out + ".json") or {}
            cur, enf = user_limits()
            hs = helper_state()
            flags = []
            if abs(enf - w) > 0.5:
                flags.append(f"enforced limit {enf} W != {w} W after run")
            if hs["restore_count"] != rc_before:
                flags.append(f"helper restored the limit during the run ({hs['last_restore_reason']})")
            if flags and r:
                r["valid_benchmark"] = r.get("valid")
                r["valid"] = False
                r["invalid_reason"] = "; ".join([x for x in [r.get("invalid_reason")] if x] + flags)
                r["orchestrator_flags"] = flags
                dump(out + ".json", r)
            avg_run_s = 0.7 * avg_run_s + 0.3 * (time.time() - t_run0)
            log.info("Run %s (block %d, seq %d) rc=%s valid=%s P_lim=%d thr=%.0f tok/s P=%.1f W E=%.5f J/tok "
                     "T_start=%s SM=%.0f MHz %s", rid, p["block"], p["seq"], rc, r.get("valid"), w,
                     r.get("throughput_tokens_per_s") or 0, r.get("avg_power_w") or 0,
                     r.get("energy_j_per_token") or 0, r.get("temperature_c_measure_start"),
                     r.get("sm_clock_mhz_mean") or 0, r.get("invalid_reason", ""))
            if (r.get("max_foreign_procs") or 0) > 0:
                stop_foreign(f"during {rid}", "see run telemetry")
            if hs["foreign"]:
                stop_foreign(f"after {rid} (helper)", hs["foreign"])
    if not restore_and_verify("sweep finished"):
        raise PowerSetError("final restore failed")
    do_idle("A_idle_post", "idle", m["idle_settle_s"] * 4, m["idle_duration_s"])
    n_valid = sum(1 for p in plan if (load(os.path.join(RUNS, p["run_id"]) + ".json") or {}).get("valid"))
    return "COMPLETED" if n_valid == len(plan) else "COMPLETED_PARTIAL"


# ----------------------------------------------------------------------------- main
def main():
    global ARGS, T_START
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "config.yaml"))
    ap.add_argument("--mode", choices=["plan", "preflight", "full"], default="plan")
    ap.add_argument("--keep-helper", action="store_true", help="do not shut odc_powerd down at the end")
    ARGS = a = ap.parse_args()
    T_START = time.time()
    for d in (RUNS, RES, LOGS, os.path.join(ROOT, "data", "processed"), os.path.join(ROOT, "figures")):
        os.makedirs(d, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(LOGS, "orchestrator.log")),
                                  logging.StreamHandler(sys.stdout)])
    with open(a.config) as f:
        cfg_text = f.read()
    cfg = yaml.safe_load(cfg_text)
    cfg_hash = hashlib.sha256(cfg_text.encode()).hexdigest()[:12]
    cvc = control_variable_check(cfg)
    plan = make_plan(cfg)
    if not cvc["identical"]:
        log.error("Control-variable check FAILED vs phase 1: %s", cvc["differences"])
        return 2
    log.info("Control-variable check vs phase 1: identical model/training/MBS/warm-up rule (model.py sha256 equal: %s)",
             cvc["phase1_model_sha256"] == cvc["phase2_model_sha256"])
    if a.mode == "plan":
        for b in range(1, cfg["experiments"]["blocks"] + 1):
            print(f"block {b}: " + ", ".join(str(p["power_w"]) for p in plan if p["block"] == b))
        print(f"{len(plan)} training runs")
        for k, (lo, hi) in estimate(cfg, plan).items():
            print(f"runtime estimate [{k}]: {lo:.1f}-{hi:.1f} h (planning only)")
        return 0
    if a.mode == "full" and not cfg["experiments"]["exclusive_gpu_confirmed"]:
        log.error("experiments.exclusive_gpu_confirmed is false in configs/config.yaml: not starting the sweep")
        return 2

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    import check_environment
    env = check_environment.main(os.path.join(RES if a.mode == "full" else os.path.join(LOGS, "preflight"),
                                              "environment_info.json"))
    monitor.init()
    STATE["h"] = monitor.handle(cfg["gpu_index"])
    uuid = monitor.N.nvmlDeviceGetUUID(STATE["h"])
    if uuid != cfg["gpu_uuid"]:
        log.error("GPU UUID %s != configured %s", uuid, cfg["gpu_uuid"])
        return 2
    if not powerctl.alive():
        log.error("odc_powerd is not running (start it with ./start.sh); nothing was changed")
        return 2
    hs = helper_state()
    cur, enf = user_limits()
    problems = []
    if hs["gpu_uuid"] != uuid:
        problems.append("helper GPU UUID mismatch")
    if not set(cfg["experiments"]["power_levels_w"]) <= set(hs["allowed_w"]):
        problems.append("config levels not allowed by helper")
    if abs(hs["original_w"] - cur) > 0.5 and hs["target_w"] == hs["original_w"]:
        problems.append(f"helper original {hs['original_w']} W != current {cur} W")
    if problems:
        log.error("Helper check failed: %s", problems)
        return 2
    STATE["orig_w"] = hs["original_w"]
    log.info("Helper OK: pid %s, original limit %.1f W, persistence_mode=%s, %.1f h left, sha256 %s",
             hs["helper_pid"], hs["original_w"], hs["persistence_mode"], hs["seconds_left"] / 3600, hs["self_sha256"])
    STATE["hb"] = Heartbeat(cfg["runtime"]["heartbeat_interval_s"])
    STATE["hb"].start()
    STATE["status"] = {"mode": a.mode, "original_power_limit_w": STATE["orig_w"], "started": time.strftime("%F %T")}
    fp = foreign_now()
    if fp:
        log.error("Foreign GPU process(es) %s present: not starting", fp)
        set_status("NOT_STARTED_FOREIGN_GPU_PROCESS", pids=fp)
        return 2

    if a.mode == "preflight":
        set_status("PREFLIGHT_RUNNING")
        rc = preflight(cfg)
        set_status("PREFLIGHT_" + ("PASS" if rc == 0 else "FAIL"), restore_verified=STATE["status"].get("last_restore_verified"))
        STATE["hb"].stop_evt.set()
        return rc

    state, reason = "FAILED", ""
    try:
        set_status("RUNNING", stage="start")
        state = full(cfg, cfg_hash, cvc)
        reason = state
    except ForeignStop as e:
        state, reason = "STOPPED_FOREIGN_GPU_PROCESS", str(e)
    except TimeoutError as e:
        state, reason = "TIMEOUT_PARTIAL", str(e)
        restore_and_verify("timeout")
    except HelperLost as e:
        state, reason = "HELPER_LOST", str(e)
        log.error("odc_powerd unreachable. It restores the limit itself after 90 s without heartbeat; "
                  "check with: nvidia-smi -i 0 --query-gpu=power.limit --format=csv")
    except Exception as e:  # noqa: BLE001
        log.exception("Orchestrator failure")
        state, reason = "FAILED", f"{type(e).__name__}: {e}"
        restore_and_verify("exception")
    finally:
        good = restore_and_verify("orchestrator exit")
        STATE["hb"].stop_evt.set()
        if not a.keep_helper and state in ("COMPLETED", "COMPLETED_PARTIAL"):
            try:
                powerctl.call("shutdown", timeout=120)
                log.info("odc_powerd shut down (it restored and verified the original limit itself)")
            except powerctl.PowerdError as e:
                log.warning("helper shutdown: %s", e)
        try:
            shutil.copy(HELPER_LOG, os.path.join(LOGS, "powerd.log"))
        except OSError as e:
            log.warning("could not copy helper log: %s", e)
        cur, enf = user_limits()
        set_status("RUNNING", stage="analysis", final_power_limit_w=cur, final_enforced_w=enf, restore_verified=good)
    ana = run_child([PY, "scripts/analyze_sweep.py", "--config", a.config], os.path.join(LOGS, "analysis.log"), 1800)
    plt_rc = run_child([PY, "scripts/plot_sweep.py", "--config", a.config], os.path.join(LOGS, "analysis.log"), 1800)
    set_status(state, reason=reason, analysis_rc=ana, plot_rc=plt_rc, elapsed_h=(time.time() - T_START) / 3600,
               finished=time.strftime("%F %T"))
    log.info("Finished: %s (%s); analysis rc=%s plot rc=%s", state, reason, ana, plt_rc)
    return 0 if state.startswith("COMPLETED") else 1


ARGS = None
T_START = time.time()

if __name__ == "__main__":
    sys.exit(main())
