"""Phase-2 single measurement executor (one process per measurement; runs as the NORMAL user).

Modes:
  idle     idle power, NO CUDA context (identical to phase 1)
  ctxidle  idle power WITH a CUDA context and the MBS-4 model + AdamW state resident (no kernels running)
  train    one warm-up + steady-state training measurement at the power limit already set by odc_powerd

`build` and `make_step` are copied verbatim from phase-1 scripts/benchmark.py (same model, init, data
stream, optimizer, step). Differences from phase 1 (all in measurement bookkeeping, not in the workload):
  * the measurement window is EXACTLY `measure_steps` (300) optimizer steps (phase 1: >=300 steps AND
    >=60 s, which for MBS 4 at 250 W also gave exactly 300); >=60 s is now a validity check;
  * every telemetry sample in the window must show enforced limit == requested limit (+-0.5 W);
  * extra fields: start/measure-start temperature, per-reason throttle fractions, loss mean, FLOPs/token,
    wall-clock window timestamps, block / sequence metadata, thermal-gate info.
The power limit is NEVER changed here.
"""
import argparse
import csv
import json
import math
import os
import signal
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, ".pylibs"))
import yaml  # noqa: E402

import monitor  # noqa: E402

_STOP = False


def _sig(signum, frame):
    global _STOP
    _STOP = True


signal.signal(signal.SIGTERM, _sig)
signal.signal(signal.SIGINT, _sig)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def write_telemetry(path, samples, run_id):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id"] + monitor.TELEMETRY_FIELDS)
        w.writeheader()
        for s in samples:
            w.writerow({"run_id": run_id, **s})


def window_stats(samples, t0, t1, key):
    v = [s[key] for s in samples if t0 <= s["t_mono"] <= t1 and s.get(key) is not None]
    if not v:
        return None, None, None, None
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / max(1, len(v) - 1))
    return m, sd, min(v), max(v)


def value_at(samples, t, key):
    after = [s for s in samples if s["t_mono"] >= t and s.get(key) is not None]
    return after[0][key] if after else None


def enforced_check(samples, t0, t1, requested, tol):
    v = [s.get("enforced_power_limit_w") for s in samples if t0 <= s["t_mono"] <= t1]
    bad = [x for x in v if x is None or requested is None or abs(x - requested) > tol]
    return len(v), len(bad), (min(x for x in v if x is not None) if any(x is not None for x in v) else None), \
        (max(x for x in v if x is not None) if any(x is not None for x in v) else None)


# --------------------------------------------------------------------------- idle (no CUDA context)
def run_idle(cfg, args):
    mcfg = cfg["measurement"]
    s = monitor.Sampler(cfg["gpu_index"], mcfg["sample_interval_s"], requested_w=args.requested_w)
    s.phase = "settle"
    s.start()
    t_end_settle = time.monotonic() + args.settle
    while time.monotonic() < t_end_settle and not _STOP:
        time.sleep(0.2)
    s.phase = "idle"
    t0, e0, u0 = time.monotonic(), monitor.energy_mj(s.h), time.time()
    while time.monotonic() < t0 + args.duration and not _STOP:
        time.sleep(0.2)
    t1, e1, u1 = time.monotonic(), monitor.energy_mj(s.h), time.time()
    s.stop()
    res = idle_result("idle", args, s, t0, t1, e0, e1, u0, u1)
    res["valid"] = (not _STOP) and res["max_foreign_procs"] == 0 and (res["gpu_util_pct_max"] or 0) == 0
    if not res["valid"]:
        res["invalid_reason"] = "interrupted" if _STOP else "GPU not idle / foreign process present"
    write_telemetry(args.out + "_telemetry.csv", s.samples, args.run_id)
    write_json(args.out + ".json", res)
    return 0 if res["valid"] else 3


def idle_result(mode, args, s, t0, t1, e0, e1, u0, u1):
    res = {"mode": mode, "run_id": args.run_id, "gpu_uuid": s.uuid, "duration_s": t1 - t0,
           "requested_power_limit_w": args.requested_w, "window_t0_unix": u0, "window_t1_unix": u1,
           "interrupted": _STOP}
    for key in ("power_instant_w", "power_avg_w", "temperature_c", "gpu_util_pct", "mem_used_mib",
                "enforced_power_limit_w", "sm_clock_mhz"):
        m, sd, mn, mx = window_stats(s.samples, t0, t1, key)
        res.update({f"{key}_mean": m, f"{key}_std": sd, f"{key}_min": mn, f"{key}_max": mx})
    res["energy_counter_j"] = (e1 - e0) / 1000 if e0 is not None and e1 is not None else None
    res["power_from_counter_w"] = res["energy_counter_j"] / (t1 - t0) if res["energy_counter_j"] else None
    res["energy_trapz_j"] = monitor.trapz_energy_j(s.samples, t0, t1)
    res["n_samples"] = sum(1 for x in s.samples if t0 <= x["t_mono"] <= t1)
    res["max_foreign_procs"] = max((x["n_foreign_procs"] for x in s.samples), default=0)
    return res


# ------------------------------------------------------------------------ training (verbatim from phase 1)
def build(cfg, mbs):
    import torch
    from model import GPT, count_params
    torch.manual_seed(cfg["training"]["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda", 0)
    model = GPT(**cfg["model"]).to(dev)
    tc = cfg["training"]
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=tc["lr"], betas=tuple(tc["betas"]), fused=True)
    g = torch.Generator(device=dev).manual_seed(tc["data_seed"])
    T, V = cfg["model"]["seq_len"], cfg["model"]["vocab_size"]
    # GPU-resident synthetic tokens, a FRESH batch every step (no repetition, so the
    # model cannot memorize and loss stays at the early-pretraining level, as in real
    # pre-training). Generated on-device from a seeded generator, so the token
    # sequence of step i is identical across all runs. T+1 tokens per sample so
    # inputs and next-token targets each have T positions.
    buf = torch.empty((mbs, T + 1), dtype=torch.long, device=dev)

    def next_batch():
        return buf.random_(0, V, generator=g)
    return model, opt, next_batch, count_params(model)


def make_step(model, opt, pool, cfg):
    import torch
    clip = cfg["training"]["grad_clip"]

    def step(i):
        batch = pool()
        x, y = batch[:, :-1], batch[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)                                   # 1-2 forward + CE loss
        loss.backward()                                          # 3 backward
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()                                               # 4 optimizer update
        opt.zero_grad(set_to_none=True)                          # 5 gradient clearing
        return loss.detach()
    return step


# --------------------------------------------------------------------------- idle WITH CUDA context
def run_ctxidle(cfg, args):
    import torch
    mcfg = cfg["measurement"]
    s = monitor.Sampler(cfg["gpu_index"], mcfg["sample_interval_s"], requested_w=args.requested_w)
    s.start()
    try:
        s.phase = "init"
        model, opt, pool, n = build(cfg, args.mbs)
        step = make_step(model, opt, pool, cfg)
        for i in range(5):  # allocate optimizer state / activations once, then stop computing
            step(i)
        torch.cuda.synchronize()
        s.phase = "settle"
        t_end = time.monotonic() + args.settle
        while time.monotonic() < t_end and not _STOP:
            time.sleep(0.2)
        s.phase = "ctx_idle"
        t0, e0, u0 = time.monotonic(), monitor.energy_mj(s.h), time.time()
        while time.monotonic() < t0 + args.duration and not _STOP:
            time.sleep(0.2)
        t1, e1, u1 = time.monotonic(), monitor.energy_mj(s.h), time.time()
        s.stop()
        res = idle_result("ctxidle", args, s, t0, t1, e0, e1, u0, u1)
        res["mbs"] = args.mbs
        res["torch_memory_allocated_gib"] = torch.cuda.memory_allocated() / 2**30
        res["valid"] = (not _STOP) and res["max_foreign_procs"] == 0 and (res["gpu_util_pct_max"] or 0) == 0
        if not res["valid"]:
            res["invalid_reason"] = "interrupted" if _STOP else "GPU not idle / foreign process present"
        del model, opt
    except Exception as e:  # noqa: BLE001
        s.stop()
        res = {"mode": "ctxidle", "run_id": args.run_id, "valid": False,
               "invalid_reason": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    write_telemetry(args.out + "_telemetry.csv", s.samples, args.run_id)
    write_json(args.out + ".json", res)
    return 0 if res.get("valid") else 3


# ------------------------------------------------------------------------------- training run
def run_train(cfg, args):
    import torch
    from model import train_flops_per_token
    mcfg = cfg["measurement"]
    seq = cfg["model"]["seq_len"]
    res = {"mode": "train", "run_id": args.run_id, "mbs": args.mbs, "experiment": args.experiment,
           "repetition": args.rep, "block": args.rep, "sequence_index": args.seq,
           "requested_power_limit_w": args.requested_w, "thermal_gate": json.loads(args.gate_json or "{}"),
           "start_unix": time.time(), "valid": False}
    s = monitor.Sampler(cfg["gpu_index"], mcfg["sample_interval_s"], requested_w=args.requested_w)
    s.start()
    try:
        res["gpu_uuid"] = s.uuid
        res["torch_device_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
        res["power_limits_at_start"] = monitor.power_limits(s.h)
        s.phase = "init"
        model, opt, pool, n = build(cfg, args.mbs)
        res["n_params"] = n
        res["flops_per_token"] = train_flops_per_token(cfg["model"], n)
        step = make_step(model, opt, pool, cfg)

        # ---- warm-up (excluded) -- identical rule to phase 1 -------------------------
        s.phase = "warmup"
        tw = time.monotonic()
        i = 0
        while (i < mcfg["warmup_steps"] or time.monotonic() - tw < mcfg["warmup_min_seconds"]) and not _STOP:
            step(i)
            i += 1
            if i % 10 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        res["warmup_steps"], res["warmup_s"] = i, time.monotonic() - tw
        res["warmup_steps_required"] = mcfg["warmup_steps"]
        res["measure_steps_required"] = mcfg["measure_steps"]
        res["measure_min_seconds_required"] = mcfg["measure_min_seconds"]
        torch.cuda.reset_peak_memory_stats()

        # ---- steady-state measurement: exactly measure_steps optimizer steps -----------
        N = int(mcfg["measure_steps"])
        losses = torch.empty(N, device="cuda")
        evs = []
        torch.cuda.synchronize()
        s.phase = "measure"
        t0, u0 = time.monotonic(), time.time()
        e0 = monitor.energy_mj(s.h)
        k = 0
        while k < N and not _STOP:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            losses[k] = step(i + k)
            b.record()
            evs.append((a, b))
            k += 1
            if k % 10 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()                 # all queued GPU work finished before the window closes
        t1, u1 = time.monotonic(), time.time()
        e1 = monitor.energy_mj(s.h)
        s.phase = "done"
        time.sleep(0.3)
        s.stop()

        elapsed = t1 - t0
        tokens = k * args.mbs * seq
        L = losses[:k].float().cpu().tolist()
        st = [x.elapsed_time(y) for x, y in evs]
        e_cnt = (e1 - e0) / 1000 if e0 is not None and e1 is not None else None
        e_trap = monitor.trapz_energy_j(s.samples, t0, t1)
        e_trap_avg = monitor.trapz_energy_j(s.samples, t0, t1, key="power_avg_w")
        energy = e_cnt if e_cnt is not None else e_trap
        win = [x for x in s.samples if t0 <= x["t_mono"] <= t1]
        thr = [x["throttle_reasons"] or 0 for x in win]
        res.update(
            steps=k, tokens=tokens, tokens_per_step=args.mbs * seq, elapsed_s=elapsed,
            measure_t0_unix=u0, measure_t1_unix=u1,
            throughput_tokens_per_s=tokens / elapsed,
            step_time_ms_mean=elapsed / k * 1000,
            step_time_ms_event_mean=sum(st) / len(st),
            step_time_ms_event_std=math.sqrt(sum((v - sum(st) / len(st)) ** 2 for v in st) / max(1, len(st) - 1)),
            energy_counter_j=e_cnt, energy_trapz_instant_j=e_trap, energy_trapz_avg_j=e_trap_avg,
            energy_source="nvml_counter" if e_cnt is not None else "trapz_instant",
            energy_j=energy,
            avg_power_w=energy / elapsed,
            energy_j_per_token=energy / tokens,
            tokens_per_j=tokens / energy,
            counter_vs_trapz_rel_diff=(e_cnt - e_trap) / e_cnt if e_cnt and e_trap else None,
            loss_first=L[0], loss_last=L[-1], loss_min=min(L), loss_max=max(L), loss_mean=sum(L) / len(L),
            losses_finite=all(math.isfinite(v) for v in L),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            n_samples=len(win),
            max_sample_gap_s=max((b["t_mono"] - a["t_mono"] for a, b in zip(win, win[1:])), default=None),
            max_foreign_procs=max((x["n_foreign_procs"] for x in win), default=0),
            thermal_throttle_fraction=sum(1 for v in thr if v & monitor.THERMAL_MASK) / max(1, len(thr)),
            power_cap_fraction=sum(1 for v in thr if v & 0x4) / max(1, len(thr)),
            interrupted=_STOP,
            temperature_c_process_start=s.samples[0]["temperature_c"] if s.samples else None,
            temperature_c_measure_start=value_at(s.samples, t0, "temperature_c"),
            temperature_c_measure_end=([x["temperature_c"] for x in win if x.get("temperature_c") is not None]
                                       or [None])[-1],
        )
        for bit, name in monitor.THROTTLE_BITS.items():
            res[f"throttle_{name}_fraction"] = sum(1 for v in thr if v & bit) / max(1, len(thr))
        for key in ("temperature_c", "sm_clock_mhz", "mem_clock_mhz", "gpu_util_pct",
                    "mem_util_pct", "mem_used_mib", "enforced_power_limit_w", "power_instant_w", "power_avg_w"):
            m, sd, mn, mx = window_stats(s.samples, t0, t1, key)
            res[f"{key}_mean"], res[f"{key}_std"], res[f"{key}_min"], res[f"{key}_max"] = m, sd, mn, mx
        res["peak_sampled_power_w"] = res["power_instant_w_max"]
        n_enf, n_bad, enf_min, enf_max = enforced_check(s.samples, t0, t1, args.requested_w,
                                                        mcfg["enforced_limit_tolerance_w"])
        res.update(enforced_samples=n_enf, enforced_mismatch_samples=n_bad,
                   enforced_power_limit_w_min=enf_min, enforced_power_limit_w_max=enf_max)
        reasons = []
        if _STOP:
            reasons.append("interrupted")
        if not res["losses_finite"]:
            reasons.append("non-finite loss")
        if res["max_foreign_procs"] > 0:
            reasons.append("foreign GPU process during measurement")
        if k < N:
            reasons.append(f"only {k}/{N} measurement steps")
        if elapsed < mcfg["measure_min_seconds"]:
            reasons.append(f"measurement window {elapsed:.1f} s < {mcfg['measure_min_seconds']} s")
        if n_bad > 0 or n_enf == 0:
            reasons.append(f"enforced power limit != requested in {n_bad}/{n_enf} samples")
        if res["thermal_throttle_fraction"] > 0.05:
            reasons.append("thermal/HW throttling > 5% of samples")
        if res["n_samples"] < 0.5 * elapsed / mcfg["sample_interval_s"]:
            reasons.append("telemetry sampling too sparse")
        res["valid"] = not reasons
        res["invalid_reason"] = "; ".join(reasons)
        res["measure_t0_mono"], res["measure_t1_mono"] = t0, t1
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
        res["invalid_reason"] = res["error"]
        s.stop()
    res["end_unix"] = time.time()
    write_telemetry(args.out + "_telemetry.csv", s.samples, args.run_id)
    write_json(args.out + ".json", res)
    return 0 if res.get("valid") else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["idle", "ctxidle", "train"])
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "config.yaml"))
    ap.add_argument("--mbs", type=int, default=None)
    ap.add_argument("--out", required=True, help="output path prefix (no extension)")
    ap.add_argument("--run-id", default="adhoc")
    ap.add_argument("--experiment", default="B_power_sweep")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--seq", type=int, default=-1)
    ap.add_argument("--requested-w", type=float, default=None)
    ap.add_argument("--gate-json", default=None)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--settle", type=float, default=0.0)
    # preflight-only overrides (never used for the formal sweep)
    ap.add_argument("--warmup-steps", type=int)
    ap.add_argument("--warmup-min-seconds", type=float)
    ap.add_argument("--measure-steps", type=int)
    ap.add_argument("--measure-min-seconds", type=float)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    m = cfg["measurement"]
    for k in ("warmup_steps", "warmup_min_seconds", "measure_steps", "measure_min_seconds"):
        if getattr(args, k) is not None:
            m[k] = getattr(args, k)
    if args.mbs is None:
        args.mbs = cfg["micro_batch_size"]
    if args.duration is None:
        args.duration = m["ctx_idle_duration_s"] if args.mode == "ctxidle" else m["idle_duration_s"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fn = {"idle": run_idle, "ctxidle": run_ctxidle, "train": run_train}[args.mode]
    sys.exit(fn(cfg, args))


if __name__ == "__main__":
    main()
