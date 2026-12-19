"""NVML telemetry: background sampler, energy counter, power-limit control."""
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), ".pylibs"))
import pynvml as N  # noqa: E402

# Clock event (throttle) reason bits
THROTTLE_BITS = {
    0x1: "gpu_idle", 0x2: "app_clocks", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
    0x10: "sync_boost", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake",
    0x100: "display_clocks",
}
THERMAL_MASK = 0x8 | 0x20 | 0x40 | 0x80

TELEMETRY_FIELDS = [
    "t_mono", "t_unix", "gpu_uuid", "requested_power_limit_w", "enforced_power_limit_w",
    "power_instant_w", "power_avg_w", "temperature_c", "gpu_util_pct", "mem_util_pct",
    "mem_used_mib", "sm_clock_mhz", "mem_clock_mhz", "throttle_reasons",
    "energy_counter_mj", "n_foreign_procs", "phase",
]


def init():
    N.nvmlInit()


def handle(index=0):
    return N.nvmlDeviceGetHandleByIndex(index)


def _safe(fn, default=None):
    try:
        return fn()
    except N.NVMLError:
        return default


def energy_mj(h):
    return _safe(lambda: N.nvmlDeviceGetTotalEnergyConsumption(h))


def power_instant_w(h):
    try:
        fv = N.nvmlDeviceGetFieldValues(h, [N.NVML_FI_DEV_POWER_INSTANT])[0]
        if fv.nvmlReturn == 0:
            return fv.value.uiVal / 1000.0
    except N.NVMLError:
        pass
    return None


def gpu_pids(h):
    pids = set()
    for fn in (N.nvmlDeviceGetComputeRunningProcesses, N.nvmlDeviceGetGraphicsRunningProcesses):
        for p in _safe(lambda: fn(h), []) or []:
            pids.add(int(p.pid))
    return pids


def foreign_pids(h, own_pids):
    return sorted(gpu_pids(h) - set(own_pids))


def power_limits(h):
    mn, mx = N.nvmlDeviceGetPowerManagementLimitConstraints(h)
    return {
        "min_w": mn / 1000, "max_w": mx / 1000,
        "default_w": N.nvmlDeviceGetPowerManagementDefaultLimit(h) / 1000,
        "current_w": N.nvmlDeviceGetPowerManagementLimit(h) / 1000,
        "enforced_w": N.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
    }


def can_set_power_limit(h):
    """Zero-effect probe: re-apply the current limit. Never changes the setting."""
    cur = N.nvmlDeviceGetPowerManagementLimit(h)
    try:
        N.nvmlDeviceSetPowerManagementLimit(h, cur)
        return True, "ok"
    except N.NVMLError as e:
        return False, str(e)


def set_power_limit_w(h, watts):
    N.nvmlDeviceSetPowerManagementLimit(h, int(round(watts * 1000)))
    time.sleep(1.0)
    return N.nvmlDeviceGetEnforcedPowerLimit(h) / 1000


def sample(h, uuid, requested_w, own_pids, phase):
    util = _safe(lambda: N.nvmlDeviceGetUtilizationRates(h))
    mem = _safe(lambda: N.nvmlDeviceGetMemoryInfo(h))
    pu = _safe(lambda: N.nvmlDeviceGetPowerUsage(h))
    enf = _safe(lambda: N.nvmlDeviceGetEnforcedPowerLimit(h))
    return {
        "t_mono": time.monotonic(), "t_unix": time.time(), "gpu_uuid": uuid,
        "requested_power_limit_w": requested_w,
        "enforced_power_limit_w": enf / 1000 if enf is not None else None,
        "power_instant_w": power_instant_w(h),
        "power_avg_w": pu / 1000 if pu is not None else None,
        "temperature_c": _safe(lambda: N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)),
        "gpu_util_pct": util.gpu if util else None,
        "mem_util_pct": util.memory if util else None,
        "mem_used_mib": mem.used / 2**20 if mem else None,
        "sm_clock_mhz": _safe(lambda: N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)),
        "mem_clock_mhz": _safe(lambda: N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM)),
        "throttle_reasons": _safe(lambda: N.nvmlDeviceGetCurrentClocksEventReasons(h)),
        "energy_counter_mj": energy_mj(h),
        "n_foreign_procs": len(foreign_pids(h, own_pids)),
        "phase": phase,
    }


class Sampler(threading.Thread):
    """Background NVML sampler. `phase` can be switched by the main thread."""

    def __init__(self, index=0, interval=0.1, requested_w=None, own_pids=()):
        super().__init__(daemon=True)
        init()
        self.h = handle(index)
        self.uuid = N.nvmlDeviceGetUUID(self.h)
        self.interval = interval
        self.requested_w = requested_w
        self.own_pids = set(own_pids) | {os.getpid()}
        self.phase = "init"
        self.samples = []
        self._stop_evt = threading.Event()

    def run(self):
        nxt = time.monotonic()
        while not self._stop_evt.is_set():
            self.samples.append(sample(self.h, self.uuid, self.requested_w, self.own_pids, self.phase))
            nxt += self.interval
            time.sleep(max(0.0, nxt - time.monotonic()))

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=5)


def trapz_energy_j(samples, t0, t1, key="power_instant_w"):
    """Trapezoidal integral of power over [t0, t1] (monotonic s), with linear
    interpolation at the window edges. Returns joules."""
    pts = [(s["t_mono"], s[key]) for s in samples if s.get(key) is not None]
    pts.sort()
    if len(pts) < 2:
        return None

    def interp(t):
        for (ta, pa), (tb, pb) in zip(pts, pts[1:]):
            if ta <= t <= tb:
                return pa + (pb - pa) * (t - ta) / (tb - ta) if tb > ta else pa
        return pts[0][1] if t < pts[0][0] else pts[-1][1]

    inner = [(t, p) for t, p in pts if t0 < t < t1]
    seq = [(t0, interp(t0))] + inner + [(t1, interp(t1))]
    return sum((tb - ta) * (pa + pb) / 2 for (ta, pa), (tb, pb) in zip(seq, seq[1:]))


def decode_throttle(mask):
    if mask is None:
        return ""
    return "|".join(n for b, n in THROTTLE_BITS.items() if mask & b)
