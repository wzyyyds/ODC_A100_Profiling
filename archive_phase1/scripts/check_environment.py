"""Environment & safety check. Read-only except a zero-effect power-limit
permission probe (re-applies the CURRENT limit; never changes it)."""
import json
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import monitor  # noqa: E402
import pynvml as N  # noqa: E402


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def main(out=os.path.join(ROOT, "results", "environment_info.json")):
    monitor.init()
    h = monitor.handle(0)
    info = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "hostname": platform.node(),
            "kernel": platform.release(), "python": sys.version.split()[0], "user": os.getenv("USER")}
    g = {"name": N.nvmlDeviceGetName(h), "uuid": N.nvmlDeviceGetUUID(h),
         "pci_bus_id": N.nvmlDeviceGetPciInfo(h).busId,
         "memory_total_mib": N.nvmlDeviceGetMemoryInfo(h).total / 2**20,
         "driver_version": N.nvmlSystemGetDriverVersion(),
         "nvml_cuda_driver_version": N.nvmlSystemGetCudaDriverVersion_v2(),
         "gpu_count": N.nvmlDeviceGetCount()}
    try:
        g["mig_mode_current"], g["mig_mode_pending"] = N.nvmlDeviceGetMigMode(h)
    except N.NVMLError as e:
        g["mig_mode_current"] = str(e)
    g["persistence_mode"] = monitor._safe(lambda: N.nvmlDeviceGetPersistenceMode(h))
    g["compute_mode"] = monitor._safe(lambda: N.nvmlDeviceGetComputeMode(h))
    g["power_limits_w"] = monitor.power_limits(h)
    ok, msg = monitor.can_set_power_limit(h)
    g["power_limit_control_permitted"], g["power_limit_control_message"] = ok, msg
    g["power_limit_after_probe_w"] = N.nvmlDeviceGetPowerManagementLimit(h) / 1000
    g["nvml_energy_counter_available"] = monitor.energy_mj(h) is not None
    g["nvml_power_instant_available"] = monitor.power_instant_w(h) is not None
    g["nvml_power_usage_available"] = monitor._safe(lambda: N.nvmlDeviceGetPowerUsage(h)) is not None
    g["clock_event_reasons_available"] = monitor._safe(lambda: N.nvmlDeviceGetCurrentClocksEventReasons(h)) is not None
    g["current_utilization"] = {"gpu": N.nvmlDeviceGetUtilizationRates(h).gpu,
                                "memory": N.nvmlDeviceGetUtilizationRates(h).memory}
    g["running_gpu_pids"] = sorted(monitor.gpu_pids(h))
    g["temperature_c"] = N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)
    info["gpu"] = g

    try:
        import torch
        info["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                         "cudnn": torch.backends.cudnn.version(),
                         "cuda_available": torch.cuda.is_available(),
                         "bf16_supported": torch.cuda.is_bf16_supported(),
                         "device_name": torch.cuda.get_device_name(0)}
    except Exception as e:  # noqa: BLE001
        info["torch"] = {"error": str(e)}

    info["scheduler"] = {k: shutil.which(k) for k in ("sbatch", "squeue", "qsub", "bsub", "flux")}
    info["scheduler"]["detected"] = any(info["scheduler"].values())
    info["logged_in_users"] = sorted(set(sh("who | awk '{print $1}'").split()))
    info["users_with_processes"] = sorted(set(sh("ps -eo user= | sort -u").split()))
    du = shutil.disk_usage(os.path.expanduser("~"))
    info["disk_home_free_gib"] = du.free / 2**30
    info["cpu_count"] = os.cpu_count()
    info["nvidia_smi"] = sh("nvidia-smi")
    info["gpu_exclusive_assessment"] = (
        "NOT GUARANTEED: no job scheduler; compute mode Default (shared); other users "
        f"logged in/active: {[u for u in info['logged_in_users'] if u != info['user']]}. "
        "Runs are protected by per-sample foreign-process detection instead.")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(info, f, indent=2, default=str)
    return info


if __name__ == "__main__":
    i = main(*sys.argv[1:])
    print(json.dumps({k: v for k, v in i.items() if k != "nvidia_smi"}, indent=2, default=str))
