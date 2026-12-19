"""odc_powerd -- minimal privileged GPU power-limit helper for the ODC phase-2 sweep.

Started ONCE by the user via `sudo` (see start_powerd.sh). Before execution, root copies this file to a
root-owned location (/run/odc-powerd/odc_powerd.py) and checks its SHA-256, then runs it with
`/usr/bin/python3 -I -S -B` (isolated mode: no user site-packages, no PYTHON* env vars, script directory
not on sys.path, no bytecode written). Only the Python standard library and the root-owned system NVML
library are loaded.

Security policy (all hard-coded here; nothing is read from user-writable files):
  * exactly one GPU: index 0, UUID GPU_UUID, power-limit constraints 150-250 W;
  * exactly 11 settable limits: ALLOWED_W = 150, 160, ..., 250 W;
  * no shell, no arbitrary commands: the only external program is /usr/bin/nvidia-smi with fixed,
    read-only query arguments; limits are set through NVML (ctypes);
  * clients are accepted only on a Unix socket owned by the invoking user (mode 0600), and the peer's
    kernel-verified UID (SO_PEERCRED) must be that user's UID (or root);
  * requests are one JSON line <= 512 bytes with a fixed command vocabulary.

Safety behaviour (restores the ORIGINAL limit recorded at start-up, then verifies it):
  * explicit `restore` / `shutdown` requests;
  * heartbeat loss: limit != original and no heartbeat for HEARTBEAT_TIMEOUT_S;
  * a GPU compute process owned by ANY OTHER UID appears (and `set` is refused while one exists);
  * hard maximum runtime (--max-hours, ceiling MAX_HOURS_CEILING) -> restore and exit;
  * SIGTERM / SIGINT / SIGHUP (e.g. tmux session killed), and any internal error -> restore and exit;
  * idle exit after IDLE_EXIT_S without any client contact while at the original limit.
It cannot act if it is SIGKILLed or the machine loses power; see README.md.

A `--mock` mode (refused when running as root) replaces the GPU with an in-memory fake for testing.
"""
import argparse
import ctypes
import hashlib
import json
import os
import pwd
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import time

VERSION = "1.0"
# ----------------------------------------------------------------------------- hard-coded policy
GPU_INDEX = 0
GPU_UUID = "GPU-92d9a6cc-5f22-6c2c-6ffd-b1b25e32e5e7"
GPU_NAME_SUBSTR = "A100"
HW_MIN_MW, HW_MAX_MW = 150000, 250000
ALLOWED_W = (150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 250)
HEARTBEAT_TIMEOUT_S = 90.0
FOREIGN_POLL_S = 3.0
MAX_HOURS_CEILING = 12.0
IDLE_EXIT_S = 3600.0
VERIFY_TIMEOUT_S = 10.0
SOCK_DIR = "/run/odc-powerd"
SOCK_NAME = "powerd.sock"
LOG_NAME = "powerd.log"
NVML_LIB = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1"
NVIDIA_SMI = "/usr/bin/nvidia-smi"
SAFE_ENV = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C"}
MAX_REQ_BYTES = 512
COMMANDS = {"ping", "status", "heartbeat", "set", "restore", "shutdown"}
REQ_KEYS = {"cmd", "watts", "client"}

_LOG_FD = None


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + f" [odc_powerd {os.getpid()}] {msg}\n"
    try:
        sys.stdout.write(line)
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        pass
    if _LOG_FD is not None:
        try:
            os.write(_LOG_FD, line.encode())
        except OSError:
            pass


def die(msg, code=2):
    log("FATAL: " + msg)
    sys.exit(code)


def check_trusted(path):
    """Resolve symlinks; every component must be root-owned and not group/world-writable."""
    real = os.path.realpath(path)
    p = real
    while True:
        st = os.stat(p)
        if st.st_uid != 0 or (st.st_mode & 0o022):
            raise RuntimeError(f"untrusted path component {p} (uid={st.st_uid}, mode={oct(st.st_mode)})")
        if p == "/":
            return real
        p = os.path.dirname(p)


class NVMLError(Exception):
    pass


# ----------------------------------------------------------------------------- GPU back-ends
class RealGPU:
    def __init__(self):
        self.lib = lib = ctypes.CDLL(check_trusted(NVML_LIB))
        self.smi = check_trusted(NVIDIA_SMI)
        P, U, I, V = ctypes.POINTER, ctypes.c_uint, ctypes.c_int, ctypes.c_void_p
        lib.nvmlErrorString.restype = ctypes.c_char_p
        lib.nvmlErrorString.argtypes = [I]
        lib.nvmlInit_v2.restype = I
        lib.nvmlShutdown.restype = I
        sigs = {
            "nvmlDeviceGetHandleByIndex_v2": [U, P(V)],
            "nvmlDeviceGetUUID": [V, ctypes.c_char_p, U],
            "nvmlDeviceGetName": [V, ctypes.c_char_p, U],
            "nvmlDeviceGetPowerManagementLimit": [V, P(U)],
            "nvmlDeviceGetEnforcedPowerLimit": [V, P(U)],
            "nvmlDeviceGetPowerManagementDefaultLimit": [V, P(U)],
            "nvmlDeviceGetPowerManagementLimitConstraints": [V, P(U), P(U)],
            "nvmlDeviceSetPowerManagementLimit": [V, U],
            "nvmlDeviceGetPersistenceMode": [V, P(I)],
            "nvmlDeviceGetTemperature": [V, I, P(U)],
        }
        for name, args in sigs.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, I
        self._ok(lib.nvmlInit_v2())  # NVML session stays open for the helper's lifetime
        h = V()
        self._ok(lib.nvmlDeviceGetHandleByIndex_v2(GPU_INDEX, ctypes.byref(h)))
        self.h = h

    def _ok(self, rc):
        if rc != 0:
            raise NVMLError(f"NVML error {rc}: {self.lib.nvmlErrorString(rc).decode()}")

    def _str(self, fn):
        buf = ctypes.create_string_buffer(96)
        self._ok(fn(self.h, buf, 96))
        return buf.value.decode()

    def _uint(self, fn):
        v = ctypes.c_uint()
        self._ok(fn(self.h, ctypes.byref(v)))
        return v.value

    def uuid(self):
        return self._str(self.lib.nvmlDeviceGetUUID)

    def name(self):
        return self._str(self.lib.nvmlDeviceGetName)

    def limit_mw(self):
        return self._uint(self.lib.nvmlDeviceGetPowerManagementLimit)

    def enforced_mw(self):
        return self._uint(self.lib.nvmlDeviceGetEnforcedPowerLimit)

    def default_mw(self):
        return self._uint(self.lib.nvmlDeviceGetPowerManagementDefaultLimit)

    def constraints_mw(self):
        a, b = ctypes.c_uint(), ctypes.c_uint()
        self._ok(self.lib.nvmlDeviceGetPowerManagementLimitConstraints(self.h, ctypes.byref(a), ctypes.byref(b)))
        return a.value, b.value

    def persistence(self):
        v = ctypes.c_int()
        self._ok(self.lib.nvmlDeviceGetPersistenceMode(self.h, ctypes.byref(v)))
        return v.value

    def temperature(self):
        v = ctypes.c_uint()
        self._ok(self.lib.nvmlDeviceGetTemperature(self.h, 0, ctypes.byref(v)))
        return v.value

    def set_limit_mw(self, mw):
        self._ok(self.lib.nvmlDeviceSetPowerManagementLimit(self.h, int(mw)))

    def _smi(self, query):
        r = subprocess.run([self.smi, "-i", GPU_UUID, query, "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30, env=SAFE_ENV, cwd="/",
                           stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            raise RuntimeError(f"nvidia-smi rc={r.returncode}: {r.stderr.strip()[:200]}")
        return r.stdout

    def smi_limits_w(self):
        """Independent cross-check through nvidia-smi: (power.limit, enforced.power.limit) in W."""
        a, b = self._smi("--query-gpu=power.limit,enforced.power.limit").strip().split(",")
        return float(a), float(b)

    def compute_pids(self):
        return [int(x) for x in self._smi("--query-compute-apps=pid").split() if x.strip().isdigit()]

    def close(self):
        try:
            self.lib.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


class MockGPU:
    """Test double (non-root only). Files in mock_dir steer it:
    'foreign' present -> a foreign PID (1, owned by root) is on the GPU;
    'drift'   present -> the driver silently enforces 250 W;  'fail_set' present -> set raises."""

    def __init__(self, mock_dir):
        self.d = mock_dir
        self.cur = 250000

    def _f(self, n):
        return os.path.exists(os.path.join(self.d, n))

    def uuid(self):
        return GPU_UUID

    def name(self):
        return "MOCK NVIDIA A100-PCIE-40GB"

    def limit_mw(self):
        return self.cur

    def enforced_mw(self):
        return 250000 if self._f("drift") else self.cur

    def default_mw(self):
        return 250000

    def constraints_mw(self):
        return HW_MIN_MW, HW_MAX_MW

    def persistence(self):
        return 0

    def temperature(self):
        return 30

    def set_limit_mw(self, mw):
        if self._f("fail_set"):
            raise NVMLError("mock set failure")
        self.cur = int(mw)

    def smi_limits_w(self):
        return self.limit_mw() / 1000, self.enforced_mw() / 1000

    def compute_pids(self):
        return [1] if self._f("foreign") else []

    def close(self):
        pass


# ----------------------------------------------------------------------------- helper
class Helper:
    def __init__(self, gpu, uid, max_hours, sock_path):
        self.gpu, self.uid, self.sock_path = gpu, uid, sock_path
        uuid, name = gpu.uuid(), gpu.name()
        if uuid != GPU_UUID:
            raise RuntimeError(f"GPU index {GPU_INDEX} has UUID {uuid}, expected {GPU_UUID}")
        if GPU_NAME_SUBSTR not in name:
            raise RuntimeError(f"unexpected GPU name {name}")
        if gpu.constraints_mw() != (HW_MIN_MW, HW_MAX_MW):
            raise RuntimeError(f"unexpected power-limit constraints {gpu.constraints_mw()}")
        self.original_mw = gpu.limit_mw()
        if not HW_MIN_MW <= self.original_mw <= HW_MAX_MW:
            raise RuntimeError(f"original limit {self.original_mw} mW outside constraints")
        self.target_mw = self.original_mw
        self.t_start = time.time()
        self.deadline = self.t_start + max_hours * 3600
        self.last_hb = self.last_contact = time.time()
        self.foreign, self.next_poll = [], 0.0
        self.restore_count, self.last_restore_reason, self.restore_failures = 0, None, 0
        self.drift_count, self._drifting = 0, False
        self.n_set, self.stop, self.stop_reason = 0, False, None
        try:
            with open(os.path.abspath(sys.argv[0]), "rb") as f:
                self.self_sha256 = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            self.self_sha256 = None
        log(f"start v{VERSION}: GPU {name} {uuid}; original limit {self.original_mw / 1000:.1f} W; "
            f"default {gpu.default_mw() / 1000:.1f} W; enforced {gpu.enforced_mw() / 1000:.1f} W; "
            f"persistence_mode={gpu.persistence()}; client uid={uid}; max runtime {max_hours:.2f} h "
            f"(deadline {time.strftime('%F %T', time.localtime(self.deadline))}); sha256={self.self_sha256}")

    # -- foreign GPU processes (other UIDs) --------------------------------------------------
    def poll_foreign(self, force=False):
        now = time.time()
        if not force and now < self.next_poll:
            return self.foreign
        self.next_poll = now + FOREIGN_POLL_S
        found = []
        try:
            for pid in self.gpu.compute_pids():
                try:
                    owner = os.stat(f"/proc/{pid}").st_uid
                except OSError:
                    continue
                if owner != self.uid:
                    found.append({"pid": pid, "uid": owner})
        except Exception as e:  # noqa: BLE001  fail safe: treat query failure as foreign activity
            found = [{"pid": -1, "uid": -1, "error": str(e)[:200]}]
        if found != self.foreign:
            log(f"foreign GPU processes: {found}")
        self.foreign = found
        return found

    # -- set + verify -------------------------------------------------------------------------
    def apply(self, mw):
        self.gpu.set_limit_mw(mw)
        t_end = time.time() + VERIFY_TIMEOUT_S
        while True:
            cur, enf = self.gpu.limit_mw(), self.gpu.enforced_mw()
            if cur == mw and enf == mw:
                break
            if time.time() > t_end:
                return False, f"verify timeout: limit={cur} enforced={enf} mW, wanted {mw}"
            time.sleep(0.25)
        s_lim, s_enf = self.gpu.smi_limits_w()
        if abs(s_lim - mw / 1000) > 0.5 or abs(s_enf - mw / 1000) > 0.5:
            return False, f"nvidia-smi cross-check failed: {s_lim} / {s_enf} W"
        return True, f"verified NVML limit=enforced={mw / 1000:.1f} W; nvidia-smi {s_lim:.2f}/{s_enf:.2f} W"

    def restore(self, reason):
        for attempt in range(1, 4):
            try:
                ok, info = self.apply(self.original_mw)
            except Exception as e:  # noqa: BLE001
                ok, info = False, f"{type(e).__name__}: {e}"
            if ok:
                self.target_mw = self.original_mw
                self.restore_count += 1
                self.last_restore_reason = reason
                self._drifting = False
                log(f"RESTORED original limit ({reason}): {info}")
                return True
            log(f"restore attempt {attempt} failed ({reason}): {info}")
            time.sleep(2)
        self.restore_failures += 1
        log(f"CRITICAL: could not restore {self.original_mw / 1000:.0f} W. Manual fix: "
            f"sudo nvidia-smi -i {GPU_INDEX} -pl {self.original_mw / 1000:.0f}")
        return False

    # -- state / requests ---------------------------------------------------------------------
    def state(self):
        now = time.time()
        try:
            cur, enf = self.gpu.limit_mw() / 1000, self.gpu.enforced_mw() / 1000
            pm, temp = self.gpu.persistence(), self.gpu.temperature()
        except Exception as e:  # noqa: BLE001
            cur = enf = pm = temp = None
            log(f"state read error: {e}")
        return {"version": VERSION, "helper_pid": os.getpid(), "gpu_uuid": GPU_UUID, "gpu_index": GPU_INDEX,
                "allowed_w": list(ALLOWED_W), "original_w": self.original_mw / 1000,
                "target_w": self.target_mw / 1000, "current_limit_w": cur, "enforced_limit_w": enf,
                "persistence_mode": pm, "temperature_c": temp, "foreign": self.foreign,
                "heartbeat_age_s": round(now - self.last_hb, 1), "heartbeat_timeout_s": HEARTBEAT_TIMEOUT_S,
                "started_unix": self.t_start, "deadline_unix": self.deadline,
                "seconds_left": round(self.deadline - now), "restore_count": self.restore_count,
                "last_restore_reason": self.last_restore_reason, "restore_failures": self.restore_failures,
                "drift_count": self.drift_count, "n_set": self.n_set, "self_sha256": self.self_sha256}

    def handle(self, req):
        if not isinstance(req, dict) or not set(req) <= REQ_KEYS or req.get("cmd") not in COMMANDS:
            return {"ok": False, "error": "bad request"}
        cmd = req["cmd"]
        self.last_contact = time.time()
        if cmd in ("ping", "status"):
            return {"ok": True, "state": self.state()}
        if cmd == "heartbeat":
            self.last_hb = time.time()
            return {"ok": True, "state": self.state()}
        if cmd == "set":
            w = req.get("watts")
            if isinstance(w, bool) or not isinstance(w, int) or w not in ALLOWED_W:
                return {"ok": False, "error": f"watts must be one of {list(ALLOWED_W)}"}
            if time.time() >= self.deadline:
                return {"ok": False, "error": "helper max runtime reached"}
            if self.poll_foreign(force=True):
                return {"ok": False, "error": "foreign GPU process present; refusing", "state": self.state()}
            try:
                ok, info = self.apply(w * 1000)
            except Exception as e:  # noqa: BLE001
                ok, info = False, f"{type(e).__name__}: {e}"
            if not ok:
                log(f"set {w} W FAILED: {info}")
                self.restore(f"set {w} W failed")
                return {"ok": False, "error": info, "state": self.state()}
            self.target_mw, self.last_hb, self._drifting = w * 1000, time.time(), False
            self.n_set += 1
            log(f"SET {w} W: {info}")
            return {"ok": True, "info": info, "state": self.state()}
        if cmd == "restore":
            ok = self.restore("client request")
            return {"ok": ok, "state": self.state()}
        if cmd == "shutdown":
            ok = self.restore("client shutdown")
            self.stop, self.stop_reason = True, "client shutdown"
            return {"ok": ok, "state": self.state()}
        return {"ok": False, "error": "unreachable"}

    def tick(self):
        now = time.time()
        if now >= self.deadline:
            log("maximum runtime reached")
            self.stop, self.stop_reason = True, "max runtime reached"
            return
        changed = self.target_mw != self.original_mw
        foreign = self.poll_foreign()
        if changed and foreign:
            self.restore(f"foreign GPU process {foreign}")
        elif changed and now - self.last_hb > HEARTBEAT_TIMEOUT_S:
            self.restore(f"heartbeat timeout ({now - self.last_hb:.0f} s)")
        try:
            enf = self.gpu.enforced_mw()
        except Exception as e:  # noqa: BLE001
            log(f"enforced-limit read error: {e}")
            enf = None
        if enf != self.target_mw:
            if not self._drifting:
                self.drift_count += 1
                log(f"DRIFT: enforced {enf} mW != target {self.target_mw} mW")
            self._drifting = True
        else:
            self._drifting = False
        if self.target_mw == self.original_mw and now - self.last_contact > IDLE_EXIT_S:
            self.stop, self.stop_reason = True, f"idle for {IDLE_EXIT_S:.0f} s"

    def serve_one(self, conn):
        try:
            conn.settimeout(5.0)
            pid, uid, gid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED,
                                                                 struct.calcsize("3i")))
            if uid not in (self.uid, 0):
                log(f"rejected client pid={pid} uid={uid}")
                return
            buf = b""
            while b"\n" not in buf and len(buf) <= MAX_REQ_BYTES:
                chunk = conn.recv(MAX_REQ_BYTES + 1)
                if not chunk:
                    break
                buf += chunk
            if len(buf) > MAX_REQ_BYTES:
                resp = {"ok": False, "error": "request too long"}
            else:
                try:
                    req = json.loads(buf.decode("utf-8").strip())
                except (ValueError, UnicodeDecodeError):
                    req = None
                resp = self.handle(req)
            conn.sendall((json.dumps(resp) + "\n").encode())
        except Exception as e:  # noqa: BLE001
            log(f"client error: {type(e).__name__}: {e}")
        finally:
            conn.close()


def make_socket(path, uid, chown):
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(2)
        probe.connect(path)
        die("another odc_powerd instance is already serving " + path)
    except (FileNotFoundError, ConnectionRefusedError, socket.timeout, OSError):
        pass
    finally:
        probe.close()
    if os.path.lexists(path):
        os.unlink(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)
    try:
        srv.bind(path)
    finally:
        os.umask(old)
    if chown:
        os.chown(path, uid, -1)
    os.chmod(path, 0o600)
    srv.listen(8)
    return srv


def prepare_root_dir(d):
    os.makedirs(d, mode=0o755, exist_ok=True)
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != 0 or (st.st_mode & 0o022):
        die(f"{d} must be a root-owned directory without group/world write")


def main():
    global _LOG_FD
    ap = argparse.ArgumentParser()
    ap.add_argument("--uid", type=int, required=True, help="UID of the only allowed client")
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--mock", metavar="DIR", help="test mode with a fake GPU (refused as root)")
    a = ap.parse_args()
    os.umask(0o022)
    os.chdir("/")
    is_root = os.geteuid() == 0
    if a.mock and is_root:
        die("--mock is not allowed as root")
    if not a.mock and not is_root:
        die("must run as root (via sudo)")
    if not 0 < a.max_hours <= MAX_HOURS_CEILING:
        die(f"--max-hours must be in (0, {MAX_HOURS_CEILING}]")
    if a.uid == 0:
        die("--uid must be the unprivileged experiment user")
    try:
        pwd.getpwuid(a.uid)
    except KeyError:
        die(f"unknown uid {a.uid}")
    su = os.environ.get("SUDO_UID")
    if is_root and su is not None and int(su) != a.uid:
        die(f"--uid {a.uid} != SUDO_UID {su}")

    d = a.mock if a.mock else SOCK_DIR
    if not a.mock:
        prepare_root_dir(d)
    _LOG_FD = os.open(os.path.join(d, LOG_NAME), os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o644)

    gpu = MockGPU(a.mock) if a.mock else RealGPU()
    helper = None
    srv = None

    def on_signal(signum, frame):
        if helper is not None:
            helper.stop, helper.stop_reason = True, f"signal {signum}"

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    sock_path = os.path.join(d, SOCK_NAME)
    rc = 0
    try:
        helper = Helper(gpu, a.uid, a.max_hours, sock_path)
        srv = make_socket(sock_path, a.uid, chown=not a.mock)
        log(f"READY: listening on {sock_path} (allowed limits {list(ALLOWED_W)} W)")
        while not helper.stop:
            r, _, _ = select.select([srv], [], [], 1.0)
            if r:
                conn, _ = srv.accept()
                helper.serve_one(conn)
            helper.tick()
        log(f"stopping: {helper.stop_reason}")
    except Exception as e:  # noqa: BLE001
        log(f"ERROR: {type(e).__name__}: {e}")
        rc = 1
    finally:
        if srv is not None:
            srv.close()
            try:
                os.unlink(sock_path)
            except OSError:
                pass
        if helper is not None:
            try:
                if gpu.limit_mw() != helper.original_mw or gpu.enforced_mw() != helper.original_mw \
                        or helper.target_mw != helper.original_mw:
                    helper.restore("helper exit")
                fin = (gpu.limit_mw(), gpu.enforced_mw())
                log(f"final limit check: limit={fin[0] / 1000:.1f} W enforced={fin[1] / 1000:.1f} W "
                    f"original={helper.original_mw / 1000:.1f} W -> "
                    f"{'OK' if fin == (helper.original_mw, helper.original_mw) else 'MISMATCH'}")
                if fin != (helper.original_mw, helper.original_mw):
                    rc = 3
            except Exception as e:  # noqa: BLE001
                log(f"CRITICAL: final restore check failed: {e}")
                rc = 3
        gpu.close()
        log(f"exit rc={rc}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
