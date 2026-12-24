"""Unprivileged client for odc_powerd (runs as the normal user; never uses sudo).

CLI:  python powerctl.py status | ping | heartbeat | set <W> | restore | shutdown
Env:  ODC_POWERD_SOCK overrides the socket path (used only for mock tests).
"""
import json
import os
import socket
import sys

SOCK = os.environ.get("ODC_POWERD_SOCK", "/run/odc-powerd/powerd.sock")


class PowerdError(RuntimeError):
    pass


def call(cmd, watts=None, timeout=60.0, sock=None):
    req = {"cmd": cmd, "client": "orchestrate_sweep"}
    if watts is not None:
        req["watts"] = int(watts)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(sock or SOCK)
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    except OSError as e:
        raise PowerdError(f"odc_powerd unreachable at {sock or SOCK}: {e}") from e
    finally:
        s.close()
    if not buf:
        raise PowerdError("empty response from odc_powerd")
    return json.loads(buf.decode())


def alive(sock=None):
    try:
        return call("ping", timeout=5, sock=sock).get("ok", False)
    except (PowerdError, ValueError):
        return False


def main(argv):
    if not argv or argv[0] not in ("status", "ping", "heartbeat", "set", "restore", "shutdown"):
        print(__doc__)
        return 2
    w = int(argv[1]) if argv[0] == "set" and len(argv) > 1 else None
    if argv[0] == "set" and w is None:
        print("usage: powerctl.py set <W>")
        return 2
    try:
        r = call(argv[0], watts=w)
    except PowerdError as e:
        print(f"ERROR: {e}")
        return 1
    print(json.dumps(r, indent=2))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
