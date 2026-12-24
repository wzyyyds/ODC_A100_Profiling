#!/usr/bin/env bash
# Safe stop. Default: SIGTERM the orchestrator -> it aborts the current run (kept as invalid), asks odc_powerd
# to restore the original limit, verifies it, writes STATUS=STOPPED. The helper keeps running (so a resume
# needs no password); it exits by itself after 60 min without clients.
#   ./stop.sh          stop the sweep, keep helper
#   ./stop.sh --all    additionally shut down odc_powerd (restores + verifies) and close the tmux session
cd "$(dirname "$(readlink -f "$0")")"
PY="$HOME/miniconda3/envs/neo/bin/python"
PID=$(pgrep -u "$USER" -f "scripts/orchestrate_sweep.py --mode" | head -1)
if [ -n "$PID" ]; then
  echo "SIGTERM -> orchestrator PID $PID"; kill -TERM "$PID"
  for i in $(seq 1 150); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  cat results/STATUS.json 2>/dev/null; echo
else
  echo "orchestrator not running"
fi
"$PY" scripts/powerctl.py restore >/dev/null 2>&1 && echo "helper: restore requested + verified" || echo "helper not reachable"
if [ "${1:-}" = "--all" ]; then
  "$PY" scripts/powerctl.py shutdown >/dev/null 2>&1 && echo "helper shut down"
  sleep 2; tmux kill-session -t odc_power_sweep 2>/dev/null; true
fi
nvidia-smi -i 0 --query-gpu=power.limit,enforced.power.limit,power.default_limit --format=csv
