#!/usr/bin/env bash
# Runs inside tmux window 'preflight' or 'full' (started by start.sh). Normal user only; never uses sudo.
set -u
cd "$(dirname "$(readlink -f "$0")")"
MODE="$1"
PY="$HOME/miniconda3/envs/neo/bin/python"
OUT="logs/run_${MODE}.out"
echo "==== $(date) run_sweep.sh $MODE" | tee -a "$OUT"
echo "Waiting for odc_powerd (max 15 min) ..." | tee -a "$OUT"
for i in $(seq 1 180); do
  "$PY" scripts/powerctl.py ping >/dev/null 2>&1 && break
  sleep 5
done
if ! "$PY" scripts/powerctl.py ping >/dev/null 2>&1; then
  echo "odc_powerd not available; nothing was changed. Exit." | tee -a "$OUT"; exit 1
fi
# Hard wall-clock caps (TERM lets the orchestrator restore the limit and write STATUS); the helper has its own 8 h cap.
run_mode() {
  timeout --signal=TERM --kill-after=180 "$2" "$PY" scripts/orchestrate_sweep.py --mode "$1" >> "$OUT" 2>&1
  local rc=$?
  echo "==== $(date) orchestrator --mode $1 exit rc=$rc" | tee -a "$OUT"
  return $rc
}
if [ "$MODE" = "auto" ]; then
  # one helper (one password): preflight first; the full sweep starts ONLY if every preflight check passed
  if run_mode preflight 0.5h; then
    run_mode full 7.5h
  else
    echo "PREFLIGHT FAILED: full sweep NOT started (see logs/preflight/preflight_report.json)" | tee -a "$OUT"
    "$PY" scripts/powerctl.py shutdown >> "$OUT" 2>&1
  fi
else
  run_mode "$MODE" 7.75h
fi
nvidia-smi -i 0 --query-gpu=power.limit,enforced.power.limit --format=csv,noheader | tee -a "$OUT"
