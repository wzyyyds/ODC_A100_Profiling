#!/usr/bin/env bash
# Gracefully stop: SIGTERM -> orchestrator terminates the running measurement,
# restores the original power limit (if it was changed), writes results/STATUS.json = STOPPED.
cd "$(dirname "$(readlink -f "$0")")"
PID=$(pgrep -u "$USER" -f "scripts/orchestrate.py" | head -1)
if [ -z "$PID" ]; then echo "orchestrator not running"; exit 0; fi
echo "Sending SIGTERM to orchestrator PID $PID"; kill -TERM "$PID"
for i in $(seq 1 90); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
cat results/STATUS.json; echo
nvidia-smi --query-gpu=power.limit,memory.used --format=csv,noheader
tmux kill-session -t odc_profiling 2>/dev/null; true
