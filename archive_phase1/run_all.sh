#!/usr/bin/env bash
# Launch the full, standalone experiment in a detached tmux session.
# Usage: ./run_all.sh            (full run, background)
#        ./run_all.sh --smoke    (short smoke test, foreground)
#        ./run_all.sh --foreground
set -u
cd "$(dirname "$(readlink -f "$0")")"
PY="$HOME/miniconda3/envs/neo/bin/python"
SESSION=odc_profiling
mkdir -p logs results
if [[ "${1:-}" == "--smoke" ]]; then
  rm -rf smoke_test
  exec "$PY" scripts/orchestrate.py --smoke
fi
if [[ "${1:-}" == "--foreground" ]]; then
  # hard 8-hour cap; TERM lets the orchestrator restore power limit + write status
  exec timeout --signal=TERM --kill-after=120 8h "$PY" scripts/orchestrate.py >> logs/run_all.out 2>&1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists; use ./status.sh"; exit 1
fi
tmux new-session -d -s "$SESSION" "bash -lc '$PWD/run_all.sh --foreground; echo EXIT=\$? >> $PWD/logs/run_all.out'"
sleep 2
echo "Launched tmux session '$SESSION' at $(date)"
tmux list-sessions | grep "$SESSION"
