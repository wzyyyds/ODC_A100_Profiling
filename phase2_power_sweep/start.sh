#!/usr/bin/env bash
# Launch phase 2 in the tmux session 'odc_power_sweep'.
#   ./start.sh preflight   ~6-min functional test of power control + restore (changes the GPU limit briefly)
#   ./start.sh full        the 55-run sweep (requires exclusive_gpu_confirmed: true in configs/config.yaml)
#   ./start.sh auto        preflight, then (only if all checks pass) the full sweep -- ONE password
# If odc_powerd is not yet running, a window 'powerd' is opened and you are attached to it to type the sudo
# password ONCE; then detach with Ctrl-b d. The sweep window waits (<= 15 min) for the helper to be READY.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
MODE="${1:-}"
[[ "$MODE" == "preflight" || "$MODE" == "full" || "$MODE" == "auto" ]] || { echo "usage: ./start.sh preflight|full|auto"; exit 2; }
PY="$HOME/miniconda3/envs/neo/bin/python"
SESSION=odc_power_sweep
mkdir -p logs
if pgrep -u "$USER" -f "scripts/orchestrate_sweep.py --mode (preflight|full)" >/dev/null; then
  echo "An orchestrator is already running; see ./status.sh"; exit 1
fi
if [[ "$MODE" != "preflight" ]] && ! grep -Eq '^\s*exclusive_gpu_confirmed:\s*true' configs/config.yaml; then
  echo "Refusing: set experiments.exclusive_gpu_confirmed: true in configs/config.yaml after lab approval."; exit 2
fi
if nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -q .; then
  echo "Refusing: processes are using GPU 0:"; nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv; exit 2
fi
tmux has-session -t "$SESSION" 2>/dev/null || {
  tmux new-session -d -s "$SESSION" -n shell
  tmux set-option -t "$SESSION" remain-on-exit on >/dev/null
}
NEED_PW=0
if ! "$PY" scripts/powerctl.py ping >/dev/null 2>&1; then
  NEED_PW=1
  tmux kill-window -t "$SESSION:powerd" 2>/dev/null || true
  tmux new-window -t "$SESSION" -n powerd "bash -c '$PWD/powerd/start_powerd.sh 2>&1 | tee -a $PWD/logs/powerd_console.log'"
fi
tmux kill-window -t "$SESSION:$MODE" 2>/dev/null || true
tmux new-window -d -t "$SESSION" -n "$MODE" "bash -c '$PWD/run_sweep.sh $MODE'"
echo "tmux session '$SESSION': window '$MODE' started at $(date)"
if [[ $NEED_PW -eq 1 ]]; then
  echo "Attaching to window 'powerd': type your sudo password there, wait for READY, then press Ctrl-b d."
  sleep 1
  if [[ -n "${TMUX:-}" ]]; then tmux switch-client -t "$SESSION:powerd"; else tmux attach -t "$SESSION:powerd"; fi
fi
