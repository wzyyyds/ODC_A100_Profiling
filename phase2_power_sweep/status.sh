#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")"
PY="$HOME/miniconda3/envs/neo/bin/python"
echo "== STATUS =="; cat results/STATUS.json 2>/dev/null || echo "no status yet"
echo; echo "== odc_powerd =="
"$PY" - <<'EOF'
import sys; sys.path.insert(0, "scripts")
import powerctl
try:
    s = powerctl.call("status", timeout=10)["state"]
    print(f"pid {s['helper_pid']}  original {s['original_w']} W  target {s['target_w']} W  "
          f"limit {s['current_limit_w']} W  enforced {s['enforced_limit_w']} W  persistence {s['persistence_mode']}")
    print(f"heartbeat age {s['heartbeat_age_s']} s  restores {s['restore_count']} (last: {s['last_restore_reason']})  "
          f"drift {s['drift_count']}  foreign {s['foreign']}  time left {s['seconds_left']/3600:.2f} h")
except Exception as e:
    print("not running:", e)
EOF
echo; echo "== tmux =="; tmux list-windows -t odc_power_sweep 2>/dev/null || echo "session not running"
echo; echo "== GPU =="; nvidia-smi -i 0 --query-gpu=power.draw,power.limit,enforced.power.limit,temperature.gpu,clocks.sm,utilization.gpu,memory.used --format=csv
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
echo; echo "== valid / recorded training runs =="
v=$(ls data/raw/runs/B_power_sweep_*.json 2>/dev/null | grep -v attempt | xargs -r grep -l '"valid": true' | wc -l)
t=$(ls data/raw/runs/B_power_sweep_*.json 2>/dev/null | grep -v attempt | wc -l); echo "$v valid / $t recorded / 55 planned"
echo; echo "== last log lines =="; tail -n 12 logs/orchestrator.log 2>/dev/null
