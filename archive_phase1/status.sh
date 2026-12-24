#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")"
echo "== STATUS =="; cat results/STATUS.json 2>/dev/null || echo "no status yet"
echo; echo "== tmux =="; tmux ls 2>/dev/null | grep odc_profiling || echo "session not running"
echo; echo "== GPU =="; nvidia-smi --query-gpu=power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
echo; echo "== valid/total training runs =="
ls data/raw/runs/*.json 2>/dev/null | grep -v -e attempt -e A_idle | xargs -r grep -l '"valid": true' | wc -l
echo; echo "== last log lines =="; tail -n 12 logs/orchestrator.log 2>/dev/null
