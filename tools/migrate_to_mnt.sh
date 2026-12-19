#!/usr/bin/env bash
# Deferred, verified migration of ODC_A100_Profiling to /mnt/data/zwang266/.
#  1. waits until the running experiment has finished (never interrupts it)
#  2. waits until /mnt/data/zwang266 exists and is writable (needs an admin to create it)
#  3. copies everything (incl. hidden files) with rsync -aHAX, verifies with a full
#     SHA-256 manifest + rsync checksum dry-run, checks/fixes paths, tests runnability
#  4. NEVER deletes the old directory (requires the user's explicit confirmation).
# Run inside tmux:  tmux new-session -d -s odc_migrate "bash <this script>"
set -uo pipefail

SRC=${ODC_SRC:-/home/zwang266/ODC_A100_Profiling}
DEST_PARENT=${ODC_DEST_PARENT:-/mnt/data/zwang266}
DEST=$DEST_PARENT/ODC_A100_Profiling
PY=/home/zwang266/miniconda3/envs/neo/bin/python      # conda env is NOT moved
LOG=$SRC/logs/migration.log
STATUS_FILE=$SRC/logs/MIGRATION_STATUS
POLL_EXP_S=60
POLL_DIR_S=300
MAX_WAIT_DIR_DAYS=30

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
status() { echo "$(date '+%F %T') $*" > "$STATUS_FILE"; [ -d "$DEST" ] && cp "$STATUS_FILE" "$DEST/MIGRATION_STATUS" 2>/dev/null; true; }
fail() { log "FAILED: $*"; status "FAILED: $*"; exit 1; }

log "==== migration task started (PID $$) ===="
status "WAITING_FOR_EXPERIMENT"

# ---- 1. wait for experiment to finish --------------------------------------------
while [ -z "${ODC_TEST:-}" ] && { pgrep -u "$USER" -f "scripts/orchestrate.py" >/dev/null || grep -qx RUNNING "$SRC/results/STATUS" 2>/dev/null; }; do
  if ! pgrep -u "$USER" -f "scripts/orchestrate.py" >/dev/null; then
    log "STATUS says RUNNING but no orchestrator process; treating experiment as ended"; break
  fi
  sleep $POLL_EXP_S
done
log "Experiment finished: STATUS=$(cat "$SRC/results/STATUS" 2>/dev/null)"
[ -n "${ODC_TEST:-}" ] || sleep 20   # let tmux session / final writes settle

# ---- 2. wait for destination parent ----------------------------------------------
status "WAITING_FOR_DEST_DIR ($DEST_PARENT must be created by an administrator)"
t0=$(date +%s)
until [ -d "$DEST_PARENT" ] && [ -w "$DEST_PARENT" ]; do
  [ -d /mnt/data ] && mkdir "$DEST_PARENT" 2>/dev/null && { log "Created $DEST_PARENT"; break; }
  if (( $(date +%s) - t0 > MAX_WAIT_DIR_DAYS*86400 )); then fail "$DEST_PARENT not available after $MAX_WAIT_DIR_DAYS days"; fi
  log "Waiting: $DEST_PARENT does not exist or is not writable (ask admin: mkdir + chown zwang266)"
  sleep $POLL_DIR_S
done
log "Destination parent available: $(ls -ld "$DEST_PARENT")"

# ---- 3. safety checks --------------------------------------------------------------
[ -z "${ODC_TEST:-}" ] && pgrep -u "$USER" -f "scripts/orchestrate.py" >/dev/null && fail "experiment running again; refusing to migrate"
if [ -e "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then fail "$DEST exists and is not empty; refusing to overwrite"; fi
need_kb=$(du -sk "$SRC" | cut -f1); free_kb=$(df -Pk "$DEST_PARENT" | awk 'NR==2{print $4}')
log "Source size ${need_kb} KiB; free at destination ${free_kb} KiB"
(( free_kb > 10*need_kb + 1048576 )) || fail "insufficient space at destination"

# ---- 4. copy ----------------------------------------------------------------------
status "COPYING"
mkdir -p "$DEST"
rsync -aHAX --numeric-ids "$SRC/" "$DEST/" --exclude "logs/migration.log" --exclude "logs/MIGRATION_STATUS" >>"$LOG" 2>&1 \
  || fail "rsync copy failed"
log "Copy done"

# ---- 5. integrity verification -------------------------------------------------------
status "VERIFYING_INTEGRITY"
manifest() { (cd "$1" && find . -type f ! -path ./logs/migration.log ! -path ./logs/MIGRATION_STATUS ! -name MIGRATION_STATUS \
              ! -name MIGRATION_REPORT.md -print0 | sort -z | xargs -0 sha256sum); }
manifest "$SRC"  > "$DEST/.migration_manifest_src.sha256"
manifest "$DEST" | grep -v -e '\.migration_manifest_' > "$DEST/.migration_manifest_dest.sha256"
grep -v -e '\.migration_manifest_' "$DEST/.migration_manifest_src.sha256" > /tmp/.odc_src_$$ || true
if diff -q /tmp/.odc_src_$$ "$DEST/.migration_manifest_dest.sha256" >/dev/null; then
  n_files=$(wc -l < "$DEST/.migration_manifest_dest.sha256"); log "SHA-256 manifest identical: $n_files files"
else
  diff /tmp/.odc_src_$$ "$DEST/.migration_manifest_dest.sha256" | head -20 >>"$LOG"; rm -f /tmp/.odc_src_$$; fail "checksum mismatch"
fi
rm -f /tmp/.odc_src_$$
n_hidden=$(cd "$DEST" && find . -name '.*' ! -name '.' ! -name '.migration_manifest_*' | wc -l)
dry=$(rsync -aHAXn --numeric-ids -c --itemize-changes "$SRC/" "$DEST/" --exclude "logs/migration.log" --exclude "logs/MIGRATION_STATUS" | grep -v '^\.d' || true)
[ -z "$dry" ] || { echo "$dry" | head >>"$LOG"; fail "rsync checksum dry-run shows differences (content/permissions/timestamps)"; }
src_n=$(find "$SRC" -mindepth 1 ! -path "$SRC/logs/migration.log" ! -path "$SRC/logs/MIGRATION_STATUS" | wc -l)
dst_n=$(find "$DEST" -mindepth 1 ! -name '.migration_manifest_*' ! -name MIGRATION_STATUS | wc -l)
log "Entries: src=$src_n dest=$dst_n; hidden entries at dest=$n_hidden; rsync -c dry-run: no differences"
[ "$src_n" = "$dst_n" ] || fail "entry count mismatch"

# ---- 6. path check / fix ---------------------------------------------------------------
status "FIXING_PATHS"
# Executable code/config/docs only. logs/, data/, results/, archive/ are historical records and keep original paths.
fixed=$(cd "$DEST" && grep -rIl -e "$SRC" -e "~/ODC_A100_Profiling" --include='*.py' --include='*.sh' --include='*.yaml' \
        --include='*.md' --include='*.txt' scripts tools README.md config.yaml run_all.sh status.sh stop.sh requirements.txt 2>/dev/null \
        | grep -v '^tools/migrate_to_mnt.sh$' || true)
for f in $fixed; do
  sed -i -e "s|$SRC|$DEST|g" -e "s|~/ODC_A100_Profiling|$DEST|g" "$DEST/$f"; log "Path fixed in $f"
done
[ -z "$fixed" ] && log "No hard-coded old paths in code/config (scripts resolve their own location)"

# ---- 7. runnability verification (no GPU training, no impact on other users) ------------
status "VERIFYING_RUNNABILITY"
V=$DEST/_migration_verify; mkdir -p "$V"
ok=1
cd "$DEST" || fail "cannot cd to $DEST"
for s in run_all.sh status.sh stop.sh tools/migrate_to_mnt.sh; do bash -n "$s" || { log "bash syntax error $s"; ok=0; }; done
"$PY" -m py_compile scripts/*.py >>"$LOG" 2>&1 || { log "py_compile failed"; ok=0; }
"$PY" - >>"$LOG" 2>&1 <<EOF || { log "import / CPU model test failed"; ok=0; }
import os, sys
sys.path.insert(0, "$DEST/scripts")
import monitor, model, benchmark, analyze, plot_results, orchestrate, check_environment
assert os.path.dirname(os.path.abspath(orchestrate.__file__)) == "$DEST/scripts", orchestrate.__file__
assert orchestrate.ROOT == "$DEST", orchestrate.ROOT
import yaml, pynvml; print("pyyaml from", yaml.__file__); print("pynvml from", pynvml.__file__)
assert yaml.__file__.startswith("$DEST/.pylibs") and pynvml.__file__.startswith("$DEST/.pylibs")
import torch
m = model.GPT(n_layers=2, d_model=64, n_heads=4, d_ff=256, vocab_size=101, seq_len=16)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
x = torch.randint(0, 101, (2, 17)); l = m(x[:, :-1], x[:, 1:]); l.backward(); opt.step(); opt.zero_grad()
print("CPU tiny-model train step OK, loss", float(l))
monitor.init(); h = monitor.handle(0); print("NVML read-only OK", monitor.power_limits(h))
EOF
"$PY" scripts/check_environment.py "$V/environment_info.json" >/dev/null 2>>"$LOG" || { log "check_environment failed"; ok=0; }
mkdir -p "$V/data" "$V/results" "$V/figures"
cp -a data/raw "$V/data/raw"; cp -a results/environment_info.json results/experiment_config.json "$V/results/"
if "$PY" scripts/analyze.py --raw "$V/data/raw" --results "$V/results" >>"$LOG" 2>&1 \
   && "$PY" scripts/plot_results.py --results "$V/results" --figures "$V/figures" >>"$LOG" 2>&1; then
  for f in per_run_results.csv summary_statistics.csv power_throughput_lookup.csv idle_power.csv batch_scaling_default_power.csv; do
    if [ -f "results/$f" ]; then cmp -s "results/$f" "$V/results/$f" && log "Regenerated $f identical" || { log "Regenerated $f DIFFERS"; ok=0; }; fi
  done
else
  log "analyze/plot failed in new location"; ok=0
fi
(( ok )) || fail "runnability verification failed (see $LOG); old directory untouched"

# ---- 8. report ---------------------------------------------------------------------------
cat > "$DEST/MIGRATION_REPORT.md" <<EOF
# Migration report
- From: $SRC
- To:   $DEST
- Finished: $(date '+%F %T')
- Experiment status at migration: $(cat "$SRC/results/STATUS" 2>/dev/null)
- Files verified by SHA-256: $(wc -l < "$DEST/.migration_manifest_dest.sha256") (manifests: .migration_manifest_src.sha256 / _dest.sha256)
- rsync -aHAX copy; rsync -c dry-run shows no content/permission/timestamp differences; hidden files included ($n_hidden hidden entries)
- Code paths fixed: ${fixed:-none needed (scripts locate the project from their own path)}
- Historical logs/JSON keep the original /home path as provenance (not modified).
- Runnability: bash -n, py_compile, imports, CPU tiny training step, NVML read, check_environment,
  analyze + plot regenerated into _migration_verify/ and CSVs byte-identical to migrated results.
- conda env 'neo' was NOT moved or modified (still $PY).
- OLD DIRECTORY NOT DELETED. After user confirmation:  rm -rf $SRC
EOF
echo "MIGRATED to $DEST on $(date '+%F %T'). Awaiting user confirmation before deletion." > "$SRC/MIGRATED_TO_mnt_data.txt"
log "MIGRATION COMPLETE AND VERIFIED -> $DEST (old directory kept)"
status "COMPLETED_VERIFIED: $DEST (old dir kept, awaiting user confirmation to delete)"
cp "$LOG" "$DEST/logs/migration.log"
