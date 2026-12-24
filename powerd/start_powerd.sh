#!/usr/bin/env bash
# Starts the privileged power-limit helper. Run it INSIDE the tmux window 'powerd' (start.sh does this).
# Uses exactly ONE sudo invocation (one password prompt). The password goes only to sudo itself;
# this script never reads, stores or forwards it. Nothing is installed permanently: the root-owned
# copy lives in /run (tmpfs, removed at reboot); sudoers and system configuration are not touched.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
SRC="$HERE/odc_powerd.py"
EXPECTED=$(cut -d' ' -f1 "$HERE/odc_powerd.sha256")
ACTUAL=$(sha256sum "$SRC" | cut -d' ' -f1)
MAXH="${ODC_POWERD_MAX_HOURS:-8}"
if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "ABORT: odc_powerd.py SHA-256 $ACTUAL != reviewed hash $EXPECTED (powerd/odc_powerd.sha256)"; exit 1
fi
cat <<EOF
================================================================================
 odc_powerd: privileged GPU power-limit helper
   reviewed SHA-256 : $EXPECTED
   allowed GPU      : index 0, UUID GPU-92d9a6cc-5f22-6c2c-6ffd-b1b25e32e5e7
   allowed limits   : 150,160,...,250 W (11 levels, hard-coded)
   max runtime      : $MAXH h (then restores the original limit and exits)
 sudo will ask for YOUR password once. After 'READY' appears, detach: Ctrl-b then d.
================================================================================
EOF
sudo /bin/sh -c '
set -eu
umask 022
/usr/bin/install -d -o root -g root -m 0755 /run/odc-powerd
/usr/bin/install -o root -g root -m 0444 "$1" /run/odc-powerd/odc_powerd.py
got=$(/usr/bin/sha256sum /run/odc-powerd/odc_powerd.py | /usr/bin/cut -d" " -f1)
if [ "$got" != "$2" ]; then echo "ABORT: hash mismatch after root copy"; /bin/rm -f /run/odc-powerd/odc_powerd.py; exit 1; fi
exec /usr/bin/python3 -I -S -B /run/odc-powerd/odc_powerd.py --uid "$3" --max-hours "$4"
' odc_powerd "$SRC" "$EXPECTED" "$(id -u)" "$MAXH"
rc=$?
echo "odc_powerd exited with rc=$rc at $(date). Current limit:"
nvidia-smi -i 0 --query-gpu=power.limit,enforced.power.limit --format=csv,noheader
