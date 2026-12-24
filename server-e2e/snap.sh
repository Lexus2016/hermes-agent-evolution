#!/bin/bash
# Read-only picture of the install; callable from inside the cron script without touching its env.
export XDG_RUNTIME_DIR=/run/user/0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/0/bus
. /opt/cut/h/lib.sh
echo "===== SNAP $1 ($(date -u +%T), uptime $(uptime_s)s)"
echo "head=$(head_sha | cut -c1-11) branch=$(git -C "$REPO" branch --show-current)"
echo "config=$(cfg_version) schema=$(schema)"
s="$REPO/install-stamp.json"
if [ -f "$s" ]; then
  python3 -I -c 'import json,sys;d=json.load(open(sys.argv[1]));print("stamp: commit=%s mechanism=%s adopted=%s dirty=%s" % (str(d.get("commit"))[:11],d.get("updateMechanism"),d.get("adoptedAt"),d.get("dirty")))' "$s"
else echo "stamp: absent"; fi
echo "markers: $(find "$REPO" "$HH" -maxdepth 4 \( -name '*completion-pending*' -o -name '.update-incomplete' -o -name '.lazy-refresh-incomplete' -o -name '*restart-pending*' -o -name 'fleet*pending*' \) 2>/dev/null | tr '\n' ' ')"
echo "pre-layer-backup: $(ls "$HH/pre-layer-backup" 2>/dev/null | tr '\n' ' ')"
for b in "$HH"/pre-layer-backup/*/; do [ -f "$b/state.db" ] && echo "  $(basename "$b"): config=$(cfg_version "$b/config.yaml") schema=$(schema "$b/state.db")"; done
echo "state-snapshots: $(ls "$HH/state-snapshots" 2>/dev/null | tr '\n' ' ')"
p="$(main_pid)"
echo "gateway: active=$(systemctl --user is-active hermes-gateway 2>&1) MainPID=$p NRestarts=$(n_restarts) python=$(py_of "$p") started_uptime=$(started_at "$p")s health=$(healthy && echo ok || echo DOWN) listener=$(listener_pid)"
echo "wrapper=$(sha256sum /root/.local/bin/hermes 2>/dev/null | cut -c1-12) venv-python=$("$REPO/.venv/bin/python" -V 2>&1)"
echo "launcher .hermes/bin: $(ls "$REPO/.hermes/bin" 2>/dev/null | tr '\n' ' ')"
echo "git status: $(git -C "$REPO" status --porcelain 2>/dev/null | head -8 | tr '\n' ' ')"
echo "stash: $(git -C "$REPO" stash list 2>/dev/null | wc -l)"
echo "other gateway processes: $(pgrep -af 'gateway.*run' | grep -v "^$p " | grep -v pgrep | cut -c1-160 | tr '\n' ';')"
[ -f "$HH/cron/jobs.json" ] && python3 -I -c 'import json,sys
d=json.load(open(sys.argv[1]));j=d.get("jobs",d) if isinstance(d,dict) else d
print("cron jobs=%d enabled=%d paused=%s" % (len(j),sum(1 for x in j if x.get("enabled") is not False and x.get("state")!="paused"),sorted(x.get("name") for x in j if x.get("enabled") is False or x.get("state")=="paused")))' "$HH/cron/jobs.json"
echo "===== END $1"
