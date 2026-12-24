#!/bin/bash
# usage: night.sh LABEL [restart-always] -- run the server's nightly script from root's real crontab.
# The script is the server's, command for command. Added: `echo rc` lines, read-only snapshots, and
# log files where the server discards output.
. /opt/cut/h/lib.sh
label="$1"
restart_cond='[ "$HEAD_BEFORE" != "$HEAD_AFTER" ]'
[ "${2:-}" = restart-always ] && restart_cond=true
skew=""
[ "$LEG/$label" != cron-race/cutover ] || skew="bash /opt/cut/h/skew.sh"
cat > /root/hermes-nightly-update.sh <<EOF
#!/bin/bash
set +e
REPO=$REPO
HERMES=/root/.local/bin/hermes
UV=/root/.local/bin/uv
snap() { LEG=$LEG bash /opt/cut/h/snap.sh "\$1"; }
echo "--- cron environment"; env | sort
cd \$REPO
git stash push -u -m nightly-pre-update; echo "rc[stash]=\$?"
HEAD_BEFORE=\$(git rev-parse HEAD)
git fetch origin --prune; echo "rc[fetch]=\$?"
git checkout -f main && git reset --hard origin/main; echo "rc[reset]=\$?"
snap $label-after-reset
$skew
echo "--- hermes update --yes"
T=\$SECONDS
"\$HERMES" update --yes; echo "rc[update]=\$? seconds=\$((SECONDS-T))"
snap $label-after-update
"\$UV" tool upgrade turbo-memory-mcp 2>/dev/null; echo "rc[uv-tool-upgrade]=\$?"
HEAD_AFTER=\$(git rev-parse HEAD)
if $restart_cond; then
  VIRTUAL_ENV="\$REPO/.venv" "\$UV" pip install -e "\$REPO"[all] > $OUT/pip-$label.log 2>&1; echo "rc[pip]=\$?"
  snap $label-after-pip
  HERMES_HOME=/root/.hermes "\$REPO"/.venv/bin/python "\$REPO"/scripts/register_evolution_cron.py > $OUT/register-$label.log 2>&1; echo "rc[register]=\$?"
  snap $label-after-register
  "\$HERMES" gateway restart; echo "rc[gateway-restart]=\$?"
fi
sleep 30
snap $label-end
echo "NIGHT-DONE \$HEAD_BEFORE -> \$HEAD_AFTER"
EOF
chmod +x /root/hermes-nightly-update.sh
log="$OUT/night-$label.log"; : > "$log"
at="$(date -d '+70 seconds' '+%M %H %d %m')"
# PAM loads the runner's /etc/environment into cron sessions; `env -i` gives the script the server's bare one.
echo "$at * env -i HOME=/root LOGNAME=root SHELL=/bin/sh PATH=/usr/bin:/bin /root/hermes-nightly-update.sh >> $log 2>&1" | crontab -
echo "crontab: $(crontab -l)"
for _ in $(seq 40); do [ -s "$log" ] && break; sleep 5; done
[ -s "$log" ] || { crontab -r; die "[$label] cron started the script" "empty log after 200s"; }
crontab -r
for _ in $(seq 540); do grep -q '^NIGHT-DONE' "$log" && break; sleep 5; done
expect "[$label] the script ran without any XDG_ or DBUS_ variable" "$(sed -n '/--- cron environment/,/^rc\[stash\]/p' "$log" | grep -E '^(PATH|HOME|XDG_|DBUS_)' | tr '\n' ' ')" \
  sh -c "! grep -qE '^(XDG_|DBUS_)' '$log'"
echo "::group::night-$label.log"; cut -c1-400 "$log" | grep -vE '^\s*$' ; echo "::endgroup::"
expect "[$label] the cron script ran to the end" "$(grep -E '^rc\[' "$log" | tr '\n' ' ')" grep -q '^NIGHT-DONE' "$log"
for f in "$OUT/pip-$label.log" "$OUT/register-$label.log"; do
  if [ -f "$f" ]; then echo "::group::$(basename "$f") (discarded on the server)"; tail -40 "$f" | cut -c1-300; echo "::endgroup::"; fi
done
exit 0
