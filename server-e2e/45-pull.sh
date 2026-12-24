#!/bin/bash
# A client that only does `git pull` and restarts the service: no `hermes update`, no hermes CLI first.
. /opt/cut/h/lib.sh
G="$W/origin.git"
[ "$LEG" != pull-nostamp ] || rm -f "$REPO/install-stamp.json"
info "install-stamp.json before the pull" "$([ -f "$REPO/install-stamp.json" ] && echo present || echo ABSENT)"
old_pid="$(main_pid)"; CUT_UPTIME="$(uptime_s)"; since="$(date '+%Y-%m-%d %H:%M:%S')"
git --git-dir="$G" update-ref refs/heads/main "$CAND"
(cd "$REPO" && git pull) > "$OUT/pull.log" 2>&1
rc=$?; tail -5 "$OUT/pull.log"
expect "git pull succeeds and lands on the merge" "rc=$rc" test "$rc/$(head_sha)" = "0/$CAND"
( while :; do if healthy; then echo "$(date +%s) up"; else echo "$(date +%s) down"; fi; sleep 2; done ) > "$OUT/health.pull" &
poller=$!
t=$SECONDS
systemctl --user restart hermes-gateway; echo "restart rc=$?"
wait_serving 900
up=$?
info "gateway serving after systemctl restart" "$([ $up = 0 ] && echo "yes after $((SECONDS - t))s" || echo "NO after $((SECONDS - t))s") NRestarts=$(n_restarts) active=$(systemctl --user is-active hermes-gateway)"
sleep 60
kill $poller 2>/dev/null
info "API seconds down (2s polling)" "$(( $(grep -c down "$OUT/health.pull") * 2 ))s"
journalctl _SYSTEMD_USER_UNIT=hermes-gateway.service --since "$since" --no-pager > "$OUT/journal-pull.log" 2>&1
echo "::group::journal after the pull"; cut -c1-300 "$OUT/journal-pull.log" | head -120; echo ...; cut -c1-300 "$OUT/journal-pull.log" | tail -60; echo "::endgroup::"
snap after-pull-restart

p="$(main_pid)"
expect "after bare pull + restart: gateway serves" "MainPID=$p python=$(py_of "$p") NRestarts=$(n_restarts)" wait_serving 30
p="$(main_pid)"
expect "after bare pull + restart: the process is new" "" test "$p" != "$old_pid" -a "$(started_at "$p")" -gt "$CUT_UPTIME"
info "after bare pull: config/schema" "$(cat "$OUT/cfg.pre")/$(cat "$OUT/schema.pre") -> $(cfg_version)/$(schema)"
info "after bare pull: pre-layer-backup" "$(ls "$HH/pre-layer-backup" 2>/dev/null | tr '\n' ' ' || echo none)"
b=""; for d in "$HH"/pre-layer-backup/*/; do [ -f "$d/state.db" ] && b="${d%/}" && break; done
if [ -n "$b" ]; then info "after bare pull: backup content" "config=$(cfg_version "$b/config.yaml") schema=$(schema "$b/state.db")"; fi
backup_ok after-pull
if healthy; then turn_checks after-pull; fi
cli="$([ "$LEG" = pull-installer ] && echo "$HERMES" || echo /root/.local/bin/hermes)"
out="$(cronenv timeout 900 "$cli" --version 2>&1)"; rc=$?
info "after bare pull: CLI starts" "rc=$rc $(echo "$out" | grep -v '^\s*$' | tail -4 | tr '\n' ' ' | tr '|' '/' | cut -c1-300)"
snapshot_state post
sessions_kept pre post
cron_kept pre post diff-cutover

# Does the documented remedy recover whatever state the pull left?
"$HERMES" update --yes < /dev/null > "$OUT/recover.log" 2>&1
rc=$?
echo "::group::hermes update --yes after the bare pull"; cut -c1-300 "$OUT/recover.log" | grep -vE '^\s*$' | tail -80; echo "::endgroup::"
info "recovery: hermes update --yes" "rc=$rc"
expect "after hermes update: gateway serves" "" wait_serving 420
info "after hermes update: config/schema" "$(cfg_version)/$(schema)"
info "after hermes update: pre-layer-backup" "$(ls "$HH/pre-layer-backup" 2>/dev/null | tr '\n' ' ')"
b=""; for d in "$HH"/pre-layer-backup/*/; do [ -f "$d/state.db" ] && b="${d%/}" && break; done
if [ -n "$b" ]; then info "after hermes update: backup content" "config=$(cfg_version "$b/config.yaml") schema=$(schema "$b/state.db")"; fi
snap after-recover
exit 0
