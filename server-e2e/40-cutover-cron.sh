#!/bin/bash
. /opt/cut/h/lib.sh
G="$W/origin.git"
if [ "$LEG" = cron-nostamp ]; then
  find / -xdev -name install-stamp.json -not -path '/proc/*' 2>/dev/null
  rm -f "$REPO/install-stamp.json"
  info "install-stamp.json removed before the cutover night" "variant: a server whose checkout was never stamped"
else
  info "install-stamp.json before the cutover night" "$([ -f "$REPO/install-stamp.json" ] && python3 -I -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d.get("updateMechanism"), str(d.get("commit"))[:11])' "$REPO/install-stamp.json" || echo ABSENT)"
fi
old_pid="$(main_pid)"
echo "export CUT_UPTIME=$(uptime_s) CUT_OLD_PID=$old_pid" >> "$W/env.sh"
CUT_UPTIME="$(uptime_s)"; since="$(date '+%Y-%m-%d %H:%M:%S')"
git --git-dir="$G" update-ref refs/heads/main "$CAND"
( while :; do if healthy; then echo "$(date +%s) up"; else echo "$(date +%s) down"; fi; sleep 2; done ) > "$OUT/health.cutover" &
poller=$!
if [ "$LEG" = cron-race-live ]; then
  ( for _ in $(seq 3000); do grep -q 'completing source-update dependencies' "$OUT/night-cutover.log" 2>/dev/null && break; sleep 0.2; done
    date -u +%T; systemctl --user restart hermes-gateway; echo "restart rc=$?"; date -u +%T ) > "$OUT/watcher.log" 2>&1 &
fi
bash "$H/night.sh" cutover
[ -f "$OUT/watcher.log" ] && { echo "--- watcher"; cat "$OUT/watcher.log"; }
log="$OUT/night-cutover.log"
wait_serving 420
kill $poller 2>/dev/null

journalctl _SYSTEMD_USER_UNIT=hermes-gateway.service --since "$since" --no-pager > "$OUT/journal-cutover.log" 2>&1
echo "::group::gateway journal during the cutover night"; cut -c1-260 "$OUT/journal-cutover.log" | tail -150; echo "::endgroup::"
info "API seconds down during the night (2s polling)" "$(( $(grep -c down "$OUT/health.cutover") * 2 ))s"

expect "HEAD is the merge commit" "$(head_sha | cut -c1-11)" test "$(head_sha)" = "$CAND"
info "rc of each script step" "$(grep -E '^rc\[' "$log" | tr '\n' ' ')"
expect "hermes update prints what the server printed" "$(grep -m1 -E '✓ (Already up to date|Up to date with)' "$log")" grep -q '✓ Already up to date!' "$log"
info "launch-time completion ran" "$(grep -m4 -E 'completing source-update|finishing an interrupted|preparing dependencies|source-update completion failed|Code updated' "$log" | tr '\n' ';' || true)"
info "layer step ran" "$(grep -m3 -E 'Applying the evolution layer|pre-layer state|Evolution layer' "$log" | tr '\n' ';' || true)"
expect "no evolution-layer step failed" "$(grep -m3 '⚠ Evolution layer' "$log" | tr -s ' ')" sh -c "! grep -q '⚠ Evolution layer' '$log'"
expect "hermes update exit 0" "" grep -q '^rc\[update\]=0' "$log"
expect "gateway restart exit 0 from cron" "" grep -q '^rc\[gateway-restart\]=0' "$log"
expect "uv pip install -e .[all] into the 3.11 venv succeeds" "" grep -q '^rc\[pip\]=0' "$log"
expect "register_evolution_cron.py on 3.11 succeeds" "$(tail -3 "$OUT/register-cutover.log" 2>/dev/null | tr '\n' ' ' | cut -c1-300)" grep -q '^rc\[register\]=0' "$log"

expect "config migrated to 61" "$(cat "$OUT/cfg.pre") -> $(cfg_version)" test "$(cfg_version)" = 61
expect "state.db migrated to schema 35" "$(cat "$OUT/schema.pre") -> $(schema)" test "$(schema)" = 35
expect "config value kept" "$(grep -m1 'max_turns' "$HH/config.yaml")" grep -qE 'max_turns: 77' "$HH/config.yaml"
backup_ok cutover
for d in "$HH"/pre-layer-backup/*/; do [ -f "$d/state.db" ] && sha256sum "${d%/}/state.db" > "$OUT/backup.sha" && break; done
info "launches that booted while the update was unfinished" "$(grep -c 'a source update is unfinished' "$OUT/journal-cutover.log")"

expect "wrapper file unchanged" "" sha256sum -c --quiet "$OUT/wrapper.sha"
out="$(cronenv timeout 900 /root/.local/bin/hermes --version 2>&1)"; rc=$?
expect "wrapper starts (cron environment)" "rc=$rc $(echo "$out" | head -2 | tr '\n' ' ' | cut -c1-200)" test "$rc" = 0
out="$(cronenv timeout 900 "$REPO/.venv/bin/hermes" --version 2>&1)"; rc=$?
expect "3.11 .venv entry point starts" "rc=$rc $("$REPO/.venv/bin/python" -V 2>&1) $(echo "$out" | head -1 | cut -c1-160)" test "$rc" = 0
expect "version reports the v1.1.0 release" "$(echo "$out" | grep -m1 'Hermes Agent' | cut -c1-100)" grep -q 'Hermes Agent v1\.1\.0' <<< "$out"

p="$(main_pid)"
expect "gateway unit is active and serving" "MainPID=$p NRestarts=$(n_restarts)" wait_serving 120
p="$(main_pid)"
expect "gateway process was started after the reset" "pid $CUT_OLD_PID -> $p, started at uptime $(started_at "$p")s, reset after ${CUT_UPTIME}s" \
  test "$p" != "$CUT_OLD_PID" -a "$(started_at "$p")" -gt "$CUT_UPTIME"
expect "gateway runs PM python 3.14" "$(py_of "$p") $(tr '\0' ' ' < "/proc/$p/cmdline" | cut -c1-200)" sh -c "case '$(py_of "$p")' in 3.14*) exit 0;; *) exit 1;; esac"
info "unit ExecStart after the cutover" "$(grep -m1 '^ExecStart=' "$HOME/.config/systemd/user/hermes-gateway.service")"
diff "$OUT/unit.before" "$HOME/.config/systemd/user/hermes-gateway.service" > "$OUT/unit.diff"; echo "--- unit diff"; cat "$OUT/unit.diff"
turn_checks cutover
api_turn hmig-pre-1 "HMIG-MARKER-7f3a resume an old session on the new code"; expect "a pre-cutover session resumes" "" test $? = 0
"$HERMES" plugins list < /dev/null > "$OUT/plugins.txt" 2>&1
for pl in audit_trail repo_map; do
  info "plugins list: $pl" "$(grep -E "$pl" "$OUT/plugins.txt" | tr -s ' ' | tr '|' '/' | head -1 | cut -c1-120)"
done
info "layer plugin files" "$(ls -d "$REPO"/plugins/audit_trail "$REPO"/plugins/repo_map 2>/dev/null | tr '\n' ' ')"
snapshot_state post
sessions_kept pre post
cron_kept pre post diff-cutover
cat "$OUT/jobs.post"
expect "git tree is clean after the night" "$(git -C "$REPO" status --porcelain | head -5 | tr '\n' ' ')" test -z "$(git -C "$REPO" status --porcelain)"
info "stash entries" "$(git -C "$REPO" stash list | tr '\n' ' ')"
echo "::group::errors.log"; tail -60 "$HH/logs/errors.log" | cut -c1-260; echo "::endgroup::"
snap post-cutover
exit 0
