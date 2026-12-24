#!/bin/bash
# Build the old install the way the leg's client got it, and let it live on the old fork.
. /opt/cut/h/lib.sh
G="$W/origin.git"
ref() { git --git-dir="$G" update-ref refs/heads/main "$1"; }

curl -LsSf https://astral.sh/uv/install.sh | sh > "$OUT/uv-install.log" 2>&1 || die "install uv"

configure() {
  cat > /root/.local/bin/hermes-conflict-guard.sh <<EOF
#!/bin/bash
cd $REPO || exit 0
if [ -x $REPO/scripts/check-conflict-markers.sh ]; then exec $REPO/scripts/check-conflict-markers.sh; fi
exit 0
EOF
  chmod +x /root/.local/bin/hermes-conflict-guard.sh
}

if [ "$LEG" = pull-installer ]; then
  ref "$OLD"
  git --git-dir="$G" show refs/heads/main:scripts/install.sh > "$W/install-fork.sh"
  HERMES_REPO_URL="file://$G" to 2400 bash "$W/install-fork.sh" --skip-setup < /dev/null > "$OUT/install.log" 2>&1
  rc=$?
  tail -30 "$OUT/install.log" | cut -c1-300
  [ $rc = 0 ] || die "install the current fork with scripts/install.sh" "rc=$rc"
  REPO=""
  for d in /usr/local/lib/hermes-agent "$HH/hermes-agent"; do [ -d "$d/.git" ] && REPO="$d" && break; done
  [ -n "$REPO" ] || die "find the installed checkout"
  HERMES="$(command -v hermes)"
  echo "export REPO=$REPO HERMES=$HERMES" >> "$W/env.sh"
  ok "installed with scripts/install.sh" "checkout=$REPO hermes=$HERMES"
else
  # A manual clone that is older than today's main: clone at main^, later move to main.
  ref "$PREV"
  [ "$LEG" != pull-manual ] || ref "$OLD"
  git clone -q "file://$G" "$REPO" || die "clone"
  cd "$REPO" || die "cd repo"
  "$UV" venv -q --python 3.11 .venv || die "uv venv 3.11"
  VIRTUAL_ENV="$REPO/.venv" to 1800 "$UV" pip install -e '.[all]' > "$OUT/pip-setup.log" 2>&1 || { tail -30 "$OUT/pip-setup.log"; die "uv pip install -e .[all] on the old code"; }
  cat > /root/.local/bin/hermes <<EOF
#!/bin/bash
set -u
/root/.local/bin/hermes-conflict-guard.sh || exit 78
exec $REPO/.venv/bin/hermes "\$@"
EOF
  chmod +x /root/.local/bin/hermes
  configure
  cd /root
  ok "manual clone + CPython 3.11 .venv + bash wrapper" "$("$REPO/.venv/bin/python" -V 2>&1)"
fi
sha256sum /root/.local/bin/hermes > "$OUT/wrapper.sha" 2>/dev/null

mkdir -p "$HH"
"$HERMES" --version < /dev/null 2>&1 | head -5
echo "API_SERVER_KEY=$API_KEY" >> "$HH/.env"
for kv in "model.provider custom" "model.base_url http://127.0.0.1:8099/v1" "model.default fake-model" "model.api_key dummy" "agent.max_turns 77"; do
  "$HERMES" config set $kv < /dev/null || die "config set $kv"
done

register() {
  if [ -x "$REPO/.venv/bin/python" ]; then
    HERMES_HOME=$HH "$REPO/.venv/bin/python" "$REPO/scripts/register_evolution_cron.py" > "$OUT/register-setup.log" 2>&1
  else
    local py; py="$(ls -d "$HH"/tools/python-*/bin/python3 | head -1)"
    (cd "$REPO" && HERMES_HOME=$HH "$py" -I -c "import sys,os; sys.path.insert(0,os.getcwd()); sys.argv=['scripts/register_evolution_cron.py']; import hermes_bootstrap, runpy; runpy.run_path('scripts/register_evolution_cron.py', run_name='__main__')") > "$OUT/register-setup.log" 2>&1
  fi
  local rc=$?
  tail -12 "$OUT/register-setup.log"
  expect "evolution cron jobs registered on the old code" "rc=$rc" test "$rc" = 0
}
register
"$HERMES" cron create "0 3 * * *" "hmig cron prompt" --name hmig-user-job < /dev/null || die "cron create"
"$HERMES" cron create "0 3 * * *" "hmig paused prompt" --name hmig-user-paused < /dev/null || die "cron create paused"

# Past nights before the gateway service existed: this is where the old updater builds PM's state.
case "$LEG" in cron-*|pull-server) bash "$H/night.sh" setup-unchanged ;; esac

"$HERMES" gateway install --start-now --start-on-login < /dev/null > "$OUT/gateway-install.log" 2>&1
echo "gateway install rc=$?"; tail -25 "$OUT/gateway-install.log"
wait_serving 300 || { snap setup-gateway-failed; journalctl _SYSTEMD_USER_UNIT=hermes-gateway.service --no-pager | tail -50; die "old gateway is up under systemd --user"; }

# A night that moves HEAD, on the old code: main^ -> main.
case "$LEG" in
  cron-*|pull-server) ref "$OLD"; bash "$H/night.sh" setup-moved restart-always ;;
esac
[ "$LEG" != pull-manual ] || expect "manual clone never ran hermes update: no install stamp" "" test ! -f "$REPO/install-stamp.json"
wait_serving 300 || die "old gateway serves after the old nights" "pid=$(main_pid) listener=$(listener_pid)"
expect "checkout is on old main" "$(head_sha | cut -c1-11)" test "$(head_sha)" = "$OLD"
unit="$HOME/.config/systemd/user/hermes-gateway.service"
cp "$unit" "$OUT/unit.before"; echo "--- unit on the old code"; cat "$unit"
info "old unit ExecStart" "$(grep -m1 '^ExecStart=' "$unit")"
info "old unit supervision" "$(grep -E '^(Restart|RestartSec|RestartForceExitStatus|RestartPreventExitStatus|ExecReload|WorkingDirectory)=' "$unit" | tr '\n' ' ')"
info "old gateway python" "$(py_of "$(main_pid)")"
snap old-ready
exit 0
