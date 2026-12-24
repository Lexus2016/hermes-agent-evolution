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
  # The server's clone and .venv are older than PM: on today's main every dependency is marked
  # python >= 3.14, so `uv pip install -e .[all]` into a fresh 3.11 .venv installs nothing and the CLI
  # dies on `import ruamel`. Clone at the last pre-PM main, then let the nightly script bring it here.
  git --git-dir="$G" cat-file -e "$PREPM:pm/__init__.py" 2>/dev/null && die "PREPM predates PM"
  ref "$PREPM"
  git clone -q "file://$G" "$REPO" || die "clone"
  cd "$REPO" || die "cd repo"
  # The server prints "Already up to date!", which a fork only says after comparing an upstream remote.
  git remote add upstream https://github.com/NousResearch/hermes-agent.git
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

gateway_install() {
  "$HERMES" gateway install "$@" --start-now --start-on-login < /dev/null > "$OUT/gateway-install.log" 2>&1
  echo "gateway install $* rc=$?"; tail -25 "$OUT/gateway-install.log"
}
gateway_up() {
  wait_serving 300 || { snap "setup-gateway-failed-$1"; journalctl _SYSTEMD_USER_UNIT=hermes-gateway.service --no-pager | tail -50; die "gateway is up under systemd --user ($1)"; }
}
gateway_install
gateway_up first
case "$LEG" in
  cron-*|pull-server|pull-nostamp)
    # The server's history: nights of the same script, on the fork as it was then.
    snap pre-pm
    ref "$PREV"; bash "$H/night.sh" history-to-prev
    ref "$OLD"; bash "$H/night.sh" history-to-old
    bash "$H/night.sh" history-unchanged
    info "rc of the history nights" "$(grep -hE '^rc\[(update|pip|register|gateway-restart)\]' "$OUT"/night-history-*.log | tr '\n' ' ')"
    expect "the old server says Already up to date on a quiet night" "" grep -q '✓ Already up to date!' "$OUT/night-history-unchanged.log"
    if ! grep -q '^ExecStart="/root/hermes-agent-evolution/.hermes/bin/hermes" "gateway" "run"' "$HOME/.config/systemd/user/hermes-gateway.service"; then
      info "unit ExecStart after the history nights differs from the server, regenerating" "$(grep -m1 '^ExecStart=' "$HOME/.config/systemd/user/hermes-gateway.service")"
      gateway_install --force
    fi
    gateway_up after-history
    expect "old unit has the server's ExecStart" "$(grep -m1 '^ExecStart=' "$HOME/.config/systemd/user/hermes-gateway.service")" \
      grep -q '^ExecStart="/root/hermes-agent-evolution/.hermes/bin/hermes" "gateway" "run"' "$HOME/.config/systemd/user/hermes-gateway.service" ;;
esac
wait_serving 300 || die "old gateway serves after the old nights" "pid=$(main_pid) listener=$(listener_pid)"
expect "checkout is on old main" "$(head_sha | cut -c1-11)" test "$(head_sha)" = "$OLD"
unit="$HOME/.config/systemd/user/hermes-gateway.service"
cp "$unit" "$OUT/unit.before"; echo "--- unit on the old code"; cat "$unit"
info "old unit ExecStart" "$(grep -m1 '^ExecStart=' "$unit")"
info "old unit supervision" "$(grep -E '^(Restart|RestartSec|RestartForceExitStatus|RestartPreventExitStatus|ExecReload|WorkingDirectory)=' "$unit" | tr '\n' ' ')"
info "old gateway python" "$(py_of "$(main_pid)")"
snap old-ready
exit 0
