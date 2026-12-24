#!/bin/bash
# The old gateway checks for code skew every 5 minutes and restarts itself when HEAD moved. This puts
# that restart in its worst place, deterministically: after the reset, once the new tree's
# dependencies are committed and before the update tail has run.
export XDG_RUNTIME_DIR=/run/user/0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/0/bus
. /opt/cut/h/lib.sh
(cd "$REPO" && HERMES_HOME=$HH "$REPO/.venv/bin/python" -I -c 'import sys; sys.path.insert(0, "."); from pathlib import Path; from hermes_cli import venv_sync; venv_sync._sync_source_dependencies(Path.cwd(), arm=True)')
echo "rc[skew-sync]=$?"
systemctl --user restart hermes-gateway; echo "rc[skew-restart]=$?"
wait_serving 420; echo "rc[skew-serving]=$?"
snap race-after-gateway-restart
