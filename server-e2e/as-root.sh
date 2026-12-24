#!/bin/bash
# usage: as-root.sh LEG GITHUB_REPOSITORY script -- the environment of an interactive root SSH login.
exec env -i HOME=/root USER=root LOGNAME=root SHELL=/bin/bash LANG=en_US.UTF-8 TERM=dumb \
  PATH=/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  XDG_RUNTIME_DIR=/run/user/0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/0/bus \
  LEG="$1" GITHUB_REPOSITORY="$2" bash "/opt/cut/h/$3"
