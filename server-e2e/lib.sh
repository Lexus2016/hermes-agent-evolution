# Shared helpers; sourced by every step.
set +e +o pipefail
W=/opt/cut; H=$W/h; OUT=$W/out; HH=/root/.hermes; REPO=/root/hermes-agent-evolution
HERMES=/root/.local/bin/hermes; UV=/root/.local/bin/uv
export GIT_AUTHOR_NAME=hmig GIT_AUTHOR_EMAIL=hmig@example.invalid GIT_COMMITTER_NAME=hmig GIT_COMMITTER_EMAIL=hmig@example.invalid
[ -f "$W/env.sh" ] && . "$W/env.sh"
cd /root || exit 1

ok() { echo "PASS|$1|${2:-}" >> "$OUT/results"; echo "PASS: $1 ${2:-}"; }
no() { echo "FAIL|$1|${2:-}" >> "$OUT/results"; echo "::error title=FAIL $1::${2:-}"; }
info() { echo "INFO|$1|${2:-}" >> "$OUT/results"; echo "INFO: $1 ${2:-}"; }
expect() { local name="$1" detail="$2"; shift 2; if "$@"; then ok "$name" "$detail"; else no "$name" "$detail"; fi; }
die() { no "$1" "${2:-}"; exit 1; }
# A command the way root's crontab sees the world.
cronenv() { env -i HOME=/root LOGNAME=root USER=root SHELL=/bin/sh PATH=/usr/bin:/bin "$@"; }
to() { timeout "$@"; }

cfg_version() { grep -m1 -E '^_config_version' "${1:-$HH/config.yaml}" 2>/dev/null | tr -d ' ' | cut -d: -f2; }
schema() { python3 -I "$H/ro.py" schema "${1:-$HH/state.db}" 2>/dev/null; }
head_sha() { git -C "$REPO" rev-parse HEAD; }
main_pid() { systemctl --user show hermes-gateway -p MainPID --value 2>/dev/null; }
n_restarts() { systemctl --user show hermes-gateway -p NRestarts --value 2>/dev/null; }
listener_pid() { lsof -nP -iTCP:8642 -sTCP:LISTEN -t 2>/dev/null | head -1; }
healthy() { curl -sf -m 2 http://127.0.0.1:8642/health >/dev/null; }
py_of() { local p="$1"; [ -n "$p" ] && [ "$p" != 0 ] && "$(readlink "/proc/$p/exe")" -I -c 'import platform;print(platform.python_version())' 2>/dev/null; }
# Seconds since boot at which a pid started; comparable with /proc/uptime.
started_at() { awk -v t="$(getconf CLK_TCK)" '{sub(/^.*\) /,"");print int($20/t)}' "/proc/$1/stat" 2>/dev/null; }
uptime_s() { cut -d. -f1 /proc/uptime; }
# wait_serving SECONDS: the unit's main process owns the API port and answers.
wait_serving() {
  local end=$((SECONDS + $1)) p
  while [ $SECONDS -lt $end ]; do
    p="$(main_pid)"
    if [ -n "$p" ] && [ "$p" != 0 ] && healthy && [ "$(listener_pid)" = "$p" ]; then return 0; fi
    sleep 3
  done
  return 1
}
audit_file="$HH/logs/audit-trail.jsonl"
count() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }
api_turn() {  # api_turn SESSION_ID TEXT
  python3 -c 'import json,sys;print(json.dumps({"model":"hermes-agent","messages":[{"role":"user","content":sys.argv[1]}]}))' "$2" > "$W/body.json"
  curl -sS -m 300 http://127.0.0.1:8642/v1/chat/completions -H "Authorization: Bearer $API_KEY" \
    -H "Content-Type: application/json" -H "X-Hermes-Session-Id: $1" --data @"$W/body.json" > "$W/turn.json"
  grep -q HMIG-FAKE-REPLY "$W/turn.json" || { echo "turn $1 failed:"; head -c 1500 "$W/turn.json"; echo; return 1; }
}
probe() {  # probe LABEL: tool turns through the running gateway, result in $OUT/probe-LABEL
  local a q r
  a="$(count "$audit_file")"; q="$(count "$W/requests.jsonl")"; r="$(count "$W/tool_results.jsonl")"
  api_turn "probe-$1-read" "HMIG-MARKER-7f3a CALL_READ $W/sample/mod.py"; echo "TURN_READ=$?" > "$OUT/probe-$1"
  api_turn "probe-$1-map" "CALL_REPO_MAP $W/sample"; echo "TURN_MAP=$?" >> "$OUT/probe-$1"
  api_turn "probe-$1-search" "CALL_SEARCH repo"; echo "TURN_SEARCH=$?" >> "$OUT/probe-$1"
  python3 -I "$H/probe.py" "$W" "$audit_file" "$a" "$q" "$r" >> "$OUT/probe-$1"
  echo "--- probe $1"; cat "$OUT/probe-$1"
}
has() { grep -qx "$2" "$OUT/probe-$1"; }
turn_checks() {  # turn_checks LABEL
  probe "$1"
  expect "[$1] a real turn with a tool call is served" "read_file result reached the model" has "$1" READ_OK=yes
  expect "[$1] audit_trail records the turn" "" has "$1" AUDIT_READ=yes
  expect "[$1] repo_map executes in the gateway" "$(grep REPO_MAP_RESULT "$OUT/probe-$1" | cut -c17-160)" has "$1" REPO_MAP_OK=yes
}
snap() { LEG="$LEG" bash "$H/snap.sh" "$@"; }
# backup_ok LABEL: a copy of the state as it was right before the cutover, not an older night's.
backup_ok() {
  local d b="" missing
  for d in "$HH"/pre-layer-backup/*/; do [ -f "$d/state.db" ] && b="${d%/}" && break; done
  if [ -z "$b" ]; then no "[$1] pre-layer backup exists" "no copy with a state.db"; return; fi
  expect "[$1] pre-layer backup holds config 56 / schema 34" "$(basename "$b"): $(cfg_version "$b/config.yaml")/$(schema "$b/state.db")" \
    test "$(cfg_version "$b/config.yaml")/$(schema "$b/state.db")" = "$(cat "$OUT/cfg.pre")/$(cat "$OUT/schema.pre")"
  missing="$(LC_ALL=C comm -23 <(LC_ALL=C sort "$OUT/sessions.pre") <(python3 -I "$H/ro.py" sessions "$b/state.db" | LC_ALL=C sort) | tr '\n' ' ')"
  expect "[$1] pre-layer backup holds every session that existed before the cutover" "$(basename "$b"); missing: ${missing:-none}" test -z "$missing"
}
snapshot_state() {  # snapshot_state LABEL
  python3 -I "$H/ro.py" sessions "$HH/state.db" > "$OUT/sessions.$1"
  python3 -I "$H/ro.py" markers "$HH/state.db" > "$OUT/markers.$1"
  python3 -I "$H/cron.py" list "$HH/cron/jobs.json" > "$OUT/jobs.$1"
  cp "$HH/cron/jobs.json" "$OUT/jobs.$1.json"
}
sessions_kept() {  # sessions_kept BEFORE AFTER
  local missing; missing="$(comm -23 "$OUT/sessions.$1" "$OUT/sessions.$2")"
  expect "sessions kept ($1 -> $2)" "$(wc -l < "$OUT/sessions.$1" | tr -d ' ') sessions; missing: ${missing:-none}" test -z "$missing"
  expect "marker messages kept ($1 -> $2)" "$(cat "$OUT/markers.$1") -> $(cat "$OUT/markers.$2")" test "$(cat "$OUT/markers.$2")" -ge "$(cat "$OUT/markers.$1")"
  expect "state.db integrity ($2)" "" test "$(python3 -I "$H/ro.py" integrity "$HH/state.db")" = ok
}
cron_kept() {  # cron_kept BEFORE AFTER [diff-cutover]
  python3 -I "$H/cron.py" "${3:-diff}" "$OUT/jobs.$1.json" "$OUT/jobs.$2.json" > "$OUT/cron.diff.$1-$2"
  local rc=$?
  cat "$OUT/cron.diff.$1-$2"
  expect "cron jobs and their enabled/paused state unchanged ($1 -> $2)" "$(grep -E '^(counts|added|changed|missing|duplicates)' "$OUT/cron.diff.$1-$2" | tr '\n' ' ' | tr '|' '/')" test "$rc" = 0
}
