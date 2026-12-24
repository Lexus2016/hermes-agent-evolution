#!/bin/bash
. /opt/cut/h/lib.sh
wait_serving 120 || die "old gateway serving before seeding"
api_turn hmig-pre-1 "HMIG-MARKER-7f3a first question on the old code"; expect "turn 1 on the old code" "" test $? = 0
api_turn hmig-pre-2 "HMIG-MARKER-7f3a second question on the old code"; expect "turn 2 on the old code" "" test $? = 0
probe baseline
expect "baseline: tool turn and repo_map on the old code" "" has baseline REPO_MAP_OK=yes

# Paused states that must survive the cutover.
"$HERMES" cron pause hmig-user-paused < /dev/null
"$HERMES" cron pause evolution-research < /dev/null
"$HERMES" cron list --all < /dev/null > "$OUT/cron-list.old" 2>&1
snapshot_state pre
cat "$OUT/jobs.pre"
expect "evolution-implementation and evolution-integration are enabled (as on the server)" \
  "$(grep -E '^evolution-(implementation|integration) ' "$OUT/jobs.pre" | tr '\n' ' ')" \
  test "$(grep -cE '^evolution-(implementation|integration) enabled=True paused=False' "$OUT/jobs.pre")" = 2
expect "two jobs are paused by the user" "$(grep 'paused=True' "$OUT/jobs.pre" | cut -d' ' -f1 | tr '\n' ' ')" \
  test "$(grep -c 'paused=True' "$OUT/jobs.pre")" -ge 2
echo "$(cfg_version)" > "$OUT/cfg.pre"; schema > "$OUT/schema.pre"
info "state before the cutover" "config=$(cat "$OUT/cfg.pre") schema=$(cat "$OUT/schema.pre") jobs=$(wc -l < "$OUT/jobs.pre" | tr -d ' ')"
expect "old state is config 56 / schema 34" "" test "$(cat "$OUT/cfg.pre")/$(cat "$OUT/schema.pre")" = 56/34
snap pre-cutover
exit 0
