#!/bin/bash
. /opt/cut/h/lib.sh
backup_now() { ls "$HH/pre-layer-backup" 2>/dev/null | tr '\n' ' '; }
later() {  # later LABEL PREVIOUS [restart-always]
  local label="$1" prev="$2" before_backup before_stash log
  before_backup="$(backup_now)"; before_stash="$(git -C "$REPO" stash list | wc -l)"
  bash "$H/night.sh" "$label" ${3:-}
  log="$OUT/night-$label.log"
  expect "[$label] update exit 0 and already up to date" "$(grep -m1 -E '✓ (Already up to date|Up to date with)' "$log")" \
    sh -c "grep -q '^rc\[update\]=0' '$log' && grep -q '✓ Already up to date!' '$log'"
  expect "[$label] nothing was migrated or synced again" "$(grep -m3 -E 'completing source-update|finishing an interrupted|preparing dependencies|pre-layer state|Migrat|⚠' "$log" | tr '\n' ';' | tr '|' '/' | cut -c1-300)" \
    sh -c "! grep -qE 'completing source-update|finishing an interrupted|pre-layer state|Evolution layer' '$log'"
  expect "[$label] config/schema stay 61/35" "$(cfg_version)/$(schema)" test "$(cfg_version)/$(schema)" = 61/35
  expect "[$label] pre-layer-backup unchanged" "$(backup_now)" test "$(backup_now)" = "$before_backup"
  [ -f "$OUT/backup.sha" ] && expect "[$label] pre-layer state.db untouched" "" sha256sum -c --quiet "$OUT/backup.sha"
  expect "[$label] no new stash entry" "" test "$(git -C "$REPO" stash list | wc -l)" = "$before_stash"
  expect "[$label] gateway serving" "MainPID=$(main_pid) NRestarts=$(n_restarts)" wait_serving 240
  turn_checks "$label"
  snapshot_state "$label"
  cron_kept "$prev" "$label"
  sessions_kept "$prev" "$label"
}
later night2 post
later night3 night2 restart-always
expect "[night3] gateway restart exit 0" "" grep -q '^rc\[gateway-restart\]=0' "$OUT/night-night3.log"
exit 0
