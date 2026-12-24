#!/usr/bin/env bash
# install_auto_update.sh — schedule the official `hermes update` to run daily.
#
# The install's git `origin` must point at this fork, or the update pulls the
# wrong repository (upgrade.sh sets that; see docs/evolution-cutover.md).
#
# Usage:
#   scripts/install_auto_update.sh                       # install (daily 04:17)
#   AUTO_UPDATE_SCHEDULE="30 5 * * *" scripts/install_auto_update.sh
#   scripts/install_auto_update.sh --remove
#
# Windows has no cron: use Task Scheduler (docs/evolution-cutover.md).

set -euo pipefail

MARKER="hermes-evolution-auto-update"
# Off-zero minute on purpose (avoid the :00 thundering herd).
SCHEDULE="${AUTO_UPDATE_SCHEDULE:-17 4 * * *}"
HOME_DIR="${HERMES_HOME:-$HOME/.hermes}"
LOG="$HOME_DIR/logs/auto-update.log"

if ! command -v crontab >/dev/null 2>&1; then
    echo "❌ 'crontab' not found." >&2
    echo "   Windows: use Task Scheduler to run 'hermes update --yes' daily." >&2
    exit 1
fi

# Every entry except ours (an empty crontab is not an error).
KEPT="$(crontab -l 2>/dev/null | grep -v "$MARKER" || true)"

if [ "${1:-}" = "--remove" ]; then
    if [ -n "$KEPT" ]; then
        printf '%s\n' "$KEPT" | crontab -
    else
        crontab -r 2>/dev/null || true
    fi
    echo "✅ Removed the Hermes Evolution auto-update cron entry."
    exit 0
fi

HERMES_BIN="$(command -v hermes || true)"
[ -n "$HERMES_BIN" ] || HERMES_BIN="$HOME/.local/bin/hermes"
if [ ! -x "$HERMES_BIN" ]; then
    echo "❌ 'hermes' not found. Install it first (docs/evolution-cutover.md)." >&2
    exit 1
fi

mkdir -p "$(dirname "$LOG")"

# cron starts with a bare environment: a non-default data directory must be named.
ENTRY="'$HERMES_BIN' update --yes >> '$LOG' 2>&1"
if [ "$HOME_DIR" != "$HOME/.hermes" ]; then
    ENTRY="HERMES_HOME='$HOME_DIR' $ENTRY"
fi
ENTRY="$SCHEDULE $ENTRY  # $MARKER"

if [ -n "$KEPT" ]; then
    printf '%s\n%s\n' "$KEPT" "$ENTRY" | crontab -
else
    printf '%s\n' "$ENTRY" | crontab -
fi

echo "✅ Scheduled daily 'hermes update --yes':"
echo "   $ENTRY"
echo "📂 Log:     $LOG"
echo "🧪 Preview: hermes update --check"
echo "🗑  Remove:  $0 --remove"
