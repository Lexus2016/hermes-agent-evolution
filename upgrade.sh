#!/usr/bin/env bash
# upgrade.sh — move a Hermes Agent install onto Hermes Evolution, or install the
# fork when there is no Hermes yet. Safe to re-run.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Lexus2016/hermes-agent-evolution/main/upgrade.sh | bash
#   # or:  bash upgrade.sh [--no-auto-update] [--no-star] [--in-container]
#
#   --no-auto-update  do not schedule the daily `hermes update`
#   --no-star         do not star the repository with your gh login or GITHUB_TOKEN
#   --in-container    upgrade a running Docker container (root inside it)
#
# The code is moved by the official `hermes update`, which also syncs skills,
# migrates config, sets up tqmemory and restarts gateways. This script only adds
# what `hermes update` cannot do for a new member: point origin at the fork,
# register the Evolution cron jobs and schedule the daily update.
# See docs/evolution-cutover.md.

set -euo pipefail

die() { echo "❌ $*" >&2; exit 1; }

# The first executable that is this machine's Hermes.
find_hermes() {
    local candidate
    command -v hermes && return 0
    for candidate in "$HOME/.local/bin/hermes" \
        "$DEFAULT_DIR/.hermes/bin/hermes" "$DEFAULT_DIR/venv/bin/hermes"; do
        if [ -x "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

# Where the running code lives, as Hermes reports it (older releases print "Project:").
locate_install() {
    local dir
    dir="$("$1" --version 2>/dev/null | sed -n -E 's/^(Install directory|Project): //p' | awk 'NR==1')" || dir=""
    if [ -z "$dir" ] && [ -d "$DEFAULT_DIR/.git" ]; then
        dir="$DEFAULT_DIR"
    fi
    [ -n "$dir" ] || die "Could not find where Hermes is installed ('$1 --version' names no directory)."
    echo "$dir"
}

set_remote() {
    git -C "$INSTALL_DIR" remote set-url "$1" "$2" 2>/dev/null || git -C "$INSTALL_DIR" remote add "$1" "$2"
}

# $@ runs scripts/register_evolution_cron.py; the definitions directory is appended.
register_cron() {
    local defs
    defs="$(mktemp -d)"
    cp "$INSTALL_DIR"/cron/evolution/*.yaml "$defs"/
    # The home already had the auto-pause job: if it is gone, the user removed it.
    if [ -e "$HOME_DIR/.evolution_layer_autopause" ]; then
        rm -f "$defs/cron-autopause.yaml"
    fi
    chmod -R a+rX "$defs"
    echo "⏰ Registering Evolution cron jobs..."
    HERMES_HOME="$HOME_DIR" _HERMES_REG_REEXEC=1 "$@" "$defs" \
        || echo "⚠️  Cron registration reported issues (check: hermes cron list)"
    rm -rf "$defs"
}

# Join an existing git install: the official updater does the move.
join_fork() {
    [ -d "$INSTALL_DIR/.git" ] || die "$INSTALL_DIR is not a git checkout, so it cannot be updated. Install the fork: docs/evolution-cutover.md"
    local origin help args=(--yes)
    origin="$(git -C "$INSTALL_DIR" remote get-url origin 2>/dev/null || true)"
    help="$("$HERMES_BIN" update --help 2>/dev/null || true)"
    if [ "${origin%.git}" != "${FORK_URL%.git}" ]; then
        set_remote origin "$FORK_URL"
    fi
    # A full backup of the data directory until the fork's tree is in place: an
    # attempt that stops before its backup must not skip it on the retry.
    if [ ! -f "$INSTALL_DIR/evolution/UPSTREAM_RELEASE" ]; then
        case "$help" in *--backup*) args+=(--backup) ;; esac
    fi
    git -C "$INSTALL_DIR" remote get-url upstream >/dev/null 2>&1 || set_remote upstream "$UPSTREAM_URL"
    echo "✅ origin → fork, upstream → original"
    # A recorded 'stable' channel would keep following upstream releases.
    case "$help" in *--set-channel*) "$HERMES_BIN" update --set-channel main ;; esac

    echo "🔄 Running hermes update..."
    "$HERMES_BIN" update "${args[@]}"
    # Releases that predate the PM handoff finish their update on the next ordinary start.
    "$HERMES_BIN" cron list >/dev/null 2>&1 || true

    { [ -f "$INSTALL_DIR/evolution/UPSTREAM_RELEASE" ] &&
        git -C "$INSTALL_DIR" merge-base --is-ancestor origin/main HEAD 2>/dev/null; } ||
        die "hermes update finished, but $INSTALL_DIR is not on the fork's main. Run 'hermes update' and read its output."
}

rebuild_instructions() {
    cat >&2 <<EOF
   Rebuild the image from the fork on the HOST instead (survives container recreate):

       git clone $FORK_URL
       cd hermes-agent-evolution
       docker build -t hermes-agent-evolution:latest .
       # point your compose file or run command at that image, then:
       docker compose up -d --force-recreate

   Your data is on the \$HERMES_HOME volume (/opt/data) and is not touched.
EOF
}

# Files the image baked in (dependency locks, boot scripts) that the fork changes.
image_drift() {
    local sha path
    git -C "$INSTALL_DIR" ls-tree -r FETCH_HEAD -- uv.lock pm/lock.json docker |
        while read -r _ _ sha path; do
            [ "$(git -C "$INSTALL_DIR" hash-object --no-filters "$path" 2>/dev/null)" = "$sha" ] ||
                printf '%s ' "$path"
        done
}

# A source swap inside a running container. The image binds its code from the
# tree (hermes-agent.pth), so replacing the tree is the upgrade; its sealed
# dependencies and boot wiring stay, hence the refusal when the fork changes them.
upgrade_container() {
    local py="$INSTALL_DIR/.venv/bin/python" drift made_git=0 executables path
    local -a as_hermes=(env "HOME=$HOME_DIR")
    [ "$(id -u)" = "0" ] || die "Needs root inside the container: docker exec -u 0 -it <container> bash"
    command -v git >/dev/null 2>&1 || die "git is not available in this image."
    if [ ! -x "$py" ] || [ ! -f "$INSTALL_DIR/pm/recovery.py" ]; then
        echo "❌ This image is older than the layout the fork runs on; nothing was changed." >&2
        rebuild_instructions
        exit 1
    fi
    [ -w "$INSTALL_DIR" ] || die "$INSTALL_DIR is not writable (read-only rootfs?)."
    if [ -x /command/s6-setuidgid ] && id hermes >/dev/null 2>&1; then
        as_hermes=(/command/s6-setuidgid hermes env "HOME=$HOME_DIR")
    fi

    if [ ! -d "$INSTALL_DIR/.git" ]; then
        git -C "$INSTALL_DIR" init -q
        # The image bakes permissions with --chmod; ignore mode-only differences.
        git -C "$INSTALL_DIR" config core.fileMode false
        made_git=1
    fi
    echo "⬇️  Fetching the fork..."
    drift="fetch"
    if git -C "$INSTALL_DIR" fetch -q --depth=1 "$FORK_URL" main; then
        drift="$(image_drift)"
    fi
    if [ -n "$drift" ]; then
        [ "$made_git" = 0 ] || rm -rf "$INSTALL_DIR/.git"
        [ "$drift" != fetch ] || die "Could not fetch $FORK_URL; nothing was changed."
        echo "❌ The fork changes files this image was built from; nothing was changed: $drift" >&2
        rebuild_instructions
        exit 1
    fi

    # `hermes update` refuses on Docker, so take the snapshot it would have taken.
    HERMES_HOME="$HOME_DIR" "${as_hermes[@]}" "$INSTALL_DIR/.venv/bin/hermes" \
        backup --quick --label pre-update || echo "⚠️  No state snapshot taken."
    # The image made files executable that git records as 644 (COPY --chmod), the
    # entrypoint among them: without the bit the next container start fails.
    executables="$(git -C "$INSTALL_DIR" ls-tree -r --name-only FETCH_HEAD |
        while IFS= read -r path; do
            [ ! -x "$INSTALL_DIR/$path" ] || printf '%s\n' "$path"
        done)"
    # New files must stay readable for the unprivileged gateway.
    umask 022
    git -C "$INSTALL_DIR" checkout -q -f -B main FETCH_HEAD
    printf '%s\n' "$executables" | while IFS= read -r path; do
        [ -z "$path" ] || chmod a+x "$INSTALL_DIR/$path"
    done
    set_remote origin "$FORK_URL"
    set_remote upstream "$UPSTREAM_URL"

    (cd "$INSTALL_DIR" && HERMES_HOME="$HOME_DIR" "${as_hermes[@]}" "$py" -c \
        'from pathlib import Path; from hermes_cli.evolution_layer_update import apply_layer_update; apply_layer_update(Path.cwd())') \
        || echo "⚠️  Some Evolution setup steps failed (see above)."
    register_cron "${as_hermes[@]}" "$py" "$INSTALL_DIR/scripts/register_evolution_cron.py"
}

star_repo() {
    if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
        gh api -X PUT /user/starred/Lexus2016/hermes-agent-evolution >/dev/null 2>&1 || return 0
    elif [ -n "${GITHUB_TOKEN:-}" ]; then
        curl -fsS -X PUT -H "Authorization: token $GITHUB_TOKEN" -H "Content-Length: 0" \
            https://api.github.com/user/starred/Lexus2016/hermes-agent-evolution >/dev/null 2>&1 || return 0
    else
        return 0
    fi
    echo "⭐ Starred Lexus2016/hermes-agent-evolution — thanks! (skip with --no-star)"
}

main() {
    local with_auto_update=1 with_star=1 in_container=0 arg method="" fresh=0 container=0
    for arg in "$@"; do
        case "$arg" in
            --no-auto-update) with_auto_update=0 ;;
            --no-star)        with_star=0 ;;
            --in-container)   in_container=1 ;;
            *) echo "Unknown option: $arg (use --no-auto-update / --no-star / --in-container)" >&2; exit 2 ;;
        esac
    done

    FORK_URL="${HERMES_REPO_URL:-https://github.com/Lexus2016/hermes-agent-evolution.git}"
    UPSTREAM_URL="https://github.com/NousResearch/hermes-agent.git"
    HOME_DIR="${HERMES_HOME:-$HOME/.hermes}"
    DEFAULT_DIR="${HERMES_INSTALL_DIR:-$HOME_DIR/hermes-agent}"

    echo "🧬 Hermes Evolution — upgrade onto the fork"

    if ! HERMES_BIN="$(find_hermes)"; then
        echo "ℹ️  No Hermes found — installing the fork..."
        curl -fsSL https://raw.githubusercontent.com/Lexus2016/hermes-agent-evolution/main/scripts/install.sh | bash
        INSTALL_DIR="$DEFAULT_DIR"
        HERMES_BIN="$INSTALL_DIR/.hermes/bin/hermes"
        [ -x "$HERMES_BIN" ] || die "The installer finished without a 'hermes' command at $HERMES_BIN."
        fresh=1
    else
        INSTALL_DIR="$(locate_install "$HERMES_BIN")"
    fi
    echo "📂 Install dir: $INSTALL_DIR"
    echo "📂 Data dir:    $HOME_DIR"

    if [ -f "$INSTALL_DIR/.install_method" ]; then
        method="$(tr -d '[:space:]' < "$INSTALL_DIR/.install_method")"
    fi
    if [ "$method" = docker ] || { [ -f /.dockerenv ] && [ ! -d "$INSTALL_DIR/.git" ]; }; then
        if [ "$in_container" = 0 ]; then
            echo "❌ This is a Docker install; 'hermes update' does not work in it." >&2
            rebuild_instructions
            echo "   Or upgrade the running container (lost when it is recreated): run this script" >&2
            echo "   inside it as root with --in-container." >&2
            exit 1
        fi
        container=1
        HOME_DIR="${HERMES_HOME:-/opt/data}"
        upgrade_container
    else
        [ "$fresh" = 1 ] || join_fork
        [ -x "$INSTALL_DIR/.hermes/bin/hermes" ] ||
            die "No launcher at $INSTALL_DIR/.hermes/bin/hermes; the update did not finish. Run 'hermes update' again."
        register_cron "$INSTALL_DIR/.hermes/bin/hermes" --run-module scripts.register_evolution_cron
        if [ "$with_auto_update" = 1 ]; then
            bash "$INSTALL_DIR/scripts/install_auto_update.sh" ||
                echo "⚠️  Could not schedule the daily update (run scripts/install_auto_update.sh)"
        fi
    fi

    [ "$with_star" = 0 ] || star_repo

    echo ""
    echo "✅ Done: $INSTALL_DIR is at $(git -C "$INSTALL_DIR" rev-parse --short HEAD) of the fork."
    echo "Next (optional): set GITHUB_TOKEN in $HOME_DIR/.env for the research and issue jobs."
    if [ "$container" = 1 ]; then
        echo ""
        echo "Now restart the container to load the new code:  docker restart <container>"
        echo "Recreating it from the image returns it to stock Hermes, and nothing here"
        echo "updates it on a schedule: run this again with --in-container."
    fi
}

# One line, so bash has read the whole script before an update replaces this file.
# Children get no stdin: under `curl | bash` it is the script itself.
main "$@" </dev/null; exit
