# Cutover: Hermes Evolution on upstream v1.1.0

The fork's `main` becomes upstream `v1.1.0` plus the Evolution layer. It replaces the old tree
(a continuously synced upstream `main` plus the layer).

**Requirement for the cutover itself:** one commit with the layer's tree and **both** parents, the
previous `main` and the layer tip:

```bash
git commit-tree '<layer-tip>^{tree}' -p <previous-main> -p <layer-tip> -m "cutover"
```

The first parent lets `hermes update` move clients along normally; without the second, the `v1.1.0` tag
is not an ancestor of `main` and the next release merge starts from an old base. Deliver it by a pull
request merged with a merge commit, or a fast-forward push. Never force-push or squash it. Write down the
previous `main` commit; rollback needs it.

## What changes for a client

- The install updates from the fork's `main`. Upstream releases arrive when they are merged into the
  fork, not when NousResearch publishes them.
- `hermes --version` shows `v1.1.0`, or `v1.1.0+<commits>.g<sha>` on a checkout that has the upstream tags.
- A source install already on the fork runs nothing: the next `hermes update` moves it (Docker: see below).
- The configuration schema moves from 56 (old fork) to 61; `hermes update` migrates it.
- After an update that moves the code, the layer:
  - copies the pre-update state snapshot of each profile to `pre-layer-backup/` (once);
  - installs and registers Turbo-Quant Memory (opt out: `HERMES_NO_TQMEMORY=1`, or
    `memory.tqmemory_autoinstall: false` in `config.yaml`);
  - adds the `evolution-cron-autopause` job to every profile that has a cron job;
  - reconciles Evolution cron jobs in profiles that already have `evolution-*` jobs, and pauses the
    removed `evolution-upstream-sync` job.
- Jobs that need GitHub push access are not registered without an authenticated `gh`.
- The update also installs upstream's default catalog plugins into the profile.

## What was exercised

In Linux containers, against a local git copy of the fork:

- joining from a stock upstream `v1.1.0` install;
- the in-place upgrade of the published `v1.1.0` image, with restarts;
- `hermes update` from the old fork tree (`65a5815e64`) to a cutover commit and on to a rollback commit
  (the version stayed `1.1.0`), then restoring the pre-layer snapshot (configuration back to 56).

Not exercised: macOS, Windows, real GitHub remotes, a rebuilt fork image, a fresh install through
`upgrade.sh`, joining from a release older than `v1.1.0`, a real crontab, a running gateway, named
profiles, data with real sessions, and the interactive `/backup snapshot restore` (the function it calls
was run directly).

## Is this install on the fork?

```bash
hermes --version                              # prints "Install directory: <dir>"
git -C "<dir>" remote -v                      # origin must be github.com/Lexus2016/hermes-agent-evolution
cat "<dir>/evolution/UPSTREAM_RELEASE"        # 1.1.0
```

## Install from the fork

### Linux and macOS

New machine, or an existing upstream install (same command, safe to re-run):

```bash
curl -fsSL https://raw.githubusercontent.com/Lexus2016/hermes-agent-evolution/main/upgrade.sh | bash
```

It installs the fork or points the existing checkout at it, runs `hermes update`, registers the
Evolution cron jobs and schedules a daily update (`--no-auto-update` skips that, `--no-star` skips
starring the repository). Joining takes a full data backup into `backups/`.

The installer alone clones the fork by default. It registers no Evolution cron jobs:

```bash
curl -fsSL https://raw.githubusercontent.com/Lexus2016/hermes-agent-evolution/main/scripts/install.sh | bash
hermes --run-module scripts.register_evolution_cron
```

`HERMES_REPO_URL` names another source (a mirror, or the fork when you use upstream's installer). In a
piped command it belongs to `bash`, not to `curl`:

```bash
curl -fsSL https://hermes-agent.nousresearch.com/install.sh |
    HERMES_REPO_URL=https://github.com/Lexus2016/hermes-agent-evolution.git bash
```

### Windows (PowerShell)

`upgrade.sh` does not support Windows. New install:

```powershell
iex (irm https://raw.githubusercontent.com/Lexus2016/hermes-agent-evolution/main/scripts/install.ps1)
hermes --run-module scripts.register_evolution_cron
```

`$env:HERMES_REPO_URL = "<url>"` before `iex` names another source.

Existing upstream install (the default directory is shown; use the one `hermes --version` prints):

```powershell
$dir = "$env:LOCALAPPDATA\hermes\hermes-agent"
git -C $dir remote set-url origin https://github.com/Lexus2016/hermes-agent-evolution.git
hermes update --set-channel main   # a stable-channel install would keep following upstream releases
hermes update --yes --backup
hermes --run-module scripts.register_evolution_cron
schtasks /Create /SC DAILY /ST 04:17 /TN HermesEvolutionUpdate /TR "hermes update --yes" /F
```

### Docker

`hermes update` refuses to run in the image. Either build the image from the fork on the host
(survives container recreation):

```bash
git clone https://github.com/Lexus2016/hermes-agent-evolution.git
cd hermes-agent-evolution
docker build -t hermes-agent-evolution:latest .
docker compose up -d --force-recreate    # after pointing compose at that image
```

or upgrade a running container, then restart it:

```bash
docker exec -u 0 <container> bash -c \
    'curl -fsSL https://raw.githubusercontent.com/Lexus2016/hermes-agent-evolution/main/upgrade.sh | bash -s -- --in-container'
docker restart <container>
```

- The in-place change lives in the container's writable layer. Recreating the container removes it.
- The script changes nothing and asks for a rebuild when `uv.lock`, `pm/lock.json` or `docker/`
  differ from the image, or the image predates the `pm/` layout. That includes containers upgraded in
  place by the old `upgrade.sh`.
- `hermes --version` keeps showing the image's build commit; `git -C /opt/hermes rev-parse HEAD`
  shows the running code.

## Rollback

A rollback is a new commit on `main` that carries the old tree. Do it in a fresh clone
(`read-tree --reset` discards local changes):

```bash
git clone https://github.com/Lexus2016/hermes-agent-evolution.git rollback && cd rollback
git switch -c rollback origin/main
git read-tree -u --reset <previous-main-commit>
git checkout HEAD -- evolution/UPSTREAM_RELEASE
# add the version floor below to hermes_cli/version_info.py
git add -A && git commit -m "revert: restore the pre-layer tree"
git push -u origin rollback
gh pr create --repo Lexus2016/hermes-agent-evolution --base main
```

### Keep the version floor

The old tree reports version `0.23.6`. Plugins that declare `requires_hermes: ">=1.0.0"` (the feishu
plugin, `plugin-catalog/feishu.yaml`) are then refused. Keep `evolution/UPSTREAM_RELEASE` and port the
floor into the old `hermes_cli/version_info.py`; the layer's patch does not apply to it cleanly. Add
this function above `_git_version_info`:

```python
def _raise_to_upstream_release(tree: Path, base_version: str, distance: int | None) -> tuple[str, int | None]:
    """Never report an older release than ``evolution/UPSTREAM_RELEASE`` names."""
    try:
        floor = (tree / "evolution" / "UPSTREAM_RELEASE").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError):
        return base_version, distance
    def key(version: str) -> tuple[int, ...]:
        return tuple(int(part) for part in version.split("."))
    if not STABLE_TAG_RE.fullmatch(f"v{floor}"):
        return base_version, distance
    if STABLE_TAG_RE.fullmatch(f"v{base_version}") and key(base_version) >= key(floor):
        return base_version, distance
    return floor, None
```

and, inside `_git_version_info`, just before the `short_commit = ...` line:

```python
    base_version, distance = _raise_to_upstream_release(repo_dir, base_version, distance)
```

Containers upgraded in place do not update themselves and are not reached: rebuild or recreate them.

### Client data

- Clients receive the rollback from their next `hermes update`, including the unattended daily one.
  The downgrade guard does not stop it, because the commit is a descendant.
- A code rollback leaves data as the layer left it (configuration schema 61, for one). Restoring the
  pre-layer snapshot is how to get the earlier state back. It discards what changed since.

Restore, for each profile (a named profile lives in `<data>/profiles/<name>` and runs as
`hermes -p <name>`):

```bash
H="${HERMES_HOME:-$HOME/.hermes}"
ls "$H/pre-layer-backup"                       # the snapshot id
cat "$H/pre-layer-backup/<id>/manifest.json"   # check failed_dbs and oversized_skipped
mkdir -p "$H/state-snapshots"
cp -a "$H/pre-layer-backup/<id>" "$H/state-snapshots/"
hermes gateway stop
hermes                                         # then type: /backup snapshot restore <id>
hermes gateway start
```

`/backup snapshot restore` reads only `state-snapshots/`, hence the copy. A profile without
`pre-layer-backup/` had no pre-update snapshot (`updates.pre_update_backup: off`, or the update did
not reach the layer); use the newest `backups/pre-update-*.zip` with `hermes import`, if there is one.

## The next upstream release

Merge the release tag into the layer; do not rebase the layer.

```bash
git remote add upstream https://github.com/NousResearch/hermes-agent.git   # once
git fetch upstream --tags
git switch -c sync/vX.Y.Z origin/main
git merge vX.Y.Z
echo X.Y.Z > evolution/UPSTREAM_RELEASE      # no leading "v"
python scripts/check
scripts/run_tests.sh
```

- Conflicts come from the files the layer changes: `git diff --stat <previous-tag> origin/main --
  hermes_cli tools persistence scripts/install*`.
- Open the pull request against the fork and merge it with a **merge commit**. A squash drops the tag
  from history, and the next release conflicts with itself.
- If `uv.lock`, `pm/lock.json` or `docker/` changed, container users must rebuild their image.
