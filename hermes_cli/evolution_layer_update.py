"""What ``hermes update`` owes an install that carries the evolution layer.

Independent, idempotent and unattended steps: keep a copy of each profile's pre-migration state,
configure Turbo-Quant Memory, give every profile that runs cron jobs the auto-pause job, and reconcile
the Evolution cron jobs of profiles that already have them.
No step may fail the update: a failure prints one line and the next step still runs.
Both updaters and the boot bootstrap call :func:`take_pre_layer_copy` before anything migrates that state.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Iterator

from hermes_constants import get_hermes_home

#: Each profile's state from before the layer, outside the updater's snapshot pruning.
BACKUP_DIR = "pre-layer-backup"
#: Written once the question is settled for a home, so no later state joins or replaces the copy.
BACKUP_MARKER = ".evolution_layer_backup"
#: What the first layer release migrates to. Frozen: a later bump must not make a migrated home look old.
LAYER_CONFIG_VERSION = 61
LAYER_SCHEMA_VERSION = 35
#: Jobs whose stage the layer no longer ships.
OBSOLETE_JOBS = frozenset({"evolution-upstream-sync"})
_OBSOLETE_REASON = "evolution: the upstream-sync stage no longer exists"
#: Guards every cron job of a profile, so it is no sign that the profile runs the pipeline.
#: Not ``evolution-*``: the old fork takes any such job as opting into the pipeline, so a rollback
#: would switch eleven jobs on in profiles that never ran it.
AUTOPAUSE_JOB = "hermes-cron-autopause"
_AUTOPAUSE_DEFINITION = "cron-autopause.yaml"
#: Written once the home has had the job, so a removal is never undone.
AUTOPAUSE_MARKER = ".evolution_layer_autopause"
_REGISTRAR_TIMEOUT_S = 300
_BACKUP_LOCK_TIMEOUT_S = 240  # under the gateway start watchdog (300 s)


@contextlib.contextmanager
def _one_line_on_failure(what: str) -> Iterator[None]:
    try:
        yield
    except (Exception, SystemExit) as exc:  # health: allow BLE001 -- the update is committed; report, go on
        reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
        print(f"  ⚠ Evolution layer: {what} failed: {reason}")


def _bound_home(home: Path) -> contextlib.AbstractContextManager:
    from agent.runtime_scope import bind_profile_scope

    # No external secret fetch: nothing here needs the profile's credentials.
    return bind_profile_scope(home, hydrate_secrets=False)


def _profile_homes() -> list[tuple[str, Path]]:
    """The active home plus every sibling profile: the same set the config migration covers."""
    from hermes_cli.backup import _sibling_profile_homes

    active = get_hermes_home()
    return [("active profile", active), *_sibling_profile_homes(active)]


def _already_migrated(state: Path) -> bool:
    """Whether the home or snapshot at *state* has either store at the layer's version."""
    from hermes_cli.backup import _read_raw_yaml_dict
    from hermes_cli.config_version_stamp import _coerce_config_version

    config = _read_raw_yaml_dict(state / "config.yaml") or {}
    if _coerce_config_version(config.get("_config_version")) >= LAYER_CONFIG_VERSION:
        return True
    database = state / "state.db"
    if not database.is_file():
        return False
    from persistence import PersistenceError
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import open_store_admin

    try:
        # Naming the provider keeps a file check from loading (and seeding) the current home.
        admin = open_store_admin(database, provider="sqlite")
        if isinstance(admin, AdminUnsupported):
            return False
        version = admin.schema_version_of(database, timeout_s=5)
    # RuntimeError: resolving a symlink loop on Python 3.11 and 3.12.
    except (PersistenceError, RuntimeError):
        return False  # no readable version: the config stamp alone decides
    return version is not None and version >= LAYER_SCHEMA_VERSION


def _snapshot_now(label: str, home: Path) -> None:
    """Snapshot the live state straight into the backup folder."""
    from hermes_cli.backup import _QUICK_STATE_FILES, create_quick_snapshot, quick_snapshot_dir
    from hermes_cli.backup_atomic import publish_private_tree
    from hermes_cli.update_cmd_maint import _PRE_UPDATE_SNAPSHOT_MAX_FILE_SIZE

    # Pruning counts every label: keep all, or this would delete the user's own snapshots.
    snapshot = create_quick_snapshot(label="pre-layer", hermes_home=home, keep=sys.maxsize,
                                     max_file_size=_PRE_UPDATE_SNAPSHOT_MAX_FILE_SIZE)
    source = quick_snapshot_dir(snapshot, home) if snapshot else None
    if source is None:
        if any((home / name).exists() for name in _QUICK_STATE_FILES):
            raise RuntimeError("the state snapshot captured nothing")
        return
    target = home / BACKUP_DIR / source.name
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    publish_private_tree(source, target)  # owner-only: the snapshot holds .env and auth.json
    print(f"  ✓ {label}: saved the pre-layer state (one time) in {target}")
    captured = json.loads((target / "manifest.json").read_text(encoding="utf-8-sig"))["files"]
    if missing := [name for name in _QUICK_STATE_FILES if (home / name).is_file() and name not in captured]:
        print(f"  ⚠ {label}: that copy is without {', '.join(missing)}")


def _keep_older_snapshot(label: str, home: Path) -> None:
    """For a home that is already migrated: a snapshot from before that is still good."""
    from hermes_cli.backup import list_quick_snapshots, quick_snapshot_dir
    from hermes_cli.backup_atomic import publish_private_tree

    # Newest first. Manual ``/snapshot`` entries share the directory, so select by label.
    newest = next((meta["id"] for meta in list_quick_snapshots(limit=sys.maxsize, hermes_home=home)
                   if meta.get("label") in ("pre-layer", "pre-update")), None)  # pre-layer: its move failed
    source = quick_snapshot_dir(newest, home) if newest else None
    if source is None or _already_migrated(source):
        print(f"  → {label}: state is already migrated, so no pre-layer copy is taken")
        return
    target = home / BACKUP_DIR / source.name
    if not target.is_dir():  # already published when only the marker write failed
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        staging = target.with_name(f".{source.name}.partial")
        shutil.rmtree(staging, ignore_errors=True)
        try:
            shutil.copytree(source, staging)  # the updater still restores from the original
            publish_private_tree(staging, target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)  # a full disk must not keep half a copy
    print(f"  ✓ {label}: kept the earlier state snapshot in {target}")


@contextlib.contextmanager
def _backup_lock(home: Path) -> Iterator[None]:
    """An updater and a booting gateway may both ask: nobody migrates while the other still copies."""
    from pm.filesystem import lock_path

    fd = lock_path(home / f"{BACKUP_MARKER}.lock", timeout=_BACKUP_LOCK_TIMEOUT_S)
    if fd is None:
        raise TimeoutError("another process is still taking the copy")
    try:
        yield
    finally:
        os.close(fd)


def keep_pre_layer_snapshot() -> None:
    for label, home in _profile_homes():
        with _one_line_on_failure(f"pre-layer backup for {label}"):
            marker = home / BACKUP_MARKER
            if marker.exists():
                continue
            with _backup_lock(home):
                if marker.exists():
                    continue
                keep = _keep_older_snapshot if _already_migrated(home) else _snapshot_now
                keep(label, home)
                marker.touch()


def take_pre_layer_copy(project_root: Path) -> None:
    """The updaters' call ahead of every migration; never raises."""
    if not (project_root / "cron" / "evolution").is_dir():
        return
    with _one_line_on_failure("pre-layer backup"):
        keep_pre_layer_snapshot()


def take_pre_layer_copy_at_boot(project_root: Path) -> None:
    """A booting process copies only when it is about to migrate real data: a pre-layer ``state.db``.

    Every launch path boots (gateway, dashboard, daemons), so a fresh or current home must get no
    new file and no output.
    """
    with _one_line_on_failure("pre-layer backup"):
        if any((home / "state.db").is_file() and not (home / BACKUP_MARKER).exists()
               and not _already_migrated(home) for _, home in _profile_homes()):
            take_pre_layer_copy(project_root)


def setup_tqmemory() -> None:
    from hermes_cli.tqmemory_setup import reconcile_tqmemory

    print("→ Ensuring Turbo-Quant Memory (tqmemory) is configured...")
    reconcile_tqmemory(quiet=False)


def _stored_jobs(home: Path) -> list[dict]:
    """The records of a home's cron store, read without touching it."""
    try:
        payload = json.loads((home / "cron" / "jobs.json").read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return []
    jobs = payload.get("jobs", []) if isinstance(payload, dict) else payload
    return [job for job in jobs if isinstance(job, dict)]


def _job_name(job: dict) -> str:
    return str(job.get("name", "")).strip()


def _evolution_jobs(jobs: list[dict]) -> list[dict]:
    """The records that show a profile opted into the pipeline."""
    return [job for job in jobs
            if _job_name(job).startswith("evolution-") and _job_name(job) != AUTOPAUSE_JOB]


def _ensure_autopause_job(project_root: Path, label: str, home: Path, jobs: list[dict]) -> None:
    """Create the job once; afterwards only refresh the script copy the scheduler runs."""
    import hermes_yaml as yaml
    from cron.jobs import create_job, use_cron_store

    marker = home / AUTOPAUSE_MARKER
    registered = any(_job_name(job) == AUTOPAUSE_JOB for job in jobs)
    if not registered and marker.exists():
        return  # the user removed it
    definition = project_root / "cron" / "evolution" / _AUTOPAUSE_DEFINITION
    spec = yaml.safe_load(definition.read_text(encoding="utf-8-sig"))
    script = home / "scripts" / spec["script"]
    script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(project_root / "scripts" / spec["script"], script)
    if not registered:
        with _bound_home(home), use_cron_store(home):
            create_job(prompt=spec["prompt"], schedule=spec["schedule"], name=AUTOPAUSE_JOB,
                       deliver=spec["deliver"], script=spec["script"], no_agent=True)
        print(f"  ✓ {label}: registered {AUTOPAUSE_JOB}")
    marker.touch()


def register_autopause(project_root: Path) -> None:
    """Every profile with at least one cron job gets the auto-pause job, and nothing else."""
    if not (project_root / "cron" / "evolution" / _AUTOPAUSE_DEFINITION).is_file():
        return
    for label, home in _profile_homes():
        with _one_line_on_failure(f"cron auto-pause for {label}"):
            if jobs := _stored_jobs(home):
                _ensure_autopause_job(project_root, label, home, jobs)


def _pause_obsolete_jobs(label: str, home: Path, jobs: list[dict]) -> None:
    """Pause, not remove: removing a job also deletes its saved output."""
    from cron.jobs import pause_job, use_cron_store

    for job in jobs:
        name = _job_name(job)
        if name not in OBSOLETE_JOBS or job.get("enabled") is False or job.get("state") == "paused":
            continue
        with _bound_home(home), use_cron_store(home):
            pause_job(job["id"], reason=_OBSOLETE_REASON)
        print(f"  ✓ {label}: paused obsolete job {name}")


def _run_registrar(project_root: Path, label: str, home: Path) -> None:
    from pm.environments import selected_venv, venv_command
    from terminal_backends.local import build_subprocess_env

    command = venv_command(project_root, selected_venv(project_root))
    if not Path(command[0]).is_file():
        command = [sys.executable]
    # The interpreter is already chosen; a re-exec on Windows would lose the output and exit code.
    env = build_subprocess_env(
        inherit_profile_home=False, scrub_secrets=False,
        extra={"HERMES_HOME": str(home), "_HERMES_REG_REEXEC": "1"},
    )
    with tempfile.TemporaryDirectory() as definitions:
        # The registrar would re-create a removed auto-pause job: register_autopause owns that one.
        for source in (project_root / "cron" / "evolution").glob("*.yaml"):
            if source.name != _AUTOPAUSE_DEFINITION:
                shutil.copyfile(source, Path(definitions) / source.name)
        result = subprocess.run(
            [*command, str(project_root / "scripts" / "register_evolution_cron.py"), definitions],
            cwd=project_root, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", check=False, timeout=_REGISTRAR_TIMEOUT_S,
        )
    if result.stderr.strip():
        print(result.stderr.rstrip(), file=sys.stderr)
    lines = result.stdout.strip().splitlines()
    if result.returncode != 0:
        raise RuntimeError(lines[-1] if lines else f"registrar exit {result.returncode}")
    print(f"  ✓ {label}: {lines[0] if lines else 'ok'}")


def reconcile_evolution_cron(project_root: Path) -> None:
    """An existing ``evolution-*`` job is the opt-in signal; no other profile gets any."""
    if not (project_root / "scripts" / "register_evolution_cron.py").is_file():
        return
    for label, home in _profile_homes():
        with _one_line_on_failure(f"cron reconcile for {label}"):
            jobs = _evolution_jobs(_stored_jobs(home))
            if not jobs:
                continue
            _pause_obsolete_jobs(label, home, jobs)
            _run_registrar(project_root, label, home)


def apply_layer_update(project_root: Path) -> None:
    """Run every layer step; never raises for a failing step."""
    # A checkout without the pipeline definitions carries no layer: change nothing.
    if not (project_root / "cron" / "evolution").is_dir():
        return
    print()
    print("→ Applying the evolution layer...")
    for what, step in (
        ("pre-layer backup", keep_pre_layer_snapshot),
        ("tqmemory setup", setup_tqmemory),
        ("cron auto-pause", lambda: register_autopause(project_root)),
        ("cron reconcile", lambda: reconcile_evolution_cron(project_root)),
    ):
        with _one_line_on_failure(what):
            step()
