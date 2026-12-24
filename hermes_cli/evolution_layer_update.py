"""What ``hermes update`` owes an install that carries the evolution layer.

Independent, idempotent and unattended steps: keep a copy of each profile's pre-update state snapshot,
configure Turbo-Quant Memory, give every profile that runs cron jobs the auto-pause job, and reconcile
the Evolution cron jobs of profiles that already have them.
No step may fail the update: a failure prints one line and the next step still runs.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Iterator

from hermes_constants import get_hermes_home

#: Updates keep one state snapshot; the first one seen is copied here so rollback survives later updates.
BACKUP_DIR = "pre-layer-backup"
#: Written once the home has its copy, so no later snapshot joins or replaces it.
BACKUP_MARKER = ".evolution_layer_backup"
#: Jobs whose stage the layer no longer ships.
OBSOLETE_JOBS = frozenset({"evolution-upstream-sync"})
_OBSOLETE_REASON = "evolution: the upstream-sync stage no longer exists"
#: Guards every cron job of a profile, so it is no sign that the profile runs the pipeline.
AUTOPAUSE_JOB = "evolution-cron-autopause"
_AUTOPAUSE_DEFINITION = "cron-autopause.yaml"
#: Written once the home has had the job, so a removal is never undone.
AUTOPAUSE_MARKER = ".evolution_layer_autopause"
_REGISTRAR_TIMEOUT_S = 300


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


def _keep_snapshot(label: str, home: Path) -> None:
    from hermes_cli.backup import list_quick_snapshots, quick_snapshot_dir
    from hermes_cli.backup_atomic import publish_private_tree

    marker = home / BACKUP_MARKER
    if marker.exists():
        return
    # Newest first. Manual ``/snapshot`` entries share the directory, so select by label.
    newest = next((meta["id"] for meta in list_quick_snapshots(limit=sys.maxsize, hermes_home=home)
                   if meta.get("label") == "pre-update"), None)
    source = quick_snapshot_dir(newest, home) if newest else None
    if source is None:
        print(f"  ⚠ {label}: no pre-update state snapshot to keep; the next update tries again")
        return
    target = home / BACKUP_DIR / source.name
    if not target.is_dir():  # already published when only the marker write failed
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        staging = target.with_name(f".{source.name}.partial")
        shutil.rmtree(staging, ignore_errors=True)
        try:
            shutil.copytree(source, staging)
            publish_private_tree(staging, target)  # owner-only: the snapshot holds .env and auth.json
        finally:
            shutil.rmtree(staging, ignore_errors=True)  # a full disk must not keep half a copy
    marker.touch()
    print(f"  ✓ {label}: kept pre-update snapshot in {target}")


def keep_pre_layer_snapshot() -> None:
    for label, home in _profile_homes():
        with _one_line_on_failure(f"pre-layer backup for {label}"):
            _keep_snapshot(label, home)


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
