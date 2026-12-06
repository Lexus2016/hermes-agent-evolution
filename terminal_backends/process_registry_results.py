"""Bounded, profile-local receipts for completed terminal processes.

Receipts are read through process_manage, never replayed as notifications or
adopted as live PIDs. Each producer writes its own file so independent one-shot
parents cannot overwrite each other's results in the running-PID checkpoint.
"""

import json
import logging
import re
import time
from hermes_dir_acl import make_user_dir

from hermes_constants import get_hermes_home
from persistence import STORE_FAILURES
from utils import atomic_json_write
from utils.text import strip_ansi

logger = logging.getLogger("terminal_backends.process_registry")

RESULT_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_RETAINED_RESULTS = 64
_RESULT_FIELDS = (
    "id", "command", "cwd", "task_id", "owner_task_id", "session_key",
    "parent_session_id", "started_at", "exit_code", "completion_reason",
    "termination_source", "notify_on_complete",
)


def output_tail(session, n: int) -> str:
    """Last *n* chars of a session's output with ANSI sequences stripped. The buffer is masked as it
    fills (``ProcessSession._append_locked``), so this cut cannot split a registered secret."""
    return strip_ansi(session.output_buffer[-n:])


def _result_paths():
    """Prune by completion time, not start time (jobs can take days)."""
    directory = get_hermes_home() / "logs" / "process-results"
    cutoff = time.time() - RESULT_RETENTION_SECONDS
    retained = []
    for path in directory.glob("proc_*.json"):
        try:
            modified = path.stat().st_mtime
            if modified < cutoff:
                path.unlink(missing_ok=True)
            else:
                retained.append((modified, path))
        except FileNotFoundError:
            continue  # Another producer pruned it.
    retained.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    for _, path in retained[MAX_RETAINED_RESULTS:]:
        path.unlink(missing_ok=True)
    return [path for _, path in retained[:MAX_RETAINED_RESULTS]]


def save_completed_result(session) -> None:
    """Retain *session*'s completion receipt under this profile's logs. A hosted agent's process
    has none on this host: its command and output are the tenant's, kept in the live registry only."""
    if session.sandbox_key:
        return
    from agent.redact import redact_sensitive_text, redact_terminal_output
    from terminal_backends.process_registry import MAX_OUTPUT_CHARS

    with session._lock:
        record = {key: getattr(session, key) for key in _RESULT_FIELDS}
        record["output"] = session.output_buffer[-MAX_OUTPUT_CHARS:]
    # Live-output opt-out must not persist raw credentials in durable receipts.
    record["output"] = redact_terminal_output(record["output"], record["command"], force=True)
    record["command"] = redact_sensitive_text(record["command"], code_file=True, force=True)
    directory = get_hermes_home() / "logs" / "process-results"
    try:
        from hermes_constants import assert_named_profile_home_live
        assert_named_profile_home_live(directory)
        make_user_dir(directory, mode=0o700, parents=True, exist_ok=True)
        atomic_json_write(directory / f"{session.id}.json", record, mode=0o600)
        _result_paths()
    except OSError:
        # Preserve live delivery on disk failure, but never silently claim durability.
        logger.warning("Could not retain completed process result %s", session.id, exc_info=True)


def _owns_result(owner: str, parent: str | None) -> bool:
    if not parent:
        return False
    if owner == parent:
        return True
    from persistence_assembly import open_persistence_reader, profile_scope

    # Pure lineage read on the hot path of every retained-result load; a writable open here
    # was one more writer handle per call inside the gateway (#100896).
    with open_persistence_reader(profile_scope().profile_dir) as persistence:
        return persistence.lineage.tip(parent) == owner


def load_completed_results(prefix: str = "") -> dict:
    """Restore read-only snapshots; no process handles, watchers, or queue events."""
    from terminal_backends.process_registry import ProcessSession

    from gateway.session_context import get_session_env
    from terminal_backends.hosted_scope import hosted_scope

    owner = get_session_env("HERMES_SESSION_ID", "")
    # A hosted agent's processes leave no receipt here and it sees no local one: never read or prune them.
    if not owner or hosted_scope() is not None:
        return {}
    results = {}
    try:
        paths = _result_paths()
    except OSError:
        logger.warning("Could not read retained process results", exc_info=True)
        return results
    for path in paths:
        if not path.stem.startswith(prefix):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if record["id"] != path.stem or not re.fullmatch(r"proc_[\w]+", record["id"]):
                continue
            if not _owns_result(owner, record.get("parent_session_id")):
                continue
            session = ProcessSession(
                **{key: record[key] for key in _RESULT_FIELDS},
                # Receipts written before processes carried a sandbox are a local activity's.
                sandbox_key=record.get("sandbox_key", ""), exited=True, output_buffer=record["output"],
            )
            session._completion_event.set()
            results[session.id] = session
        except (OSError, ValueError, KeyError, TypeError, *STORE_FAILURES):
            logger.debug("Skipping unreadable process result %s", path.name, exc_info=True)
    return results


def suggest_process_action(action: str) -> str | None:
    """Return the closest valid action name by synonym or edit distance."""
    import difflib

    valid = ["list", "poll", "log", "wait", "kill", "write", "submit", "close"]
    synonyms = {
        "create": "list",
        "start": "list",
        "run": "list",
        "status": "poll",
        "check": "poll",
        "stop": "kill",
        "tail": "log",
        "restart": "poll",
        "read": "log",
        "send": "submit",
        "output": "log",
        "info": "list",
        "delete": "kill",
        "remove": "kill",
        "end": "kill",
        "terminate": "kill",
        "attach": "log",
        "show": "log",
    }
    if action in synonyms:
        return synonyms[action]
    matches = difflib.get_close_matches(action, valid, n=1, cutoff=0.4)
    return matches[0] if matches else None


def _current_session_key() -> str:
    try:
        from approval.context import get_current_session_key
        return get_current_session_key(default="") or ""
    except (ImportError, RuntimeError, AttributeError):
        return ""


def resolve_missing_session_id(action: str, task_id: str | None) -> tuple[str, str | None]:
    """Auto-fill session_id when a single process exists, else return error string."""
    from terminal_backends.process_registry import process_registry

    session_key = _current_session_key()
    all_procs = process_registry.list_sessions(task_id=task_id, session_key=session_key or None)
    active_procs = [p for p in all_procs if isinstance(p, dict) and p.get("status") != "exited"]
    if len(active_procs) == 1:
        return active_procs[0].get("session_id", ""), None
    if len(all_procs) == 1:
        return all_procs[0].get("session_id", ""), None
    hint = ""
    if len(active_procs) > 1:
        ids = ", ".join(p.get("session_id", "?") for p in active_procs[:5])
        hint = f" {len(active_procs)} processes are running. Specify one of: {ids}"
    elif len(all_procs) > 1:
        hint = f" {len(all_procs)} processes exist. Use action='list' to see all."
    return "", f"session_id is required for {action}.{hint}"


def missing_session_hint_json(
    session_id: str, task_id: str | None, *, unknown_to_caller: bool = False,
) -> str | None:
    """If *session_id* is unknown (or hidden from caller), return enriched JSON error payload."""
    from terminal_backends.process_registry import _not_found, process_registry

    if not unknown_to_caller and process_registry.get(session_id) is not None:
        return None
    avail = process_registry.list_sessions(task_id=task_id, session_key=_current_session_key() or None)
    avail_ids = [p.get("session_id", "?") for p in avail if isinstance(p, dict) and p.get("session_id")]
    payload = _not_found(session_id)
    if avail_ids:
        payload["error"] = (
            f"No process with ID '{session_id}'. "
            f"Available: {', '.join(avail_ids[:5])}. "
            f"Use action='list' to see all processes."
        )
    else:
        payload["error"] = (
            f"No process with ID '{session_id}'. "
            "No processes are currently registered. "
            "Use action='list' to verify."
        )
    return json.dumps(payload, ensure_ascii=False)

