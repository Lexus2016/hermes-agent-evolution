"""Tamper-evident audit trail: a hash-chained JSONL log of agent actions.

On-disk format, unchanged from the fork's ``agent/audit_trail.py`` so a log written by either stays
readable and verifiable. ``<HERMES_HOME>/logs/audit-trail.jsonl`` holds one JSON object per line,
``{"ts", "prev_hash", "payload", "hash"}``: ``payload`` is the sorted-key JSON of an event record and
``hash = sha256(prev_hash + payload)``. The first entry chains from the literal ``"genesis"``.
Editing or deleting a line breaks ``verify()``; ``prune()`` drops expired lines and re-anchors the chain.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from hermes_cli.config import load_config_readonly
from hermes_constants import get_hermes_home, mkdir_under_hermes_home

try:
    import fcntl
except ImportError:  # Windows: appends are not locked across processes
    fcntl = None

logger = logging.getLogger(__name__)

GENESIS = "genesis"
DEFAULT_RETENTION_DAYS = 90
EVENT_TYPES = ("action", "artifact", "validation", "delegation")

_LOG_NAME = "audit-trail.jsonl"
_TAIL_BLOCK = 4096
_SECRET_KEYS = frozenset({"api_key", "token", "password", "secret", "authorization"})
_SECRET_IN_TEXT = re.compile(r"(?i)\b(key|token|secret|password|bearer)(?:[:=\s]+)['\"]?([^\s'\"]+)")
_COMMIT_SHA = re.compile(r"\[[\w.\-/]+\s+([0-9a-f]{7,40})\]|\bcommit\s+([0-9a-f]{7,40})\b")
_FAILED_COUNT = re.compile(r"\b([1-9]\d*)\s+failed\b")
_PASSED_COUNT = re.compile(r"\b([1-9]\d*)\s+passed\b")

_WRITE_TOOLS = frozenset({
    "write_file", "write_to_file", "edit_file", "replace_file_content", "patch_file",
    "create_file", "append_to_file", "save_file", "write_code",
})
_PATH_ARGS = ("file", "path", "file_path", "target_file", "targetfile", "destination", "dest", "filename")
_SHELL_TOOLS = frozenset({"terminal", "bash", "execute_command", "run_command"})
_URL_TOOLS = frozenset({"browser_navigate", "web_fetch", "export", "download"})
_LINTERS = ("ruff", "flake8", "mypy", "eslint", "golangci-lint", "black --check", "isort --check")
_TEST_RUNNERS = ("pytest", "python -m unittest", "cargo test", "npm test", "go test", "ctest", "mvn test")


def audit_path() -> Path:
    return get_hermes_home() / "logs" / _LOG_NAME


def _audit_settings() -> dict[str, Any]:
    """``security.audit`` from config.yaml. Unreadable config keeps the defaults (fail-open, as in the fork)."""
    try:
        cfg = load_config_readonly()
    except Exception:
        logger.debug("_audit_settings: using the fallback after an error", exc_info=True)
        return {}
    return (cfg.get("security") or {}).get("audit") or {}


def is_enabled() -> bool:
    return bool(_audit_settings().get("enabled", True))


def retention_days() -> int:
    try:
        days = int(_audit_settings().get("retention_days", DEFAULT_RETENTION_DAYS))
    except (TypeError, ValueError):
        return DEFAULT_RETENTION_DAYS
    return days if days > 0 else DEFAULT_RETENTION_DAYS


def _hash(prev_hash: str, payload: str) -> str:
    return hashlib.sha256((prev_hash + payload).encode("utf-8")).hexdigest()


def _lock(fh, exclusive: bool) -> None:
    """Best-effort flock: exclusive while appending or pruning, released afterwards."""
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_EX if exclusive else fcntl.LOCK_UN)


def _hash_of_line(raw: bytes) -> Optional[str]:
    """The ``hash`` of one log line, or None when it does not parse or carries none."""
    try:
        entry = json.loads(raw.decode("utf-8"))
    except ValueError:  # JSONDecodeError and UnicodeDecodeError are both ValueError
        return None
    return entry.get("hash") if isinstance(entry, dict) else None


def _last_line(fh) -> Optional[bytes]:
    """The final non-empty line of an open log, read from the tail so an append does not parse the whole file."""
    pos = fh.seek(0, os.SEEK_END)
    buf = b""
    while pos > 0:
        step = min(_TAIL_BLOCK, pos)
        pos -= step
        fh.seek(pos)
        buf = fh.read(step) + buf
        body = buf.rstrip(b"\r\n")
        if b"\n" in body or pos == 0:
            return body.rsplit(b"\n", 1)[-1].strip() or None
    return None


def _chain_head(fh) -> str:
    """Hash of the newest entry that parses; GENESIS for an empty log.

    A tail line that is damaged or has no hash falls back to the fork's full scan, so both paths agree.
    """
    tail = _last_line(fh)
    head = _hash_of_line(tail) if tail is not None else None
    if head is not None:
        return head
    prev = GENESIS
    fh.seek(0)
    for raw in fh:
        found = _hash_of_line(raw.strip())
        if found is not None:
            prev = found
    return prev


def append(record: dict, *, path: Optional[Path] = None) -> dict:
    """Chain *record* onto the log under the lock and return the stored entry."""
    path = path or audit_path()
    mkdir_under_hermes_home(path.parent)
    payload = json.dumps(record, sort_keys=True)
    with open(path, "a+b") as fh:
        _lock(fh, exclusive=True)
        try:
            prev = _chain_head(fh)
            entry = {"ts": int(time.time()), "prev_hash": prev, "payload": payload, "hash": _hash(prev, payload)}
            fh.write((json.dumps(entry, sort_keys=True) + "\n").encode("utf-8"))
            fh.flush()
            return entry
        finally:
            _lock(fh, exclusive=False)


def _cap(text: str) -> str:
    return text[:500] + ("..." if len(text) > 500 else "")


def sanitize_metadata(metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Redact secret-looking keys and values, and cap strings at 500 characters."""
    if not metadata:
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if key in _SECRET_KEYS:
            cleaned[key] = "[REDACTED]"
        elif isinstance(value, str):
            cleaned[key] = _cap(_SECRET_IN_TEXT.sub(r"\1=[REDACTED]", value))
        elif isinstance(value, (int, float, bool)):
            cleaned[key] = value
        elif isinstance(value, (list, dict)):
            cleaned[key] = json.dumps(value, default=str)[:500]
        else:
            cleaned[key] = _cap(str(value))
    return cleaned


def _digest(inputs: Any) -> str:
    raw = json.dumps(inputs, sort_keys=True, default=str) if isinstance(inputs, (dict, list)) else str(inputs)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def extract_artifact_refs(tool_name: str, args: Optional[dict[str, Any]] = None, result: Any = None) -> list[str]:
    """``file://``, ``git://`` and URL artifacts a call produced. Read-only tools produce none."""
    refs: set[str] = set()
    args = args or {}
    name = (tool_name or "").strip().lower()
    if name in _WRITE_TOOLS:
        for key in _PATH_ARGS:
            val = args.get(key)
            if val and isinstance(val, str) and not val.startswith(("http://", "https://")):
                refs.add(f"file://{val.strip()}")
    cmd = str(args.get("command") or args.get("cmd") or "").strip()
    if (name in _SHELL_TOOLS and "git commit" in cmd) or name == "git_commit":
        match = _COMMIT_SHA.search(result) if isinstance(result, str) else None
        if match:
            refs.add(f"git://{match.group(1) or match.group(2)}")
    if name in _URL_TOOLS:
        url = args.get("url") or args.get("uri")
        if url and isinstance(url, str) and url.startswith(("http://", "https://")):
            refs.add(url.strip())
    return sorted(refs)


def _test_status(text: str) -> str:
    has_fail = bool(_FAILED_COUNT.search(text)) or ("FAIL" in text and "FAILED" in text)
    has_pass = bool(_PASSED_COUNT.search(text)) or "SUCCESS" in text or "passed" in text
    return "failed" if has_fail else ("passed" if has_pass else "completed")


def extract_validation_refs(tool_name: str, args: Optional[dict[str, Any]] = None, result: Any = None) -> list[str]:
    """``lint://`` and ``test://`` refs for shell runs of a linter or test runner."""
    args = args or {}
    name = (tool_name or "").strip().lower()
    cmd = str(args.get("command") or args.get("cmd") or "").strip()
    if name not in _SHELL_TOOLS or not cmd:
        return []
    result_text = str(result or "")
    if any(linter in cmd for linter in _LINTERS):
        failed = "error:" in result_text.lower() or "failed" in result_text.lower()
        return [f"lint://{cmd[:60].strip()}:{'failed' if failed else 'passed'}"]
    if any(runner in cmd for runner in _TEST_RUNNERS):
        return [f"test://{cmd[:60].strip()}:{_test_status(result_text)}"]
    return []


def record_event(
    event_type: str,
    session_id: str,
    *,
    task_id: Optional[str] = None,
    parent_event_id: Optional[str] = None,
    tool_name: Optional[str] = None,
    inputs: Any = None,
    artifact_refs: Optional[list[str]] = None,
    validation_refs: Optional[list[str]] = None,
    status: str = "success",
    metadata: Optional[dict[str, Any]] = None,
    path: Optional[Path] = None,
) -> Optional[dict]:
    """Chain one event; None when ``security.audit.enabled`` is off."""
    if not is_enabled():
        return None
    artifacts = list(artifact_refs or [])
    validations = list(validation_refs or [])
    if tool_name and isinstance(inputs, dict):
        result = (metadata or {}).get("result")
        if not artifact_refs:
            artifacts += extract_artifact_refs(tool_name, inputs, result)
        if not validation_refs:
            validations += extract_validation_refs(tool_name, inputs, result)
    record = {
        "event_id": uuid.uuid4().hex,
        "event_type": event_type,
        "session_id": session_id,
        "task_id": task_id,
        "parent_event_id": parent_event_id,
        "tool_name": tool_name,
        "inputs_digest": _digest(inputs) if inputs is not None else None,
        "artifact_refs": sorted(set(artifacts)),
        "validation_refs": sorted(set(validations)),
        "status": status,
        "metadata": sanitize_metadata(metadata),
        "ts": int(time.time()),
    }
    return append(record, path=path)


def query_trail(
    *,
    session_id: Optional[str] = None,
    task_id: Optional[str] = None,
    event_type: Optional[str] = None,
    limit: Optional[int] = 500,
    newest_first: bool = True,
    path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Entries whose payload matches the filters; ``{"entry", "payload"}`` pairs, newest first by default."""
    path = path or audit_path()
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    results: list[dict[str, Any]] = []
    for line in (reversed(lines) if newest_first else lines):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            payload_raw = entry.get("payload", "{}")
            payload = json.loads(payload_raw) if isinstance(payload_raw, str) else payload_raw
        except (ValueError, AttributeError):
            continue
        if not isinstance(payload, dict):
            continue
        if session_id and payload.get("session_id") != session_id:
            continue
        if task_id and payload.get("task_id") != task_id:
            continue
        if event_type and payload.get("event_type") != event_type:
            continue
        results.append({"entry": entry, "payload": payload})
        if limit is not None and len(results) >= limit:
            break
    return results


def _status_bucket(status: str) -> str:
    if status == "success":
        return "successful"
    if status in ("failure", "error", "interrupted"):
        return "failed"
    if status == "denied":
        return "denied"
    return "other"


def reconstruct_run(session_id: str, *, path: Optional[Path] = None) -> dict[str, Any]:
    """Action -> artifact -> validation summary and causal links for one session."""
    events = query_trail(session_id=session_id, limit=None, newest_first=False, path=path)
    chain_valid, _ = verify(path)
    actions: list[dict[str, Any]] = []
    delegations: list[dict[str, Any]] = []
    artifacts: set[str] = set()
    validations: list[str] = []
    parent_map: dict[str, list[str]] = {}
    buckets = {"successful": 0, "failed": 0, "denied": 0}

    for event in events:
        p = event["payload"]
        etype = p.get("event_type", "action")
        status = p.get("status", "success")
        eid = p.get("event_id", "")
        peid = p.get("parent_event_id")
        if peid and eid:
            parent_map.setdefault(peid, []).append(eid)
        artifacts.update(p.get("artifact_refs") or [])
        validations.extend(p.get("validation_refs") or [])
        if etype == "delegation":
            delegations.append(p)
        elif etype == "validation":
            if not p.get("validation_refs") and p.get("tool_name"):
                validations.append(f"{p.get('tool_name')}:{status}")
        else:
            actions.append(p)
        bucket = _status_bucket(status)
        if bucket in buckets:
            buckets[bucket] += 1

    total_ops = sum(buckets.values())
    success_rate = (buckets["successful"] / total_ops) if total_ops > 0 else 1.0
    return {
        "session_id": session_id,
        "event_count": len(events),
        "valid_chain": chain_valid,
        "actions": actions,
        "artifacts": sorted(artifacts),
        "validations": validations,
        "delegations": delegations,
        "causal_graph": parent_map,
        "summary": {
            "total_events": len(events),
            "actions_count": len(actions),
            "artifacts_count": len(artifacts),
            "validations_count": len(validations),
            "delegations_count": len(delegations),
            "successful_ops": buckets["successful"],
            "failed_ops": buckets["failed"],
            "denied_ops": buckets["denied"],
            "success_rate": round(success_rate, 4),
        },
    }


def verify(path: Optional[Path] = None) -> tuple[bool, int]:
    """Recompute the chain; ``(valid, entries_checked)``. Stops at the first broken entry."""
    path = path or audit_path()
    if not path.exists():
        return True, 0
    prev, count = GENESIS, 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            return False, count
        if not isinstance(entry, dict):
            return False, count
        if entry.get("prev_hash") != prev or entry.get("hash") != _hash(prev, entry.get("payload", "")):
            return False, count
        prev = entry["hash"]
        count += 1
    return True, count


def prune(*, days: Optional[int] = None, now: Optional[float] = None, path: Optional[Path] = None) -> int:
    """Drop entries older than the retention window and re-chain the rest. Returns the number dropped."""
    path = path or audit_path()
    if not path.exists():
        return 0
    retention = days if days is not None and days > 0 else retention_days()
    cutoff = (now if now is not None else time.time()) - retention * 86400
    kept: list[dict[str, Any]] = []
    removed = 0
    with open(path, "r+", encoding="utf-8") as fh:
        _lock(fh, exclusive=True)
        try:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                entry = json.loads(line)  # a damaged line stops the prune before anything is written
                ts = entry.get("ts") if isinstance(entry, dict) else None
                if isinstance(ts, (int, float)) and ts < cutoff:
                    removed += 1
                else:
                    kept.append(entry)
            if not removed:
                return 0
            prev = GENESIS
            out: list[str] = []
            for entry in kept:
                entry["prev_hash"] = prev
                entry["hash"] = _hash(prev, entry["payload"])
                out.append(json.dumps(entry, sort_keys=True))
                prev = entry["hash"]
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
            os.replace(tmp_path, path)
            return removed
        finally:
            _lock(fh, exclusive=False)
