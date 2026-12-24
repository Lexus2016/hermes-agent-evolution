#!/usr/bin/env python3
"""Evolution cron auto-pause: pause a job after N consecutive failures with the same error.

Re-creates the old fork's failure circuit breaker (origin/main cron/jobs.py, #70,
``cron.failure_auto_pause_threshold`` default 10); v1.1.0 has none. Runs as a ``no_agent`` cron
job (cron/evolution/cron-autopause.yaml). Prints one line per job it pauses, nothing otherwise.

Rules, mirroring the fork:
- Only ``completed`` and ``failed`` attempts count. ``cancelled``, ``missed``, ``unknown`` and
  in-flight rows neither extend nor break a streak.
- "Same error" is ``cron.incidents._error_signature``: whitespace and case folded, durations
  masked. Numbers that are not durations still differ.
- A job with an active unreachable-model retry ladder or quota hold is skipped; the fork did not
  auto-pause on those paths either.
- The streak is carried between runs in ``evolution/cron-autopause.json``, so the ledger's global
  row cap (``MAX_TERMINAL_EXECUTIONS``) cannot erase it. The first run counts only the history
  the ledger still holds.
- A paused job (by us or an operator) has its streak marked handled, so a resume does not
  re-pause it until a new completed or failed attempt lands. One more identical failure then
  pauses again, as in the fork.

The copied script runs from HERMES_HOME/scripts. The scheduler's bootstrap puts the checkout on
sys.path; otherwise set ``EVOLUTION_REPO_DIR`` (the watchdog's override) to the checkout.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if os.environ.get("EVOLUTION_REPO_DIR"):
    sys.path.insert(0, os.environ["EVOLUTION_REPO_DIR"])

from cron.executions import list_executions
from cron.incidents import _error_signature
from cron.jobs import list_jobs, pause_job
from cron.quota_hold import hold_active
from cron.unreachable_retry import STATE_KEY as RETRY_STATE_KEY
from hermes_constants import get_hermes_home

FAILURE_THRESHOLD = 10  # the old fork's cron.failure_auto_pause_threshold default
HISTORY_LIMIT = 500  # newest attempts read per job per run (list_executions caps at 500)


def _state_file() -> Path:
    return get_hermes_home() / "evolution" / "cron-autopause.json"


def _load_state() -> dict[str, dict]:
    path = _state_file()
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def _save_state(state: dict[str, dict]) -> None:
    path = _state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _one_line(text: str, limit: int = 160) -> str:
    return " ".join(text.split())[:limit]


def _fold_new_attempts(job_id: str, streak: dict) -> None:
    """Fold the attempts newer than ``streak["after"]`` into the streak, oldest first."""
    rows = list_executions(job_id=job_id, limit=HISTORY_LIMIT)  # newest first
    ids = [row["id"] for row in rows]
    # Rows up to the last folded attempt are already counted. If that attempt has aged out of
    # the window, every row in the window is newer than it.
    fresh = rows[: ids.index(streak["after"])] if streak.get("after") in ids else rows
    for row in reversed(fresh):
        if row["status"] == "completed":
            streak.update(signature=None, count=0)
        elif row["status"] == "failed":
            error = row["error"] or ""
            signature = _error_signature(job_id, error)
            count = streak.get("count", 0) + 1 if signature == streak.get("signature") else 1
            streak.update(signature=signature, count=count, error=error)
        else:
            continue
        streak.update(after=row["id"], handled=False)


def run_once(threshold: int = FAILURE_THRESHOLD) -> list[str]:
    """Pause each enabled job whose streak reached *threshold*; return the report lines."""
    old_state = _load_state()
    state: dict[str, dict] = {}
    lines: list[str] = []
    for job in list_jobs(include_disabled=True):
        job_id = job["id"]
        streak = old_state.get(job_id, {})
        _fold_new_attempts(job_id, streak)
        state[job_id] = streak
        if not job.get("enabled", True):
            streak["handled"] = True  # paused by anyone: a resume must not re-pause this streak
            continue
        if streak.get("count", 0) < threshold or streak.get("handled"):
            continue
        if job.get(RETRY_STATE_KEY) or hold_active(job):
            continue
        summary = f"{streak['count']} consecutive failures with the same error: {_one_line(streak['error'])}"
        try:
            pause_job(job_id, f"auto-paused after {summary} - resume to retry")
        except ValueError:
            continue  # a finished job has nothing to pause (pause_job's contract)
        streak["handled"] = True
        lines.append(f"auto-paused {job.get('name', job_id)} ({job_id}): {summary}")
    _save_state(state)
    return lines


def main() -> int:
    for line in run_once():
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
