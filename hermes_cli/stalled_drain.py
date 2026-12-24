"""Kill a gateway whose graceful stop died half-way, so the updater can start its successor.

A gateway still running older code can lose ``stop()`` to a ``CancelledError`` (seen while a
platform was reconnecting): the process stays up, publishes ``draining`` with nothing in flight,
refuses work and ignores SIGTERM, so the restart the updater waits for never happens. The updater's
waits call the watch below on every poll.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

# Past an idle gateway's teardown, far short of the ~1900 s restart wait.
STALLED_DRAIN_KILL_AFTER_S = 90.0


def _serves(pid: int, gateway_pid: object) -> bool:
    """True when *gateway_pid* is *pid* or runs below it: a launchd job's pid is the ``osascript``
    wrapper, while the state file names the gateway."""
    if gateway_pid == pid:
        return True
    if type(gateway_pid) is not int or gateway_pid <= 1:
        return False
    import psutil
    try:
        return any(parent.pid == pid for parent in psutil.Process(gateway_pid).parents())
    except psutil.Error:
        return False


def _home_serving(pid: int) -> Optional[Path]:
    """The profile home whose state file names the gateway *pid* serves; None = this process's own."""
    from gateway.status import read_runtime_status
    from hermes_cli.update_receipt import _profile_homes
    for _profile, home in _profile_homes():
        if _serves(pid, (read_runtime_status(home / "gateway_state.json") or {}).get("pid")):
            return home
    return None


def _stalled_gateway(pid: int, home: Optional[Path], born: int) -> Optional[tuple[int, int]]:
    """``(pid, start time)`` of the gateway behind the waited-on ``(pid, born)`` when its own fresh
    state file says it is draining with nothing in flight, else None."""
    from gateway.status import (
        _record_matches_live_gateway_pid, get_process_start_time, read_runtime_status, runtime_status_is_stale,
        start_time_fingerprints_match,
    )
    record = read_runtime_status(home / "gateway_state.json" if home else None)
    if record is None or runtime_status_is_stale(record) or record.get("gateway_state") != "draining":
        return None
    # Strictly the integer 0: a missing or garbled count is not "idle". ``active_work`` also names
    # what a healthy gateway waits on without counting it (background processes, queued notices).
    agents = record.get("active_agents")
    if type(agents) is not int or agents != 0 or record.get("active_work"):
        return None
    target = record.get("pid")
    if type(target) is not int or get_process_start_time(pid) != born or not _serves(pid, target):
        return None
    live = get_process_start_time(target)
    try:
        same = live is not None and start_time_fingerprints_match(record.get("start_time"), live)
    except (TypeError, ValueError):
        return None
    return (target, live) if same and _record_matches_live_gateway_pid(record, target) else None


def _kill(pid: int, born: int, after_s: float) -> None:
    from gateway.status import terminate_pid
    try:
        terminate_pid(pid, force=True, expected_start_time=born)
    except OSError as exc:
        print(f"  ⚠ Gateway PID {pid} is stuck draining with no active work and could not be killed: {exc}")
        return
    print(f"  ⚠ Gateway PID {pid} stayed draining with no active work for {after_s:.0f}s without exiting; "
          "force-killed it so a new gateway can start.")


def stalled_drain_watch(
    pid: int, home: Optional[Path] = None, *, born: Optional[int], after_s: Optional[float] = None,
    then: Optional[Callable[[], None]] = None,
) -> Callable[[], None]:
    """Zero-arg poll callback for a wait on ``(pid, born)``, a gateway or the job wrapper above it:
    force-kill the gateway, once, after its state has read stalled for ``after_s`` without a break.
    ``born`` is the start time read when the restart was asked for; without it nothing is ever
    killed. ``home`` defaults to the profile whose state file names the gateway. ``then`` runs after
    every check (the wait's progress report)."""
    delay = STALLED_DRAIN_KILL_AFTER_S if after_s is None else after_s
    home = home or _home_serving(pid)
    seen: Optional[tuple[int, int]] = None
    since = 0.0
    spent = False

    def _tick() -> None:
        nonlocal seen, since, spent
        if born is not None and not spent:
            gateway = _stalled_gateway(pid, home, born)
            if gateway != seen:  # first stalled reading, work came back, or another gateway: start over
                seen, since = gateway, time.monotonic()
            if gateway is not None and time.monotonic() - since >= delay:
                spent = True
                _kill(*gateway, delay)
        if then is not None:
            then()

    return _tick
