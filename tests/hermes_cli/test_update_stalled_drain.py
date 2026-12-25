"""A gateway whose graceful stop died half-way (``draining``, nothing in flight, deaf to SIGTERM)
is force-killed by the updater's restart wait, so the successor can start; any doubt leaves it."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from gateway.status import get_process_start_time
from hermes_cli import gateway as gw
from hermes_cli import stalled_drain, update_pause_record
from hermes_cli import update_cmd_posix_pause as pause
from hermes_cli import update_cmd_windows

pytestmark = [pytest.mark.platforms("posix"), pytest.mark.spawns_gateway_lookalike]

_STUB = """
import signal, sys, time
for sig in (signal.SIGTERM, signal.SIGUSR1):
    signal.signal(sig, signal.SIG_IGN)
print("ready", flush=True)
time.sleep(60)
"""


@pytest.fixture
def stuck_command(tmp_path, monkeypatch):
    """Argv and home of a program that reads as a gateway, ignores SIGTERM and SIGUSR1, and never exits."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    script = tmp_path / "gateway" / "run.py"
    script.parent.mkdir()
    script.write_text(_STUB, encoding="utf-8")
    return SimpleNamespace(argv=[sys.executable, str(script)], home=home)


@pytest.fixture
def stuck(stuck_command):
    proc = subprocess.Popen(stuck_command.argv, stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"
    threading.Thread(target=proc.wait, daemon=True).start()  # reap: a zombie still reads as alive
    proc.home = stuck_command.home
    yield proc
    proc.kill()
    proc.wait(timeout=5)
    proc.stdout.close()


def _publish(proc, **overrides):
    record = {
        "pid": proc.pid, "kind": "hermes-gateway", "argv": list(proc.args),
        "start_time": get_process_start_time(proc.pid), "gateway_state": "draining", "active_agents": 0,
        "updated_at": datetime.now(UTC).isoformat(), **overrides,
    }
    (proc.home / "gateway_state.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture(autouse=True)
def _short_delay(monkeypatch):
    monkeypatch.setattr(stalled_drain, "STALLED_DRAIN_KILL_AFTER_S", 0.3)


def _restart(proc, *, budget):
    return gw._graceful_restart_via_sigusr1(proc.pid, budget)


def test_an_idle_draining_gateway_that_will_not_exit_is_killed(stuck, capsys):
    _publish(stuck)
    assert _restart(stuck, budget=15.0) is True  # "exited": the caller goes on to start the successor
    assert stuck.wait(timeout=5) == -signal.SIGKILL
    assert f"Gateway PID {stuck.pid} stayed draining with no active work" in capsys.readouterr().out


@pytest.mark.parametrize("state", [
    pytest.param({"active_agents": 1}, id="active-agents"),
    pytest.param({"active_agents": None}, id="no-agent-count"),
    pytest.param({"active_agents": "0"}, id="garbled-agent-count"),
    pytest.param({"active_work": [{"kind": "process"}]}, id="uncounted-background-work"),
    pytest.param({"gateway_state": "running"}, id="not-draining"),
    pytest.param({"updated_at": (datetime.now(UTC) - timedelta(seconds=600)).isoformat()}, id="stale"),
    pytest.param({"pid": os.getpid()}, id="another-pid"),
    pytest.param({"start_time": 1}, id="recycled-pid"),
])
def test_any_doubt_leaves_the_gateway_alive(stuck, state):
    _publish(stuck, **state)
    assert _restart(stuck, budget=1.5) is False
    assert stuck.poll() is None


@pytest.mark.parametrize("content", [None, "{not json"], ids=["missing", "corrupt"])
def test_an_unreadable_state_file_leaves_the_gateway_alive(stuck, content):
    if content is not None:
        (stuck.home / "gateway_state.json").write_text(content, encoding="utf-8")
    assert _restart(stuck, budget=1.5) is False
    assert stuck.poll() is None


def test_nothing_is_killed_before_the_delay(stuck, monkeypatch):
    _publish(stuck)
    monkeypatch.setattr(stalled_drain, "STALLED_DRAIN_KILL_AFTER_S", 30.0)
    assert _restart(stuck, budget=1.5) is False
    assert stuck.poll() is None


def test_work_reappearing_restarts_the_delay(stuck, monkeypatch):
    clock, kills = [0.0], []
    monkeypatch.setattr(stalled_drain.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(stalled_drain, "_kill", lambda pid, born, after_s: kills.append((clock[0], pid)))
    watch = stalled_drain.stalled_drain_watch(stuck.pid, born=get_process_start_time(stuck.pid), after_s=90.0)
    for now, agents in ((0, 0), (60, 1), (61, 0), (150, 0), (151, 0), (400, 0)):  # idle again only since t=61
        clock[0] = now
        _publish(stuck, active_agents=agents)
        watch()
    assert kills == [(151, stuck.pid)]  # once, a full delay after the work was gone


def test_a_launchd_job_pid_reaches_the_gateway_it_wraps(tmp_path, stuck_command, monkeypatch):
    """launchd owns the ``osascript`` wrapper's pid; the state file names the gateway below it."""
    wrapper_source = ("import signal, subprocess, sys\n"
                      "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                      "child = subprocess.Popen(sys.argv[1:])\n"
                      "print(child.pid, flush=True)\n"
                      "sys.exit(128 - child.wait())\n")
    wrapper = subprocess.Popen([sys.executable, "-c", wrapper_source, *stuck_command.argv],
                               stdout=subprocess.PIPE, text=True)
    gateway_pid = int(wrapper.stdout.readline())
    try:
        assert wrapper.stdout.readline().strip() == "ready"
        _publish(SimpleNamespace(pid=gateway_pid, args=stuck_command.argv, home=stuck_command.home))
        monkeypatch.setattr(pause, "_drain_budget", lambda: 15.0)
        monkeypatch.setattr(pause, "_ask_to_drain", lambda entry: True)
        monkeypatch.setattr(pause, "_disarm", lambda entry: None)
        monkeypatch.setattr(update_pause_record, "mark_stop_sent", lambda token, pid: None)
        entry = {"kind": "launchd", "label": "ai.hermes.gateway-test", "pid": wrapper.pid, "home": None,
                 "ct": get_process_start_time(wrapper.pid)}
        pause._stop_gateways({}, [entry])
        assert wrapper.wait(timeout=5) == 128 + signal.SIGKILL  # non-zero: KeepAlive relaunches the job
    finally:
        for pid in (gateway_pid, wrapper.pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        wrapper.wait(timeout=5)
        wrapper.stdout.close()


def test_the_pre_update_pause_kills_it_too(stuck, monkeypatch):
    """The pause has its own wait; without the watch there it would leave the gateway "restart
    pending" and every later wait would skip it."""
    _publish(stuck)
    monkeypatch.setattr(pause, "_drain_budget", lambda: 15.0)
    monkeypatch.setattr(pause, "_ask_to_drain", lambda entry: True)
    monkeypatch.setattr(update_pause_record, "mark_stop_sent", lambda token, pid: None)
    entry = {"pid": stuck.pid, "home": str(stuck.home), "ct": get_process_start_time(stuck.pid)}
    pause._stop_gateways({}, [entry])  # returns: nothing left running, nothing refused
    assert stuck.wait(timeout=5) == -signal.SIGKILL


def test_the_windows_pause_wait_kills_it_too(stuck):
    """Platform-neutral wait; the native ``taskkill`` branch of ``terminate_pid`` is not run here."""
    _publish(stuck)
    assert update_cmd_windows._wait_for_windows_update_gateway_exit([stuck.pid], timeout=15.0) == set()
    assert stuck.wait(timeout=5) == -signal.SIGKILL
