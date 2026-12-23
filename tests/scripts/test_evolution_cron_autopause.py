"""Tests for scripts/evolution_cron_autopause.py against the real cron storage.

Every test runs under a temporary HERMES_HOME. Jobs and attempts are written by the real
``cron.jobs`` / ``cron.executions`` code (no mocks), and the e2e test runs the copied script
through the real scheduler runner with no argv patching.
"""

import shutil
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT = SCRIPTS / "evolution_cron_autopause.py"
REPO_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import evolution_cron_autopause as autopause
from cron import executions
from cron.executions import create_execution, finish_execution
from cron.jobs import create_job, get_job, load_jobs, pause_job, resume_job, save_jobs
from cron.unreachable_retry import STATE_KEY as RETRY_STATE_KEY

ERROR = "ValueError: provider rejected the request"


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "hermes-home"
    monkeypatch.setenv("HERMES_HOME", str(path))
    return path


@pytest.fixture
def make_job(home):
    def _make(name: str) -> str:
        job_id = create_job(prompt="noop", schedule="0 9 * * *", name=name)["id"]
        # Real storage, and it lives under the temporary home (never ~/.hermes).
        assert (home / "cron" / "jobs.json").is_file()
        return job_id

    return _make


def _attempt(job_id: str, error: str | None = None, *, cancelled: bool = False) -> None:
    row = create_execution(job_id, source="scheduler")
    finish_execution(row["id"], success=error is None, error=error, cancelled=cancelled)


def _fail(job_id: str, times: int, error: str = ERROR) -> None:
    for _ in range(times):
        _attempt(job_id, error)


def _main_output(capsys) -> str:
    assert autopause.main() == 0
    return capsys.readouterr().out


def _job(job_id: str) -> dict:
    job = get_job(job_id)
    assert job is not None
    return job


def test_ten_identical_failures_pause_only_the_failing_job(make_job, capsys):
    failing, healthy = make_job("flaky-job"), make_job("healthy-job")
    _fail(failing, 10)
    for _ in range(10):
        _attempt(healthy)

    lines = _main_output(capsys).splitlines()

    assert len(lines) == 1
    assert lines[0].startswith("auto-paused flaky-job (")
    paused = _job(failing)
    assert paused["enabled"] is False
    assert paused["state"] == "paused"
    assert "10 consecutive failures" in paused["paused_reason"]
    assert _job(healthy)["enabled"] is True


def test_nine_identical_failures_are_not_enough(make_job, capsys):
    job_id = make_job("flaky-job")
    _fail(job_id, 9)

    assert _main_output(capsys) == ""
    assert _job(job_id)["enabled"] is True


def test_job_without_history_prints_nothing(make_job, capsys):
    make_job("quiet-job")

    assert _main_output(capsys) == ""


def test_a_success_resets_the_streak(make_job, capsys):
    job_id = make_job("flaky-job")
    _fail(job_id, 6)
    _attempt(job_id)
    _fail(job_id, 6)

    assert _main_output(capsys) == ""
    assert _job(job_id)["enabled"] is True


def test_a_different_newest_error_breaks_the_streak(make_job, capsys):
    job_id = make_job("flaky-job")
    _fail(job_id, 9)
    _attempt(job_id, "RuntimeError: disk full")

    assert _main_output(capsys) == ""
    assert _job(job_id)["enabled"] is True


def test_durations_do_not_split_one_error_class(make_job, capsys):
    job_id = make_job("flaky-job")
    for i in range(10):
        _attempt(job_id, f"TimeoutError: timed out after {100 + i}s")

    assert _main_output(capsys).startswith("auto-paused flaky-job (")


def test_cancelled_attempts_do_not_break_the_streak(make_job, capsys):
    job_id = make_job("flaky-job")
    for i in range(10):
        _attempt(job_id, ERROR)
        if i == 4:
            _attempt(job_id, cancelled=True)

    assert _main_output(capsys).startswith("auto-paused flaky-job (")


def test_streak_survives_ledger_pruning_between_runs(make_job, capsys, monkeypatch):
    # The ledger keeps only the newest rows across all jobs. With a cap of 3, a run that read
    # the ledger afresh would see at most 3 failures and never reach 10.
    monkeypatch.setattr(executions, "MAX_TERMINAL_EXECUTIONS", 3)
    job_id = make_job("flaky-job")
    for _ in range(4):
        _fail(job_id, 2)
        assert _main_output(capsys) == ""

    _fail(job_id, 2)

    assert _main_output(capsys).startswith("auto-paused flaky-job (")


def test_active_retry_ladder_is_not_paused(make_job, capsys):
    job_id = make_job("flaky-job")
    _fail(job_id, 10)
    jobs = load_jobs()
    for record in jobs:
        if record["id"] == job_id:
            record[RETRY_STATE_KEY] = {"at": "2026-12-24T09:00:00+00:00"}
    save_jobs(jobs)

    assert _main_output(capsys) == ""
    assert _job(job_id)["enabled"] is True


def test_resumed_job_is_not_repaused_before_it_runs(make_job, capsys):
    job_id = make_job("flaky-job")
    _fail(job_id, 10)
    assert _main_output(capsys).startswith("auto-paused flaky-job (")

    resume_job(job_id)

    assert _main_output(capsys) == ""
    assert _job(job_id)["enabled"] is True


def test_identical_failure_after_resume_pauses_again(make_job, capsys):
    job_id = make_job("flaky-job")
    _fail(job_id, 10)
    _main_output(capsys)
    resume_job(job_id)

    _attempt(job_id, ERROR)

    assert _main_output(capsys).startswith("auto-paused flaky-job (")
    assert _job(job_id)["enabled"] is False


def test_operator_pause_then_resume_is_not_repaused(make_job, capsys):
    job_id = make_job("flaky-job")
    _fail(job_id, 10)
    pause_job(job_id, "operator stop")
    assert _main_output(capsys) == ""

    resume_job(job_id)

    assert _main_output(capsys) == ""
    assert _job(job_id)["enabled"] is True


def test_real_scheduler_runner_executes_the_copied_script(home, make_job, monkeypatch):
    """Runs the copied script through the real runner from HERMES_HOME/scripts, with no argv
    patching. The child has no checkout on sys.path (its sys.path[0] is the scripts dir), so it
    finds ``cron`` through EVOLUTION_REPO_DIR, which the child inherits."""
    from cron.scheduler_script import _run_job_script

    monkeypatch.setenv("EVOLUTION_REPO_DIR", str(REPO_ROOT))
    scripts_dir = home / "scripts"
    scripts_dir.mkdir(parents=True)
    shutil.copyfile(SCRIPT, scripts_dir / SCRIPT.name)
    job_id = make_job("flaky-job")
    _fail(job_id, 10)

    ok, output = _run_job_script(SCRIPT.name)

    assert ok, output
    assert output.startswith("auto-paused flaky-job (")
    assert _job(job_id)["enabled"] is False
