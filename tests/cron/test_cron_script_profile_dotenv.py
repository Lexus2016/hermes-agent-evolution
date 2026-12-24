"""Evolution-layer contract: a cron script receives the owning profile's whole ``.env``.

Existing client jobs (``no_agent`` and pre-run scripts) read provider keys, GitHub and bot tokens
straight from their environment. The values are fake, and the probe prints only MATCH / ABSENT /
OTHER, so output redaction cannot hide a result.
"""

import os
import textwrap

import pytest

from agent import secret_scope
from cron import scheduler
from cron.scheduler_prompt import _build_job_prompt
from cron.scheduler_script import _run_job_script
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

SECRETS = {
    "OPENROUTER_API_KEY": "fake-openrouter",
    "GITHUB_TOKEN": "fake-github",
    "TELEGRAM_BOT_TOKEN": "fake-telegram",
    "GITHUB_PRIVATE_TOKEN": "fake-private",
    "GITHUB_EVOLUTION_TOKEN": "fake-bot",
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / ".hermes"
    (path / "scripts").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(path))
    for name in (*SECRETS, "GH_TOKEN", "LAUNCH_ONLY_SETTING"):
        monkeypatch.delenv(name, raising=False)
    return path


def _write_env(home_dir, values):
    (home_dir / ".env").write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")


def _probe(home_dir, expected, name="probe.py"):
    """A script printing one ``NAME:STATE`` word per expected variable."""
    (home_dir / "scripts" / name).write_text(textwrap.dedent(f"""\
        import os
        for key, value in {expected!r}.items():
            got = os.environ.get(key)
            state = "ABSENT" if got is None else "MATCH" if got == value else "OTHER"
            print(key.lower().replace("_", "-"), state)
        """), encoding="utf-8")
    return name


def _states(output):
    return dict(line.split() for line in output.splitlines() if line.count(" ") == 1)


def _all(expected, state):
    return {key.lower().replace("_", "-"): state for key in expected}


def test_script_receives_the_profile_dotenv_read_at_each_run(home):
    _write_env(home, SECRETS)
    later = {**SECRETS, "GH_TOKEN": "fake-added-later"}
    script = _probe(home, later)
    environ_before = dict(os.environ)

    ok, output = _run_job_script(script)
    assert ok, output
    assert _states(output) == {**_all(SECRETS, "MATCH"), "gh-token": "ABSENT"}

    _write_env(home, later)  # added after the scheduler process started
    ok, output = _run_job_script(script)
    assert ok, output
    assert _states(output) == _all(later, "MATCH")
    assert dict(os.environ) == environ_before


def test_pre_run_script_receives_the_profile_dotenv(home):
    _write_env(home, SECRETS)
    script = _probe(home, SECRETS)

    prompt = _build_job_prompt({"id": "prerun", "prompt": "report", "script": script})

    assert _states(prompt) == {**_states(prompt), **_all(SECRETS, "MATCH")}


@pytest.mark.parametrize("from_dotenv", [None, "/from/dotenv"], ids=["resolved-home", "dotenv-wins"])
def test_hermes_home_is_always_exported_and_the_dotenv_value_wins(home, monkeypatch, from_dotenv):
    monkeypatch.delenv("HERMES_HOME")  # a default install: nothing in the process env names it
    monkeypatch.setattr(scheduler, "_hermes_home", home)
    _write_env(home, {"HERMES_HOME": from_dotenv} if from_dotenv else {})
    script = _probe(home, {"HERMES_HOME": from_dotenv or str(home)})

    ok, output = _run_job_script(script)

    assert ok, output
    assert _states(output) == {"hermes-home": "MATCH"}


def test_an_undecodable_dotenv_does_not_stop_the_script(home):
    (home / ".env").write_bytes(b"BROKEN=\xff\xfe\n")
    (home / "scripts" / "plain.py").write_text('print("ran")\n', encoding="utf-8")

    assert _run_job_script("plain.py") == (True, "ran")


@pytest.mark.parametrize("multiplex", [False, True], ids=["single", "multiplex"])
def test_a_script_sees_only_its_own_profiles_dotenv(home, monkeypatch, multiplex):
    launch_values = {"OPENROUTER_API_KEY": "fake-launch", "LAUNCH_ONLY_SETTING": "launch"}
    routed_values = {"GITHUB_TOKEN": "fake-routed"}
    expected = {**launch_values, **routed_values}
    routed = home / "profiles" / "ops"
    (routed / "scripts").mkdir(parents=True)
    _write_env(home, launch_values)
    _write_env(routed, routed_values)
    for name, value in launch_values.items():
        monkeypatch.setenv(name, value)  # what the launch process's dotenv load did
    _probe(home, expected)
    _probe(routed, expected)

    home_token = set_hermes_home_override(str(routed))
    context_token = secret_scope.set_multiplex_context(multiplex)
    scope_token = secret_scope.set_secret_scope(dict(routed_values))
    try:
        ok, output = _run_job_script("probe.py")
    finally:
        secret_scope.reset_secret_scope(scope_token)
        secret_scope.reset_multiplex_context(context_token)
        reset_hermes_home_override(home_token)

    assert ok, output
    assert _states(output) == {**_all(launch_values, "ABSENT"), **_all(routed_values, "MATCH")}

    ok, output = _run_job_script("probe.py")  # the launch profile's own job
    assert ok, output
    assert _states(output) == {**_all(launch_values, "MATCH"), **_all(routed_values, "ABSENT")}
