"""Evolution-layer contract: the fork's higher-privilege GitHub PATs never reach a child the agent
drives (terminal, background commands, execute_code, credentialed CLIs), and no skill or config can
pass them through. Cron scripts get them from the profile ``.env`` (tests/cron)."""

import os

import pytest

from terminal_backends.env_passthrough import clear_env_passthrough, register_env_passthrough
from terminal_backends.local import _make_run_env, _sanitize_subprocess_env, hermes_subprocess_env
from tools.code_execution_env import _scrub_child_env

FORK_TOKENS = ("GITHUB_PRIVATE_TOKEN", "GITHUB_EVOLUTION_TOKEN")

_BUILDERS = {
    "terminal": lambda: _make_run_env({}),
    "background": lambda: _sanitize_subprocess_env(dict(os.environ)),
    "execute_code": lambda: _scrub_child_env(dict(os.environ)),
    "scrubbed-cli": lambda: hermes_subprocess_env(),
    "credentialed-cli": lambda: hermes_subprocess_env(inherit_credentials=True),
}


@pytest.fixture(autouse=True)
def tokens(monkeypatch):
    for name in FORK_TOKENS:
        monkeypatch.setenv(name, f"fake-{name.lower()}")
    clear_env_passthrough()
    yield
    clear_env_passthrough()


@pytest.mark.parametrize("build", _BUILDERS.values(), ids=_BUILDERS)
def test_fork_github_tokens_never_reach_an_agent_child(build):
    register_env_passthrough(FORK_TOKENS)

    assert not set(FORK_TOKENS) & set(build())
