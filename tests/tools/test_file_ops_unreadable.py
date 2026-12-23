"""A file that exists but cannot be read is an error, never an empty file.

Real ``LocalEnvironment`` against ``tmp_path``. ``0o200`` (write-only) is the sharp case: the
atomic write would replace it through the directory, so a read that claims "empty" loses the data.
"""

import os

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations

pytestmark = [
    pytest.mark.platforms("posix"),
    pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root reads any mode"),
]

ORIGINAL = "precious data\n"


@pytest.fixture(params=["0", "1"], ids=["shell", "native"])
def ops(request, monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", request.param)
    env = LocalEnvironment(cwd=str(tmp_path))
    yield ShellFileOperations(env, cwd=str(tmp_path))
    env.cleanup()


@pytest.fixture(params=[0o200, 0o000], ids=["write-only", "no-access"])
def unreadable(request, tmp_path):
    path = tmp_path / "secret.txt"
    path.write_text(ORIGINAL)
    path.chmod(request.param)
    yield path
    path.chmod(0o600)


def test_read_of_unreadable_file_is_an_error(ops, unreadable):
    result = ops.read_file(str(unreadable))

    assert "cannot be read" in (result.error or ""), result
    assert "empty" not in (result.hint or "")


def test_write_does_not_replace_unreadable_file(ops, unreadable):
    result = ops.write_file(str(unreadable), "replacement\n")

    unreadable.chmod(0o600)
    assert unreadable.read_text() == ORIGINAL
    assert result.error
