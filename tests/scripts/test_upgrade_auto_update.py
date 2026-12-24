"""scripts/install_auto_update.sh keeps one cron entry and leaves the user's own alone."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "install_auto_update.sh"

_CRONTAB_STUB = """#!/bin/sh
case "$1" in
    -l) cat "$TABLE" 2>/dev/null ;;
    -r) rm -f "$TABLE" ;;
    -) cat > "$TABLE" ;;
esac
"""


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    for name, body in (("crontab", _CRONTAB_STUB), ("hermes", "#!/bin/sh\n")):
        path = tmp_path / "bin" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)
    table = tmp_path / "table"
    table.write_text("0 1 * * * backup\n", encoding="utf-8")
    return {
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "TABLE": str(table),
    }


def _run(env: dict[str, str], *args: str) -> None:
    subprocess.run(["bash", str(SCRIPT), *args], env=env, check=True, capture_output=True,
                   stdin=subprocess.DEVNULL, timeout=60)


def _table(env: dict[str, str]) -> list[str]:
    return Path(env["TABLE"]).read_text(encoding="utf-8-sig").splitlines()


def test_reinstall_keeps_one_entry_and_remove_restores_the_table(env):
    _run(env)
    _run(env)

    ours = [line for line in _table(env) if "update --yes" in line]
    assert len(ours) == 1
    assert "HERMES_HOME=" not in ours[0]
    assert "0 1 * * * backup" in _table(env)

    _run(env, "--remove")
    assert _table(env) == ["0 1 * * * backup"]


def test_a_non_default_data_directory_reaches_cron(tmp_path, env):
    env["HERMES_HOME"] = str(tmp_path / "data")

    _run(env)

    assert any(f"HERMES_HOME='{tmp_path / 'data'}'" in line for line in _table(env))
