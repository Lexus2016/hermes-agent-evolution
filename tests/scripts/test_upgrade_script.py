"""upgrade.sh moves an install onto the fork, or leaves it untouched and fails.

The script runs for real against local git repositories in ``tmp_path``; ``hermes``,
the published launcher and the image's interpreter are recording stubs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")

UPGRADE = Path(__file__).resolve().parents[2] / "upgrade.sh"

_HERMES_STUB = """#!/bin/sh
echo "hermes $*" >> "$CALLS"
case "$*" in
    --version) echo "Install directory: $INSTALL" ;;
    "update --help") echo "--yes --backup --set-channel" ;;
    "update --set-channel main") ;;
    update*)
        [ -n "$UPDATE_STAYS" ] && exit 0
        git -C "$INSTALL" fetch -q origin && git -C "$INSTALL" reset -q --hard origin/main
        mkdir -p "$INSTALL/.hermes/bin" && cp "$LAUNCHER" "$INSTALL/.hermes/bin/hermes" ;;
esac
"""

# Records the call, then the definitions the registrar was handed (its last argument).
_RECORDER = """#!/bin/sh
echo "run $*" >> "$CALLS"
for last in "$@"; do :; done
if [ -d "$last" ]; then ls "$last" >> "$CALLS"; fi
"""


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, encoding="utf-8", stdin=subprocess.DEVNULL).stdout.strip()


def _repo(path: Path, files: dict[str, str]) -> Path:
    for name, body in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(body, encoding="utf-8")
    _git(path, "init", "-q", "-b", "main")
    _git(path, "add", "-A")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "tree")
    return path


_IMAGE_FILES = {"uv.lock": "locked\n", "pm/lock.json": "{}\n", "pm/recovery.py": "",
                "docker/stage2-hook.sh": "boot\n", "docker/entrypoint.sh": "start\n", "code.py": "upstream\n"}
_FORK_FILES = {**_IMAGE_FILES, "code.py": "fork\n", "evolution/UPSTREAM_RELEASE": "1.1.0\n",
               "cron/evolution/research.yaml": "name: a\n", "cron/evolution/cron-autopause.yaml": "name: b\n"}


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    calls = tmp_path / "calls"
    calls.touch()
    _script(tmp_path / "bin" / "hermes", _HERMES_STUB)
    (tmp_path / "home").mkdir()
    return {
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "HERMES_HOME": str(tmp_path / "home" / ".hermes"),
        "CALLS": str(calls),
        "LAUNCHER": str(_script(tmp_path / "launcher", _RECORDER)),
        "INSTALL": str(tmp_path / "install"),
        "UPDATE_STAYS": "",
    }


def _upgrade(env: dict[str, str], *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(UPGRADE), "--no-star", "--no-auto-update", *flags], env=env,
                          capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=120, check=False)


def _calls(env: dict[str, str]) -> list[str]:
    return Path(env["CALLS"]).read_text(encoding="utf-8-sig").splitlines()


@pytest.fixture
def upstream_install(tmp_path: Path, env: dict[str, str]) -> Path:
    upstream = _repo(tmp_path / "upstream", _IMAGE_FILES)
    env["HERMES_REPO_URL"] = str(_repo(tmp_path / "fork", _FORK_FILES))
    install = Path(env["INSTALL"])
    subprocess.run(["git", "clone", "-q", str(upstream), str(install)], check=True, stdin=subprocess.DEVNULL)
    return install


@pytest.mark.parametrize("had_autopause", [False, True])
def test_join_moves_the_install_and_respects_a_removed_autopause_job(env, upstream_install, had_autopause):
    if had_autopause:
        home = Path(env["HERMES_HOME"])
        home.mkdir()
        (home / ".evolution_layer_autopause").touch()

    result = _upgrade(env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _git(upstream_install, "remote", "get-url", "origin") == env["HERMES_REPO_URL"]
    assert (upstream_install / "code.py").read_text(encoding="utf-8-sig") == "fork\n"
    calls = _calls(env)
    # The channel is recorded before the update, which would otherwise follow upstream releases.
    assert calls.index("hermes update --set-channel main") < calls.index("hermes update --yes --backup")
    assert "research.yaml" in calls
    assert ("cron-autopause.yaml" in calls) is not had_autopause


def test_update_that_stays_off_the_fork_is_a_failure(env, upstream_install):
    env["UPDATE_STAYS"] = "1"

    result = _upgrade(env)

    assert result.returncode != 0
    assert not any(line.startswith("run ") for line in _calls(env))

    # origin already names the fork, but the data was never carried over: back it up again.
    env["UPDATE_STAYS"] = ""
    assert _upgrade(env).returncode == 0
    assert _calls(env).count("hermes update --yes --backup") == 2


@pytest.fixture
def image(tmp_path: Path, env: dict[str, str]) -> Path:
    """A container's code tree: no .git, a docker stamp, the venv's own commands."""
    install = Path(env["INSTALL"])
    for name, body in {**_IMAGE_FILES, ".install_method": "docker\n"}.items():
        (install / name).parent.mkdir(parents=True, exist_ok=True)
        (install / name).write_text(body, encoding="utf-8")
    # The image makes this executable (COPY --chmod) although git records it as 644.
    (install / "docker" / "entrypoint.sh").chmod(0o755)
    _script(install / ".venv" / "bin" / "python", _RECORDER)
    _script(install / ".venv" / "bin" / "hermes", _RECORDER)
    real_id = shutil.which("id")
    _script(tmp_path / "bin" / "id", f'#!/bin/sh\n[ "$*" = -u ] && echo 0 && exit 0\nexec {real_id} "$@"\n')
    return install


def test_container_upgrade_swaps_the_source_tree(tmp_path, env, image):
    env["HERMES_REPO_URL"] = str(_repo(tmp_path / "fork", _FORK_FILES))

    result = _upgrade(env, "--in-container")

    assert result.returncode == 0, result.stdout + result.stderr
    assert (image / "code.py").read_text(encoding="utf-8-sig") == "fork\n"
    # Without it the next container start fails with "permission denied".
    assert os.access(image / "docker" / "entrypoint.sh", os.X_OK)
    calls = _calls(env)
    assert any("apply_layer_update" in line for line in calls)
    assert "research.yaml" in calls
    assert not any(line.startswith("hermes update") for line in calls)


@pytest.mark.parametrize("baked_file", ["uv.lock", "docker/stage2-hook.sh"])
def test_container_upgrade_refuses_before_touching_a_differing_image(tmp_path, env, image, baked_file):
    env["HERMES_REPO_URL"] = str(_repo(tmp_path / "fork", {**_FORK_FILES, baked_file: "changed\n"}))

    result = _upgrade(env, "--in-container")

    assert result.returncode != 0
    assert baked_file in result.stderr
    assert (image / "code.py").read_text(encoding="utf-8-sig") == "upstream\n"
    assert not (image / ".git").exists()


def test_docker_install_without_the_flag_changes_nothing(tmp_path, env, image):
    env["HERMES_REPO_URL"] = str(_repo(tmp_path / "fork", _FORK_FILES))

    result = _upgrade(env)

    assert result.returncode != 0
    assert (image / "code.py").read_text(encoding="utf-8-sig") == "upstream\n"
    assert not (image / ".git").exists()
