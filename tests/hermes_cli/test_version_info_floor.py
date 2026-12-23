"""The layer never reports a release older than the upstream one it is built on.

A client cloned from the fork has no ``v1.x`` tags, so git alone resolves an older CalVer
release and catalog plugins that need ``>=1.1.0`` are silently left disabled.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from hermes_cli.plugins_manifest import version_satisfies
from hermes_cli.version_info import _git_version_info, _reset_version_info_cache, get_version_info

_SHIPPED_FLOOR = Path(__file__).resolve().parents[2] / "evolution" / "UPSTREAM_RELEASE"


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)


def _layer_clone(repo: Path, *, calver_tag: str | None) -> Path:
    """A checkout that ships the layer's floor file and has no semver tags."""
    (repo / "evolution").mkdir(parents=True)
    if _SHIPPED_FLOOR.is_file():
        shutil.copy(_SHIPPED_FLOOR, repo / "evolution" / "UPSTREAM_RELEASE")
    (repo / "pyproject.toml").write_text('[project]\nversion = "0.23.6"\n', encoding="utf-8")
    _git(repo, "init", "-q")
    _commit(repo, "old release")
    if calver_tag:
        _git(repo, "tag", calver_tag)
    _commit(repo, "layer")
    return repo


@pytest.mark.parametrize("calver_tag", ["v2026.9.24", None])
def test_tagless_clone_reports_at_least_the_upstream_release(tmp_path, calver_tag):
    info = _git_version_info(_layer_clone(tmp_path, calver_tag=calver_tag))

    assert info.base_version == "1.1.0"
    assert version_satisfies(">=1.1.0", info.base_version)
    # Commits counted from an older tag say nothing about the floor release.
    assert info.distance is None
    assert info.derived_version == info.display_version == "1.1.0"


def test_a_newer_release_tag_beats_the_floor(tmp_path):
    repo = _layer_clone(tmp_path, calver_tag="v2026.9.24")
    _git(repo, "tag", "v1.2.0")
    _commit(repo, "after the release")

    info = _git_version_info(repo)

    assert (info.base_version, info.distance) == ("1.2.0", 1)


def test_stale_source_stamp_is_raised_to_the_floor(tmp_path, monkeypatch):
    """A pre-migration updater can stamp the new HEAD with the old release, and a stamp
    matching HEAD is trusted over git."""
    repo = _layer_clone(tmp_path, calver_tag="v2026.9.24")
    stamp = {"commit": _git(repo, "rev-parse", "HEAD"), "source": "git", "updateMechanism": "self",
             "baseVersion": "0.23.6", "displayVersion": "0.23.6+1", "distance": 1}
    stamp_file = repo / "install-stamp.json"
    stamp_file.write_text(json.dumps(stamp), encoding="utf-8")
    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: stamp_file)
    _reset_version_info_cache()
    try:
        info = get_version_info()
    finally:
        _reset_version_info_cache()

    assert (info.base_version, info.derived_version, info.distance) == ("1.1.0", "1.1.0", None)
