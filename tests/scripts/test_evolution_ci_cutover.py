"""The one-time comparison base of the pull request that moves the fork onto the layer.

Runs the real script of .github/actions/evolution-cutover-base against a small repository shaped
like that pull request: a base without evolution/UPSTREAM_RELEASE and a synthetic merge commit.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
ACTION = ROOT / ".github/actions/evolution-cutover-base/action.yml"
pytestmark = pytest.mark.platforms("posix")


def _git(repo, *args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True,
                          stdin=subprocess.DEVNULL, text=True, encoding="utf-8").stdout.strip()


def _commit(repo, name, text="x\n"):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", name)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def cutover(tmp_path):
    """(repo, release sha). The candidate records the old fork main as a parent but carries the tree of
    release + layer, and HEAD is the pull request's synthetic merge of it into that main."""
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("git and bash required")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    root = _commit(repo, "root.txt")
    old_main = _commit(repo, "fork.txt")
    _git(repo, "checkout", "-qb", "layer", root)
    release = _commit(repo, "upstream.txt")
    _git(repo, "tag", "-am", "release", "v9.9.9")
    layer = _commit(repo, "evolution/UPSTREAM_RELEASE", "9.9.9\n")
    head = _git(repo, "commit-tree", f"{layer}^{{tree}}", "-p", old_main, "-p", layer, "-m", "candidate")
    merge = _git(repo, "commit-tree", f"{layer}^{{tree}}", "-p", old_main, "-p", head, "-m", "merge")
    _git(repo, "update-ref", "refs/remotes/origin/main", old_main)
    _git(repo, "checkout", "-q", "--detach", merge)
    return repo, release


def _run(repo, tmp_path, event="pull_request"):
    script = YAML(typ="safe", pure=True).load(ACTION.read_text(encoding="utf-8"))["runs"]["steps"][0]["run"]
    output = tmp_path / "output"
    output.write_text("", encoding="utf-8")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "EVENT_NAME": event, "UPSTREAM_URL": str(repo),
           "GITHUB_OUTPUT": str(output)}
    result = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script], cwd=repo,
                            env=env, capture_output=True, text=True, encoding="utf-8", timeout=60,
                            stdin=subprocess.DEVNULL, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return output.read_text(encoding="utf-8").strip()


def test_base_without_the_marker_becomes_the_release(cutover, tmp_path):
    repo, release = cutover
    old_main = _git(repo, "rev-parse", "origin/main")
    assert _run(repo, tmp_path) == f"base={release}"
    assert _git(repo, "rev-parse", "HEAD^1") == release
    assert _git(repo, "diff", "--name-only", "HEAD^1", "HEAD") == "evolution/UPSTREAM_RELEASE"
    # The contributor check walks from origin/main: the old fork commits must stay behind it.
    assert _git(repo, "merge-base", "origin/main", "HEAD") == old_main


def test_only_a_pull_request_without_the_marker_is_touched(cutover, tmp_path):
    repo, _release = cutover
    base = _git(repo, "rev-parse", "HEAD^1")
    assert _run(repo, tmp_path, event="push") == "base="
    assert _git(repo, "rev-parse", "HEAD^1") == base
    merged = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "next.txt")
    assert _run(repo, tmp_path) == "base="
    assert _git(repo, "rev-parse", "HEAD^1") == merged
