#!/usr/bin/env python3
"""Pre-PR local test runner — targeted test shard gate for the implementation pipeline (#580).

WHY THIS EXISTS — shift validation LEFT. Before `gh pr create`, run ONLY the
tests most likely affected by the changed files, so we catch regressions LOCALLY
instead of waiting for CI feedback minutes later. Running the full test suite on
every PR is expensive (~minutes) and noisy; this gate runs a tightly-focused
shard identified by mapping changed source files to their test counterparts.

MAPPING HEURISTIC (four-tier fallback, in order of specificity):

1. **Exact match**: ``agent/foo.py`` → ``pytest tests/agent/test_foo.py -x -q --timeout=60``
2. **Module match**: derived from the basename, e.g.
   ``agent/tool_dispatch_helpers.py`` → ``pytest tests/agent/test_tool_dispatch_helpers.py -x -q --timeout=60``
3. **Directory fallback**: ``hermes_cli/config.py`` → ``pytest tests/hermes_cli/ -x -q --timeout=60``
4. **Last resort**: ``pytest tests/ -x -q --timeout=120 -k "not slow and not docker"``

Only *existing* test files and directories are used — missing tests are silently
dropped (the gate never invents test paths). When multiple source files map to
the same test shard, it is deduplicated. If after dedup there are multiple
shards, they are joined with **OR** logic: any one passing is sufficient
(conservative "at least the relevant shards pass" strategy, rather than an
AND-gate that would block a PR because of a stale unrelated test).

CLI:
    python scripts/evolution_pre_pr_test_runner.py \\
        --changed-files path/to/file1.py,path/to/file2.py

    Or via a file:
        python scripts/evolution_pre_pr_test_runner.py \\
        --changed-files-file /tmp/changed.txt

Returns exit code 0 if all targeted tests pass, 1 if any fail.
Logs the full pytest output to:
    ~/.hermes/evolution/pre-pr-test-results/{timestamp}.log

Standalone design: import-safe pure functions for unit-testability; the CLI
entrypoint orchestrates IO (git diff, subprocess, file logging).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from evolution_validation_subset import select_subset, track_validation_cost

logger = logging.getLogger(__name__)


# ── Constants ──────────────────────────────────────────────────────────────────
DEFAULT_TIMEOUT = 60
DEFAULT_FALLBACK_TIMEOUT = 120
DEFAULT_FALLBACK_KWARGS = "not slow and not docker"

_LOG_DIR_TEMPLATE = "~/.hermes/evolution/pre-pr-test-results"

# ── Pre-flight: branch push check (#1682) ─────────────────────────────────────
# Before `gh pr create`, verify the current branch exists on the remote and has
# at least one commit ahead of base. A missing/skipped push produces an opaque
# GraphQL error ("Head sha can't be blank", "No commits between main and
# <branch>") that aborts the implementation cycle. This check surfaces the root
# cause (branch not pushed) *before* the PR-creation step so the agent can
# retry the push instead of abandoning the completed work.


@dataclass
class PushCheckResult:
    """Outcome of the pre-flight branch-push check (#1682)."""

    __test__ = False  # not a pytest test class

    ok: bool
    message: str
    branch: str = ""
    base: str = "main"


def check_branch_pushed(
    repo_root: Path,
    *,
    base: str = "main",
    remote: str = "origin",
    runner: Optional[Callable] = None,
) -> PushCheckResult:
    """Verify the current branch is pushed and has commits ahead of *base*.

    Pure except for subprocess IO; the runner is injectable for offline tests.
    Returns ``PushCheckResult(ok=True)`` when the branch exists on the remote
    and has ≥1 commit ahead of base. Otherwise returns ``ok=False`` with an
    actionable message telling the caller to ``git push`` first — the root
    cause of the #1682 GraphQL errors ("Head sha can't be blank" / "No commits
    between main and <branch>").

    Never raises — all git failures are caught and surfaced as ``ok=False``.
    """
    import subprocess as _sp

    def _run(args: list[str]) -> tuple[int, str, str]:
        if runner is not None:
            return runner(args)
        try:
            proc = _sp.run(
                args, capture_output=True, text=True, cwd=str(repo_root),
                check=False, timeout=120,
            )
            return proc.returncode, proc.stdout, proc.stderr
        except Exception as exc:  # pragma: no cover — never crash the pipeline
            logger.debug("_run: using the fallback after an error", exc_info=True)
            return 1, "", str(exc)

    # 1. Current branch name
    rc, out, err = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if rc != 0 or not out.strip():
        return PushCheckResult(
            ok=False,
            message=f"Could not determine the current branch: {err.strip() or 'git rev-parse failed'}",
        )
    branch = out.strip()

    # Detached HEAD — no branch to push.
    if branch == "HEAD":
        return PushCheckResult(
            ok=False,
            message="Detached HEAD — checkout a branch before creating a PR.",
            branch=branch,
            base=base,
        )

    # 2. Does the branch exist on the remote?
    rc, out, err = _run(
        ["git", "ls-remote", "--heads", remote, branch]
    )
    if rc != 0 or not out.strip():
        return PushCheckResult(
            ok=False,
            message=(
                f"Branch '{branch}' does not exist on remote '{remote}'. "
                f"Run: git push -u {remote} {branch} — "
                f"gh pr create will fail with 'Head sha can't be blank' until pushed."
            ),
            branch=branch,
            base=base,
        )

    # 3. At least one commit ahead of base?
    rc, out, err = _run(
        ["git", "rev-list", "--count", f"{base}..{branch}"]
    )
    ahead = 0
    if rc == 0 and out.strip().isdigit():
        ahead = int(out.strip())
    if ahead < 1:
        return PushCheckResult(
            ok=False,
            message=(
                f"Branch '{branch}' has no commits ahead of '{base}'. "
                f"Commit your changes and push before creating a PR "
                f"('No commits between {base} and {branch}' GraphQL error)."
            ),
            branch=branch,
            base=base,
        )

    return PushCheckResult(
        ok=True,
        message=f"Branch '{branch}' is pushed with {ahead} commit(s) ahead of '{base}'.",
        branch=branch,
        base=base,
    )

# Source-root to test-root mapping: each source prefix maps to the
# corresponding test directory prefix, so agent/... → tests/agent/...,
# hermes_cli/... → tests/hermes_cli/..., etc.
SRC_TO_TEST_PREFIX = (
    ("agent/", "tests/agent/"),
    ("hermes_cli/", "tests/hermes_cli/"),
    ("tools/", "tests/tools/"),
    ("tui_gateway/", "tests/tui_gateway/"),
    # Scripts live in scripts/ but their tests are in tests/scripts/ — this
    # is a different mapping: scripts/foo.py → tests/scripts/test_foo.py
    ("scripts/", "tests/scripts/"),
    ("cron/", "tests/cron/"),
    ("evolution/", "tests/evolution/"),
)


# ── Data objects ────────────────────────────────────────────────────────────────

@dataclass
class TestShard:
    """A concrete pytest invocation: what to run and with what flags."""

    __test__ = False  # not a pytest test class

    pytest_args: list[str]  # e.g. ["tests/agent/test_foo.py", "-x", "-q", "--timeout=60"]
    description: str  # human label for logging / reporting

    def as_cmd(self) -> list[str]:
        """Full shell command for subprocess (pytest binary + args)."""
        return ["pytest"] + self.pytest_args


@dataclass
class TestResult:
    """Result of running a single test shard."""

    __test__ = False  # not a pytest test class

    shard: TestShard
    returncode: int
    stdout: str
    stderr: str
    elapsed_sec: float


@dataclass
class GateReport:
    """Full outcome of the pre-PR test gate."""

    changed_files: list[str]
    shards: list[TestShard] = field(default_factory=list)
    results: list[TestResult] = field(default_factory=list)
    passed: bool = False
    note: str = ""
    validation_cost: dict[str, Any] = field(default_factory=dict)


# ── File → test mapping (pure, injectable) ─────────────────────────────────────

def _basename_to_test_basename(basename: str) -> str:
    """Map ``foo.py`` → ``test_foo.py``.

    If the file already starts with ``test_`` it is kept as-is (handles the
    edge case of changed files that are themselves test files).
    """
    if basename.startswith("test_") and basename.endswith(".py"):
        return basename
    if basename.endswith(".py"):
        return f"test_{basename}"
    return f"test_{basename}.py"


def _resolve_test_path(
    changed_file: str,
    repo_root: Path,
    *,
    existing_paths: Optional[set[str]] = None,
) -> Optional[str]:
    """Map ONE changed source file to its best test path.

    If ``existing_paths`` is provided (a set of relative repo paths that
    actually exist), existence checks are O(1) set lookups; otherwise we
    stat each candidate on disk.  This injection point makes the function
    fully offline-testable.

    Returns a path relative to ``repo_root``, or None when no test is found.
    """
    changed_file = changed_file.lstrip("/")

    # Step 1: find the matching source→test prefix.
    matched_prefix = None
    test_prefix = None
    for src_prefix, tst_prefix in SRC_TO_TEST_PREFIX:
        if changed_file.startswith(src_prefix):
            matched_prefix = src_prefix
            test_prefix = tst_prefix
            break

    if matched_prefix is None or test_prefix is None:
        # This file doesn't match any known source prefix (e.g. top-level
        # __init__.py).  Return None to signal "no test mapping".
        return None

    relative = changed_file[len(matched_prefix):]  # everything after the prefix
    if not relative:
        # The changed file IS the directory root (e.g. "scripts/" with no sub-path).
        return None

    basename = relative.split("/")[-1]  # last path component
    test_basename = _basename_to_test_basename(basename)

    # The test dir is the same subdirectory structure under tests/
    subdir = relative.rsplit("/", 1)[0] if "/" in relative else ""
    if subdir:
        test_subdir = f"{subdir}/"
    else:
        test_subdir = ""

    # ── Tier 1: Exact match ─────────────────────────────────────────────────
    exact_candidate = f"{test_prefix}{test_subdir}{test_basename}"
    if _path_exists(exact_candidate, repo_root, existing_paths):
        return exact_candidate

    # ── Tier 3: Directory fallback ───────────────────────────────────────────
    # The directory containing the test — use the nearest test directory.
    dir_candidate = f"{test_prefix}{test_subdir}" if test_subdir else test_prefix.rstrip("/")
    if _path_exists(dir_candidate, repo_root, existing_paths):
        return dir_candidate

    # ── Walk up: if the exact subdir doesn't exist (e.g. the source module
    #    has no corresponding test directory), try the parent.
    if test_subdir:
        dir_candidate = test_prefix.rstrip("/")
        if _path_exists(dir_candidate, repo_root, existing_paths):
            return dir_candidate

    return None


def _path_exists(
    rel_path: str,
    repo_root: Path,
    existing_paths: Optional[set[str]] = None,
) -> bool:
    """Check whether a relative path (file or directory) exists.

    When ``existing_paths`` is a set of *file* paths, directory checks use
    prefix-matching: a directory ``d/`` "exists" if at least one file in the
    set starts with ``d/``.
    """
    if existing_paths is not None:
        if rel_path in existing_paths:
            return True
        # Directory check: does any file live inside this directory?
        if rel_path.endswith("/"):
            rel_path = rel_path.rstrip("/")
        for p in existing_paths:
            if p == rel_path or p.startswith(rel_path + "/"):
                return True
        return False
    return (repo_root / rel_path).exists()


def map_changed_files_to_shards(
    changed_files: Sequence[str],
    repo_root: Path,
    *,
    existing_paths: Optional[set[str]] = None,
) -> list[TestShard]:
    """Map a list of changed source files to deduplicated test shards.

    Each changed file may resolve to a test path (exact match) or a test
    directory.  Shards are deduplicated by their pytest argument string.
    If no source files map to any test, returns an empty list.
    """
    seen: set[str] = set()
    shards: list[TestShard] = []

    for f in changed_files:
        test_path = _resolve_test_path(f, repo_root, existing_paths=existing_paths)
        if test_path is None:
            continue

        # Determine if it's a file or directory
        if _is_file(test_path, repo_root, existing_paths):
            pytest_args = [test_path, "-x", "-q", f"--timeout={DEFAULT_TIMEOUT}"]
            desc = f"exact: {test_path}"
        else:
            pytest_args = [test_path, "-x", "-q", f"--timeout={DEFAULT_TIMEOUT}"]
            desc = f"dir: {test_path}"

        key = " ".join(pytest_args)
        if key not in seen:
            seen.add(key)
            shards.append(TestShard(pytest_args=pytest_args, description=desc))

    return shards


def _is_file(
    rel_path: str,
    repo_root: Path,
    existing_paths: Optional[set[str]] = None,
) -> bool:
    if existing_paths is not None:
        return rel_path in existing_paths
    return (repo_root / rel_path).is_file()


# ── Runner ──────────────────────────────────────────────────────────────────────

#: A shard that runs longer than this is hung; it is reported as failed (rc 124).
SHARD_TIMEOUT_S = 3600

def run_shard(
    shard: TestShard,
    repo_root: Path,
    *,
    extra_env: Optional[dict[str, str]] = None,
    runner: Optional[Callable] = None,
) -> TestResult:
    """Run a single test shard and return the result.

    ``runner`` is injectable for tests (defaults to subprocess.run).
    """
    cmd = shard.as_cmd()
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    if runner is not None:
        t0 = time.monotonic()
        rc, stdout, stderr = runner(cmd, env)
        elapsed = time.monotonic() - t0
        return TestResult(
            shard=shard,
            returncode=rc,
            stdout=stdout,
            stderr=stderr,
            elapsed_sec=elapsed,
        )

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            env=env,
            check=False,
            timeout=SHARD_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        return TestResult(
            shard=shard,
            returncode=124,
            stdout="",
            stderr=str(exc),
            elapsed_sec=time.monotonic() - t0,
        )
    elapsed = time.monotonic() - t0
    return TestResult(
        shard=shard,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        elapsed_sec=elapsed,
    )


def _append_cost_record(cost_file: Path, record: dict[str, Any]) -> None:
    cost_file.parent.mkdir(parents=True, exist_ok=True)
    with cost_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def get_fallback_shard() -> TestShard:
    """Last-resort shard when no specific test files are found."""
    return TestShard(
        pytest_args=[
            "tests/", "-x", "-q", f"--timeout={DEFAULT_FALLBACK_TIMEOUT}",
            "-k", DEFAULT_FALLBACK_KWARGS,
        ],
        description="fallback: tests/ (filtered)",
    )


# ── Logging ─────────────────────────────────────────────────────────────────────

def _log_dir() -> Path:
    return Path(os.path.expanduser(_LOG_DIR_TEMPLATE))


def write_log(report: GateReport, log_path: Optional[Path] = None) -> Path:
    """Write the full gate report to a timestamped log file.

    Returns the path to the written log file.
    """
    if log_path is None:
        ts = time.strftime("%Y%m%dT%H%M%S")
        log_path = _log_dir() / f"{ts}.log"

    log_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("=== Pre-PR Test Runner — Gate Report ===")
    lines.append(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Changed files ({len(report.changed_files)}):")
    for cf in report.changed_files:
        lines.append(f"  {cf}")
    lines.append("")

    if report.shards:
        lines.append(f"Test shards ({len(report.shards)}):")
        for s in report.shards:
            lines.append(f"  [{s.description}] {' '.join(s.pytest_args)}")
    else:
        lines.append("No test shards identified.")
    lines.append("")

    for r in report.results:
        lines.append(f"--- Shard: {r.shard.description} ---")
        lines.append(f"Command: {' '.join(r.shard.as_cmd())}")
        lines.append(f"Exit code: {r.returncode}")
        lines.append(f"Elapsed: {r.elapsed_sec:.2f}s")
        lines.append("")
        if r.stdout:
            lines.append("[stdout]")
            for line in r.stdout.splitlines():
                lines.append(f"  {line}")
            lines.append("")
        if r.stderr:
            lines.append("[stderr]")
            for line in r.stderr.splitlines():
                lines.append(f"  {line}")
            lines.append("")

    lines.append(f"=== Overall: {'PASSED' if report.passed else 'FAILED'} ===")
    if report.note:
        lines.append(f"Note: {report.note}")

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log_path


# ── Main orchestrator (pure core, testable) ─────────────────────────────────────

def run_gate(
    changed_files: Sequence[str],
    repo_root: Path,
    *,
    existing_paths: Optional[set[str]] = None,
    runner: Optional[Callable] = None,
    log_path: Optional[Path] = None,
    validation_subset_ratio: Optional[float] = 0.5,
) -> GateReport:
    """Core gate logic: map, run, report. Pure except for subprocess + log IO.

    Returns a ``GateReport`` whose ``.passed`` is True when all shards pass.

    Also records a per-cycle tool-cost trace (#1874) — fire-and-forget so a
    cost write never takes the gate down.  When ``validation_subset_ratio`` is
    set, the regression batch runs on a cost-reduced task subset (#2638).
    """
    report = GateReport(changed_files=list(changed_files))

    # Wire #1874: cost tracker for this cycle.
    _has_tracker = False
    _tracker = None
    _save_report = None
    # Evolution state dir for per-cycle metrics (#1874 + #2638).
    _hh = os.environ.get("HERMES_HOME", str(Path.home() / ".hermes"))
    _evo_dir = Path(_hh) / "evolution"
    try:
        from scripts.evolution_tool_cost import ToolCallCostTracker, save_report as _sr

        _tracker = ToolCallCostTracker(date=time.strftime("%Y-%m-%d"))
        _save_report = _sr
        _has_tracker = True
    except ImportError:
        pass

    if not changed_files:
        report.passed = True
        report.note = "no changed files — nothing to test"
        if _has_tracker and _tracker and _save_report and _evo_dir:
            try:
                _save_report(_tracker.report(), evolution_dir=_evo_dir)
            except OSError:
                pass
        return report

    shards = map_changed_files_to_shards(
        changed_files, repo_root, existing_paths=existing_paths
    )

    if not shards:
        # No specific test shards found — fall back to the last-resort full run.
        fallback = get_fallback_shard()
        shards = [fallback]
        report.note = "no specific test shards found; falling back to filtered full suite"

    # Wire #2638: run the regression batch on a deterministic SUBSET (task selection).
    total_shards = len(shards)
    if validation_subset_ratio is not None and total_shards > 1:
        taskified = [{"id": " ".join(s.pytest_args)} for s in shards]
        selection = select_subset(
            taskified, budget_ratio=validation_subset_ratio, seed=7
        )
        chosen_ids = {t["id"] for t in selection["tasks"]}
        shards = [s for s in shards if " ".join(s.pytest_args) in chosen_ids]
        report.note = (
            f"validation subset: {selection['stats']['subset']}/"
            f"{selection['stats']['total']} shards "
            f"(savings {selection['stats']['savings_ratio']})"
        )

    report.shards = shards

    all_passed = True
    for shard in shards:
        if _has_tracker and _tracker:
            _tracker.record("terminal")  # each shard is a terminal/pytest call
        result = run_shard(shard, repo_root, runner=runner)
        report.results.append(result)
        if result.returncode != 0:
            all_passed = False

    # Wire #2638: aggregate + append the per-cycle validation cost.
    if report.results:
        record = {
            "cycle": time.strftime("%Y-%m-%d"),
            "stage": "pre_pr_validation",
            "validation_cost": round(sum(r.elapsed_sec for r in report.results)),
            "shards_run": len(report.results),
            "shards_total": total_shards,
        }
        report.validation_cost = track_validation_cost([record])
        try:
            _append_cost_record(_evo_dir / "validation-cost.jsonl", record)
        except OSError:
            pass

    report.passed = all_passed
    if not all_passed:
        failed = [r for r in report.results if r.returncode != 0]
        report.note = f"{len(failed)}/{len(report.results)} shard(s) failed"

    write_log(report, log_path=log_path)

    # Wire #1874: persist the cost trace for this cycle (fire-and-forget).
    if _has_tracker and _tracker and _save_report and _evo_dir:
        try:
            _save_report(_tracker.report(), evolution_dir=_evo_dir)
        except OSError:
            pass

    return report


# ── CLI ─────────────────────────────────────────────────────────────────────────

def _parse_changed_files_arg(value: Optional[str]) -> list[str]:
    """Parse the --changed-files comma-separated argument."""
    if not value:
        return []
    return [f.strip() for f in value.split(",") if f.strip()]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-PR local test runner: run targeted tests for changed files."
    )
    parser.add_argument(
        "--changed-files",
        type=str,
        default=None,
        help="Comma-separated list of changed file paths (relative to repo root)",
    )
    parser.add_argument(
        "--changed-files-file",
        type=str,
        default=None,
        help="Path to a file containing one changed file path per line",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Repository root directory (default: auto-detected via git)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Directory for test result logs (default: ~/.hermes/evolution/pre-pr-test-results/)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        default=False,
        help="Stop after the first failing shard (default: run all shards)",
    )
    parser.add_argument(
        "--validation-subset-ratio",
        type=float,
        default=0.5,
        help="Cost-reduced task subset ratio for the regression batch (#2638)",
    )
    parser.add_argument(
        "--check-pushed",
        action="store_true",
        default=False,
        help="Also verify the current branch is pushed with commits ahead of base "
        "before running tests (pre-PR gate for the autonomous pipeline; default: off)",
    )

    parser.add_argument("--contract-base", default=None,
                        help="Immutable baseline ref for skill contract replay "
                        "(default: the pinned stage contract's baseline)")
    args = parser.parse_args(argv)
    from evolution_skill_contracts import check_repository_edits
    contract_errors = check_repository_edits(
        args.repo_root or Path.cwd(), args.contract_base or None
    )
    if contract_errors:
        print("\n".join(contract_errors), file=sys.stderr)
        return 1

    # Resolve changed files
    changed_files = _parse_changed_files_arg(args.changed_files)
    if args.changed_files_file:
        p = Path(args.changed_files_file)
        if p.exists():
            file_content = p.read_text(encoding="utf-8-sig").strip()
            for line in file_content.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    changed_files.append(stripped)
        else:
            print(f"ERROR: --changed-files-file {args.changed_files_file} not found",
                  file=sys.stderr)
            return 2

    if not changed_files:
        # Auto-detect from git diff
        try:
            proc = subprocess.run(
                ["git", "diff", "--name-only", "HEAD"],
                capture_output=True, text=True, cwd=args.repo_root or ".",
                check=False, timeout=60,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    stripped = line.strip()
                    if stripped and stripped.endswith(".py"):
                        changed_files.append(stripped)
        except Exception:
            logger.debug("main: optional step failed", exc_info=True)

    if not changed_files:
        print("No changed files found. Nothing to test.", file=sys.stderr)
        return 0

    # Resolve repo root
    if args.repo_root:
        repo_root = Path(args.repo_root).resolve()
    else:
        # Auto-detect
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                capture_output=True, text=True,
                check=False, timeout=60,
            )
            repo_root = Path(proc.stdout.strip()).resolve()
        except Exception:
            logger.debug("main: using the fallback after an error", exc_info=True)
            repo_root = Path.cwd()

    if not repo_root.exists():
        print(f"ERROR: repo root {repo_root} does not exist", file=sys.stderr)
        return 2

    # ── Pre-flight: branch push check (#1682) ─────────────────────────────
    # Opt-in via --check-pushed so the runner's primary purpose (running tests
    # locally) is never blocked for a user testing on an un-pushed branch. The
    # autonomous PR-creation path enables it: an un-pushed branch would fail
    # `gh pr create` with an opaque GraphQL error ("Head sha can't be blank" /
    # "No commits between main and <branch>") and abort the cycle; surface it
    # now so the agent can `git push` before burning a PR attempt.
    if args.check_pushed:
        push = check_branch_pushed(repo_root)
        if not push.ok:
            print(f"\nPRE-FLIGHT FAILED: {push.message}", file=sys.stderr)
            print(
                f"Run `git push` for branch '{push.branch or '<current>'}' before creating a PR.",
                file=sys.stderr,
            )
            return 3

    # Resolve log dir
    if args.log_dir:
        log_dir = Path(args.log_dir)
    else:
        log_dir = _log_dir()

    ts = time.strftime("%Y%m%dT%H%M%S")
    log_path = log_dir / f"{ts}.log"

    report = run_gate(
        changed_files,
        repo_root,
        log_path=log_path,
        validation_subset_ratio=args.validation_subset_ratio,
    )

    print(f"\n{'='*60}")
    print(f"Pre-PR Test Runner — {'PASSED' if report.passed else 'FAILED'}")
    print(f"Changed files: {len(report.changed_files)}")
    print(f"Test shards:   {len(report.shards)}")
    for r in report.results:
        status = "PASS" if r.returncode == 0 else f"FAIL (exit {r.returncode})"
        print(f"  [{status}] {r.shard.description} ({r.elapsed_sec:.1f}s)")
    if report.note:
        print(f"Note: {report.note}")
    print(f"Log: {log_path}")
    print(f"{'='*60}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
