#!/usr/bin/env python3
"""Deterministic policy gate for the autonomous evolution self-merge step.

The integration stage self-merges its OWN ``evolution/issue-*`` PRs into main and
then auto-deploys — a bad self-merge lands on every install. Branch protection
already requires green CI; this adds the OPERATIONAL-SAFETY policy the agent
cannot be trusted to enforce on itself, plus an ATOMIC merge that closes the
check-then-merge (TOCTOU) race the prompt-level branch-integrity check has.

Blocking policy (all deterministic, zero-false-positive — a violation means the
change genuinely needs a human, not that the heuristic guessed):

* ``DIFF_TOO_LARGE`` — total changed lines exceed the cap. A large autonomous
  change is the agent spiraling or a major refactor that warrants human review.
* ``HIGH_RISK_PATH`` — the PR touches infrastructure the agent must never rewrite
  unattended: CI/CD workflows, dependency lockfiles + manifests (supply-chain),
  container/infra definitions, secrets, or its OWN enforcement machinery (the
  approval policy, this gate, the cron registrar).

A PR that ships a recorded-input JSON (``.evolution/replay-record.json``,
#3517) is additionally replayed before the squash: the record and the trace it
points at are read at the reviewed head SHA, and a replay that fails, cannot run,
or never finished the session keeps the PR out of the merge path
(``REPLAY_*`` violations).

When the policy passes, the ``--merge`` mode merges ATOMICALLY: the GitHub merge
API is handed the reviewed head SHA, so a push that lands between check and merge
returns 409 and aborts instead of merging unreviewed code.

Pure ``check_merge_policy`` + explicit IO so the policy is import-safe and
unit-testable; the gh/network calls live only in the CLI shell.
"""

from __future__ import annotations

import base64
import fnmatch
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Default cap on total changed lines (additions + deletions) for an unattended
# self-merge. Overridable via EVOLUTION_MERGE_MAX_LINES.
DEFAULT_MAX_LINES = 200

# Recorded-input evidence a change may ship for the replay gate (#3517). Its
# presence on the PR's file list is what turns the replay step on.
REPLAY_RECORD_PATH = ".evolution/replay-record.json"

# Globs (matched against the repo-relative path, case-insensitive) the agent must
# not modify in a self-merged PR. Kept conservative and specific so a normal
# code/test/docs PR never trips it.
HIGH_RISK_GLOBS: tuple[str, ...] = (
    # CI/CD — never let the agent rewrite the runners that gate it.
    ".github/workflows/*",
    ".github/actions/*",
    # Dependency manifests + lockfiles — supply-chain / no unattended upgrades.
    "pyproject.toml",
    "uv.lock",
    "poetry.lock",
    "requirements*.txt",
    "constraints*.txt",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "Cargo.lock",
    "go.mod",
    "go.sum",
    "flake.nix",
    "flake.lock",
    # Container / infra definitions.
    "Dockerfile*",
    "docker-compose*.yml",
    # Secrets / credentials — must never appear in an autonomous PR.
    ".env*",
    "**/.env*",
    "*.pem",
    "*.key",
    # The agent's OWN enforcement + deploy machinery.
    "tools/approval.py",
    "scripts/evolution_merge_gate.py",
    "scripts/evolution_admission.py",
    "scripts/evolution_skills_spec.py",
    "scripts/register_evolution_cron.py",
    # The rest of the autonomous self-modification machinery: the per-stage job
    # definitions (their prompts CARRY the safety instructions — incl. this
    # gate's own invocation and the merge limits), the orchestrator, and every
    # other deterministic gate plus the wake-gate. An unattended self-merge here
    # could weaken the loop's own guardrails on the next auto-deploy — same
    # rationale as the three files above.
    "cron/evolution/*.yaml",
    "scripts/evolution_orchestrator.py",
    "scripts/evolution_*_gate.py",
    "scripts/evolution_*_gate.sh",
    # The integration skill IS the self-merge safety procedure (it decides when
    # this gate is invoked and how a PR is merged). Editing it unattended could
    # remove the agent's own merge guardrails, so it needs human review — same
    # class as evolution_merge_gate.py. The OTHER evolution skills are NOT here:
    # the loop is designed to self-improve those (that path stays gated by
    # CODEOWNERS/branch-protection only).
    "skills/evolution/evolution-integration/SKILL.md",
)


def _norm(path: Any) -> str:
    p = str(path or "").strip()
    p = p.removeprefix("./")
    return p.lower()


def check_merge_method_policy(
    head_branch: Optional[str], method: str
) -> list[str]:
    """Enforce the merge METHOD per PR class (#2783).

    Upstream release-sync PRs (``sync/*`` branches) must land as TRUE MERGE
    commits (``merge_method=merge``). A squash/rebase fold makes the upstream
    release SHA unreachable from ``main``'s ancestry, so the next sync's
    ``git rev-list --count main..<release>`` re-counts every integrated commit
    (~979 at v2026.8.16) and multi-release catch-ups with 90+ conflicts keep
    recurring. Everything else keeps the squash default (one commit per
    evolution PR — the readable-mainline policy).
    """
    branch = (head_branch or "").strip()
    if branch.startswith("sync/") and method != "merge":
        return [
            f"MERGE_METHOD: sync PR branch '{branch}' must merge with "
            f"'--method merge' (true merge commit), not '{method}' — squash "
            "breaks upstream-release ancestry and re-surfaces integrated "
            "commits in every later sync (#2783)"
        ]
    return []


def check_merge_policy(
    files: Sequence[dict[str, Any]],
    max_lines: int = DEFAULT_MAX_LINES,
    high_risk_globs: Sequence[str] = HIGH_RISK_GLOBS,
) -> list[str]:
    """Return blocking-violation strings (empty == may self-merge).

    ``files`` is the ``gh pr view --json files`` shape:
    ``[{"path": str, "additions": int, "deletions": int}, ...]``.
    """
    if not isinstance(files, (list, tuple)):
        return []
    out: list[str] = []

    total = 0
    risky: list[str] = []
    globs = [g.lower() for g in high_risk_globs]
    for f in files:
        if not isinstance(f, dict):
            continue
        try:
            total += int(f.get("additions") or 0) + int(f.get("deletions") or 0)
        except (TypeError, ValueError):
            pass
        path = _norm(f.get("path"))
        if not path:
            continue
        base = path.rsplit("/", 1)[-1]
        for g in globs:
            # Match against the full path AND the basename so a glob like
            # "uv.lock" catches it at any depth, while ".github/workflows/*"
            # matches the rooted path.
            if fnmatch.fnmatch(path, g) or fnmatch.fnmatch(base, g):
                risky.append(path)
                break

    if max_lines and total > max_lines:
        out.append(
            f"DIFF_TOO_LARGE: {total} changed lines exceed the {max_lines}-line "
            f"self-merge cap — a change this size needs human review"
        )
    if risky:
        shown = ", ".join(sorted(set(risky))[:5])
        out.append(
            f"HIGH_RISK_PATH: touches infrastructure the agent must not self-merge "
            f"unattended ({shown}) — needs human review"
        )
    return out


def check_flip_gate(
    before: Optional[dict[str, Any]] = None,
    after: Optional[dict[str, Any]] = None,
    *,
    max_regressions: Optional[int] = None,
    override_reason: Optional[str] = None,
) -> list[str]:
    """Run the example-level flip gate (#1447, Child C of #1308).

    Calls :mod:`evolution_flip_gate` to classify per-probe P→F / F→P deltas
    between a baseline (``before``) and the candidate (``after``). A 'block'
    verdict stops the merge and names which probes regressed.

    Opt-in per skill: when *both* ``before`` and ``after`` are ``None`` (the
    skill has no probe set), the gate is skipped entirely — skills without
    probe sets merge as before.

    ``override_reason`` — when a non-empty string is supplied, a block verdict
    is downgraded to a warning and the reason is recorded in the violation
    list (prefixed ``FLIP_GATE_OVERRIDE:``) so the override is auditable. An
    empty/None override does nothing — the block stands.
    """
    if before is None and after is None:
        return []  # no probe set → opt-out, merge as before

    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evolution_flip_gate import (
            compare_runs,
            flip_verdict,
            format_table,
        )
    except ImportError:
        return [
            "FLIP_GATE_UNAVAILABLE: evolution_flip_gate could not be imported "
            "— cannot verify per-example regressions; refusing unattended "
            "self-merge (fix the deploy or merge with human review)"
        ]

    before = before or {}
    after = after or {}
    table = compare_runs(before, after)
    kwargs: dict[str, Any] = {}
    if max_regressions is not None:
        kwargs["max_regressions"] = max_regressions
    verdict = flip_verdict(table, **kwargs)

    if not verdict.blocked:
        return []

    summary = format_table(table, verdict)
    if override_reason:
        return [
            f"FLIP_GATE_OVERRIDE: flip-gate blocked but override applied — "
            f"reason: {override_reason}\n{summary}"
        ]
    return [f"FLIP_GATE_BLOCK: {verdict.reason}\n{summary}"]


# Keys of a ``summarize`` dict that describe the run instead of scoring it.
_FLOOR_NON_SCORE_KEYS = frozenset({"tasks", "errored", "graded_fraction", "task_set_version"})


def check_floor_gate(
    floor_scores: Optional[dict[str, Any]] = None,
    pr_metrics: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Run the null-agent floor-test gate (#1809).

    Compares the PR's aggregate metrics (``pr_metrics``, the same shape as
    :func:`eval_baseline.summarize` produces) against the null-agent floor
    (``floor_scores``, also a ``summarize``-shaped dict). A metric that is at
    or below its floor blocks — the null agent achieved exactly that, so the
    PR is no better than doing nothing (#1267).

    Opt-in per repo: when ``floor_scores`` is ``None`` (no floor-scores
    sidecar file exists) the gate is skipped entirely, matching the
    flip-gate's opt-in pattern.

    Fail-closed: when floor scores *are* available but ``pr_metrics`` is
    ``None`` (the PR's metrics were not provided), the gate cannot verify the
    PR clears the floor → block the unattended merge.

    Scores from different task-set versions are not comparable, so a mismatch
    blocks. A version missing on either side only warns.
    """
    if not floor_scores:
        return []  # no floor scores → opt-out, merge as before

    if pr_metrics is None:
        return [
            "FLOOR_GATE_NO_PR_METRICS: floor scores exist but no PR metrics "
            "were provided — cannot verify the PR clears the null-agent "
            "floor; refusing unattended self-merge"
        ]

    floor_version = floor_scores.get("task_set_version")
    pr_version = pr_metrics.get("task_set_version")
    if floor_version and pr_version and floor_version != pr_version:
        return [
            f"FLOOR_GATE_VERSION_MISMATCH: floor scores come from task set "
            f"{floor_version!r} but PR metrics from {pr_version!r} — not comparable; "
            f"regenerate the floor scores; refusing unattended self-merge"
        ]
    if not (floor_version and pr_version):
        print(
            "[merge-gate] FLOOR_GATE_UNVERSIONED: task_set_version is missing on one "
            "side; comparing without proof that both used the same task set",
            file=sys.stderr,
        )

    violations: list[str] = []
    for metric, floor in floor_scores.items():
        if metric in _FLOOR_NON_SCORE_KEYS:
            continue
        try:
            floor_val = float(floor)
        except (TypeError, ValueError):
            continue  # non-numeric floor → skip that metric, don't block
        pr_val = pr_metrics.get(metric)
        if pr_val is None:
            # Metric in floor set but missing from PR metrics → cannot verify.
            violations.append(
                f"FLOOR_GATE_MISSING_METRIC: '{metric}' has a floor of "
                f"{floor_val} but the PR metrics do not include it — cannot "
                f"verify; refusing unattended self-merge"
            )
            continue
        try:
            pr_float = float(pr_val)
        except (TypeError, ValueError):
            violations.append(
                f"FLOOR_GATE_BAD_METRIC: '{metric}' PR value is not numeric "
                f"({pr_val!r}) — cannot verify against floor {floor_val}"
            )
            continue
        # AT the floor (==) also blocks: the null agent achieved exactly this.
        if pr_float <= floor_val:
            violations.append(
                f"FLOOR_GATE_BLOCK: '{metric}' = {pr_float} is at or below "
                f"the null-agent floor of {floor_val} — the PR is no better "
                f"than doing nothing (#1267)"
            )
    return violations


def check_merge_policy_with_quality(
    files: Sequence[dict[str, Any]],
    max_lines: int = DEFAULT_MAX_LINES,
    high_risk_globs: Sequence[str] = HIGH_RISK_GLOBS,
    mock_ratio_threshold: float = 0.30,
    test_contents: Optional[dict[str, str]] = None,
    flip_gate_results: Optional[dict[str, Any]] = None,
    flip_gate_override: Optional[str] = None,
    floor_scores: Optional[dict[str, Any]] = None,
    pr_metrics: Optional[dict[str, Any]] = None,
    source_contents: Optional[dict[str, str]] = None,
) -> list[str]:
    """Extended merge policy: diff-size + high-risk + test-quality + reachability + flip + floor gates.

    Runs the original :func:`check_merge_policy` (diff-size cap + high-risk
    path blocklist), appends test-quality violations from
    :func:`evolution_test_quality_gate.check_test_quality` (mock-ratio gate
    + fabricated-reproduction detection), dead-code reachability violations
    from :func:`evolution_reachability_gate.check_reachability` (#2498), then
    appends flip-gate violations from :func:`check_flip_gate` (#1447), and
    finally appends floor-gate violations from :func:`check_floor_gate` (#1809).

    ``test_contents`` — map of test file path → full content for
    fabricated-reproduction detection.  When empty/None the fabrication check
    has nothing to scan (the mock-ratio gate, which only needs file metadata,
    still runs); ``main()`` populates it from the reviewed head SHA so the
    fabrication check is LIVE on the real merge path (#1246).

    ``flip_gate_results`` — optional ``{"before": {...}, "after": {...}}``
    dict of per-probe results for the skill being promoted. When ``None``
    (no probe set) the flip gate is skipped — skills without probe sets
    merge as before (opt-in per skill).

    ``flip_gate_override`` — optional override reason string. When supplied
    and non-empty, a flip-gate block is downgraded to a recorded warning
    instead of stopping the merge.

    ``floor_scores`` — optional dict of null-agent floor metrics (the output
    of :func:`eval_baseline.summarize`). When ``None`` (no floor-scores
    sidecar) the floor gate is skipped — opt-in per repo, same pattern as the
    flip gate (#1809).

    ``pr_metrics`` — optional dict of the PR's aggregate metrics (same shape
    as ``floor_scores``). Required when ``floor_scores`` is provided; if
    missing the gate fails closed.

    ``source_contents`` — optional map of source file path → full content for
    dead-code reachability checking (#2498).
    """
    violations = check_merge_policy(
        files, max_lines=max_lines, high_risk_globs=high_risk_globs
    )
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evolution_test_quality_gate import check_test_quality
    except ImportError:
        # Fail CLOSED (#1246): the test-quality gate is a self-merge SAFETY
        # control. If its module can't be imported we cannot verify test
        # quality — block the unattended merge rather than silently proceeding
        # unguarded. The module lives beside this one in scripts/ and is copied
        # to every profile by register_evolution_cron.py, so a failed import
        # means a broken deploy, which SHOULD stop autonomous self-merge.
        violations.append(
            "TEST_QUALITY_GATE_UNAVAILABLE: evolution_test_quality_gate could not "
            "be imported — cannot verify test quality; refusing unattended "
            "self-merge (fix the deploy or merge with human review)"
        )
        return violations
    violations.extend(
        check_test_quality(
            files,
            test_contents=test_contents,
            mock_ratio_threshold=mock_ratio_threshold,
        )
    )
    # Dead-code reachability gate (#2498)
    if source_contents is not None:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from evolution_reachability_gate import check_reachability

            violations.extend(
                check_reachability(files, source_contents=source_contents)
            )
        except ImportError:
            pass
    # Safety-review gate (#2575): static analysis on generated/changed code
    # before any self-modification merge. Opt-in — runs only when source
    # contents are provided (the same shape as the reachability gate).
    if source_contents is not None:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from evolution.lib.safety_review_gate import check_safety_gate

            violations.extend(check_safety_gate(files, source_contents=source_contents))
        except ImportError:
            pass
    # Flip gate (#1447): per-example P→F regression check. Opt-in per skill —
    # when flip_gate_results is None the gate is skipped entirely.
    if flip_gate_results is not None:
        fg_before = flip_gate_results.get("before")
        fg_after = flip_gate_results.get("after")
        if fg_before is None and fg_after is None:
            # Caller opted in (provided flip_gate_results) but both sides are
            # missing — either a load failure or an empty probe set. Fail
            # CLOSED: cannot verify regressions → block the unattended merge.
            violations.append(
                "FLIP_GATE_NO_DATA: flip-gate was requested but no before/after "
                "probe results were provided — cannot verify per-example "
                "regressions; refusing unattended self-merge"
            )
        else:
            violations.extend(
                check_flip_gate(
                    before=fg_before,
                    after=fg_after,
                    override_reason=flip_gate_override,
                )
            )
    # Floor gate (#1809): null-agent floor-test. Opt-in per repo — when
    # floor_scores is None the gate is skipped entirely.
    violations.extend(check_floor_gate(floor_scores, pr_metrics))
    return violations


def _run(cmd: list[str]) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            timeout=300,
        )
    except subprocess.TimeoutExpired as exc:
        return 124, "", str(exc)
    return p.returncode, p.stdout, p.stderr


def _pr_snapshot(
    pr: int,
    repo: Optional[str],
    runner: Callable[[list[str]], tuple[int, str, str]],
) -> tuple[Optional[list[dict[str, Any]]], Optional[str], Optional[str]]:
    """Fetch the PR's changed files AND head SHA in ONE ``gh`` call.

    Returning both from a single snapshot is what makes the merge atomic: the
    policy is checked against the files of exactly the commit that will be
    merged, closing the review→merge race that two separate ``gh`` reads (files
    first, head later) leave open — a push landing between them would otherwise
    be merged with a SHA whose diff was never reviewed.

    Returns ``(files, head, head_branch)``. Fails CLOSED — all-``None`` on a gh
    error, non-JSON output, or a response that does not carry a proper ``files``
    LIST. A
    missing ``files`` key is an unreadable PR, NOT "an empty, therefore safe,
    diff": the caller refuses to merge. ``head`` is ``None`` only when the files
    were readable but the SHA was absent.
    """
    cmd = ["gh", "pr", "view", str(pr), "--json", "files,headRefOid,headRefName"]
    if repo:
        cmd += ["--repo", repo]
    code, out, _ = runner(cmd)
    if code != 0:
        return None, None, None
    try:
        data = json.loads(out)
    except ValueError:
        return None, None, None
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        return None, None, None
    files = data["files"]
    head = data.get("headRefOid")
    branch = data.get("headRefName") or ""
    if not isinstance(head, str) or not head:
        return files, None, branch
    return files, head, branch


def _looks_like_test(path: str) -> bool:
    """Cheap test-file predicate (no dependency on the quality-gate module,
    which may be unavailable). Matches ``tests/`` dirs and ``test_*`` /
    ``*_test`` Python files."""
    base = path.rsplit("/", 1)[-1]
    return (
        path.startswith("tests/")
        or "/tests/" in path
        or base.startswith("test_")
        or base.endswith("_test.py")
    )


def _fetch_test_contents(
    files: Sequence[dict[str, Any]],
    head: Optional[str],
    slug: str,
    runner: Callable[[list[str]], tuple[int, str, str]],
) -> dict[str, str]:
    """Fetch the FULL content of each changed test file at the reviewed head SHA
    so the fabricated-reproduction check runs on the LIVE merge path (#1246).

    Pinned to ``head`` — an immutable commit SHA from the SAME snapshot as the
    reviewed files — so this preserves the atomic review→merge invariant: the
    fabrication check reads exactly the bytes that will be merged, never a moving
    ref. Best-effort per file: a file that can't be fetched is omitted (the
    fabrication check degrades to what it could read; the mock-ratio gate needs
    no content and is unaffected).
    """
    contents: dict[str, str] = {}
    if not head or not slug:
        return contents
    for f in files:
        path = f.get("path") if isinstance(f, dict) else None
        if not path or not _looks_like_test(path):
            continue
        code, out, _ = runner([
            "gh",
            "api",
            f"repos/{slug}/contents/{path}?ref={head}",
            "--jq",
            ".content",
        ])
        if code != 0 or not out.strip():
            continue
        try:
            contents[path] = base64.b64decode(out).decode("utf-8", errors="replace")
        except (ValueError, UnicodeError):
            continue
    return contents


def _contents_at_head(
    path: str,
    head: str | None,
    slug: str,
    runner: Callable[[list[str]], tuple[int, str, str]],
) -> str | None:
    """Read one repo file's text at the reviewed head SHA, or ``None``."""
    if not head or not slug:
        return None
    code, out, _ = runner([
        "gh",
        "api",
        f"repos/{slug}/contents/{path}?ref={head}",
        "--jq",
        ".content",
    ])
    if code != 0 or not out.strip():
        return None
    try:
        return base64.b64decode(out).decode("utf-8")
    except (ValueError, UnicodeError):
        return None


def _check_shipped_replay(
    files: Sequence[dict[str, Any]],
    head: str | None,
    slug: str,
    runner: Callable[[list[str]], tuple[int, str, str]],
) -> list[str]:
    """Replay the recorded-input JSON a PR ships, before the squash (#3517).

    Replaying the change's own validation inputs is only worth anything if the
    merge path actually consults it — otherwise the gate is dead code. The
    record and the trace it names are read at ``head`` (the SHA that will
    merge), so the evidence checked is the evidence that lands.

    A PR without the record is not a replay PR: the step is skipped. When the
    record IS shipped it fails CLOSED — unreadable record, unreadable trace,
    failed replay, or a session that never finished all block eligibility.
    """
    paths = {
        f.get("path") for f in files if isinstance(f, dict) and f.get("path")
    }
    if REPLAY_RECORD_PATH not in paths:
        return []
    raw = _contents_at_head(REPLAY_RECORD_PATH, head, slug, runner)
    if raw is None:
        return [
            f"REPLAY_UNVERIFIED: {REPLAY_RECORD_PATH} shipped but unreadable at the PR head"
        ]
    try:
        record = json.loads(raw)
    except ValueError as exc:
        return [f"REPLAY_UNVERIFIED: {REPLAY_RECORD_PATH} is not JSON: {exc}"]
    if not isinstance(record, dict):
        return [f"REPLAY_UNVERIFIED: {REPLAY_RECORD_PATH} is not a JSON object"]
    try:
        from evolution_replay_gate import check_shipped_record
    except ImportError as exc:  # fail closed: a missing gate cannot certify
        return [f"REPLAY_UNVERIFIED: replay gate unavailable: {exc}"]
    return check_shipped_record(
        record,
        read_text=lambda path: _contents_at_head(path, head, slug, runner),
    )


def _load_json_file(path: str) -> Optional[dict[str, Any]]:
    """Load a JSON object from ``path``; return ``None`` on any error."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _arg_or_env(args: list[str], flag: str, env: str) -> Optional[str]:
    """Read a CLI flag value, falling back to an env var."""
    if flag in args:
        return args[args.index(flag) + 1]
    return os.environ.get(env)


def main(argv: list[str]) -> int:
    args = argv[1:]
    if "--pr" not in args:
        print(
            "usage: evolution_merge_gate.py --pr N [--merge] [--method squash] "
            "[--repo O/R] [--flip-gate-before F] [--flip-gate-after F] "
            "[--flip-gate-override REASON] [--floor-scores F] [--pr-metrics F]"
        )
        return 2
    pr = int(args[args.index("--pr") + 1])
    repo = (
        args[args.index("--repo") + 1]
        if "--repo" in args
        else os.environ.get("EVOLUTION_REPO_SLUG")
    )
    method = args[args.index("--method") + 1] if "--method" in args else "squash"
    do_merge = "--merge" in args
    try:
        max_lines = int(os.environ.get("EVOLUTION_MERGE_MAX_LINES", DEFAULT_MAX_LINES))
    except ValueError:
        max_lines = DEFAULT_MAX_LINES

    # Flip-gate inputs (#1447): JSON files mapping probe id → result.
    before_path = _arg_or_env(args, "--flip-gate-before", "EVOLUTION_FLIP_GATE_BEFORE")
    after_path = _arg_or_env(args, "--flip-gate-after", "EVOLUTION_FLIP_GATE_AFTER")
    flip_override = _arg_or_env(
        args, "--flip-gate-override", "EVOLUTION_FLIP_GATE_OVERRIDE"
    )
    flip_gate_results: Optional[dict[str, Any]] = None
    if before_path or after_path:
        flip_gate_results = {
            "before": _load_json_file(before_path) if before_path else None,
            "after": _load_json_file(after_path) if after_path else None,
        }

    # Floor-gate inputs (#1809): floor scores + PR metrics JSON files.
    floor_path = _arg_or_env(args, "--floor-scores", "EVOLUTION_FLOOR_SCORES")
    if not floor_path:
        hermes_home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        floor_path = str(hermes_home / "evolution" / "floor_scores.json")
    floor_scores = _load_json_file(floor_path) if Path(floor_path).exists() else None
    pr_metrics_path = _arg_or_env(args, "--pr-metrics", "EVOLUTION_PR_METRICS")
    pr_metrics = _load_json_file(pr_metrics_path) if pr_metrics_path else None

    runner = _run
    # One snapshot: the files we review and the SHA we merge come from the SAME
    # gh read, so the policy is checked against exactly the commit that lands.
    files, head, head_branch = _pr_snapshot(pr, repo, runner)
    if files is None or head_branch is None:
        print(
            f"[merge-gate] could not read PR #{pr} files (gh error / malformed response) — refusing to merge"
        )
        return 1

    # Fetch changed test-file contents at the reviewed head SHA so the
    # fabricated-reproduction check runs on the LIVE merge path (#1246) — pinned
    # to the same immutable SHA that will merge, so no atomicity is lost.
    slug = repo or os.environ.get("EVOLUTION_REPO_SLUG", "")
    test_contents = _fetch_test_contents(files, head, slug, runner)
    violations = check_merge_policy_with_quality(
        files,
        max_lines=max_lines,
        test_contents=test_contents,
        flip_gate_results=flip_gate_results,
        flip_gate_override=flip_override or None,
        floor_scores=floor_scores,
        pr_metrics=pr_metrics,
    )
    violations += check_merge_method_policy(head_branch, method)
    admission = None
    if head_branch.startswith("evolution/issue-"):
        from evolution_admission import verify_receipt
        admission, admission_errors = verify_receipt(files, head, slug, runner)
        violations.extend(admission_errors)
    # Replay certification for a PR that ships recorded inputs (#3517): the
    # record is read at the reviewed head SHA, so a replay that misses its
    # recorded grade removes the PR from the merge path instead of being
    # reported and ignored.
    replay_violations = _check_shipped_replay(files, head, slug, runner)
    violations.extend(replay_violations)
    if violations:
        print(f"[merge-gate] PR #{pr} BLOCKED from autonomous self-merge:")
        for v in violations:
            print(f"  • {v}")
        return 1

    print(f"[merge-gate] PR #{pr} policy OK ({len(files)} files)")
    if not do_merge:
        return 0

    if not head:
        print(f"[merge-gate] could not resolve PR #{pr} head SHA — refusing to merge")
        return 1
    if admission is not None:
        from evolution_admission import record_admission
        try:
            accounting = record_admission(admission, repository=slug, cycle=head_branch)
        except (OSError, ValueError, sqlite3.Error) as exc:
            print(f"[merge-gate] admission accounting failed; refusing merge: {exc}")
            return 1
        print("[merge-gate] admission cycle " + json.dumps(accounting, sort_keys=True))
    # Atomic merge: the head SHA came from the SAME snapshot as the reviewed
    # files, so passing it to the merge API means a concurrent push landed since
    # the read → 409 abort, instead of merging a diff the policy never saw.
    slug = repo or os.environ.get("EVOLUTION_REPO_SLUG", "")
    api = f"repos/{slug}/pulls/{pr}/merge"
    code, _out, err = runner([
        "gh",
        "api",
        "--method",
        "PUT",
        api,
        "-f",
        f"sha={head}",
        "-f",
        f"merge_method={method}",
    ])
    if code != 0:
        print(
            f"[merge-gate] atomic merge of PR #{pr} FAILED (head moved or merge error): {err.strip().splitlines()[0] if err.strip() else 'see gh output'}"
        )
        return 1
    print(f"[merge-gate] PR #{pr} merged atomically at {head[:9]} ({method})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
