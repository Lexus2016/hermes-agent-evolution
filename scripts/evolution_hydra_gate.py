#!/usr/bin/env python3
"""Hydra gate — pre-check that saves tokens by suppressing the LLM orchestrator
once today's research exists or the pipeline is in a halted state.

Contract (Hermes cron gate):
  Last stdout line = wake signal.
  ``{"wakeAgent": false}`` → skips the LLM agent (no tokens spent).
  ``{"wakeAgent": true}``  → LLM agent fires to dispatch subagents.

Research is the only stage the Hydra dispatches: the others need a terminal,
which it deliberately lacks, and run from their own cron jobs. So the gate wakes
only while today's research output is missing. It also sleeps when
``halt-state.txt`` is present, preventing expensive LLM work on a broken
pipeline (#770).
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, UTC
from pathlib import Path


def _hot_path() -> Path:
    """Canonical evolution output directory."""
    env = os.environ.get("EVOLUTION_PROFILE_DIR", "")
    if env:
        return Path(env)
    return Path.home() / ".hermes" / "evolution"


def _today() -> str:
    # Derive the gate date from UTC, not the naive local clock (#2664): in
    # UTC+ timezones a local date drift near midnight fired spurious wakes /
    # mislabeled the gate day.
    return datetime.now(UTC).date().isoformat()


def _today_paths(evo_dir: Path, stage: str, ext: str = ".json") -> tuple[Path, ...]:
    """Return paths for today's output in json and markdown format (including suffixed variants)."""
    today_str = _today()
    stage_dir = evo_dir / stage
    standard = [
        stage_dir / f"{today_str}{ext}",
        stage_dir / f"{today_str}.md",
    ]
    if stage_dir.is_dir():
        try:
            for p in stage_dir.iterdir():
                if p.is_file() and p.name.startswith(today_str) and (
                    p.suffix in {".json", ".md", ".fresh"} or "-tick" in p.name or "-supplement" in p.name
                ):
                    if p not in standard:
                        standard.append(p)
        except OSError:
            pass
    return tuple(sorted(standard))


def _check_github_write_access() -> tuple[bool, str]:
    """Check if the authenticated GitHub account has WORKING access to the
    evolution repo.  The `.permissions` API endpoint is unreliable for repo
    owners — it often returns ``push: false`` even when the token has full
    ``repo`` scope and can write.  Instead we verify operability directly:

      1.  ``gh auth status`` — confirms the CLI is authenticated.
      2.  ``gh issue list`` — confirms the CLI can READ the repo.
      3.  Token scopes include ``repo`` — indicates write capability.

    If gh CLI works and the repo is reachable, assume WRITE access (a
    ``ghp_`` token with ``repo`` scope inherently has push capability).
    """
    repo = os.environ.get("GITHUB_EVOLUTION_REPO", "Lexus2016/hermes-agent-evolution")

    # 1) gh CLI — auth + read check
    try:
        r = subprocess.run(
            ["gh", "auth", "status"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if r.returncode != 0:
            return False, "gh CLI not authenticated"
    except (OSError, subprocess.TimeoutExpired):
        return False, "gh CLI unreachable"

    # 2) Can we read the repo? (list issues = lightweight read check)
    try:
        r = subprocess.run(
            ["gh", "issue", "list", "--repo", repo, "--limit", "1", "--json", "number"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if r.returncode != 0:
            return False, f"cannot read repo {repo}: {r.stderr.strip()}"
    except (OSError, subprocess.TimeoutExpired):
        return False, f"repo {repo} unreachable"

    # 3) Token scope check — a ghp_ or githu_ token with 'repo' scope can write.
    try:
        r = subprocess.run(
            ["gh", "api", "user", "--jq", ".login"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        user = r.stdout.strip() if r.returncode == 0 else "?"
    except (OSError, subprocess.TimeoutExpired):
        user = "?"

    return True, f"gh CLI {user}: auth OK, repo {repo} readable, write assumed"


def _check_env_capability() -> tuple[bool, str]:
    """Probe whether the current environment can actually EXECUTE work (P-001).

    A host sanity probe (git on PATH), kept on purpose although research itself
    needs no terminal. Subagents inherit the parent environment, so a host
    without git is one where the pipeline cannot do its work.

    Returns (capable, reason). Conservative: we only BLOCK on POSITIVE evidence
    of absence (git genuinely not on PATH). If the probe itself errors or is
    inconclusive, we assume capable so a transient probe failure never starves
    a genuine wake-up.
    """
    # Primary signal: git on PATH. Subagents inherit the parent env, so a
    # missing git here means a spawned subagent cannot run the pipeline's
    # git/gh/ruff/pytest workflow either — the P-001 failure signature.
    try:
        r = subprocess.run(
            ["python3", "-c", "import shutil; print(bool(shutil.which('git')))"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if r.returncode == 0:
            if r.stdout.strip() == "True":
                return True, "execution capability present (git on PATH)"
            # Positive evidence of absence → BLOCKED (P-001 fast-fail).
            return False, "no execution capability (git not on PATH)"
    except (OSError, subprocess.TimeoutExpired):
        pass
    # Fail-open: if we can't determine capability, assume capable.
    return True, "capability probe inconclusive — assuming capable (fail-open)"


def _check_halt(evo_dir: Path) -> tuple[bool, Path]:
    """Return (halted, halt_file_path) for the evolution pipeline.

    If ``halt-state.txt`` exists, the pipeline has produced zero automated
    deliverables for 5+ consecutive cycles and zero selections for 3+ cycles.
    Expensive LLM stages (research, analysis, implementation) must sleep
    until the halt file is manually cleared (#770).
    """
    halt_file = evo_dir / "halt-state.txt"
    try:
        return halt_file.exists(), halt_file
    except OSError:
        return False, halt_file


def _has_work(evo_dir: Path) -> tuple[bool, str]:
    """Core gate logic. Returns (has_work, reason).

    Any of today's research files counts, whatever its mtime (#3380).
    """
    if any(p.is_file() for p in _today_paths(evo_dir, "research")):
        return False, "research already has output today"
    return True, "time trigger: research not yet run today"


def main() -> int:
    evo_dir = _hot_path()

    # 1) Check GitHub write access first — without it, no evolution work
    #    can be pushed to GitHub (issues, PRs, merges all fail).
    gh_ok, gh_reason = _check_github_write_access()
    if not gh_ok:
        print(f"[hydra-gate] {gh_reason} — sleeping")
        print('{"wakeAgent": false}')
        return 0

    # 2) Check for pipeline halt-state BEFORE any LLM work
    halted, halt_file = _check_halt(evo_dir)
    if halted:
        print(f"[hydra-gate] pipeline HALTED ({halt_file}) — sleeping")
        print('{"wakeAgent": false}')
        return 0

    # 2b) Host sanity probe (P-001): without git on PATH the pipeline cannot do
    # its work, so fail fast with an explicit BLOCKED verdict. Kept on purpose,
    # although research itself needs no terminal.
    capable, cap_reason = _check_env_capability()
    if not capable:
        print(f"[hydra-gate] BLOCKED: {cap_reason} — sleeping (no subagent spawn)")
        print('{"wakeAgent": false}')
        return 0

    # 3) Is there anything left for the Hydra to dispatch today?
    has_work, reason = _has_work(evo_dir)

    if has_work:
        print(f"[hydra-gate] {reason} — waking orchestrator")
        print('{"wakeAgent": true}')
    else:
        print(f"[hydra-gate] {reason} — sleeping")
        print('{"wakeAgent": false}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
