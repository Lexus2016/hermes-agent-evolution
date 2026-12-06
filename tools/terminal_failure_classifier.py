"""Lightweight failure classifier for the terminal tool.

Provides structured categories for non-zero terminal exits and execution
errors so the agent can decide whether to retry, switch tools, or surface a
blocker to the user instead of looping on the same failing command.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re


class FailureCategory(str, Enum):
    """Known terminal failure categories."""

    retryable_transient = "retryable_transient"
    missing_command = "missing_command"
    permission_denied = "permission_denied"
    persistent_error = "persistent_error"
    timeout = "timeout"
    # Repeated identical timeout — deterministic, cannot be recovered by
    # retrying with the same command.  The agent must change at least one
    # of {command, cwd, timeout, flags} or switch tools (issue #1091).
    timeout_deterministic = "timeout_deterministic"
    # Shell parse/syntax error — malformed quoting, unmatched delimiter, bad
    # token.  Deterministic: retrying the exact same command reproduces it
    # (#2243).  Distinct from a non-zero exit caused by the command running
    # and failing at runtime.
    shell_syntax_error = "shell_syntax_error"
    # Output bytes cannot be decoded — encoding/locale mismatch, mojibake,
    # invalid UTF-8.  Deterministic; the fix is the encoding, not the command
    # logic (#2717).
    output_encoding = "output_encoding"
    # Host resource exhaustion — disk full, OOM, fd/ulimit ceiling, oversized
    # argv.  Recovery is freeing/raising the resource, not blind retry (#2717).
    resource_limit = "resource_limit"
    # Environment the command needs is missing — unset variable, absent
    # interpreter environment, or undefined name.  Deterministic until fixed
    # (#2717).
    env_not_found = "env_not_found"
    unknown = "unknown"


@dataclass(frozen=True)
class TerminalFailureClassification:
    """Result of classifying a terminal failure."""

    category: FailureCategory
    hint: str
    should_retry: bool


_MISSING_CMD_PATTERNS = (
    re.compile(r"command not found", re.IGNORECASE),
    re.compile(r"not found", re.IGNORECASE),
    re.compile(r"unknown command", re.IGNORECASE),
    re.compile(r"is not recognized as an internal or external command", re.IGNORECASE),
    re.compile(r"No such file or directory", re.IGNORECASE),
    re.compile(r"could not find command", re.IGNORECASE),
)

# Syntax-error patterns — shell/interpreter syntax errors are deterministic;
# re-running the same command unchanged will fail identically (#1743).
_SYNTAX_ERROR_PATTERNS = (
    re.compile(r"syntax error", re.IGNORECASE),
    re.compile(r"unexpected token", re.IGNORECASE),
    re.compile(r"unexpected end of file", re.IGNORECASE),
    re.compile(r"SyntaxError:", re.IGNORECASE),
    re.compile(r"parse error near", re.IGNORECASE),
    re.compile(r"unterminated quoted string", re.IGNORECASE),
    re.compile(r"unexpected EOF while looking for matching", re.IGNORECASE),
)

_PERMISSION_DENIED_PATTERNS = (
    re.compile(r"permission denied", re.IGNORECASE),
    re.compile(r"operation not permitted", re.IGNORECASE),
    re.compile(r"access denied", re.IGNORECASE),
    re.compile(r"read-only file system", re.IGNORECASE),
    re.compile(r"cannot open.*permission", re.IGNORECASE),
    re.compile(r"authentication failed", re.IGNORECASE),
    re.compile(r"sorry,\s*try again", re.IGNORECASE),
    re.compile(r"incorrect password attempts?", re.IGNORECASE),
)

_TIMEOUT_PATTERNS = (
    re.compile(r"timed out", re.IGNORECASE),
    re.compile(r"timeout", re.IGNORECASE),
    re.compile(r"operation timed out", re.IGNORECASE),
    re.compile(r"connection timed out", re.IGNORECASE),
)

_TRANSIENT_PATTERNS = (
    re.compile(r"resource temporarily unavailable", re.IGNORECASE),
    re.compile(r"try again", re.IGNORECASE),
    re.compile(r"temporary failure", re.IGNORECASE),
    re.compile(r"network is unreachable", re.IGNORECASE),
    re.compile(r"connection refused", re.IGNORECASE),
    re.compile(r"could not resolve host", re.IGNORECASE),
    re.compile(r"device or resource busy", re.IGNORECASE),
)

# Output-encoding failures — bytes that cannot be decoded/encoded with the
# active locale/codec (invalid UTF-8, mojibake, Python UnicodeDecodeError).
# Deterministic: the same command reproduces the same decode failure.
_ENCODING_PATTERNS = (
    re.compile(r"unicodeencodeerror", re.IGNORECASE),
    re.compile(r"unicodedecodeerror", re.IGNORECASE),
    re.compile(r"codec can't decode", re.IGNORECASE),
    re.compile(r"codec can't encode", re.IGNORECASE),
    re.compile(r"invalid start byte", re.IGNORECASE),
    re.compile(r"invalid continuation byte", re.IGNORECASE),
    re.compile(r"character maps to <undefined>", re.IGNORECASE),
    re.compile(r"unknown encoding", re.IGNORECASE),
    re.compile(r"cannot decode", re.IGNORECASE),
    re.compile(r"decode error", re.IGNORECASE),
)

# Resource-limit failures — host limits exhausted (disk, memory, fd, argv).
_RESOURCE_LIMIT_PATTERNS = (
    re.compile(r"no space left on device", re.IGNORECASE),
    re.compile(r"disk quota exceeded", re.IGNORECASE),
    re.compile(r"cannot allocate memory", re.IGNORECASE),
    re.compile(r"out of memory", re.IGNORECASE),
    re.compile(r"memory exhausted", re.IGNORECASE),
    re.compile(r"too many open files", re.IGNORECASE),
    re.compile(r"argument list too long", re.IGNORECASE),
    re.compile(r"\bkilled\b", re.IGNORECASE),
    re.compile(r"resource limit", re.IGNORECASE),
)

# Environment-not-found failures — an env var / interpreter environment the
# command needs is absent or unset.
_ENV_NOT_FOUND_PATTERNS = (
    re.compile(r"unbound variable", re.IGNORECASE),
    re.compile(r"environment variable", re.IGNORECASE),
    re.compile(r"is not set", re.IGNORECASE),
    re.compile(r"not defined in the environment", re.IGNORECASE),
    re.compile(r"no such environment", re.IGNORECASE),
    re.compile(r"no such interpreter", re.IGNORECASE),
)

# Commands where a non-zero exit code is often informational rather than an
# error.  These should not be classified as persistent failures.
_EXPECTED_NONZERO_COMMANDS = frozenset({
    "grep",
    "egrep",
    "fgrep",
    "rg",
    "ag",
    "ack",
    "diff",
    "colordiff",
    "find",
    "test",
    "[",
    "git",
})


def _base_command(command: str) -> str:
    """Extract the base command name from a shell pipeline/chain."""
    # Split on shell operators and take the last segment because the exit code
    # in a chain is determined by the final command.
    segments = re.split(r"\s*(?:\|\||&&|[|;])\s*", command)
    last_segment = (segments[-1] if segments else command).strip()
    words = last_segment.split()
    for w in words:
        if "=" in w and not w.startswith("-"):
            continue  # skip VAR=val
        return w.split("/")[-1]
    return ""


def _output_text(stdout: str, stderr: str) -> str:
    """Return a single string suitable for pattern matching."""
    parts = []
    for part in (stdout, stderr):
        if part:
            parts.append(part)
    return "\n".join(parts)


def classify_terminal_failure(
    command: str,
    exit_code: int,
    stdout: str,
    stderr: str,
    consecutive_count: int = 0,
) -> TerminalFailureClassification:
    """Classify a terminal failure and return a user-facing recommendation.

    Args:
        command: The command that failed.
        exit_code: The exit code from the command (or -1 for internal errors).
        stdout: Command standard output.
        stderr: Command standard error.
        consecutive_count: Number of consecutive terminal invocations without
            observable state change.  High values downgrade retryable cases to
            persistent so the agent is forced to switch strategy.

    Returns:
        TerminalFailureClassification with category, human-readable hint, and
        whether the caller should retry the same command.
    """
    text = _output_text(stdout, stderr)
    base_cmd = _base_command(command)

    # Wall-clock timeout: exit_code 124 is the ``timeout`` command's kill
    # signal.  It is inherently non-retryable — the same command with the
    # same parameters will take the same amount of time and time out again.
    # Retrying amplifies a single 120s timeout into ~494s of wasted
    # wall-clock (issue #2191).  Classify as ``timeout_deterministic`` so the
    # agent gets a distinct signal to change parameters or switch tools.
    # Text-based timeouts (e.g. curl "connection timed out") are transient
    # network conditions and remain retryable on first occurrence.
    text_based_timeout = any(p.search(text) for p in _TIMEOUT_PATTERNS)
    if exit_code == 124:
        return TerminalFailureClassification(
            category=FailureCategory.timeout_deterministic,
            hint=(
                "The command exceeded the wall-clock timeout (exit_code=124). "
                "Re-running the same command unchanged will time out again. "
                "Change at least one of: the command, the working directory, "
                "the timeout value, or the flags. Alternatively, run it in "
                "the background with notify_on_complete=true, use "
                "execute_code, or split the work into smaller steps."
            ),
            should_retry=False,
        )

    # Text-based timeout (e.g. "connection timed out" from curl) — a
    # transient network condition that may recover on retry with backoff.
    # After 2 consecutive identical timeouts the failure is deterministic;
    # promote to ``timeout_deterministic`` (issue #1091).
    if text_based_timeout:
        if consecutive_count >= 2:
            return TerminalFailureClassification(
                category=FailureCategory.timeout_deterministic,
                hint=(
                    "The command has timed out deterministically ("
                    f"{consecutive_count} consecutive identical failures). "
                    "Retrying the same command with the same parameters will "
                    "produce the same timeout. Change at least one of: the "
                    "command, the working directory, the timeout value, or "
                    "the flags. Alternatively, run it in the background with "
                    "notify_on_complete=true, use execute_code, or split the "
                    "work into smaller steps."
                ),
                should_retry=False,
            )
        return TerminalFailureClassification(
            category=FailureCategory.timeout,
            hint=(
                "The command timed out. Retry with a longer timeout, run it in "
                "the background with notify_on_complete=true, or split the work."
            ),
            should_retry=True,
        )

    # Missing command / binary not on PATH.
    if exit_code == 127 or any(p.search(text) for p in _MISSING_CMD_PATTERNS):
        return TerminalFailureClassification(
            category=FailureCategory.missing_command,
            hint=(
                "The command was not found. Verify the binary is installed, "
                "use the full path, or switch to a different tool (read_file, "
                "execute_code, web_search)."
            ),
            should_retry=False,
        )

    # Permission denied / insufficient privileges.
    if exit_code == 126 or any(p.search(text) for p in _PERMISSION_DENIED_PATTERNS):
        return TerminalFailureClassification(
            category=FailureCategory.permission_denied,
            hint=(
                "Permission denied. Check file permissions, run from a "
                "directory you own, or ask the user before escalating privileges."
            ),
            should_retry=False,
        )

    # Syntax error — deterministic, non-retryable (#1743). Shell/interpreter
    # syntax errors (exit code 2 from bash, SyntaxError from Python, "unexpected
    # token" from node) reproduce identically on every run. Classify them
    # distinctly so the agent gets a targeted "fix the command" hint instead of
    # the generic persistent_error message that leaves it guessing.
    #
    # Pattern-based: NOT gated on exit_code == 2 alone, because grep/tar/diff
    # use exit code 2 for generic errors (file-not-found, archive corruption)
    # that are NOT syntax errors. Only fire when the output text contains a
    # syntax-error signature, OR when exit_code == 2 AND the base command is
    # a known interpreter (bash, python, node, …) whose exit-2 is syntax.
    _INTERPRETER_COMMANDS = frozenset({
        "bash",
        "sh",
        "zsh",
        "dash",
        "ksh",
        "python",
        "python3",
        "python2",
        "node",
        "ruby",
        "perl",
        "php",
    })
    has_syntax_text = any(p.search(text) for p in _SYNTAX_ERROR_PATTERNS)
    if has_syntax_text or (exit_code == 2 and base_cmd in _INTERPRETER_COMMANDS):
        return TerminalFailureClassification(
            category=FailureCategory.shell_syntax_error,
            hint=(
                "Syntax error in the command or script. Re-running unchanged "
                "will fail identically. Fix the syntax (quoting, brackets, "
                "operators), or use execute_code to run the corrected logic. "
                "For complex quoting (nested quotes, special characters), "
                "write the command to a script file with write_file and run "
                "it instead of trying to escape everything inline (#2243). "
                "Do NOT retry the same command."
            ),
            should_retry=False,
        )

    # Signal-based termination (128 + signal number).  These frequently
    # produce empty output and would otherwise fall through to
    # persistent_error with a generic message.  Surface the signal so the
    # agent can distinguish OOM kills, segfaults, and user interrupts.
    if exit_code >= 128:
        _signal_hints = {
            129: "SIGHUP (terminal hang up)",
            130: "SIGINT (interrupted by Ctrl+C or stop signal)",
            131: "SIGQUIT (quit with core dump)",
            134: "SIGABRT (abort, possibly assert failure or OOM)",
            137: "SIGKILL (killed, likely OOM killer or manual kill -9)",
            139: "SIGSEGV (segmentation fault — bug in the command)",
            143: "SIGTERM (terminated by request or timeout)",
        }
        sig_name = _signal_hints.get(exit_code, f"signal {exit_code - 128}")
        return TerminalFailureClassification(
            category=FailureCategory.persistent_error,
            hint=(
                f"Command terminated by {sig_name}. "
                "This is not a retryable error — investigate the cause "
                "(memory limits, missing dependencies, user interrupt) "
                "or switch to a different approach."
            ),
            should_retry=False,
        )

    # Some commands use non-zero exit codes for normal informational purposes.
    if base_cmd in _EXPECTED_NONZERO_COMMANDS:
        return TerminalFailureClassification(
            category=FailureCategory.unknown,
            hint=(
                f"{base_cmd} returned exit code {exit_code}, which may be "
                "informational rather than an error."
            ),
            should_retry=False,
        )

    # Retryable transient errors (network/resource hiccups).
    if any(p.search(text) for p in _TRANSIENT_PATTERNS):
        if consecutive_count >= 3:
            return TerminalFailureClassification(
                category=FailureCategory.persistent_error,
                hint=(
                    f"The same transient error has occurred {consecutive_count} "
                    "times in a row. Stop retrying and either switch tools or "
                    "ask the user."
                ),
                should_retry=False,
            )
        return TerminalFailureClassification(
            category=FailureCategory.retryable_transient,
            hint=(
                "A transient resource or network issue occurred. A retry with "
                "backoff may succeed."
            ),
            should_retry=True,
        )

    # Output-encoding failure — bytes cannot be decoded with the active
    # locale/codec (invalid UTF-8, mojibake, Python UnicodeDecodeError).
    # Deterministic: retrying unchanged is futile; fix the encoding/locale.
    if any(p.search(text) for p in _ENCODING_PATTERNS):
        return TerminalFailureClassification(
            category=FailureCategory.output_encoding,
            hint=(
                "The command produced output that could not be decoded with "
                "the active locale/codec (invalid UTF-8 or another encoding "
                "mismatch). Re-running unchanged will fail identically. Set "
                "a UTF-8 locale (LANG=C.UTF-8), pipe output through iconv, "
                "or read the file as binary — do not retry the same command."
            ),
            should_retry=False,
        )

    # Host resource limit — disk full, OOM, fd ceiling, oversized argv.
    if any(p.search(text) for p in _RESOURCE_LIMIT_PATTERNS):
        return TerminalFailureClassification(
            category=FailureCategory.resource_limit,
            hint=(
                "The command hit a host resource limit (disk space, memory, "
                "open-file count, or argument size). Check `df -h`/`free -h`/"
                "`ulimit -a`, free the constrained resource, or split the "
                "work — then retry. Do not loop the same command unchanged."
            ),
            should_retry=False,
        )

    # Environment not found — an env var or interpreter environment the
    # command needs is absent/unset. Deterministic until the env is fixed.
    if any(p.search(text) for p in _ENV_NOT_FOUND_PATTERNS):
        return TerminalFailureClassification(
            category=FailureCategory.env_not_found,
            hint=(
                "The command needs an environment value that is missing or "
                "unset (env var, interpreter, or environment). Export/set it "
                "explicitly or activate the right environment before retrying; "
                "the same command unchanged will fail identically."
            ),
            should_retry=False,
        )

    # Default: persistent non-zero error.
    return TerminalFailureClassification(
        category=FailureCategory.persistent_error,
        hint=(
            "The command failed with a persistent error. Review the output, "
            "fix the underlying issue, or switch to read_file/execute_code/"
            "process/web tools instead of retrying the same command."
        ),
        should_retry=False,
    )


def streak_recommendation(streak: int) -> str | None:
    """Return a recommendation when the terminal streak is high."""
    if streak >= 3:
        return (
            f"Terminal has been invoked {streak} times without state change. "
            "Consider using read_file, execute_code, process, or web tools, "
            "or ask the user before continuing."
        )
    return None


def spiral_break_diagnostic(command: str, repeat_count: int, budget: int) -> str:
    """Build the diagnostic returned when a retry spiral is detected.

    Args:
        command: The command that has been repeated back-to-back.
        repeat_count: How many times this exact failure has occurred in a row.
        budget: The configured threshold of identical consecutive failures.

    Returns:
        A directive message telling the agent to stop re-issuing the command
        and change approach.  This is an advisory signal to the model — it does
        not by itself prevent another call — so it is worded to make the futility
        explicit rather than to imply the tool blocked anything.
    """
    preview = command if len(command) <= 120 else command[:117] + "..."
    return (
        f"Retry spiral detected: this exact command has failed identically "
        f"{repeat_count} times in a row (threshold {budget}). It is failing "
        "deterministically — running it again unchanged will produce the same "
        "failure. Stop retrying it: read the last error and fix the root cause, "
        "change the command or its arguments, switch to another tool (read_file, "
        "execute_code, process, web_search), or report the blocker to the user. "
        f"Command: {preview}"
    )
