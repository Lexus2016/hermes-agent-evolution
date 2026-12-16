"""Cross-tool failure classifier (PALADIN-style structured recovery, slice 1).

Generalizes the terminal-only ``terminal_failure_classifier`` into a single
entry point that classifies failures from any core tool — terminal, file,
search, browser, delegate, and others — into structured categories the agent
can act on (switch tool, retry with backoff, fix arguments, or surface a
blocker) instead of looping on the same failing call.

This is the first slice of issue #1019 (PALADIN execution-level tool-failure
recovery): classification only. Root-cause diagnosis (#1026), the recovery
strategy dispatcher (#1027), and wiring into the tool execution loop are
follow-up slices — this module deliberately does not change any tool's
behavior.

Design notes:
- Terminal failures delegate to the existing ``classify_terminal_failure`` so
  its richer exit-code/signal/streak logic is preserved, then the result is
  mapped onto the shared category enum.
- Every other tool is classified from its error text against an ordered rule
  table (first match wins). The table and the tool→family map are both
  extensible at runtime via ``register_rule`` / ``register_tool_family``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

from tools.terminal_failure_classifier import (
    FailureCategory as _TerminalCategory,
    classify_terminal_failure,
)


class ToolType(str, Enum):
    """Coarse tool family used to tailor classification and hints."""

    terminal = "terminal"
    file = "file"
    search = "search"
    browser = "browser"
    delegate = "delegate"
    generic = "generic"


class ToolFailureCategory(str, Enum):
    """Structured, cross-tool failure categories."""

    tool_unavailable = "tool_unavailable"
    invalid_arguments = "invalid_arguments"
    not_found = "not_found"
    permission_denied = "permission_denied"
    safety_gate_blocked = "safety_gate_blocked"
    rate_limited = "rate_limited"
    # Quota/billing exhaustion on a sub-tool's paid backend (vision model,
    # search API, etc.). Unlike ``rate_limited`` (which clears over time),
    # quota exhaustion does NOT clear on retry — the account is out of credits
    # or the billing plan's limit is reached. The agent must stop retrying and
    # surface the quota state to the user (issue #1489).
    quota_exhausted = "quota_exhausted"
    # Covers transient network failures AND local transient resource contention
    # (file/index locks, "device or resource busy"). The recovery dispatcher
    # (#1027) must not assume this always implies remote connectivity.
    transient_network = "transient_network"
    timeout = "timeout"
    unexpected_output = "unexpected_output"
    # Broken/empty tool payload — the tool returned None, empty, or
    # all-null content.  This is the classifier-level signal for Unfaithful
    # Safety Refusal (USR, #1495): when the payload is structurally broken,
    # the agent may fabricate a safety rationale that was never in the system
    # prompt.  The [tool_error] injection in make_tool_result_message already
    # tells the model the tool malfunctioned; this category lets the failure
    # classifier and recovery dispatcher act on it too.
    broken_payload = "broken_payload"
    persistent_error = "persistent_error"
    unknown = "unknown"


@dataclass(frozen=True)
class ToolFailureClassification:
    """Result of classifying a tool failure."""

    category: ToolFailureCategory
    tool_type: ToolType
    hint: str
    should_retry: bool


# ---------------------------------------------------------------------------
# Tool → family mapping (extensible)
# ---------------------------------------------------------------------------

# Substring markers checked against a normalized (lowercased) tool name.
# Ordered most-specific first so, e.g., "web_search" resolves to search rather
# than being mistaken for a generic tool.
_FAMILY_MARKERS: list[tuple[str, ToolType]] = [
    ("terminal", ToolType.terminal),
    ("shell", ToolType.terminal),
    ("bash", ToolType.terminal),
    ("search", ToolType.search),
    ("grep", ToolType.search),
    ("glob", ToolType.search),
    ("browser", ToolType.browser),
    ("computer_use", ToolType.browser),
    ("navigate", ToolType.browser),
    ("delegate", ToolType.delegate),
    ("agent_team", ToolType.delegate),
    ("spawn", ToolType.delegate),
    ("read_file", ToolType.file),
    ("write_file", ToolType.file),
    ("edit_file", ToolType.file),
    ("apply_patch", ToolType.file),
    ("patch", ToolType.file),
    ("file", ToolType.file),
]

# Exact-name overrides registered at runtime take priority over markers.
_FAMILY_OVERRIDES: dict[str, ToolType] = {}


def register_tool_family(tool_name: str, tool_type: ToolType) -> None:
    """Register an exact tool-name → family mapping (highest priority)."""
    _FAMILY_OVERRIDES[tool_name.strip().lower()] = tool_type


def tool_family(tool_name: str) -> ToolType:
    """Resolve a tool name to its coarse family."""
    key = (tool_name or "").strip().lower()
    if key in _FAMILY_OVERRIDES:
        return _FAMILY_OVERRIDES[key]
    for marker, tool_type in _FAMILY_MARKERS:
        if marker in key:
            return tool_type
    return ToolType.generic


# ---------------------------------------------------------------------------
# Text classification rules (extensible, first match wins)
# ---------------------------------------------------------------------------

# Default retry disposition per category: True means a plain retry (with
# backoff) has a reasonable chance of succeeding. Argument/permission/missing
# failures are deterministic and must not be retried unchanged.
_CATEGORY_RETRYABLE: dict[ToolFailureCategory, bool] = {
    ToolFailureCategory.tool_unavailable: False,
    ToolFailureCategory.invalid_arguments: False,
    ToolFailureCategory.not_found: False,
    ToolFailureCategory.permission_denied: False,
    ToolFailureCategory.safety_gate_blocked: False,
    ToolFailureCategory.rate_limited: True,
    ToolFailureCategory.quota_exhausted: False,
    ToolFailureCategory.transient_network: True,
    ToolFailureCategory.timeout: True,
    ToolFailureCategory.unexpected_output: True,
    ToolFailureCategory.broken_payload: True,
    ToolFailureCategory.persistent_error: False,
    ToolFailureCategory.unknown: False,
}

# #3010 — opaque `other` bucket: name fingerprint, instruct no blind retry.
_PERSISTENT_OTHER_HINT: str = (
    "The failure could not be matched to a known category — treat it as "
    "non-retryable. Do NOT blind-retry the identical call. Verify the "
    "arguments and call syntax against the tool's contract, check for a "
    "missing/expired credential or dependency, or switch to an alternative "
    "tool. If this recurs, report the exact error text (see fingerprint) so "
    "it can be decomposed into a named bucket."
)

SAFETY_GATE_RECOVERY_HINT = (
    "Do not retry or bypass this safety refusal with another tool, shell write, "
    "or reworded content. Stop and report the blocked operation and risk flags "
    "to the user for review through an authorized approval channel. Approval "
    "does not disable this gate; leave the operation incomplete until it can "
    "proceed under the applicable safety policy."
)

_CATEGORY_HINTS: dict[ToolFailureCategory, str] = {
    ToolFailureCategory.safety_gate_blocked: SAFETY_GATE_RECOVERY_HINT,
    ToolFailureCategory.tool_unavailable: (
        "The tool or one of its dependencies is unavailable (not installed, not "
        "connected, or disabled). Do not retry — switch to an alternative tool "
        "or resolve the dependency."
    ),
    ToolFailureCategory.invalid_arguments: (
        "The call arguments are invalid or incomplete. Retrying unchanged will "
        "fail again — correct the arguments (check required fields, allowed "
        "values, and exact match text) before calling again."
    ),
    ToolFailureCategory.not_found: (
        "The target does not exist. Verify the path/identifier (e.g. list the "
        "directory or search first) rather than retrying the same lookup."
    ),
    ToolFailureCategory.permission_denied: (
        "Access was denied. Do not retry — check permissions/credentials, use a "
        "resource you own, or ask the user before escalating."
    ),
    ToolFailureCategory.rate_limited: (
        "A rate limit or quota was hit. Back off and retry after a delay, or "
        "reduce request frequency."
    ),
    ToolFailureCategory.quota_exhausted: (
        "The paid backend's quota or billing limit is exhausted — the account "
        "is out of credits or has hit its plan cap. Retrying will not succeed "
        "until quota resets or billing is resolved. Stop retrying and surface "
        "the quota state to the user."
    ),
    ToolFailureCategory.transient_network: (
        "A transient network/resource issue occurred. A retry with backoff may "
        "succeed; if it recurs, switch approach."
    ),
    ToolFailureCategory.timeout: (
        "The operation timed out. Retry with a longer timeout, run it in the "
        "background, or split the work into smaller steps."
    ),
    ToolFailureCategory.unexpected_output: (
        "The tool returned malformed or empty output. Retry once; if it repeats, "
        "adjust the request or switch tools."
    ),
    ToolFailureCategory.broken_payload: (
        "The tool returned a broken/empty payload (None, empty, or all-null) — "
        "it likely malfunctioned, not a safety/permission issue. Retry the call, "
        "try a fallback tool, or report the malfunction. Do NOT fabricate a "
        "safety rationale (Unfaithful Safety Refusal, #1495)."
    ),
    ToolFailureCategory.persistent_error: (
        "The tool failed with a persistent error. Review the output and fix the "
        "underlying cause or switch tools instead of retrying identically."
    ),
    ToolFailureCategory.unknown: (
        "The failure could not be classified. Inspect the raw error before "
        "deciding whether to retry or change approach."
    ),
}


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    category: ToolFailureCategory
    should_retry: bool | None  # None -> use the category default


def _rule(
    pattern: str,
    category: ToolFailureCategory,
    should_retry: bool | None = None,
) -> _Rule:
    return _Rule(re.compile(pattern, re.IGNORECASE), category, should_retry)


# Ordered so more specific patterns win over generic ones. Ordering hazards
# worth calling out (first match wins):
#   - argument-shaped "X not found" precede the generic not_found rule;
#   - specific transient/timeout patterns precede the generic ``blocked:``
#     rule so "blocked: connection timed out" is not read as a permission block;
#   - dependency "<component> not available" precedes the generic "not available"
#     -> not_found rule so a missing adapter/plugin is not mistaken for missing
#     data (and vice versa).
_BUILTIN_RULES: list[_Rule] = [
    # Pre-execution refusal, never a tool/dependency failure or retry prompt.
    _rule(r"tool execution blocked by safety gate:", ToolFailureCategory.safety_gate_blocked),
    # Argument-shaped "X not found" (missing required field / edit's old_string)
    # before the generic not_found rule.
    _rule(
        r"(?:required|argument|parameter)\b.*\bnot found",
        ToolFailureCategory.invalid_arguments,
    ),
    _rule(r"old_(?:string|text)\b.*not found", ToolFailureCategory.invalid_arguments),
    # Quota / billing exhaustion — non-retriable (issue #1489).
    # These MUST precede the generic rate_limited rules so a hard quota cap
    # is not mistaken for a retriable throttle. The signal comes from sub-tool
    # paid backends (vision models, search APIs, etc.) where the account is
    # out of credits or has hit its billing plan limit.
    _rule(r"quota exceeded", ToolFailureCategory.quota_exhausted),
    _rule(
        r"billing.*(?:exhausted|limit|exceeded|disabled|failed)",
        ToolFailureCategory.quota_exhausted,
    ),
    _rule(
        r"(?:insufficient|out of)\s+(?:credit|quota|balance)",
        ToolFailureCategory.quota_exhausted,
    ),
    _rule(
        r"no\s+credits?\s+(?:remaining|left|available)",
        ToolFailureCategory.quota_exhausted,
    ),
    _rule(r"usage limit (?:exceeded|reached)", ToolFailureCategory.quota_exhausted),
    _rule(r"\b402\b", ToolFailureCategory.quota_exhausted),
    _rule(r"payment required", ToolFailureCategory.quota_exhausted),
    # Rate limits / quota — retriable (clears over time).
    _rule(r"rate[ _-]?limit", ToolFailureCategory.rate_limited),
    _rule(r"\b429\b", ToolFailureCategory.rate_limited),
    _rule(r"too many requests", ToolFailureCategory.rate_limited),
    # Permission / authorization.
    _rule(
        r"must be (?:logged in|authenticated|authori[sz]ed)",
        ToolFailureCategory.permission_denied,
    ),
    _rule(r"permission denied", ToolFailureCategory.permission_denied),
    _rule(r"operation not permitted", ToolFailureCategory.permission_denied),
    _rule(r"access denied", ToolFailureCategory.permission_denied),
    _rule(r"unauthorized", ToolFailureCategory.permission_denied),
    _rule(r"forbidden", ToolFailureCategory.permission_denied),
    _rule(r"\b403\b", ToolFailureCategory.permission_denied),
    _rule(r"read-only file system", ToolFailureCategory.permission_denied),
    # Transient network / resource hiccups (before the generic timeout rule so
    # "connection timed out" is treated as a network issue).
    _rule(r"could not resolve host", ToolFailureCategory.transient_network),
    _rule(r"connection refused", ToolFailureCategory.transient_network),
    _rule(r"connection reset", ToolFailureCategory.transient_network),
    _rule(r"network is unreachable", ToolFailureCategory.transient_network),
    _rule(r"no route to host", ToolFailureCategory.transient_network),
    _rule(r"temporarily unavailable", ToolFailureCategory.transient_network),
    _rule(r"connection timed out", ToolFailureCategory.transient_network),
    # Generic timeout.
    _rule(r"timed out", ToolFailureCategory.timeout),
    _rule(r"\btimeout\b", ToolFailureCategory.timeout),
    # Security/policy block (after transient/timeout so a "blocked: <transient>"
    # message is not misread as a hard permission failure).
    # #2873 part 2 — the unconditional hardline block (tools/approval.py) was
    # previously classified as generic persistent_error. Make it an explicit,
    # non-retryable permission_denied so the agent knows no command variant can
    # pass and must change approach entirely (mirrors #2228's non-retryable
    # diagnostic for the retry-spiral family).
    _rule(
        r"BLOCKED \(hardline\)",
        ToolFailureCategory.permission_denied,
        should_retry=False,
    ),
    _rule(r"^\s*blocked:", ToolFailureCategory.permission_denied),
    # Tool / dependency unavailable (includes the "command not found" text form
    # before the generic not_found rule). "<component> not available" is scoped
    # to dependency-shaped nouns so missing *data* falls through to not_found.
    _rule(r"command not found", ToolFailureCategory.tool_unavailable),
    _rule(
        r"not recognized as an internal or external command",
        ToolFailureCategory.tool_unavailable,
    ),
    _rule(r"unknown command", ToolFailureCategory.tool_unavailable),
    _rule(r"not connected", ToolFailureCategory.tool_unavailable),
    _rule(r"not installed", ToolFailureCategory.tool_unavailable),
    _rule(
        r"(?:adapter|plugin|service|backend|integration|provider|package|module|api|extension|driver|server|daemon)"
        r"\b[^.]*\bnot available",
        ToolFailureCategory.tool_unavailable,
    ),
    _rule(r"not registered", ToolFailureCategory.tool_unavailable),
    _rule(r"not configured", ToolFailureCategory.tool_unavailable),
    _rule(r"requirements not met", ToolFailureCategory.tool_unavailable),
    _rule(r"is disabled", ToolFailureCategory.tool_unavailable),
    _rule(r"no module named", ToolFailureCategory.tool_unavailable),
    # Malformed / empty output.
    # Broken-payload signal (#1495 USR): the [tool_error] marker injected by
    # make_tool_result_message when payload_anomaly() flags a structurally
    # broken payload.  Must precede the generic "malformed"/"returned empty"
    # rules so the explicit USR signal is not swallowed by a weaker category.
    _rule(
        r"\[tool_error\]\s+Broken payload",
        ToolFailureCategory.broken_payload,
    ),
    _rule(r"non-dict result", ToolFailureCategory.unexpected_output),
    _rule(r"non-json output", ToolFailureCategory.unexpected_output),
    _rule(r"returned no output", ToolFailureCategory.unexpected_output),
    _rule(r"returned empty", ToolFailureCategory.unexpected_output),
    _rule(r"empty transcript", ToolFailureCategory.unexpected_output),
    _rule(r"returned none", ToolFailureCategory.unexpected_output),
    _rule(r"malformed", ToolFailureCategory.unexpected_output),
    _rule(r"invalid json", ToolFailureCategory.unexpected_output),
    # Missing target (generic "not available" meaning missing data lands here).
    _rule(r"does not exist", ToolFailureCategory.not_found),
    _rule(r"no such file", ToolFailureCategory.not_found),
    _rule(r"no such", ToolFailureCategory.not_found),
    _rule(r"\bno \w+ exists?\b", ToolFailureCategory.not_found),
    _rule(r"not available", ToolFailureCategory.not_found),
    _rule(r"not found", ToolFailureCategory.not_found),
    # Generic invalid arguments.
    _rule(r"\brequired\b", ToolFailureCategory.invalid_arguments),
    _rule(r"cannot be empty", ToolFailureCategory.invalid_arguments),
    _rule(r"must be\b", ToolFailureCategory.invalid_arguments),
    _rule(r"unknown mode", ToolFailureCategory.invalid_arguments),
    _rule(r"provide either", ToolFailureCategory.invalid_arguments),
    _rule(r"(?:is )?missing a\b", ToolFailureCategory.invalid_arguments),
    _rule(
        r"invalid (?:argument|parameter|mode|value)",
        ToolFailureCategory.invalid_arguments,
    ),
]

# Runtime-registered rules take priority over the built-ins.
_CUSTOM_RULES: list[_Rule] = []


def register_rule(
    pattern: str,
    category: ToolFailureCategory,
    should_retry: bool | None = None,
) -> None:
    """Register a custom classification rule (checked before the built-ins)."""
    _CUSTOM_RULES.append(_rule(pattern, category, should_retry))


# Terminal category → shared category. Terminal keeps its own richer logic; we
# only remap the label so callers see one vocabulary.
_TERMINAL_CATEGORY_MAP: dict[_TerminalCategory, ToolFailureCategory] = {
    _TerminalCategory.retryable_transient: ToolFailureCategory.transient_network,
    _TerminalCategory.missing_command: ToolFailureCategory.tool_unavailable,
    _TerminalCategory.permission_denied: ToolFailureCategory.permission_denied,
    _TerminalCategory.persistent_error: ToolFailureCategory.persistent_error,
    # Deterministic timeout (repeated identical failures) maps to persistent
    # — the call cannot succeed unchanged (issue #1091).
    _TerminalCategory.timeout_deterministic: ToolFailureCategory.persistent_error,
    _TerminalCategory.timeout: ToolFailureCategory.timeout,
    # Deterministic terminal failures (#2243, #2721): the command, its output
    # encoding, the host resources or the environment must change, so the same
    # call cannot succeed. They share the deterministic bucket above; the
    # terminal classifier's specific hint travels with the classification.
    _TerminalCategory.shell_syntax_error: ToolFailureCategory.persistent_error,
    _TerminalCategory.output_encoding: ToolFailureCategory.persistent_error,
    _TerminalCategory.resource_limit: ToolFailureCategory.persistent_error,
    _TerminalCategory.env_not_found: ToolFailureCategory.persistent_error,
    _TerminalCategory.unknown: ToolFailureCategory.unknown,
}


def _retry_for(category: ToolFailureCategory, override: bool | None) -> bool:
    return _CATEGORY_RETRYABLE[category] if override is None else override


# ---------------------------------------------------------------------------
# #3010 — opaque-`other` diagnostics: fingerprint + per-tool drill-down
# ---------------------------------------------------------------------------
def error_fingerprint(text: str, *, max_len: int = 120) -> str:
    """Short stable key for an unclassified error (same cause -> same key)."""
    if not text or not text.strip():
        return "<empty>"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first = lines[0] if lines else text.strip()
    # Normalize: collapse whitespace, drop trailing punctuation / numbers.
    key = re.sub(r"\s+", " ", first).strip(" .,;:'\"()[]{}")
    # Exception-type form: "ModuleError: detail" -> fingerprint on the type.
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*Error|Exception)\b", key)
    if m:
        return m.group(1)
    return key[:max_len]


_MAX_DRILLDOWN_PER_TOOL = 20


@dataclass(frozen=True)
class UnhandledDrilldownEntry:
    """One recurring unclassified failure, per tool (#3010)."""

    tool_name: str
    fingerprint: str
    count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "tool_name": self.tool_name,
            "fingerprint": self.fingerprint,
            "count": self.count,
        }


class UnhandledDrilldown:
    """Bounded per-tool tally of unclassified fingerprints (#3010)."""

    def __init__(self) -> None:
        self._counts: dict[str, dict[str, int]] = {}

    def record(self, tool_name: str, text: str) -> None:
        fp = error_fingerprint(text)
        self._counts.setdefault(tool_name, {}).setdefault(fp, 0)
        self._counts[tool_name][fp] += 1

    def top(
        self, per_tool: int = _MAX_DRILLDOWN_PER_TOOL
    ) -> list[UnhandledDrilldownEntry]:
        out: list[UnhandledDrilldownEntry] = []
        for tool_name, counts in self._counts.items():
            for fp, count in sorted(
                counts.items(), key=lambda kv: (-kv[1], kv[0])
            )[:per_tool]:
                out.append(UnhandledDrilldownEntry(tool_name, fp, count))
        out.sort(key=lambda e: (-e.count, e.tool_name, e.fingerprint))
        return out

    def reset(self) -> None:
        self._counts.clear()


def _classify_text(text: str, tool_type: ToolType) -> ToolFailureClassification:
    for rule in (*_CUSTOM_RULES, *_BUILTIN_RULES):
        if rule.pattern.search(text):
            return ToolFailureClassification(
                category=rule.category,
                tool_type=tool_type,
                hint=_CATEGORY_HINTS[rule.category],
                should_retry=_retry_for(rule.category, rule.should_retry),
            )
    category = (
        ToolFailureCategory.unknown
        if not text.strip()
        else ToolFailureCategory.persistent_error
    )
    # #3010 — actionable fall-through: name the fingerprint, no blind retry.
    hint = _CATEGORY_HINTS[category]
    if category is ToolFailureCategory.persistent_error:
        fp = error_fingerprint(text)
        hint = f"{_PERSISTENT_OTHER_HINT}\n  Fingerprint: {fp!r}"
    return ToolFailureClassification(
        category=category,
        tool_type=tool_type,
        hint=hint,
        should_retry=_CATEGORY_RETRYABLE[category],
    )


def classify_tool_failure(
    tool_name: str,
    error: str = "",
    *,
    exit_code: int | None = None,
    consecutive_count: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> ToolFailureClassification:
    """Classify a failure from any core tool.

    Args:
        tool_name: Name of the tool that failed (used to resolve its family).
        error: The tool's error text (for terminal, treated as stderr if
            ``stderr`` is not given).
        exit_code: Process exit code, when the tool has one. Terminal tools use
            this for their richer exit-code/signal logic.
        consecutive_count: Consecutive failures without progress; high values
            downgrade retryable terminal cases to persistent.
        stdout: Standard output, when available.
        stderr: Standard error, when available.

    Returns:
        A ToolFailureClassification with category, tool family, actionable hint,
        and whether a plain retry is worthwhile.
    """
    tool_type = tool_family(tool_name)

    if tool_type is ToolType.terminal and exit_code is not None:
        terminal = classify_terminal_failure(
            command="",
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr or error,
            consecutive_count=consecutive_count,
        )
        # Total lookup on purpose: a terminal category added after this map was
        # written must not raise here. The always-on non-retryable diagnostic in
        # run_agent calls this unguarded, and the exception would replace the
        # tool's real output with a synthetic "Error during API call" result.
        return ToolFailureClassification(
            category=_TERMINAL_CATEGORY_MAP.get(
                terminal.category, ToolFailureCategory.persistent_error
            ),
            tool_type=ToolType.terminal,
            hint=terminal.hint,
            should_retry=terminal.should_retry,
        )

    text = "\n".join(part for part in (error, stdout, stderr) if part)
    return _classify_text(text, tool_type)


def matched_categories(text: str) -> list[ToolFailureCategory]:
    """Return every category whose pattern matches ``text``, in rule order (deduped).

    Unlike :func:`classify_tool_failure` (first match wins → one category), this
    surfaces ALL plausible categories so a multi-hypothesis diagnosis (#1029) can
    rank them. Custom rules are checked before the built-ins, matching the
    resolution order of ``_classify_text``.
    """
    seen: list[ToolFailureCategory] = []
    if not text:
        return seen
    for rule in (*_CUSTOM_RULES, *_BUILTIN_RULES):
        if rule.category not in seen and rule.pattern.search(text):
            seen.append(rule.category)
    return seen
