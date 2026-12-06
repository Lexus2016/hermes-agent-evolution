"""Pure tool-call loop guardrail primitives.

The controller is side-effect free: it tracks per-turn tool-call observations
and returns decisions. Runtime code decides whether a decision becomes warning
guidance, a synthetic tool result, or a controlled turn halt.

A repeated IDENTICAL call never ends the turn on any surface: past the threshold the
decision is a ``steer`` that tells the model, inside the tool result, how many times it
made the call and that it must change approach or answer. The iteration budget is the
backstop for a model that ignores it (#96247).
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any, Mapping

from utils import safe_json_loads
from tools.results import (
    GUARDRAIL_REFUSAL_KEY, shape_failure_error, file_mutation_result_landed, has_failure_marker, is_guardrail_refusal, is_rate_limited,
    tool_may_have_side_effect)
from agent.tool_dispatch_helpers import _append_subdir_hint_to_multimodal
from session_rules.turns import _is_multimodal_tool_result

if TYPE_CHECKING:  # avoid a circular import; policy_interceptors imports this module
    from agent.policy_interceptors import PolicyInterceptorRegistry
    from agent.recheck_suppression import RecheckController

IDEMPOTENT_TOOL_NAMES = frozenset(
    {
        "read_file",
        "search_files",
        "web_search",
        "web_extract",
        "session_search",
        "skill_view",
        "skills_list",
        "browser_snapshot",
        "browser_console",
        "browser_get_images",
        # Deferred-tool bridge lookups: a deterministic catalog query that always "succeeds", so only
        # the no-progress detector can see a search re-issued for a capability the catalog lacks.
        "tool_search",
        "tool_describe",
        "mcp_filesystem_read_file",
        "mcp_filesystem_read_text_file",
        "mcp_filesystem_read_multiple_files",
        "mcp_filesystem_list_directory",
        "mcp_filesystem_list_directory_with_sizes",
        "mcp_filesystem_directory_tree",
        "mcp_filesystem_get_file_info",
        "mcp_filesystem_search_files",
    }
)

MUTATING_TOOL_NAMES = frozenset(
    {
        "terminal",
        "execute_code",
        "write_file",
        "patch",
        "todo",
        "todo_list",
        "memory",
        "skill_manage",
        "browser_click",
        "browser_type",
        "browser_press",
        "browser_scroll",
        "browser_navigate",
        "send_message",
        "cronjob",
        "cronjob_manage",
        "delegate_task",
        "process",
        "process_manage",
    }
)

# #974/#969/#970 — tools whose retry spirals are the system's largest failure sources.
_SPIRAL_PRONE_TOOLS = frozenset({
    "terminal",
    "execute_code",
    "read_file",
    "process",
    "process_manage",
    "search_files",
    "tool_call",
    "tool_describe",
    "memory",
    "patch",
    "write_file",
})

_SUCCESSES_TO_DECAY = 2
_READ_ONLY_SUCCESSES_TO_DECAY = 1
_READ_ONLY_DECAY_TOOLS = frozenset({"read_file", "search_files"})


def _successes_needed_to_decay(tool_name: str) -> int:
    if tool_name in _READ_ONLY_DECAY_TOOLS:
        return _READ_ONLY_SUCCESSES_TO_DECAY
    return _SUCCESSES_TO_DECAY

# Tools that are legitimately re-invoked with identical arguments and may
# legitimately return an unchanged result while waiting on external progress —
# background-process management and job pollers. The identical-call loop
# notice (agent.stall_guards) never fires for these, so polling patterns like
# ``process(action="poll")`` or repeatedly checking a generation job stay
# unannotated.
STALL_GUARD_REPEATABLE_TOOLS = frozenset(
    {
        "process_manage",
    }
)

# Poller naming conventions (e.g. ``<vendor>_get_result``) used by generated /
# MCP tool surfaces. Matched as suffixes so vendor-prefixed pollers are exempt
# without enumerating every vendor.
_STALL_GUARD_REPEATABLE_SUFFIXES = (
    "_get_result",
    "_poll",
)

# The notice fires on the Nth consecutive identical call (same tool, same
# canonical args, same result). 3 tolerates one legitimate double-check while
# catching the observed re-issue loops (3x/4x identical calls in eval traces).
STALL_GUARD_IDENTICAL_CALL_THRESHOLD = 3
# Repeating multi-call cycles (A,B,A,B,... with identical args AND results) defeat the
# consecutive streak above — every alternation resets it, so a model replaying the same
# 2–4 call batch each iteration ran to the budget unflagged (port of can1357/oh-my-pi#10521,
# which widened their loop guard from single-call turns to whole tool-call batches).
# Longest cycle period detected; laps reuse the streak thresholds (notice at
# STALL_GUARD_IDENTICAL_CALL_THRESHOLD laps, halt at no_progress_block_after laps).
_STALL_GUARD_MAX_CYCLE_PERIOD = 4
# History window: enough for block_after laps of the longest cycle plus slack.
_STALL_GUARD_CYCLE_HISTORY = 64
# From the 2nd byte-identical repeat the duplicate payload becomes a reference stub; smaller results
# aren't worth it, errors never are. The args preview keeps WHAT was called if compression evicts the original.
IDENTICAL_RESULT_STUB_MIN_CHARS = 512

# How much of the canonical args JSON the stub carries so the model still
# knows WHAT the referenced call was even if context compression later
# evicts the referenced result (cheap dangling-reference mitigation).
_RESULT_STUB_ARGS_PREVIEW_CHARS = 120


# Tools whose "failure" is a normal, informative outcome of legitimate work:
# a red test run, a grep with no matches, a failing build during a fix loop, a
# page that times out. Hard stops never fire on these from failure counts of
# DIFFERENT commands (same_tool_failure) — only an exact-args replay with NO
# intervening change, or an identical-result streak, can halt them.
FAILURE_TOLERANT_TOOL_NAMES = frozenset(
    {
        "terminal",
        "execute_code",
        "process_manage",
        "process",
        "browser_navigate",
        "web_extract",
    }
)

PROGRESS_RESET_TOOL_NAMES = frozenset(
    {
        "write_file",
        "patch",
        "terminal",
        "execute_code",
        "browser_click",
        "browser_type",
        "browser_press",
        "browser_navigate",
        "process_manage",
        "process",
        "delegate_task",
        "send_message",
        "cronjob",
        "cronjob_manage",
        "todo",
        "todo_list",
        "memory",
        "skill_manage",
    }
)

# ``action`` values that only read state: an identical-args call that succeeds with a changing
# result is observation (``delegate_task(action="list")``, ``cronjob(action="status")``), not a
# replayed side effect, so the successful-replay detector leaves it alone.
_READ_ONLY_ACTIONS = frozenset({
    "list", "status", "get", "show", "read", "view", "search", "poll", "wait", "log", "logs", "info", "describe",
})

_BOOL_FIELDS = ("warnings_enabled", "hard_stop_enabled", "non_interactive_hard_stop_enabled")
# Threshold field -> (nested section, nested key). The flat legacy key is the field name itself.
_THRESHOLD_SOURCES: dict[str, tuple[str, str]] = {
    "exact_failure_warn_after": ("warn_after", "exact_failure"),
    "same_tool_failure_warn_after": ("warn_after", "same_tool_failure"),
    "no_progress_warn_after": ("warn_after", "idempotent_no_progress"),
    "exact_failure_block_after": ("hard_stop_after", "exact_failure"),
    "same_tool_failure_halt_after": ("hard_stop_after", "same_tool_failure"),
    "no_progress_block_after": ("hard_stop_after", "idempotent_no_progress"),
}

_ATTENDED_PLATFORMS = frozenset({"cli", "tui", "desktop", "acp", "subagent", "api_server"})


def is_stall_guard_repeatable(tool_name: str) -> bool:
    """Whether a tool is exempt from the identical-call loop notice."""
    return tool_name in STALL_GUARD_REPEATABLE_TOOLS or tool_name.endswith(_STALL_GUARD_REPEATABLE_SUFFIXES)


# Default session-wide caps, matching Claude Code's v2.1.212 runaway-loop
# Per-turn (per-agent-loop) caps on runaway-prone tool calls. Counts reset at
# the start of every agent loop (reset_for_turn), so the limit is "within a
# single turn" rather than cumulative over the whole session. A single loop
# issuing dozens of web searches or spawning dozens of subagents is already
# pathological, so the defaults are deliberately low.
_DEFAULT_MAX_WEB_SEARCHES_PER_TURN = 50
_DEFAULT_MAX_SUBAGENTS_PER_TURN = 50


@dataclass(frozen=True)
class LoopCapConfig:
    """Per-turn caps on runaway-prone tool calls.

    Inspired by Claude Code v2.1.212 (Week 29, July 2026), which added caps on
    WebSearch calls and subagent spawns to stop runaway search / delegation
    loops. Here the caps count *within a single agent loop* (one turn): the
    counters reset in ``reset_for_turn`` at the start of every
    ``run_conversation``, so a legitimate multi-turn session is never starved,
    but a single turn that spirals into an unbounded search / delegation loop
    is stopped.

    Semantics differ from the per-turn loop *detector* above (which keys on
    repeated identical/failing calls): these caps are a hard ceiling on the
    total count of a tool within the turn and fire regardless of
    ``hard_stop_enabled``. A value of ``0`` disables the cap (unlimited).
    """

    max_web_searches: int = _DEFAULT_MAX_WEB_SEARCHES_PER_TURN
    max_subagents: int = _DEFAULT_MAX_SUBAGENTS_PER_TURN

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> LoopCapConfig:
        """Build config from the ``tool_loop_guardrails.loop_caps`` section."""
        if not isinstance(data, Mapping):
            return cls()
        defaults = cls()
        return cls(
            max_web_searches=_non_negative_int(
                data.get("max_web_searches"), defaults.max_web_searches
            ),
            max_subagents=_non_negative_int(
                data.get("max_subagents"), defaults.max_subagents
            ),
        )


_INTERACTIVE_PLATFORMS = frozenset({"cli", "tui", "desktop", "acp"})

# Platforms that are not chat gateways but whose work is a bounded, supervised
# task loop: a subagent inherits its parent's budget and is stopped by the
# parent; api_server runs have a live client holding the request. Both do
# real edit -> re-run work, so they keep the interactive (warn-only) default.
_SUPERVISED_TASK_PLATFORMS = frozenset({"subagent", "api_server"})


def _is_non_interactive_platform(platform: str | None) -> bool:
    """Return true for gateway/cron sessions where tool loops are unattended."""
    if not isinstance(platform, str) or not platform.strip():
        return False
    key = platform.strip().lower()
    if key in _INTERACTIVE_PLATFORMS or key in _SUPERVISED_TASK_PLATFORMS:
        return False
    return True


@dataclass(frozen=True)
class ToolCallGuardrailConfig:
    """Thresholds for per-turn tool-call loop detection. Warnings never prevent execution; the
    identical-call steer (``*_block_after`` / ``no_progress_block_after``) fires on every platform;
    ``hard_stop_enabled`` governs only the ``same_tool_failure`` turn halt (opt-in on interactive
    platforms, default on for unattended gateway/cron platforms)."""

    warnings_enabled: bool = True
    hard_stop_enabled: bool = False
    non_interactive_hard_stop_enabled: bool = True
    exact_failure_warn_after: int = 2
    exact_failure_block_after: int = 5
    same_tool_failure_warn_after: int = 3
    same_tool_failure_halt_after: int = 8
    no_progress_warn_after: int = 2
    no_progress_block_after: int = 5
    browser_failure_cap: int = 3
    spiral_failure_cap: int = 5
    per_tool_failure_caps: dict[str, int] = field(
        default_factory=lambda: {
            "memory": 3,
            "read_file": 10,
            "search_files": 10,
        }
    )
    spiral_prone_tools: frozenset[str] = field(default_factory=lambda: _SPIRAL_PRONE_TOOLS)
    idempotent_tools: frozenset[str] = field(default_factory=lambda: IDEMPOTENT_TOOL_NAMES)
    mutating_tools: frozenset[str] = field(default_factory=lambda: MUTATING_TOOL_NAMES)
    loop_caps: LoopCapConfig = field(default_factory=LoopCapConfig)

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any] | None, *, platform: str | None = None,
    ) -> ToolCallGuardrailConfig:
        """Build config from `tool_loop_guardrails`; nested ``warn_after`` / ``hard_stop_after`` win over flat legacy keys."""
        if not isinstance(data, Mapping):
            data = {}

        warn_after = data.get("warn_after")
        if not isinstance(warn_after, Mapping):
            warn_after = {}
        hard_stop_after = data.get("hard_stop_after")
        if not isinstance(hard_stop_after, Mapping):
            hard_stop_after = {}

        defaults = cls()
        hard_stop_enabled = _as_bool(data.get("hard_stop_enabled"), defaults.hard_stop_enabled)
        non_interactive_hard_stop_enabled = _as_bool(
            data.get("non_interactive_hard_stop_enabled"),
            defaults.non_interactive_hard_stop_enabled,
        )
        if _is_non_interactive_platform(platform) and non_interactive_hard_stop_enabled:
            hard_stop_enabled = True

        return cls(
            warnings_enabled=_as_bool(data.get("warnings_enabled"), defaults.warnings_enabled),
            hard_stop_enabled=hard_stop_enabled,
            non_interactive_hard_stop_enabled=non_interactive_hard_stop_enabled,
            exact_failure_warn_after=_positive_int(
                warn_after.get("exact_failure", data.get("exact_failure_warn_after")),
                defaults.exact_failure_warn_after,
            ),
            same_tool_failure_warn_after=_positive_int(
                warn_after.get(
                    "same_tool_failure", data.get("same_tool_failure_warn_after")
                ),
                defaults.same_tool_failure_warn_after,
            ),
            no_progress_warn_after=_positive_int(
                warn_after.get(
                    "idempotent_no_progress", data.get("no_progress_warn_after")
                ),
                defaults.no_progress_warn_after,
            ),
            exact_failure_block_after=_positive_int(
                hard_stop_after.get(
                    "exact_failure", data.get("exact_failure_block_after")
                ),
                defaults.exact_failure_block_after,
            ),
            same_tool_failure_halt_after=_positive_int(
                hard_stop_after.get(
                    "same_tool_failure", data.get("same_tool_failure_halt_after")
                ),
                defaults.same_tool_failure_halt_after,
            ),
            no_progress_block_after=_positive_int(
                hard_stop_after.get(
                    "idempotent_no_progress", data.get("no_progress_block_after")
                ),
                defaults.no_progress_block_after,
            ),
            browser_failure_cap=_non_negative_int(
                data.get("browser_failure_cap"),
                defaults.browser_failure_cap,
            ),
            spiral_failure_cap=_non_negative_int(
                data.get("spiral_failure_cap"),
                defaults.spiral_failure_cap,
            ),
            per_tool_failure_caps=_merge_per_tool_caps(
                data.get("per_tool_failure_caps"), defaults.per_tool_failure_caps
            ),
            loop_caps=LoopCapConfig.from_mapping(data.get("loop_caps")),
        )


@dataclass(frozen=True)
class IdenticalCallObservation:
    """``notice`` is appended after the result, ``stub`` replaces a byte-identical duplicate result;
    ``kind`` names the detector behind the notice (``identical_call_streak`` / ``identical_cycle``);
    ``steer`` is set once the streak or cycle reaches the steer threshold."""

    notice: str | None = None
    stub: str | None = None
    kind: str | None = None
    steer: ToolGuardrailDecision | None = None


@dataclass(frozen=True)
class ToolCallSignature:
    """Stable, non-reversible identity for a tool name plus canonical args."""

    tool_name: str
    args_hash: str

    @classmethod
    def from_call(cls, tool_name: str, args: Mapping[str, Any] | None) -> ToolCallSignature:
        return cls(tool_name=tool_name, args_hash=_sha256(canonical_tool_args(args or {})))

    def to_metadata(self) -> dict[str, str]:
        """Return public metadata without raw argument values."""
        return {"tool_name": self.tool_name, "args_hash": self.args_hash}


@dataclass(frozen=True)
class ToolGuardrailDecision:
    """Decision returned by the tool-call guardrail controller."""

    action: str = "allow"  # allow | warn | steer | block | halt (steer: not run, turn continues)
    code: str = "allow"
    message: str = ""
    tool_name: str = ""
    count: int = 0
    signature: ToolCallSignature | None = None
    # #744/#785 — structured fallback guidance for non-retryable failures.
    # Populated on warn/halt decisions arising from repeated tool failures so
    # the agent loop (or a policy interceptor) can surface a concrete
    # alternative action instead of only a free-text message.
    fallback_directive: str = ""

    @property
    def allows_execution(self) -> bool:
        return self.action in {"allow", "warn"}

    @property
    def should_halt(self) -> bool:
        return self.action in {"block", "halt"}

    def to_metadata(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "action": self.action,
            "code": self.code,
            "message": self.message,
            "tool_name": self.tool_name,
            "count": self.count,
        }
        if self.signature is not None:
            data["signature"] = self.signature.to_metadata()
        if self.fallback_directive:
            data["fallback_directive"] = self.fallback_directive
        return data


def canonical_tool_args(args: Mapping[str, Any]) -> str:
    """Return sorted compact JSON for parsed tool arguments."""
    if not isinstance(args, Mapping):
        raise TypeError(f"tool args must be a mapping, got {type(args).__name__}")
    return json.dumps(
        args,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def classify_tool_failure(tool_name: str, result: str | None) -> tuple[bool, str]:
    """Safety-fallback classifier used only when callers don't pass ``failed``.

    Mirrors ``agent.display._detect_tool_failure`` exactly so the guardrail
    never disagrees with the CLI's user-visible ``[error]`` tag. Production
    callers in ``run_agent.py`` always pass an explicit ``failed=`` derived
    from ``_detect_tool_failure``; this function exists so standalone callers
    (tests, tooling) still get consistent behavior.
    """
    if result is None:
        return False, ""
    if file_mutation_result_landed(tool_name, result):
        return False, ""

    # A harness REFUSAL of a redundant call (repeated identical read/search) carries
    # ``"error"`` for the model's benefit -- exactly what the substring test below keys
    # on -- but nothing failed; counting it lets the cheap refusal feed the streak that
    # fires the next, harder one. Mirrored in ``agent.display._detect_tool_failure``.
    if is_guardrail_refusal(result):
        return False, ""

    # Terminal and process: non-zero exit code is the canonical failure
    # signal. The process tool (action=poll/log/wait) returns a JSON dict
    # with exit_code but no "error" key when the background process exits
    # non-zero — without this check those results are misclassified as
    # successes and the spiral cap never fires (#1839).
    if tool_name in ("terminal", "process", "process_manage"):
        data = safe_json_loads(result)
        if isinstance(data, dict):
            exit_code = data.get("exit_code")
            if exit_code is not None and exit_code != 0:
                return True, f" [exit {exit_code}]"
            # #2241 — process-specific failure patterns that don't carry an
            # exit_code.  process_registry returns {"status": "not_found",
            # "error": "No process with ID …"} for session-not-found,
            # {"status": "error", "error": str(e)} for action failures, and
            # {"success": False, "error": …} for write/submit rejections.
            # Without these checks the early ``return False`` above swallows
            # them, the streak counter never accumulates, and the spiral cap
            # never fires — regressing to 18-deep (#2241).
            if tool_name in ("process", "process_manage"):
                status = data.get("status")
                if status in ("not_found", "error", "already_exited"):
                    return True, f" [{status}]"
                if data.get("success") is False:
                    return True, " [failed]"
                if data.get("error") and not data.get("output"):
                    return True, " [error]"
        return False, ""

    # #1188 — mirror the bot_detection_warning check from _detect_tool_failure
    # so the fallback classifier never disagrees with the production path.
    data = safe_json_loads(result)
    if isinstance(data, dict):
        if (
            data.get("success") is True
            and isinstance(data.get("bot_detection_warning"), str)
        ):
            return True, " [bot detection]"
        failed = data.get("success") is False
        if tool_name == "memory" and failed and "exceed the limit" in data.get("error", ""):
            return True, " [full]"
        # Same rule as _detect_tool_failure: a JSON object is judged by its top-level
        # shape, never by a substring scan of its nested content.
        err = data.get("error") or data.get("message")
        return (True, " [error]") if (err and (failed or "error" in data)) or shape_failure_error(data) else (False, "")
    return (True, " [error]") if has_failure_marker(result) else (False, "")


# Guardrail verdict text injected into the conversation, keyed by decision code.
# ``same_tool_failure_warning`` is built by _tool_failure_recovery_hint (tool-specific).
_STEER_CHANGE_COURSE = (
    "Repeating it will not change the outcome. Change your approach (different arguments or a "
    "different tool) or answer the user with what you already have."
)
_DECISION_MESSAGES: dict[str, str] = {
    "repeated_exact_failure_steer": (
        "Not run again: this is attempt {count} of the exact same {tool_name} call with identical "
        "arguments, and every run failed the same way. " + _STEER_CHANGE_COURSE
    ),
    "idempotent_no_progress_steer": (
        "Not run again: this is attempt {count} of the exact same {tool_name} call with identical "
        "arguments, and every run returned the same result (already above). " + _STEER_CHANGE_COURSE
    ),
    "repeated_successful_call_steer": (
        "Not run again: this is attempt {count} of the exact same {tool_name} call with identical "
        "arguments; it already succeeded, so the action is done and running it again would only "
        "duplicate its effect. Take the next step or answer the user."
    ),
    "same_tool_failure_halt": (
        "Stopped {tool_name}: it failed {count} times this turn. "
        "Stop retrying the same failing tool path and choose a different approach."
    ),
    "repeated_exact_failure_warning": (
        "{tool_name} has failed {count} times with identical arguments. This looks like a loop; "
        "inspect the error and change strategy instead of retrying it unchanged."
    ),
    "idempotent_no_progress_warning": (
        "{tool_name} returned the same result {count} times. Use the result already provided "
        "or change the query instead of repeating it unchanged."
    ),
    "identical_call_streak_steer": (
        "This is the {ordinal} consecutive identical call to {tool_name}: you have now made it {count} "
        "times in a row with identical arguments and it returned the same result each time. " + _STEER_CHANGE_COURSE
    ),
    "identical_cycle_steer": (
        "You have now repeated the same cycle of {period} tool calls (ending with {tool_name}) {count} "
        "times with identical arguments and identical results. " + _STEER_CHANGE_COURSE
    ),
    "loop_web_search_cap": (
        "Blocked web_search: this turn has already made {cap} web searches, the per-turn limit. "
        "This looks like a runaway search loop. Work with the results you already have and give the user your answer."
    ),
    "loop_subagent_cap": (
        "Blocked delegate_task: this turn has already spawned {count} subagents (limit {cap}). "
        "This looks like a runaway delegation loop. Finish the work with the results you have and answer the user."
    ),
}

_IDENTICAL_CALL_NOTICE = (
    "[hermes note: this is the {ordinal} consecutive identical call to "
    "{tool_name} with identical arguments returning the same result. "
    "Do not repeat it — change arguments, use a different tool, or "
    "proceed with what you have.]"
)

_IDENTICAL_CYCLE_NOTICE = (
    "[hermes note: the last {count} rounds repeated the same cycle of {period} tool calls "
    "(ending with {tool_name}) with identical arguments and identical results. "
    "Do not repeat the batch — change arguments, use a different tool, or "
    "proceed with what you have.]"
)

_IDENTICAL_SUCCESS_NOTICE = (
    "[hermes note: this is the {ordinal} consecutive call to {tool_name} with identical "
    "arguments, and each one succeeded. The action is already done — repeating it unchanged "
    "only duplicates its effect. Move on to the next step or report back.]"
)

# tool -> (LoopCapConfig field, controller counter attribute, decision code)
_LOOP_CAPS: dict[str, tuple[str, str, str]] = {
    "web_search": ("max_web_searches", "_turn_web_search_count", "loop_web_search_cap"),
    "delegate_task": ("max_subagents", "_turn_subagent_count", "loop_subagent_cap"),
}


class ToolCallGuardrailController:
    """Per-turn controller for repeated failed/non-progressing tool calls.

    Optionally evaluates a pluggable :class:`PolicyInterceptorRegistry` (passed
    as ``policy_registry``) *before* the loop/limit checks. Policy denials are
    hard constraints independent of ``hard_stop_enabled`` — that flag only
    governs the loop-limit circuit breaker, not user-authored policies.
    """

    def __init__(
        self,
        config: ToolCallGuardrailConfig | None = None,
        policy_registry: PolicyInterceptorRegistry | None = None,
        recheck_controller: RecheckController | None = None,
    ):
        self.config = config or ToolCallGuardrailConfig()
        self.policy_registry = policy_registry
        # #1041 — optional recheck-suppression controller. When present and
        # enabled it can suppress a single redundant read-only recheck in
        # ``before_call``; None (the default) is a full no-op.
        self.recheck_controller = recheck_controller
        # Cross-turn failure streaks — NOT reset by reset_for_turn so that
        # one-failing-call-per-turn spirals (the common pattern: the model
        # calls the same failing tool once per API turn) accumulate across
        # turns and trigger the cap.  reset_for_turn only clears per-turn
        # bookkeeping (exact-failure, no-progress, halt_decision).
        self._cross_turn_tool_failure_counts: dict[str, int] = {}
        # #1585 — track consecutive successes per spiral-prone tool so we
        # only drain the failure streak after a SUSTAINED recovery (multiple
        # successes in a row), not on a single interspersed success. Without
        # this, the fail→diagnostic-success→fail pattern (the production
        # spiral) nets 0 per cycle and the cap is unreachable.
        self._cross_turn_success_streaks: dict[str, int] = {}
        # #1826 — session-level permanent hard-stop set. Once a spiral-prone
        # tool's cross-turn streak reaches the cap, the tool is added here and
        # ALL subsequent calls are permanently blocked for the session. This is
        # the unconditional ceiling that does NOT depend on error classification
        # and CANNOT be decayed by interspersed successes. reset_for_turn does
        # NOT clear this — it survives the entire session by design.
        self._session_hard_stopped: set[str] = set()
        self.reset_for_turn()

    def reset_for_turn(self) -> None:
        self._exact_failure_counts: dict[ToolCallSignature, int] = {}
        # tool -> DISTINCT failing signatures this turn. An identical repeat is the exact-failure
        # steer's job, never this halt's, so repeats add nothing here (#96247).
        self._same_tool_failure_sigs: dict[str, set[ToolCallSignature]] = {}
        self._same_tool_failure_counts: dict[str, int] = {}
        # signature -> a mutating call succeeded since its last failure
        self._progress_since_failure: dict[ToolCallSignature, bool] = {}
        self._no_progress: dict[ToolCallSignature, tuple[str, int]] = {}
        # Successful-replay streak (#137170): CONSECUTIVE identical (tool, args) calls that each
        # succeeded with the same result apart from its identifiers. A state-changing tool re-run
        # returns a fresh id each time ({"ok": true, "comment_id": N}), so the byte-identical streak
        # below never forms; a poll whose progress moves changes beyond its ids and never counts.
        self._successful_streak_sig: ToolCallSignature | None = None
        self._successful_streak_result = ""
        self._successful_streak_count = 0
        self._halt_decision: ToolGuardrailDecision | None = None
        # #1041 — last executed call, for immediate-recheck detection.
        self._last_signature: ToolCallSignature | None = None
        self._last_call_succeeded: bool = False
        if self.policy_registry is not None:
            self.policy_registry.reset_for_turn()
        # Identical-call loop-breaker state (agent.stall_guards): tracks the CONSECUTIVE streak of identical
        # (tool, canonical args) calls whose results were also identical. Per-turn, like everything else here.
        self._identical_streak_sig: ToolCallSignature | None = None
        self._identical_streak_result_hash: str = ""
        self._identical_streak_count: int = 0
        # tool_call_id of the FIRST call in the current streak, so a
        # result-reference stub can point at the message that carries the
        # full payload.
        self._identical_streak_first_call_id: str = ""
        # Batch-cycle loop breaker (port of can1357/oh-my-pi#10521): sequence of
        # (signature, result_hash, repeatable) for every observed call this turn, so a repeating
        # multi-call cycle (A,B,A,B,...) is caught even though it resets the consecutive streak above.
        self._call_history: deque[tuple[ToolCallSignature, str, bool]] = deque(maxlen=_STALL_GUARD_CYCLE_HISTORY)
        # tool_call_id -> spillover path, so a stub referencing a persisted-output preview can't dangle.
        self._persisted_result_paths: dict[str, str] = {}
        # Per-turn runaway-loop cap counters. Reset every turn (this method
        # runs at the start of each run_conversation), so the caps bound a
        # single agent loop rather than accumulating across the session.
        self._turn_web_search_count = 0
        self._turn_subagent_count = 0

    @property
    def halt_decision(self) -> ToolGuardrailDecision | None:
        return self._halt_decision

    def _decide(
        self, action: str, code: str, tool_name: str, count: int, signature: ToolCallSignature,
        *, message: str | None = None, **fmt: Any,
    ) -> ToolGuardrailDecision:
        """Build a warn/steer/block/halt decision; block/halt is also recorded as the turn's halt decision."""
        if message is None:
            message = _DECISION_MESSAGES[code].format(tool_name=tool_name, count=count, **fmt)
        decision = ToolGuardrailDecision(action, code, message, tool_name, count, signature)
        if decision.should_halt:
            self._halt_decision = decision
        return decision

    def before_call(
        self, tool_name: str, args: Mapping[str, Any] | None
    ) -> ToolGuardrailDecision:
        # Policy interceptors run first and apply regardless of hard_stop_enabled:
        # a denied policy is a deterministic user rule, not a loop limit.
        if self.policy_registry is not None and self.policy_registry.enabled:
            policy_decision = self.policy_registry.evaluate(tool_name, args)
            if not policy_decision.allows_execution:
                self._halt_decision = policy_decision
                return policy_decision

        coerced_args = _coerce_args(args)
        signature = ToolCallSignature.from_call(tool_name, coerced_args)
        allow = ToolGuardrailDecision(tool_name=tool_name, signature=signature)

        # A mutation since this call last failed makes the retry a new experiment.
        exact_count = 0 if self._progress_since_failure.get(signature) else self._exact_failure_counts.get(signature, 0)
        if exact_count >= self.config.exact_failure_block_after:
            self._exact_failure_counts[signature] = exact_count + 1
            return self._steer("repeated_exact_failure_steer", tool_name, exact_count + 1, signature)

        # #1826 — session-level permanent hard-stop.
        if tool_name in self._session_hard_stopped:
            directive = _fallback_directive_for(tool_name)
            code = (
                "browser_tool_failure_cap"
                if (_is_browser_tool(tool_name) and tool_name not in self.config.spiral_prone_tools)
                else "session_hard_stop"
            )
            decision = ToolGuardrailDecision(
                action="block",
                code=code,
                message=(
                    f"Blocked {tool_name}: it has been permanently halted for this "
                    f"session after reaching the retry cap. This failure pattern is "
                    "deterministic — retrying will not fix it. Use the fallback "
                    "directive below."
                ),
                tool_name=tool_name,
                count=self._cross_turn_tool_failure_counts.get(tool_name, 0),
                signature=signature,
                fallback_directive=directive,
            )
            self._halt_decision = decision
            return decision

        # Cross-turn spiral enforcement (#1109..#1112).
        cross_turn_count = self._cross_turn_tool_failure_counts.get(tool_name, 0)
        effective_spiral_cap = self._effective_cap_for(tool_name)
        if cross_turn_count >= 1 and (
            (
                effective_spiral_cap >= 1
                and tool_name in self.config.spiral_prone_tools
                and tool_name not in FAILURE_TOLERANT_TOOL_NAMES
                and cross_turn_count >= effective_spiral_cap
            )
            or (
                self.config.browser_failure_cap >= 1
                and _is_browser_tool(tool_name)
                and cross_turn_count >= self.config.browser_failure_cap
            )
        ):
            directive = _fallback_directive_for(tool_name)
            if _is_browser_tool(tool_name) and tool_name not in self.config.spiral_prone_tools:
                code, cap = "browser_tool_failure_cap", self.config.browser_failure_cap
            else:
                code, cap = "spiral_prone_tool_failure_cap", effective_spiral_cap
            decision = ToolGuardrailDecision(
                action="block",
                code=code,
                message=(
                    f"Blocked {tool_name}: it has failed {cross_turn_count} times across "
                    f"recent turns, reaching the retry cap ({cap}). This failure pattern "
                    "is deterministic — retrying the same way will not fix it. "
                    "Use the fallback directive below."
                ),
                tool_name=tool_name,
                count=cross_turn_count,
                signature=signature,
                fallback_directive=directive,
            )
            self._halt_decision = decision
            return decision

        # #1041 — recheck suppression.
        if (
            self.recheck_controller is not None
            and self.recheck_controller.enabled
            and self._is_idempotent(tool_name)
        ):
            is_immediate_repeat = (
                self._last_signature is not None
                and signature == self._last_signature
                and self._last_call_succeeded
            )
            suppress, _result = self.recheck_controller.decide(
                tool_name,
                is_idempotent=True,
                is_immediate_repeat=is_immediate_repeat,
                prior_succeeded=self._last_call_succeeded,
            )
            if suppress:
                return ToolGuardrailDecision(
                    action="suppress",
                    code="recheck_suppressed",
                    message=(
                        f"Suppressed {tool_name}: this read-only call is an immediate "
                        "repeat of one that just succeeded with identical arguments. "
                        "Reuse the previous result instead of re-verifying it."
                    ),
                    tool_name=tool_name,
                    count=0,
                    signature=signature,
                )

        if signature != self._successful_streak_sig:
            self._successful_streak_sig = None
            self._successful_streak_count = 0
        # Argument-only replay protection: the (block_after+1)-th identical successful call never runs.
        elif (
            self._tracks_successful_replay(tool_name, coerced_args)
            and self._successful_streak_count >= self.config.no_progress_block_after
        ):
            self._successful_streak_count += 1
            return self._steer("repeated_successful_call_steer", tool_name, self._successful_streak_count, signature)

        record = self._no_progress.get(signature) if self._is_idempotent(tool_name) else None
        if record is not None and record[1] >= self.config.no_progress_block_after:
            self._no_progress[signature] = (record[0], record[1] + 1)
            return self._steer("idempotent_no_progress_steer", tool_name, record[1] + 1, signature)
        # Loop caps apply regardless of hard_stop_enabled.
        return self._check_loop_cap(tool_name, coerced_args, signature) or allow

    def _steer(self, code: str, tool_name: str, count: int, signature: ToolCallSignature, **fmt: Any) -> ToolGuardrailDecision:
        return self._decide("steer", code, tool_name, count, signature, **fmt)

    def _check_browser_failure_cap(
        self,
        tool_name: str,
        signature: ToolCallSignature,
        effective_streak: int,
    ) -> ToolGuardrailDecision | None:
        if (
            self.config.browser_failure_cap < 1
            or not _is_browser_tool(tool_name)
            or effective_streak < self.config.browser_failure_cap
        ):
            return None
        self._session_hard_stopped.add(tool_name)
        decision = ToolGuardrailDecision(
            action="halt",
            code="browser_tool_failure_cap",
            message=(
                f"Stopped {tool_name}: it failed {effective_streak} times, "
                f"reaching the browser retry cap ({self.config.browser_failure_cap}). "
                "Browser retries are expensive and this failure is deterministic — "
                "stop re-driving the browser and use the fallback."
            ),
            tool_name=tool_name,
            count=effective_streak,
            signature=signature,
            fallback_directive=_fallback_directive_for(tool_name),
        )
        self._halt_decision = decision
        return decision

    def after_call(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None,
        result: str | None,
        *,
        failed: bool | None = None,
    ) -> ToolGuardrailDecision:
        args = _coerce_args(args)
        signature = ToolCallSignature.from_call(tool_name, args)
        if failed is None:
            failed, _ = classify_tool_failure(tool_name, result)

        # #1041 — record the last executed call so the next before_call can
        # detect an immediate identical recheck of a successful read-only call.
        self._last_signature = signature
        self._last_call_succeeded = not failed

        # Feed the per-turn observation ledger so ordering-aware policy
        # interceptors (e.g. read-before-write) can see prior calls.
        if self.policy_registry is not None and self.policy_registry.enabled:
            self.policy_registry.record_observation(tool_name, args, failed=failed)

        if failed:
            self._successful_streak_sig = None
            self._successful_streak_count = 0
            # An identical failing call is only a REPLAY if nothing landed in between;
            # a mutation since the last identical failure restarts the exact-args streak.
            if self._progress_since_failure.pop(signature, False):
                self._exact_failure_counts.pop(signature, None)
            # A throttled call retried after its cooldown is the correct move, so it never draws the
            # exact-args "stop retrying unchanged" warning. It still counts toward the exact-args
            # streak: an endpoint that keeps throttling the same call is steered like any identical
            # failure (refused, rising count), never left to the iteration budget unsteered.
            throttled = is_rate_limited(result)
            exact_count = self._exact_failure_counts[signature] = self._exact_failure_counts.get(signature, 0) + 1
            failing_sigs = self._same_tool_failure_sigs.setdefault(tool_name, set())
            failing_sigs.add(signature)
            self._no_progress.pop(signature, None)

            same_count = len(failing_sigs)

            # Cross-turn accumulation: the same tool failing once per turn
            # is the dominant spiral pattern.  The per-turn counter resets
            # each API turn, so without this cross-turn tracker the cap
            # only catches rare within-turn spirals (multiple calls in one
            # tool batch).  Here we carry the streak forward.
            cross_turn_count = (
                self._cross_turn_tool_failure_counts.get(tool_name, 0) + 1
            )
            self._cross_turn_tool_failure_counts[tool_name] = cross_turn_count
            # #1585 — a failure breaks the consecutive-success chain, so the
            # sustained-recovery counter restarts from zero.
            self._cross_turn_success_streaks.pop(tool_name, None)

            # Effective streak is the max of per-turn and cross-turn counts.
            # Within-turn spirals (5 calls in one batch) still trip the cap
            # via the per-turn count; cross-turn spirals (1 call/turn for 5
            # turns) trip it via the cross-turn count.
            effective_streak = max(same_count, cross_turn_count)

            # #745 — browser tools get an always-on per-tool failure cap that
            # halts REGARDLESS of ``hard_stop_enabled``. Browser retries are
            # expensive and their deterministic failures (CDP down, nav timeout,
            # missing tool) do not recover on a blind retry, so bound the spiral
            # even in the default hard-stop-off mode. This mirrors the per-URL
            # cap in ``tools/browser_navigate_fallback`` and does NOT change the
            # generic hard_stop circuit breaker for native tools below.
            if browser_halt := self._check_browser_failure_cap(tool_name, signature, effective_streak):
                return browser_halt

            # #974/#969/#970 — terminal, execute_code, and read_file are the
            # system's largest failure sources. Their retry spirals persist
            # because the loop_guard's fallback_directive is advisory (the
            # agent ignores it and retries). This always-on cap halts the
            # turn after N consecutive same-tool failures REGARDLESS of
            # ``hard_stop_enabled``, mirroring the browser_failure_cap pattern.
            # The fallback_directive gives the agent a concrete alternative.
            if (
                self._effective_cap_for(tool_name) >= 1
                and tool_name in self.config.spiral_prone_tools
                and effective_streak >= self._effective_cap_for(tool_name)
            ):
                _cap = self._effective_cap_for(tool_name)
                # When hard_stop_enabled is True on unattended platforms, distinct commands
                # of failure-tolerant tools warn instead of halting (Teknium Sep 2026).
                if self.config.hard_stop_enabled and tool_name in FAILURE_TOLERANT_TOOL_NAMES and exact_count < self.config.exact_failure_block_after:
                    pass
                else:
                    self._session_hard_stopped.add(tool_name)
                    directive = _fallback_directive_for(tool_name)
                    decision = ToolGuardrailDecision(
                        action="halt",
                        code="spiral_prone_tool_failure_cap",
                        message=(
                            f"Stopped {tool_name}: it failed {effective_streak} times, "
                            f"reaching the retry cap ({_cap}). "
                            "This failure pattern is deterministic — retrying the same way "
                            "will not fix it. Use the fallback directive below."
                        ),
                        tool_name=tool_name,
                        count=effective_streak,
                        signature=signature,
                        fallback_directive=directive,
                    )
                    self._halt_decision = decision
                    return decision

            same_tool_halt_eligible = tool_name not in FAILURE_TOLERANT_TOOL_NAMES
            if (
                self.config.hard_stop_enabled
                and same_tool_halt_eligible
                and same_count >= self.config.same_tool_failure_halt_after
            ):
                decision = ToolGuardrailDecision(
                    action="halt",
                    code="same_tool_failure_halt",
                    message=(
                        f"Stopped {tool_name}: it failed {same_count} times. "
                        "Stop retrying the same failing tool path and choose a different approach."
                    ),
                    tool_name=tool_name,
                    count=same_count,
                    signature=signature,
                    fallback_directive=_fallback_directive_for(tool_name),
                )
                self._halt_decision = decision
                return decision

            if (
                self.config.warnings_enabled
                and not throttled
                and exact_count >= self.config.exact_failure_warn_after
            ):
                return ToolGuardrailDecision(
                    action="warn",
                    code="repeated_exact_failure_warning",
                    message=(
                        f"{tool_name} has failed {exact_count} times with identical arguments. "
                        "This looks like a loop; inspect the error and change strategy "
                        "instead of retrying it unchanged."
                    ),
                    tool_name=tool_name,
                    count=exact_count,
                    signature=signature,
                    fallback_directive=_fallback_directive_for(tool_name),
                )

            if (
                self.config.warnings_enabled
                and same_count >= self.config.same_tool_failure_warn_after
            ):
                return ToolGuardrailDecision(
                    action="warn",
                    code="same_tool_failure_warning",
                    message=_tool_failure_recovery_hint(tool_name, same_count),
                    tool_name=tool_name,
                    count=same_count,
                    signature=signature,
                    fallback_directive=_fallback_directive_for(tool_name),
                )

            return ToolGuardrailDecision(
                tool_name=tool_name, count=exact_count, signature=signature
            )

        return self._record_success_after_call(tool_name, signature, result, args=args)

    def _record_success_after_call(
        self,
        tool_name: str,
        signature: ToolCallSignature,
        result: str | None,
        *,
        args: Mapping[str, Any] | None = None,
    ) -> ToolGuardrailDecision:
        """Update failure-decay, mutation-progress, and idempotent-repeat state on success."""
        self._exact_failure_counts.pop(signature, None)
        self._same_tool_failure_counts.pop(tool_name, None)
        self._same_tool_failure_sigs.pop(tool_name, None)
        if tool_name in self._cross_turn_tool_failure_counts:
            current = self._cross_turn_tool_failure_counts[tool_name]
            is_spiral_prone = tool_name in self.config.spiral_prone_tools
            if tool_name in self._session_hard_stopped:
                pass
            elif is_spiral_prone:
                succ = self._cross_turn_success_streaks.get(tool_name, 0) + 1
                if succ >= _successes_needed_to_decay(tool_name):
                    if current <= 1:
                        self._cross_turn_tool_failure_counts.pop(tool_name, None)
                    else:
                        self._cross_turn_tool_failure_counts[tool_name] = current - 1
                    self._cross_turn_success_streaks.pop(tool_name, None)
                else:
                    self._cross_turn_success_streaks[tool_name] = succ
            elif current <= 1:
                self._cross_turn_tool_failure_counts.pop(tool_name, None)
            else:
                self._cross_turn_tool_failure_counts[tool_name] = current - 1

        if tool_name in {"patch", "write_file"} or file_mutation_result_landed(tool_name, result):
            self._progress_since_failure.update(dict.fromkeys(self._exact_failure_counts, True))
            self._same_tool_failure_counts.clear()
            self._same_tool_failure_sigs.clear()
            self._no_progress.clear()
            self._cross_turn_tool_failure_counts.pop("terminal", None)
            self._cross_turn_tool_failure_counts.pop("execute_code", None)
        elif _is_browser_tool(tool_name) and tool_name != "browser_navigate":
            self._progress_since_failure.update(dict.fromkeys(self._exact_failure_counts, True))
            self._same_tool_failure_counts.clear()
            self._same_tool_failure_sigs.clear()
            self._no_progress.clear()
            self._cross_turn_tool_failure_counts.pop("browser_navigate", None)
        elif tool_name in PROGRESS_RESET_TOOL_NAMES:
            self._progress_since_failure.update(dict.fromkeys(self._exact_failure_counts, True))
            self._same_tool_failure_counts.clear()
            self._same_tool_failure_sigs.clear()
            self._no_progress.clear()

        replay_hash = _replay_result_hash(result) if self._tracks_successful_replay(tool_name, args or {}) else None
        if replay_hash is None:
            self._successful_streak_sig = None
            self._successful_streak_count = 0
        elif (signature, replay_hash) == (self._successful_streak_sig, self._successful_streak_result):
            self._successful_streak_count += 1
        else:
            self._successful_streak_sig, self._successful_streak_result = signature, replay_hash
            self._successful_streak_count = 1
        if not self._is_idempotent(tool_name):
            self._no_progress.pop(signature, None)
            return ToolGuardrailDecision(tool_name=tool_name, signature=signature)

        result_hash = _result_hash(result, tool_name)
        previous = self._no_progress.get(signature)
        repeat_count = 1
        if previous is not None and previous[0] == result_hash:
            repeat_count = previous[1] + 1
        self._no_progress[signature] = (result_hash, repeat_count)

        if (
            self.config.warnings_enabled
            and repeat_count >= self.config.no_progress_warn_after
        ):
            return ToolGuardrailDecision(
                action="warn",
                code="idempotent_no_progress_warning",
                message=(
                    f"{tool_name} returned the same result {repeat_count} times. "
                    "Use the result already provided or change the query instead of "
                    "repeating it unchanged."
                ),
                tool_name=tool_name,
                count=repeat_count,
                signature=signature,
            )

        return ToolGuardrailDecision(
            tool_name=tool_name, count=repeat_count, signature=signature
        )

    def _is_idempotent(self, tool_name: str) -> bool:
        if tool_name in self.config.mutating_tools:
            return False
        return tool_name in self.config.idempotent_tools

    def _effective_cap_for(self, tool_name: str) -> int:
        """Return the effective spiral-failure cap for *tool_name*."""
        caps = self.config.per_tool_failure_caps
        if tool_name in caps and caps[tool_name] >= 1:
            return caps[tool_name]
        return self.config.spiral_failure_cap

    def observe_identical_call(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None,
        result: str | None,
    ) -> str | None:
        """Back-compat wrapper around :meth:`observe_call` for callers wanting only the notice."""
        return self.observe_call(tool_name, args, result).notice

    def _tracks_successful_replay(self, tool_name: str, args: Mapping[str, Any]) -> bool:
        """Whether an identical-args success counts toward the successful-replay streak."""
        action = args.get("action")
        return not (
            self._is_idempotent(tool_name)
            or not tool_may_have_side_effect(tool_name)
            or tool_name in FAILURE_TOLERANT_TOOL_NAMES
            or is_stall_guard_repeatable(tool_name)
            or _drives_live_ui(tool_name)
            or (isinstance(action, str) and action.strip().lower() in _READ_ONLY_ACTIONS)
        )

    def observe_call(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None,
        result: str | None,
        *,
        tool_call_id: str = "",
        failed: bool = False,
    ) -> IdenticalCallObservation:
        """Track consecutive identical calls; return notice + dedupe stub info.

        Two independent outputs from the same consecutive-streak tracker:

        - ``notice``: the compact loop-breaker notice, fired when the SAME
          tool is called with identical canonical arguments AND returns an
          identical result for the ``STALL_GUARD_IDENTICAL_CALL_THRESHOLD``-th
          (and every subsequent) consecutive time within the turn. Purely
          observational — never blocks the call. Allowlisted pollers
          (``is_stall_guard_repeatable``) are exempt from the NOTICE.
        - ``stub``: a short reference replacement for the CURRENT result,
          produced from the 2nd consecutive identical call whose fresh result
          is byte-identical to the previous one. The tool still executed —
          only the context representation is deduplicated, so polling
          semantics are preserved (a changed result flows through whole and
          resets the streak). Pollers are NOT exempt from stubbing: for a
          poller, an identical result means nothing changed, which is exactly
          when the stub saves the most context and loses nothing. Results
          under ``IDENTICAL_RESULT_STUB_MIN_CHARS`` and failed/error results
          are never stubbed, and only plain-string results are considered.

        Any intervening different call or changed result resets the streak.
        Callers substitute/append at tool RESULT construction time, which is
        cache-safe: tool results are append-only and never mutate
        already-sent context.
        """
        is_plain_str = isinstance(result, str)
        signature = ToolCallSignature.from_call(tool_name, _coerce_args(args))
        result_hash = _result_hash(result, tool_name) if is_plain_str else ""

        if (
            is_plain_str
            and self._identical_streak_sig == signature
            and self._identical_streak_result_hash == result_hash
        ):
            self._identical_streak_count += 1
        else:
            # New streak (or non-string result, which never forms a streak —
            # multimodal content lists pass through untouched).
            self._identical_streak_sig = signature if is_plain_str else None
            self._identical_streak_result_hash = result_hash
            self._identical_streak_count = 1 if is_plain_str else 0
            self._identical_streak_first_call_id = tool_call_id or ""

        count = self._identical_streak_count

        notice = kind = None
        steer = None
        if not is_stall_guard_repeatable(tool_name) and count >= STALL_GUARD_IDENTICAL_CALL_THRESHOLD:
            notice, kind = _IDENTICAL_CALL_NOTICE.format(ordinal=_ordinal(count), tool_name=tool_name), "identical_call_streak"
            # The no-progress steer in before_call only covers idempotent_tools; this streak is
            # tool-agnostic (a model replaying a successful `terminal` call), so it steers at the same
            # threshold. It stays observational (never refuses the call: an unchanged poll may be
            # legitimate waiting); every further repeat carries the steer with its rising count.
            if count >= self.config.no_progress_block_after:
                steer = self._steer("identical_call_streak_steer", tool_name, count, signature, ordinal=_ordinal(count))

        # Batch-cycle detection (oh-my-pi#10521): a repeating multi-call cycle resets the
        # consecutive streak on every alternation, so check the call history for a period-p lap.
        if is_plain_str:
            self._call_history.append((signature, result_hash, is_stall_guard_repeatable(tool_name)))
        else:
            self._call_history.clear()
        if notice is None and is_plain_str:
            cycle = self._detect_identical_cycle()
            if cycle is not None:
                period, laps = cycle
                notice, kind = _IDENTICAL_CYCLE_NOTICE.format(count=laps, period=period, tool_name=tool_name), "identical_cycle"
                if laps >= self.config.no_progress_block_after:
                    steer = self._steer("identical_cycle_steer", tool_name, laps, signature, period=period)

        # Successful replay (streak kept by after_call, which runs first): the fresh result IS the
        # duplicated effect, not progress. The refusing steer itself lives in before_call.
        success_count = self._successful_streak_count if signature == self._successful_streak_sig else 0
        if notice is None and not failed and success_count >= STALL_GUARD_IDENTICAL_CALL_THRESHOLD:
            notice = _IDENTICAL_SUCCESS_NOTICE.format(ordinal=_ordinal(success_count), tool_name=tool_name)
            kind = "identical_success_streak"

        stub = None
        if (
            is_plain_str
            and count >= 2
            and not failed
            and len(result) >= IDENTICAL_RESULT_STUB_MIN_CHARS
        ):
            stub = self._build_result_reference_stub(tool_name, args)
        if steer is not None:
            notice = toolguard_note(steer)  # the steer supersedes the advisory notice it escalates
        return IdenticalCallObservation(notice=notice, stub=stub, kind=kind, steer=steer)

    def _detect_identical_cycle(self) -> tuple[int, int] | None:
        """Detect a repeating identical-call cycle ending at the latest observed call.

        Returns ``(period, laps)`` for the smallest period 2..max whose trailing laps
        (identical signature AND result per position) reach the notice threshold, else None.
        Period 1 is the consecutive streak's job. A cycle made ONLY of poller-exempt tools
        is exempt (an unchanged poll loop is legitimate waiting); one non-exempt call in
        the cycle keeps the guard armed, matching the single-call exemption semantics.
        """
        history = self._call_history
        for period in range(2, _STALL_GUARD_MAX_CYCLE_PERIOD + 1):
            if len(history) < period * STALL_GUARD_IDENTICAL_CALL_THRESHOLD:
                continue
            laps = 1
            # Count how many consecutive trailing laps equal the final lap.
            while True:
                base = len(history) - period * (laps + 1)
                if base < 0:
                    break
                lap_equal = all(
                    history[base + i][:2] == history[len(history) - period + i][:2]
                    for i in range(period)
                )
                if not lap_equal:
                    break
                laps += 1
            if laps >= STALL_GUARD_IDENTICAL_CALL_THRESHOLD:
                tail = [history[len(history) - period + i] for i in range(period)]
                if all(repeatable for _, _, repeatable in tail):
                    continue
                # A constant sub-cycle would already have fired at a smaller period.
                return period, laps
        return None

    def record_persisted_result(self, tool_call_id: str, file_path: str) -> None:
        """Remember the spillover path a persisted result was saved to.

        When the first occurrence of a result entered context as a
        persisted-output preview, a later reference stub must carry the
        spillover file path so the reference can't dangle.
        """
        if tool_call_id and file_path:
            self._persisted_result_paths[tool_call_id] = file_path

    def _build_result_reference_stub(
        self, tool_name: str, args: Mapping[str, Any] | None
    ) -> str:
        """Build the reference stub replacing a byte-identical duplicate result.

        Carries the tool name + a canonical-args preview so that even if
        context compression later evicts the referenced result, the model
        still knows WHAT the call was (cheap dangling-reference mitigation).
        """
        try:
            args_preview = canonical_tool_args(_coerce_args(args))
        except TypeError:
            args_preview = "{}"
        if len(args_preview) > _RESULT_STUB_ARGS_PREVIEW_CHARS:
            args_preview = args_preview[:_RESULT_STUB_ARGS_PREVIEW_CHARS] + "…"
        first_id = self._identical_streak_first_call_id
        ref = f" (tool_call_id {first_id})" if first_id else ""
        stub = (
            f"[hermes note: this result is byte-identical to the {tool_name} "
            f"result earlier this turn{ref}. Refer to that result; it has not "
            f"changed. Args: {args_preview}]"
        )
        spill_path = self._persisted_result_paths.get(first_id) if first_id else None
        if spill_path:
            stub += (
                f"\n[The referenced result was persisted to: {spill_path} — "
                "page through it with read_file if you need the full content.]"
            )
        return stub

    def _check_loop_cap(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        signature: ToolCallSignature,
    ) -> ToolGuardrailDecision | None:
        """Enforce and advance the per-turn runaway-loop counters.

        Returns a ``block`` decision when the cap is already reached, otherwise
        increments the relevant counter for the allowed call and returns
        ``None``. A cap of 0 disables that limit entirely. Counters reset each
        turn via ``reset_for_turn``.
        """
        caps = self.config.loop_caps

        if tool_name == "web_search":
            cap = caps.max_web_searches
            if cap and self._turn_web_search_count >= cap:
                decision = ToolGuardrailDecision(
                    action="block",
                    code="loop_web_search_cap",
                    message=(
                        f"Blocked web_search: this turn has already made {cap} "
                        "web searches, the per-turn limit. This looks like a "
                        "runaway search loop. Work with the results you already "
                        "have and give the user your answer."
                    ),
                    tool_name=tool_name,
                    count=self._turn_web_search_count,
                    signature=signature,
                )
                self._halt_decision = decision
                return decision
            self._turn_web_search_count += 1
            return None

        if tool_name == "delegate_task":
            cap = caps.max_subagents
            if not cap:
                return None
            spawn_count = _subagent_spawn_count(args)
            if spawn_count == 0:
                # Control action (list/steer/stop) — spawns nothing. Never
                # block: once the spawn cap is hit, steering/stopping the
                # existing children is exactly what should still work.
                return None
            if self._turn_subagent_count >= cap:
                decision = ToolGuardrailDecision(
                    action="block",
                    code="loop_subagent_cap",
                    message=(
                        f"Blocked delegate_task: this turn has already spawned "
                        f"{self._turn_subagent_count} subagents (limit {cap}). "
                        "This looks like a runaway delegation loop. Finish the "
                        "work with the results you have and answer the user."
                    ),
                    tool_name=tool_name,
                    count=self._turn_subagent_count,
                    signature=signature,
                )
                self._halt_decision = decision
                return decision
            self._turn_subagent_count += spawn_count
            return None

        return None


def toolguard_synthetic_result(decision: ToolGuardrailDecision) -> str:
    """Build a synthetic role=tool content string for a blocked or steered tool call."""
    body: dict[str, Any] = {"error": decision.message, "guardrail": decision.to_metadata()}
    if decision.action == "steer":
        body.update({"error": toolguard_note(decision), GUARDRAIL_REFUSAL_KEY: True})
    if decision.fallback_directive:
        body["fallback_directive"] = decision.fallback_directive
    return json.dumps(body, ensure_ascii=False)


def append_tool_result_note(result: Any, note: str) -> Any:
    """Append ``note`` as its own paragraph to a tool result in its own shape."""
    if _is_multimodal_tool_result(result):
        _append_subdir_hint_to_multimodal(result, "\n\n" + note)
        return result
    if isinstance(result, list):  # a bare content-part list (MCP text + image parts)
        return [*result, {"type": "text", "text": note}]
    if isinstance(result, str) or result is None:
        return (result or "") + "\n\n" + note
    return result


def toolguard_note(decision: ToolGuardrailDecision) -> str:
    """The bracketed guidance line a warn/steer/halt decision adds to a tool result."""
    label = {"halt": "Tool loop hard stop", "steer": "Tool loop steer"}.get(decision.action, "Tool loop warning")
    note = f"[{label}: {decision.code}; count={decision.count}; {decision.message}]"
    if decision.fallback_directive:
        note += f"\n[Fallback directive: {decision.fallback_directive}]"
    return note


def append_toolguard_guidance(result: Any, decision: ToolGuardrailDecision) -> Any:
    """Append runtime guidance to the current tool result content."""
    if decision.action not in {"warn", "halt"} or not decision.message:
        return result
    return append_tool_result_note(result, toolguard_note(decision))


def append_non_retryable_notice(result: str, notice: str) -> str:
    """Attach a non-retryable diagnostic without splitting a JSON tool result."""
    if not isinstance(result, str) or not notice or "Non-retryable:" in result:
        return result
    text = result
    stripped = text.strip()
    payload = safe_json_loads(stripped) if stripped.startswith("{") else None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, str):
            payload["error"] = f"{error}{notice}"
        elif not error:
            payload["error"] = notice.strip()
        else:
            payload["non_retryable"] = notice.strip()
        return json.dumps(payload, ensure_ascii=False)
    return text + notice


def _tool_failure_recovery_hint(tool_name: str, count: int) -> str:
    """Action-oriented guidance for recovering from repeated tool failures."""
    common = (
        f"{tool_name} has failed {count} times this turn. This looks like a loop. "
        "Do not switch to text-only replies; keep using tools, but diagnose before retrying. "
        "First inspect the latest error/output and verify your assumptions. "
    )
    if tool_name == "terminal":
        return common + (
            "For terminal failures, run a small diagnostic such as `pwd && ls -la` "
            "in the same tool, then try an absolute path, a simpler command, a different "
            "working directory, or a different tool such as read_file/write_file/patch."
        )
    return common + (
        "Try different arguments, a narrower query/path, an absolute path when relevant, "
        "or a different tool that can make progress. If the blocker is external, report "
        "the blocker after one diagnostic attempt instead of repeating the same failing path."
    )


# #744/#785 — concise, structured fallback directives keyed by tool name.
# Unlike _tool_failure_recovery_hint (which is a free-text nudge), these are
# short imperative phrases suitable for structured consumption by the agent
# loop or policy interceptors: "use <alternative> instead".
_TOOL_FALLBACK_DIRECTIVE: dict[str, str] = {
    "read_file": "use search_files to locate the file, or vision_analyze for binary/image files",
    "terminal": "run a read-only diagnostic (pwd, ls) before retrying, or switch to read_file/patch; for timeouts, use background=true with notify_on_complete=true instead of retrying in foreground",
    "execute_code": "install missing packages via terminal, or verify the interpreter/venv first",
    "web_search": "try web_extract on a known URL, or refine the query terms",
    "web_extract": "try web_search to find alternative URLs, or use the browser tool",
    "search_files": "no results found repeatedly — switch strategy: (a) use target=files mode instead of content, (b) broaden the directory path, (c) try a different glob pattern instead of regex, or (d) ask the user for the correct path",
    "patch": "use read_file to verify the exact text before patching, or use write_file",
    "write_file": "verify the directory exists with terminal, or use patch for targeted edits; for parse-errors, fix the syntax in the content argument — the same malformed content will fail identically on retry",
    "process": "use process action=list to find the correct session_id before retrying",
    "process_manage": "use process_manage action=list to find the correct session_id before retrying",
    "todo": "use todo action=list to check current items before retrying",
    "todo_list": "use todo_list action=list to check current items before retrying",
    "cronjob": "use cronjob action=list to inspect scheduled jobs before retrying",
    "cronjob_manage": "use cronjob_manage action=list to inspect scheduled jobs before retrying",
    "tour": "use tour action=list to inspect available tour steps",
    "gui_tour": "use gui_tour action=list to inspect available tour steps",
    "tip": "verify tip identifier or category before retrying",
    "show_tip": "verify tip identifier or category before retrying",
    # #739 — media tools: a failed visual call is usually a bad path/format or an
    # unavailable provider, not something a blind retry fixes. Route to a check
    # or a text fallback instead of spiraling on the same call.
    "vision_analyze": "verify the image path exists and is a supported format (png/jpg/webp) with read_file, or proceed from a text description instead of retrying",
    "image_generate": "report the visual blocker and supply a text description/placeholder instead of retrying, or verify the prompt and image-provider configuration",
    "video_analyze": "verify the video path and format with read_file, or work from a text summary of the video instead of retrying",
    "video_generate": "report the visual blocker and supply a text placeholder instead of retrying, or verify the prompt and video-provider configuration",
    # #745 — browser tools: a deterministic browser failure (backend down, nav
    # timeout, stale ref) does not recover on a blind retry. Route to the
    # web_extract/web_search text fallback or a fresh snapshot instead of
    # re-driving the browser.
    "browser_navigate": "use web_extract or web_search for this URL instead of re-navigating; the page-text fallback is in the last result",
    "browser_click": "re-run browser_snapshot to refresh element refs, or extract the page text with web_extract instead of retrying the same ref",
    "browser_type": "re-run browser_snapshot to refresh element refs, or extract the page text with web_extract instead of retrying the same ref",
    "browser_console": "the JS eval failed deterministically; read values via browser_snapshot or extract the page with web_extract instead of re-evaluating",
    # #1185 — tool_call (deferred-tool invocation) failures spiral because the
    # agent retries the same failing deferred call (wrong args schema, tool
    # unavailable, provider rejection) instead of switching strategy. Route
    # to a search/describe refresh or a core tool rather than blind-retrying.
    "tool_call": "do not retry the same deferred tool with the same args — run tool_search for an alternative, use tool_describe to validate the schema first, or invoke a core tool (terminal/read_file/search_files) instead",
    # #1187 — tool_describe is the middle step of the search→describe→call
    # chain; when it fails the agent has no schema to invoke the deferred tool.
    # Re-running tool_search refreshes the catalog; retrying the same name is
    # deterministic and won't recover.
    "tool_describe": "the schema lookup is not resolving — re-run tool_search to refresh the catalog, verify the exact tool name/spelling from the search results, and do not keep describing the same failing name",
    # #1186 — memory failures (94/21 sessions, 11-deep) regressed from
    # #1135/#1136. The store may be busy/locked (transient) or genuinely
    # failed; blind retries don't recover. Distinguish transient from hard
    # failure, retry once if busy, else skip-and-continue.
    "memory": "memory operation failed repeatedly — distinguish busy/locked (transient, retry once) from genuine failure (non-retryable); if not transient, memory tools are unavailable this session — proceed without them and log the unmet persistence need",
}

# #745 — generic fallback for any browser_* tool not explicitly listed above.
_BROWSER_FALLBACK_DIRECTIVE = (
    "stop re-driving the browser; use web_extract/web_search on the target URL, "
    "or work from the page text already retrieved, instead of retrying"
)


def _is_browser_tool(tool_name: str) -> bool:
    """Whether ``tool_name`` is a browser tool subject to the browser retry cap."""
    return tool_name.startswith("browser_")


def _fallback_directive_for(tool_name: str) -> str:
    """Return a concise fallback directive for a failing tool, or empty string."""
    directive = _TOOL_FALLBACK_DIRECTIVE.get(tool_name)
    if directive is not None:
        return directive
    if _is_browser_tool(tool_name):
        return _BROWSER_FALLBACK_DIRECTIVE
    return ""


def _drives_live_ui(tool_name: str) -> bool:
    """Browser / desktop drivers (built-in ``browser_*``, MCP ``*__browser_*``, ``computer_use``):
    the same scroll, key press or page script legitimately repeats while the page moves under it."""
    return tool_name == "computer_use" or tool_name.rpartition("__")[2].startswith("browser_")


def _coerce_args(args: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return args if isinstance(args, Mapping) else {}


def _merge_per_tool_caps(raw: Any, defaults: dict[str, int]) -> dict[str, int]:
    """Parse the ``per_tool_failure_caps`` config section (#1825).

    Accepts a mapping of ``{tool_name: cap}`` from config.yaml and merges it
    over the defaults. Invalid entries (non-int, negative) are silently
    dropped so a typo in config doesn't crash the agent loop.
    """
    if not isinstance(raw, Mapping):
        return dict(defaults)
    merged = dict(defaults)
    for key, value in raw.items():
        if not isinstance(key, str):
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed >= 1:
            merged[key] = parsed
    return merged


# execute_code reports per-call kernel bookkeeping — a running `kernel.execution_count` and wall-clock
# `duration_seconds` — that changes on every invocation even when the code did the same thing. Hashed
# as-is, every replay of an identical empty probe looks new and the identical-call streak never forms
# (a model re-ran one empty execute_code call 147 times unflagged). Only these known locations in
# execute_code's own result shape are dropped: for any other tool the same key names can be real output.
def _without_execute_code_metadata(parsed: Any) -> Any:
    if not isinstance(parsed, dict):
        return parsed
    cleaned = {k: v for k, v in parsed.items() if k != "duration_seconds"}
    kernel = cleaned.get("kernel")
    if isinstance(kernel, dict):
        cleaned["kernel"] = {k: v for k, v in kernel.items() if k != "execution_count"}
    return cleaned


def _canonical_json(value: Any) -> str:
    """Return sorted compact JSON for parsed tool output."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _ordinal(count: int) -> str:
    return f"{count}{'th' if 11 <= count % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(count % 10, 'th')}"


# Keys whose values a repeated state-changing call legitimately refreshes;
# everything else in its result must match for the call to count as a replay.
_IDENTIFIER_KEYS = frozenset({"id", "ids", "uuid", "guid", "url", "uri", "href", "link", "etag", "timestamp", "created", "updated"})
_IDENTIFIER_KEY_SUFFIXES = ("_id", "_ids", "_url", "_uri", "_at", "_ts", "Id", "Ids", "Url", "At")


def _is_identifier_key(key: Any) -> bool:
    return isinstance(key, str) and (key.lower() in _IDENTIFIER_KEYS or key.endswith(_IDENTIFIER_KEY_SUFFIXES))


def _without_identifiers(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_identifiers(v) for k, v in value.items() if not _is_identifier_key(k)}
    if isinstance(value, list):
        return [_without_identifiers(v) for v in value]
    return value


def _replay_result_hash(result: Any) -> str:
    """Fingerprint of a successful result for the successful-replay streak."""
    parsed = result if isinstance(result, (dict, list)) else safe_json_loads(result or "")
    if parsed is None:
        return _sha256(str(result or ""))
    return _sha256(_canonical_json(_without_identifiers(parsed)))


def _result_hash(result: str | None, tool_name: str = "") -> str:
    parsed = safe_json_loads(result or "")
    if parsed is None:
        return _sha256(result or "")
    if tool_name == "execute_code":
        parsed = _without_execute_code_metadata(parsed)
    return _sha256(_canonical_json(parsed))


_BOOL_WORDS = {w: True for w in ("1", "true", "yes", "on", "enabled")} | {w: False for w in ("0", "false", "no", "off", "disabled")}


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on", "enabled"}:
            return True
        if lowered in {"0", "false", "no", "off", "disabled"}:
            return False
    return default


def _positive_int(value: Any, default: int) -> int:
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 1 else default


def _non_negative_int(value: Any, default: int) -> int:
    """Parse a session-cap value. 0 is a valid (disable) value; negatives and
    junk fall back to the default. Used for caps where 0 means DISABLE (e.g.
    the browser failure cap), unlike ``_positive_int``."""
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _subagent_spawn_count(args: Mapping[str, Any]) -> int:
    """How many subagents a single delegate_task call spawns.

    delegate_task runs in one of two modes: a batch (``tasks`` is a non-empty
    list, one child per item) or a single task (``goal``). Count the batch size
    when present, otherwise 1, so the session subagent cap reflects real spawns
    rather than delegate_task invocations. Control actions (list/steer/stop)
    spawn nothing and must not consume the cap.
    """
    action = ""
    if isinstance(args, Mapping):
        action = str(args.get("action") or "").strip().lower()
    if action in {"list", "steer", "stop"}:
        return 0
    tasks = args.get("tasks") if isinstance(args, Mapping) else None
    if isinstance(tasks, list) and tasks:
        return len(tasks)
    return 1


def _sha256(value: str) -> str:
    # surrogatepass: tool results scraped from the web can carry unpaired
    # UTF-16 surrogates (e.g. half of a mathematical-bold pair); a strict
    # encode raises and takes down the whole conversation loop. The hash only
    # needs deterministic bytes, not valid UTF-8.
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()
