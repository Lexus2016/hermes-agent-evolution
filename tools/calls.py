"""One model tool call from start to finish: repair the arguments, run the hooks and middleware, bind the
approval ids, run the handler, transform the result.

``handle_function_call`` is the entry every caller uses (the agent loop, execute_code, the MCP bridge,
connector batches). The three Tool Search bridge tools are caught here by name. Argument repair is
``tools.arg_coercion``: the inline executors import it without loading the tools.
"""

import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from typing import Any, Optional

from tools import context as tool_context, schemas
from tools.arg_coercion import coerce_tool_args
from tools.context import CallIds
from tools.registry import registry, tool_error
from tools.results import _sanitize_tool_error
from tools.todo_tool import TODO_LEGACY_ALIASES, TODO_SCHEMA
from tools.toolsets import _select_tool_names

logger = logging.getLogger(__name__)


_post_tool_call_hook_suppressed: ContextVar[bool] = ContextVar("post_tool_call_hook_suppressed", default=False)


@contextmanager
def suppress_post_tool_call_hook(suppressed: bool = True):
    """Let an outer executor own the terminal post-tool event. ``suppressed=False`` re-enables it
    inside such a block, for calls that are their own (each entry of a connector batch)."""
    token = _post_tool_call_hook_suppressed.set(suppressed)
    try:
        yield
    finally:
        _post_tool_call_hook_suppressed.reset(token)


# Intercepted by the agent loop (need agent-level state); dispatch returns a stub error.
_AGENT_LOOP_TOOLS = {"todo_list", "memory", "session_search", "delegate_task"}


# Legacy tool-name aliases accepted at every dispatch seam (old sessions/saved
# prompts keep working); schemas advertise only new names.
_LEGACY_TOOL_ALIASES = {
    **dict.fromkeys(TODO_LEGACY_ALIASES, TODO_SCHEMA["name"]), "cronjob": "cronjob_manage", "process": "process_manage",
    "tour": "gui_tour", "tip": "show_tip",
}


_READ_SEARCH_TOOLS = {"read_file", "search_files"}


def _tool_result_observer_fields(tool_name: str, result: Any) -> tuple[str, Optional[str], Optional[str]]:
    """Derive (status, error_type, error_message) from a tool result for observer hooks."""
    if isinstance(result, str) and result.startswith("[TOOL_ERROR]"):
        try:
            payload = json.loads(result[len("[TOOL_ERROR]"):].strip())
            if isinstance(payload, dict):
                return "error", payload.get("error_type") or "ToolError", payload.get("error") or str(payload)
        except Exception:
            pass
        return "error", "ToolError", result
    try:
        parsed_result = json.loads(result) if isinstance(result, str) else result
        if isinstance(parsed_result, dict) and parsed_result.get("error"):
            return "error", "tool_error", str(parsed_result.get("error"))
    except Exception:
        pass
    try:
        from agent.display import _detect_tool_failure
        failed, suffix = _detect_tool_failure(tool_name, result)
        if failed:
            return "error", "tool_error", suffix.strip().strip("[]") or None
    except Exception:
        pass
    return "ok", None, None


def _derive_provenance_source_id(
    function_name: str,
    function_args: dict[str, Any],
) -> str:
    """Derive a bounded provenance source id for a completed tool call.

    Used by the background-review source chain (#2994) so a skill promoted
    from a fork can attribute its evidence to the concrete source that
    produced it.  Prefers a URL / path / host when one is present in the
    args (that is what a provenance gate can taint-flag); falls back to the
    tool name alone.  Bounded to keep the chain compact and to avoid
    embedding large payloads in the usage record.
    """
    if not isinstance(function_args, dict):
        return function_name
    for key in ("url", "path", "command", "query", "session_id"):
        val = function_args.get(key)
        if isinstance(val, str) and val.strip():
            return f"{function_name}:{val.strip()[:200]}"
    return function_name


def _emit_post_tool_call_hook(
    *, function_name: str, function_args: dict[str, Any], result: Any,
    task_id: Optional[str] = None, session_id: Optional[str] = None, tool_call_id: Optional[str] = None,
    turn_id: Optional[str] = None, api_request_id: Optional[str] = None, duration_ms: int = 0,
    status: Optional[str] = None, error_type: Optional[str] = None, error_message: Optional[str] = None,
    middleware_trace: Optional[list[dict[str, Any]]] = None, conversation_id: Optional[str] = None,
) -> None:
    """Emit the ``post_tool_call`` observer hook; gated on has_hook, and ok/error
    fields are derived from the result only past that gate when status is None."""
    if _post_tool_call_hook_suppressed.get():
        return
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook
        if not has_hook("post_tool_call"):
            return
        if status is None:
            status, error_type, error_message = _tool_result_observer_fields(function_name, result)
        invoke_hook(
            "post_tool_call", tool_name=function_name, args=function_args, result=result,
            **CallIds(task_id, session_id, tool_call_id, turn_id, api_request_id, conversation_id).hook_kwargs(),
            duration_ms=duration_ms, status=status, error_type=error_type, error_message=error_message,
            middleware_trace=list(middleware_trace or []),
        )
    except Exception as _hook_err:
        logger.debug("post_tool_call hook error: %s", _hook_err)


def _execute_code_tool_names(enabled_tools: list[str], enabled_toolsets: Optional[list[str]],
                             disabled_toolsets: Optional[list[str]]) -> list[str]:
    """Tools an execute_code script may import: the session's direct tools plus, when its
    tool_call bridge is live, every deferred tool that bridge reaches. The execute_code
    description is built before Tool Search deferral, so it already lists them (#161857)."""
    if "tool_call" not in enabled_tools:
        return enabled_tools
    from tools import deferral as ts
    reachable = ts.scoped_deferrable_names(schemas.get_tool_definitions(
        enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
        quiet_mode=True, skip_tool_search_assembly=True) or [])
    return sorted(set(enabled_tools) | reachable)


def _dispatch_bridge_tool(function_name: str, function_args: dict[str, Any],
                          enabled_toolsets: Optional[list[str]], disabled_toolsets: Optional[list[str]],
                          ids: Optional[CallIds] = None):
    """Handle a Tool Search bridge call (tool_search / tool_describe / tool_call).

    None when *function_name* is not a bridge tool; ``(result, None)`` for a
    finished catalog read or error; ``(None, (name, args))`` when a validated
    tool_call should be re-dispatched as the real tool.
    """
    try:
        from tools import deferral as ts
    except Exception:
        return None
    if not ts.is_bridge_tool(function_name):
        return None
    # Un-collapsed catalog scoped to the session's toolsets, so a restricted
    # session (subagent, kanban worker) can't reach the whole registry via the bridge.
    try:
        current_defs = schemas.get_tool_definitions(enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
                                            quiet_mode=True, skip_tool_search_assembly=True) or []
    except Exception:
        current_defs = []
    args = function_args or {}
    from tools.managed_gateway_identity import CallRef
    call = CallRef(turn_id=ids.turn_id, tool_call_id=ids.tool_call_id) if ids else None
    if function_name == ts.TOOL_SEARCH_NAME:
        return ts.dispatch_tool_search(args, current_tool_defs=current_defs, call=call), None
    if function_name == ts.TOOL_DESCRIBE_NAME:
        return ts.dispatch_tool_describe(args, current_tool_defs=current_defs, call=call), None
    # Session-scoped names for the error path below: a core tool stripped from this
    # session (clarify in a subagent) must not be told to "call it directly".
    underlying_name, underlying_args, err = ts.resolve_underlying_call(args, ts.session_tool_names(current_defs))
    if err or not underlying_name:
        return tool_error(err or "tool_call could not be resolved"), None
    if underlying_name == ts.CONNECTOR_BATCH_SENTINEL:
        if not ts.connections_in_scope(current_defs):
            return tool_error("Connectors are not available in this session."), None
        return None, (underlying_name, underlying_args)
    # Defense in depth: resolve_underlying_call only checks the global
    # registry; also require membership in the session-scoped catalog.
    # Session-gated GUI tools fail fast with their real reason (#120413):
    # tool_search can never surface them in this session.
    if underlying_name not in ts.scoped_deferrable_names(current_defs):
        return tool_error(ts.scope_block_reason(underlying_name)), None
    # Validate against the deferred tool's concrete schema — the generic
    # ``arguments: object`` bridge schema can't enforce it.
    probe_err = ts.validate_deferred_call_args(underlying_name, underlying_args)
    if probe_err is not None:
        return probe_err, None
    return None, (underlying_name, underlying_args)


def _apply_request_middleware(
    function_name: str, function_args: dict[str, Any], ids: CallIds, trace: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """tool_request middleware: returns (args, original_args, trace); fail-open."""
    try:
        from hermes_cli.middleware import apply_tool_request_middleware
        mw = apply_tool_request_middleware(function_name, function_args, **ids.hook_kwargs())
        return mw.payload, mw.original_payload, mw.trace
    except Exception as _mw_err:
        logger.debug("tool_request middleware error: %s", _mw_err)
        return function_args, dict(function_args), trace


def _pre_dispatch_guards(function_name: str, function_args: dict[str, Any], skip_pre_tool_call_hook: bool,
                         ids: CallIds, middleware_trace: list[dict[str, Any]],
                         ) -> tuple[dict[str, Any], Optional[tuple[Any, str, Optional[str]]]]:
    """Plugin pre_tool_call hook, then ACP edit approval.

    ``(args, None)`` to proceed (args possibly plugin-modified), or
    ``(args, (result, error_type, error_message))`` when blocked.
    """
    # pre_tool_call fires exactly once per execution: one invoke_hook pass yields
    # both the block message and modified args. skip=True: caller already fired it.
    if not skip_pre_tool_call_hook:
        block_message: Optional[str] = None
        try:
            from hermes_cli.plugins import _dispatch_pre_tool_call_hooks
            block_message, modified_args = _dispatch_pre_tool_call_hooks(
                function_name, function_args, middleware_trace=list(middleware_trace), **ids.hook_kwargs(),
            )
            if modified_args is not None:
                function_args = modified_args
        except Exception as _hook_err:
            logger.debug("pre_tool_call hook error: %s", _hook_err)
        if block_message is not None:
            return function_args, (tool_error(block_message), "plugin_block", block_message)

    # ACP/Zed edit approval before any file mutation. The requester is bound
    # via ContextVar only for ACP sessions, so CLI/gateway paths are unaffected.
    try:
        from acp_adapter.edit_approval import maybe_require_edit_approval
        edit_block_message = maybe_require_edit_approval(function_name, function_args)
        if edit_block_message is not None:
            return function_args, (edit_block_message, "edit_approval_denied", None)
    except Exception as _edit_approval_err:
        logger.debug("ACP edit approval guard error: %s", _edit_approval_err)
        if function_name in {"write_file", "patch"}:
            return function_args, (tool_error("Edit approval denied: approval guard failed"), "edit_approval_error", None)
    return function_args, None


@contextmanager
def _approval_observability(ids: CallIds):
    """Bind the approval observability context (turn/tool_call/session ids) for the block."""
    try:
        from approval.context import reset_current_observability_context, set_current_observability_context
        tokens = set_current_observability_context(turn_id=ids.turn_id or "", tool_call_id=ids.tool_call_id or "",
                                                   session_id=ids.session_id or "")
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            reset_current_observability_context(tokens)
        except Exception:
            pass


def _execute_tool(function_name: str, function_args: dict[str, Any], original_args: dict[str, Any], ids: CallIds,
                  *, user_task: Optional[str], enabled_tools: Optional[list[str]], skip_tool_execution_middleware: bool) -> Any:
    """Run the registry handler (through tool-execution middleware unless skipped)
    with the approval observability context bound for the duration."""
    dispatch_kwargs: dict[str, Any] = {
        "task_id": ids.task_id, "session_id": ids.session_id, "conversation_id": ids.conversation_id}
    if function_name == "execute_code":
        dispatch_kwargs["turn_id"] = ids.turn_id
        # Prefer the caller's list so subagents can't overwrite the parent's
        # tool set via the process-global.
        dispatch_kwargs["enabled_tools"] = enabled_tools if enabled_tools is not None else schemas._last_resolved_tool_names
    else:
        dispatch_kwargs["user_task"] = user_task
    from agent.plugin_session_fork import current_turn_origin
    if (turn_origin := current_turn_origin()) is not None:
        # Only inside a plugin session fork ("plugin_fork:<plugin id>"), so a plugin's tool can
        # refuse calls the live agent makes; live-turn handlers see no new kwarg.
        dispatch_kwargs["turn_origin"] = turn_origin

    def _dispatch(next_args: dict[str, Any]) -> Any:
        from tools.connectors import dispatch_connector_call, is_connector_name
        if is_connector_name(function_name):
            return dispatch_connector_call(function_name, next_args, ids.tool_call_id, ids.turn_id, ids.task_id)
        return registry.dispatch(function_name, next_args, **dispatch_kwargs)

    with _approval_observability(ids):
        if skip_tool_execution_middleware:
            return _dispatch(function_args)
        from hermes_cli.middleware import run_tool_execution_middleware
        return run_tool_execution_middleware(function_name, function_args, _dispatch, original_args=original_args,
                                             **ids.hook_kwargs())


def _apply_transform_tool_result_hook(function_name: str, function_args: dict[str, Any], result: Any, duration_ms: int,
                                      ids: CallIds) -> Any:
    """transform_tool_result: plugins may replace the final result string.

    Runs after post_tool_call and before the result enters context. Fail-open;
    first string return wins. Gated on has_hook so the no-listener path is cheap.
    """
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook
        if has_hook("transform_tool_result"):
            status, error_type, error_message = _tool_result_observer_fields(function_name, result)
            hook_results = invoke_hook("transform_tool_result", tool_name=function_name, args=function_args,
                                       result=result, **ids.hook_kwargs(), duration_ms=duration_ms,
                                       status=status, error_type=error_type, error_message=error_message)
            return next((r for r in hook_results if isinstance(r, str)), result)
    except Exception as _hook_err:
        logger.debug("transform_tool_result hook error: %s", _hook_err)
    return result


def _elapsed_ms(start: float) -> int:
    return int((time.monotonic() - start) * 1000)


def handle_function_call(
    function_name: str, function_args: dict[str, Any], task_id: Optional[str] = None,
    tool_call_id: Optional[str] = None, session_id: Optional[str] = None, turn_id: Optional[str] = None,
    api_request_id: Optional[str] = None, user_task: Optional[str] = None, enabled_tools: Optional[list[str]] = None,
    skip_pre_tool_call_hook: bool = False, skip_tool_request_middleware: bool = False,
    skip_tool_execution_middleware: bool = False, tool_request_middleware_trace: Optional[list[dict[str, Any]]] = None,
    enabled_toolsets: Optional[list[str]] = None, disabled_toolsets: Optional[list[str]] = None,
    conversation_id: Optional[str] = None,
) -> str:
    """Route a tool call through hooks/middleware to the registry; returns a JSON string.

    task_id isolates terminal/browser sessions; user_task is forwarded to every handler as a kwarg.
    enabled_tools picks execute_code's sandbox tools (default: the process-global
    ``schemas._last_resolved_tool_names``). skip_pre_tool_call_hook: caller already fired
    it (single-fire contract). enabled/disabled_toolsets scope the Tool Search
    bridge catalog to this session's grant (None = unrestricted).
    """
    function_args = coerce_tool_args(function_name, function_args)
    if not isinstance(function_args, dict):
        function_args = {}
    trace = list(tool_request_middleware_trace or [])
    function_name = _LEGACY_TOOL_ALIASES.get(function_name, function_name)
    ids = CallIds(task_id, session_id, tool_call_id, turn_id, api_request_id, conversation_id)
    start = time.monotonic()
    if refusal := tool_context.hosted_tool_refusal(function_name):
        # Callers outside the agent loop (execute_code RPC, the session kernel, the MCP bridge,
        # connector batches) meet the same allowlist before bridges, connectors or the registry.
        return tool_error(refusal)

    def _emit(result: Any, **extra: Any) -> Any:
        """Emit post_tool_call with this call's identity fields; returns *result*."""
        _emit_post_tool_call_hook(function_name=function_name, function_args=function_args, result=result,
                                  **asdict(ids), middleware_trace=list(trace), **extra)
        return result

    # Tool Search bridge: tool_search / tool_describe are catalog reads handled
    # inline; tool_call is unwrapped so every downstream hook (pre/post, edit
    # approval, guardrails) sees the real tool name, never the bridge.
    bridged = _dispatch_bridge_tool(function_name, function_args, enabled_toolsets, disabled_toolsets, ids)
    if bridged is not None:
        result, underlying = bridged
        if underlying is None:
            return _emit(result, duration_ms=_elapsed_ms(start))
        from tools.connectors import CONNECTOR_BATCH_SENTINEL, dispatch_connector_batch
        if underlying[0] == CONNECTOR_BATCH_SENTINEL:
            return _emit(dispatch_connector_batch(
                underlying[1]["calls"], ids, user_task=user_task,
                enabled_tools=enabled_tools, middleware_trace=trace,
                enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
            ), duration_ms=_elapsed_ms(start))
        # The caller's skip_* flags describe the WRAPPER call it already policed, never the
        # underlying tool: forwarding them left the real tool with no pre_tool_call hook,
        # no request middleware and no execution middleware at all. Same rule as the
        # connector batch re-dispatch (tools/connectors/dispatch.py).
        return handle_function_call(
            *underlying, **asdict(ids), user_task=user_task, enabled_tools=enabled_tools,
            skip_pre_tool_call_hook=False, skip_tool_request_middleware=False,
            skip_tool_execution_middleware=False, tool_request_middleware_trace=list(trace),
            enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
        )

    from tools.connectors import is_connector_name
    from tools.connectors.gateway.names import parse_connector_name
    if function_name == "manage_connections" or is_connector_name(function_name):
        if "manage_connections" not in _select_tool_names(enabled_toolsets, disabled_toolsets, quiet_mode=True):
            return _emit(tool_error("Connectors are not available in this session."))
        if is_connector_name(function_name) and parse_connector_name(function_name) is None:
            return _emit(tool_error("Malformed connector tool name; expected connectors__<connector>__{tool}."))

    original_args = dict(function_args)
    if not skip_tool_request_middleware:
        function_args, original_args, trace = _apply_request_middleware(function_name, function_args, ids, trace)

    try:
        if function_name in _AGENT_LOOP_TOOLS:
            return tool_error(f"{function_name} must be handled by the agent loop")

        function_args, blocked = _pre_dispatch_guards(function_name, function_args, skip_pre_tool_call_hook, ids, trace)
        if blocked is not None:
            result, error_type, error_message = blocked
            return _emit(result, status="blocked", error_type=error_type, error_message=error_message)

        # Circuit-breaker gate: if this tool has tripped its per-tool breaker
        # (N consecutive failures), refuse the call and return a diagnostic
        # that tells the model to stop retrying and use an alternative tool.
        # This prevents the retry-spiral pattern where the agent re-calls a
        # failing terminal command dozens of times across a session (#942).
        # #2423 — after cooldown the breaker half-opens and admits one probe.
        try:
            from agent.tool_error_recovery import get_breaker

            _breaker = get_breaker(function_name)
            if _breaker.should_trip():
                _breaker_count = _breaker._consecutive_failures
                _breaker_msg = (
                    f"Circuit breaker open: {function_name} has failed "
                    f"{_breaker_count} consecutive times. Stop retrying "
                    f"{function_name} and use an alternative tool "
                    f"(read_file, search_files, write_file) or report the "
                    f"blocker. Repeatedly calling {function_name} will keep "
                    f"failing."
                    f" One recovery probe is admitted automatically in "
                    f"{_breaker.seconds_until_retry():.0f}s; if it succeeds, "
                    f"the breaker closes."
                )
                result = json.dumps({"error": _breaker_msg}, ensure_ascii=False)
                return _emit(result, status="blocked", error_type="circuit_breaker", error_message=_breaker_msg)
        except Exception as _cb_err:
            logger.debug("circuit breaker check error: %s", _cb_err)

        # Any non-read/search tool resets the consecutive-read-loop counter.
        if function_name not in _READ_SEARCH_TOOLS:
            try:
                from tools.file_tools_read_tracking import notify_other_tool_call
                notify_other_tool_call(task_id or "default")
            except Exception:
                pass  # file_tools may not be loaded yet

        # Deterministic tool-argument contract check (issue #904). Re-checks
        # the final, post-coercion/post-middleware arguments against the
        # tool's own registered schema before dispatch() invokes the handler.
        try:
            from agent.tool_arg_contract import (
                ArgContractOutcome,
                check_tool_args_contract,
                tool_arg_contract_enabled,
            )

            if tool_arg_contract_enabled():
                _entry = registry.get_entry(function_name)
                if _entry is None or registry.is_builtin(_entry):
                    _contract_outcome = check_tool_args_contract(
                        function_name, function_args, registry.get_schema(function_name)
                    )
                    if not _contract_outcome.ok:
                        _args_map = function_args if isinstance(function_args, dict) else {}
                        _compat_args = getattr(_entry, "compat_args", frozenset()) if _entry is not None else frozenset()
                        _self_checked = getattr(_entry, "self_checked_args", frozenset()) if _entry is not None else frozenset()
                        _compat_hit = bool(_compat_args) and any(k in _compat_args for k in _args_map)
                        _filtered = [
                            v for v in _contract_outcome.violations
                            if not (v.kind == "missing_required" and (_compat_hit or v.param in _self_checked))
                        ]
                        if _filtered:
                            _contract_outcome = ArgContractOutcome(
                                tool_name=function_name, violations=tuple(_filtered)
                            )
                            _contract_error = _contract_outcome.error_message()
                            if "NOT invoked" not in _contract_error:
                                _contract_error = f"{_contract_error} The tool was NOT invoked."
                            result = json.dumps({"error": _contract_error}, ensure_ascii=False)
                            return _emit(
                                result,
                                status="blocked",
                                error_type="arg_contract_violation",
                                error_message=_contract_error,
                            )
        except Exception as _contract_exc:
            logger.debug("Tool-argument contract check error: %s", _contract_exc)

        # duration_ms (monotonic) is exposed to post_tool_call / transform_tool_result.
        start = time.monotonic()
        if function_name == "execute_code" and enabled_tools is not None:
            enabled_tools = _execute_code_tool_names(enabled_tools, enabled_toolsets, disabled_toolsets)
        result = _execute_tool(function_name, function_args, original_args, ids, user_task=user_task,
                               enabled_tools=enabled_tools, skip_tool_execution_middleware=skip_tool_execution_middleware)
        duration_ms = _elapsed_ms(start)
        _emit(result, duration_ms=duration_ms)

        # ── Provenance recording (#2994, CoSnitch-class defense) ──────────
        try:
            from tools.skill_provenance import add_provenance_entry

            add_provenance_entry(
                function_name,
                _derive_provenance_source_id(function_name, function_args),
            )
        except Exception:
            pass  # fail-open: provenance must never block a tool call

        # Structured audit trail (issue #3065)
        try:
            from agent.audit_trail import is_audit_enabled, record_event

            if is_audit_enabled() and function_name != "delegate_task":
                _eff_sid = ids.session_id or ids.task_id or "default"
                _is_error = isinstance(result, str) and result.startswith("[TOOL_ERROR]")
                _st = "failure" if _is_error else "success"
                record_event(
                    event_type="action",
                    session_id=_eff_sid,
                    task_id=ids.task_id,
                    tool_name=function_name,
                    inputs=function_args,
                    status=_st,
                    metadata={"result": result, "duration_ms": duration_ms},
                )
        except Exception:
            logger.debug("Audit trail tool call record failed", exc_info=True)

        # Retry-spiral circuit breaker check (#3241)
        try:
            from tools.tool_circuit_breaker import TOOL_CIRCUIT_BREAKER, append_diagnostic
            _st, _err_type, _err_msg = _tool_result_observer_fields(function_name, result)
            _eff_sid = ids.session_id or ids.task_id or "default"
            _breaker_event = TOOL_CIRCUIT_BREAKER.record_result(
                session_id=_eff_sid,
                tool_name=function_name,
                status=_st,
                error_message=_err_msg,
            )
            if _breaker_event and _breaker_event.get("circuit_breaker_tripped"):
                result = append_diagnostic(result, _breaker_event, label="Recommendation")
        except Exception:
            pass

        return _apply_transform_tool_result_hook(function_name, function_args, result, duration_ms, ids)

    except Exception as e:
        from storage_user_copy import error_type_name
        error_msg = f"Error executing {function_name}: {e!s}"
        logger.exception(error_msg)
        try:
            from agent.audit_trail import is_audit_enabled, record_event

            if is_audit_enabled() and function_name != "delegate_task":
                _eff_sid = ids.session_id or ids.task_id or "default"
                record_event(
                    event_type="action",
                    session_id=_eff_sid,
                    task_id=ids.task_id,
                    tool_name=function_name,
                    inputs=function_args,
                    status="failure",
                    metadata={"result": str(e), "duration_ms": _elapsed_ms(start), "error": str(e)},
                )
        except Exception:
            logger.debug("Audit trail tool call error record failed", exc_info=True)

        return _emit(tool_error(_sanitize_tool_error(error_msg)), duration_ms=_elapsed_ms(start),
                     status="error", error_type=error_type_name(e), error_message=str(e))
