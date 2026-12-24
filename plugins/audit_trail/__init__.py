"""audit_trail: records every tool call and subagent delegation in the hash-chained audit log.

On by default (``kind: backend`` loads a bundled plugin without ``plugins.enabled``, so a gateway that
``hermes update`` restarts before its maintenance tail already runs it); ``plugins.disabled: [audit_trail]``
switches it off. ``hermes audit`` verifies, lists, shows and prunes the log (``cli.py``). The on-disk format is the fork's (``trail.py``),
so an existing log keeps verifying. ``security.audit.enabled: false`` still switches recording off and
``security.audit.retention_days`` still sets the prune window.
"""

from __future__ import annotations

from typing import Any

from . import cli, trail

# A delegation is recorded once per child, from subagent_stop, under the parent session. The
# delegate_task tool call itself is skipped here so it is never counted twice.
_DELEGATE_TOOL = "delegate_task"
# post_tool_call reports ok / error / blocked; the fork's vocabulary is success / failure / denied.
_STATUS_BY_HOOK = {"ok": "success", "error": "failure", "blocked": "denied"}


def _tool_status(kwargs: dict[str, Any]) -> str:
    if kwargs.get("cancellation"):
        return "interrupted"
    return _STATUS_BY_HOOK.get(kwargs.get("status") or "ok", "failure")


def _on_post_tool_call(**kwargs: Any) -> None:
    tool_name = kwargs.get("tool_name") or ""
    if tool_name == _DELEGATE_TOOL:
        return
    metadata: dict[str, Any] = {"result": kwargs.get("result"), "duration_ms": kwargs.get("duration_ms", 0)}
    if kwargs.get("error_message"):
        metadata["error"] = kwargs["error_message"]
    trail.record_event(
        "action",
        kwargs.get("session_id") or kwargs.get("task_id") or "default",
        task_id=kwargs.get("task_id") or None,
        tool_name=tool_name,
        inputs=kwargs.get("args"),
        status=_tool_status(kwargs),
        metadata=metadata,
    )


def _on_subagent_stop(**kwargs: Any) -> None:
    duration_ms = kwargs.get("duration_ms") or 0
    child_status = kwargs.get("child_status")
    trail.record_event(
        "delegation",
        kwargs.get("parent_session_id") or "delegation",
        task_id=kwargs.get("child_session_id") or None,
        tool_name=_DELEGATE_TOOL,
        status="success" if child_status == "completed" else "failure",
        metadata={
            "status": child_status,
            "child_role": kwargs.get("child_role"),
            "duration_seconds": round(duration_ms / 1000, 3),
        },
    )


def register(ctx) -> None:
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    ctx.register_hook("subagent_stop", _on_subagent_stop)
    ctx.register_cli_command(
        name="audit",
        help="Verify, list, show and prune the tamper-evident audit trail",
        setup_fn=cli.setup_parser,
        handler_fn=cli.run,
        description="Inspect the hash-chained audit log at <HERMES_HOME>/logs/audit-trail.jsonl.",
    )
